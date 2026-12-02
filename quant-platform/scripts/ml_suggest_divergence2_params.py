from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from optimize_divergence2_params import (  # noqa: E402
    BASE_PARAMS,
    PARAM_COLUMNS,
    add_params,
    aggregate_yearly_metrics,
    sample_global_params,
    sample_local_params,
    sample_tight_local_params,
    score_metrics,
    unprefix_metrics,
)


from quant_platform.config import RESULT_DIR
from quant_platform.metrics import METRICS_VERSION
DEFAULT_INPUT_ROOT = RESULT_DIR
DEFAULT_OUTPUT_DIR = RESULT_DIR / "ml_suggest"
YEAR_METRIC_NAMES = [
    "cumulative_return",
    "annual_return",
    "max_drawdown",
    "sharpe",
    "win_rate",
    "avg_trade_return",
    "best_trade_return",
    "worst_trade_return",
    "trade_count",
    "buy_count",
    "sell_count",
    "final_value",
]
HISTORY_METRIC_COLUMNS = [
    "hist_cumulative_return",
    "hist_win_rate",
    "hist_trade_count",
    "hist_annual_return",
    "hist_max_drawdown",
]


@dataclass
class HistoryLoadResult:
    frame: pd.DataFrame
    files_scanned: int
    rows_seen: int
    rows_used: int


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a model on historical divergence2 optimization results and suggest new params."
    )
    parser.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--candidate-count", type=int, default=100_000)
    parser.add_argument("--top-n", type=int, default=1000)
    parser.add_argument("--top-bases", type=int, default=25, help="How many best historical params to search around.")
    parser.add_argument("--global-ratio", type=float, default=0.35, help="Share of candidates sampled from broad space.")
    parser.add_argument(
        "--local-mode",
        choices=["standard", "tight"],
        default="standard",
        help="Local candidate sampler used for the non-global share.",
    )
    parser.add_argument("--model", choices=["random_forest", "lightgbm"], default="random_forest")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu", help="Only used by --model lightgbm.")
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05, help="Only used by --model lightgbm.")
    parser.add_argument("--num-leaves", type=int, default=31, help="Only used by --model lightgbm.")
    parser.add_argument("--min-score", type=float, default=-998.0)
    parser.add_argument(
        "--score-years",
        default="",
        help="Optional comma-separated years to recompute the training score from yearly metrics, e.g. 2024,2025,2026.",
    )
    parser.add_argument(
        "--score-min-trades",
        type=int,
        default=0,
        help="Minimum trades used by the recomputed score. Defaults to 10 trades per score year.",
    )
    parser.add_argument(
        "--score-target-trades",
        type=int,
        default=0,
        help="Optional preferred total trade count used by recomputed training scores.",
    )
    parser.add_argument(
        "--score-max-trades",
        type=int,
        default=0,
        help="Optional upper comfort bound used by recomputed training scores.",
    )
    parser.add_argument(
        "--score-mode",
        choices=["default", "winrate65", "profit400_win65", "profit1000_win75_dd8", "profit1000_win80_train"],
        default="default",
        help=(
            "default uses the original score formula; winrate65 recomputes a high-win-rate score; "
            "profit400_win65 targets cumulative return > 400%%, win rate > 65%%, and enough trades; "
            "profit1000_win75_dd8 targets cumulative return > 1000%%, win rate > 75%%, "
            "at least 90 trades, and max drawdown <= 8%%; "
            "profit1000_win80_train is the train-only score for >=1000%% return, >=80%% win rate, "
            "and at least 90 trades."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260514)
    parser.add_argument("--allow-seen", action="store_true", help="Allow suggesting params already present in history.")
    parser.add_argument("--save-all", action="store_true", help="Also write all generated candidates with predictions.")
    parser.add_argument(
        "--diversify-top",
        action="store_true",
        help="Interleave high-prediction candidates with lower-entry and longer-hold profit-style candidates.",
    )
    parser.add_argument(
        "--frequency-relax",
        action="store_true",
        help="Bias generated candidates toward looser entry/setup filters and more trades.",
    )
    args = parser.parse_args()
    from research.common import archived_search_cli
    archived_search_cli()

    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    score_years = parse_score_years(str(args.score_years))
    score_min_trades = int(args.score_min_trades or (len(score_years) * 10 if score_years else 0))
    score_target_trades = int(args.score_target_trades or 0)
    score_max_trades = int(args.score_max_trades or 0)
    loaded = load_history(
        input_root,
        float(args.min_score),
        score_years,
        score_min_trades,
        score_target_trades,
        score_max_trades,
        str(args.score_mode),
    )
    if loaded.frame.empty:
        raise SystemExit(f"No compatible continuous-account scored rows found under {input_root}; rerun minute verification with current metrics before ML suggestion.")
    if len(loaded.frame) < 30:
        raise SystemExit(f"Need at least 30 usable rows, found {len(loaded.frame)}")

    model, metrics, importances = train_model(loaded.frame, args)
    candidates = generate_candidates(
        history=loaded.frame,
        count=int(args.candidate_count),
        seed=int(args.seed),
        top_bases=int(args.top_bases),
        global_ratio=float(args.global_ratio),
        local_mode=str(args.local_mode),
        allow_seen=bool(args.allow_seen),
        frequency_relax=bool(args.frequency_relax),
    )
    if candidates.empty:
        raise SystemExit("No candidates generated.")

    candidates["predicted_score"] = model.predict(candidates[PARAM_COLUMNS])
    if args.diversify_top:
        top_rows = select_diverse_top(candidates, max(1, int(args.top_n)))
    else:
        top_rows = candidates.sort_values("predicted_score", ascending=False).head(max(1, int(args.top_n))).copy()
    top_rows.insert(0, "rank", range(1, len(top_rows) + 1))
    top_rows["predicted_score"] = top_rows["predicted_score"].round(6)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    top_path = output_dir / f"ml_suggest_top_{stamp}.csv"
    all_path = output_dir / f"ml_suggest_all_{stamp}.csv"
    feature_path = output_dir / f"ml_suggest_feature_importance_{stamp}.csv"
    best_json_path = output_dir / f"ml_suggest_best_params_{stamp}.json"
    report_path = output_dir / f"ml_suggest_report_{stamp}.json"

    top_rows.to_csv(top_path, index=False, encoding="utf-8-sig")
    importances.to_csv(feature_path, index=False, encoding="utf-8-sig")
    if args.save_all:
        candidates.sort_values("predicted_score", ascending=False).to_csv(all_path, index=False, encoding="utf-8-sig")

    best = top_rows.iloc[0]
    best_params = coerce_params(best.to_dict())
    best_json_path.write_text(
        json.dumps(
            {
                "best_params": best_params,
                "predicted_score": float(best["predicted_score"]),
                "generated_at": date.today().isoformat(),
                "source": "ml_suggest_divergence2_params.py",
                "training_score_years": score_years,
                "training_score_min_trades": score_min_trades,
                "training_score_target_trades": score_target_trades,
                "training_score_max_trades": score_max_trades,
                "training_score_mode": str(args.score_mode),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report = {
        "input_root": str(input_root),
        "output_dir": str(output_dir),
        "files_scanned": loaded.files_scanned,
        "rows_seen": loaded.rows_seen,
        "rows_used": loaded.rows_used,
        "unique_train_rows": len(loaded.frame),
        "candidate_count_requested": int(args.candidate_count),
        "candidate_count_generated": len(candidates),
        "top_n": int(args.top_n),
        "top_bases": int(args.top_bases),
        "global_ratio": float(args.global_ratio),
        "local_mode": str(args.local_mode),
        "frequency_relax": bool(args.frequency_relax),
        "diversify_top": bool(args.diversify_top),
        "score_years": score_years,
        "score_min_trades": score_min_trades,
        "score_target_trades": score_target_trades,
        "score_max_trades": score_max_trades,
        "score_mode": str(args.score_mode),
        "min_score": float(args.min_score),
        "trees": int(args.trees),
        "seed": int(args.seed),
        "metrics": metrics,
        "top_path": str(top_path),
        "feature_importance_path": str(feature_path),
        "best_params_json": str(best_json_path),
        "all_path": str(all_path) if args.save_all else "",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[ml-suggest] rows_used={loaded.rows_used} unique_train={len(loaded.frame)} files={loaded.files_scanned}", flush=True)
    if score_years:
        print(f"[ml-suggest] training score_years={','.join(score_years)} score_min_trades={score_min_trades}", flush=True)
    if score_target_trades:
        print(
            f"[ml-suggest] training frequency target={score_target_trades} max={score_max_trades or 'off'}",
            flush=True,
        )
    if args.score_mode != "default":
        print(f"[ml-suggest] training score_mode={args.score_mode}", flush=True)
    print(f"[ml-suggest] model r2_test={metrics.get('test_r2')} mae_test={metrics.get('test_mae')}", flush=True)
    print(f"[ml-suggest] candidates={len(candidates)} top={top_path}", flush=True)
    print(f"[ml-suggest] best predicted={float(best['predicted_score']):.6f} json={best_json_path}", flush=True)


def load_history(
    input_root: Path,
    min_score: float,
    score_years: list[str] | None = None,
    score_min_trades: int = 0,
    score_target_trades: int = 0,
    score_max_trades: int = 0,
    score_mode: str = "default",
) -> HistoryLoadResult:
    score_years = score_years or []
    rows: list[dict[str, Any]] = []
    files_scanned = 0
    rows_seen = 0
    for path in input_root.rglob("*.csv"):
        if path.stat().st_size <= 0:
            continue
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames or "score" not in reader.fieldnames:
                    continue
                required_params = {
                    "max_positions",
                    "hold_days",
                    "stop_loss",
                    "entry_min_high_from_open_pct_chg",
                }
                if not required_params.issubset(set(reader.fieldnames)):
                    continue
                files_scanned += 1
                for row in reader:
                    rows_seen += 1
                    if row.get("all_metrics_version") != METRICS_VERSION or row.get("all_aggregation_mode") != "continuous":
                        continue
                    if score_years:
                        start, end = row.get("all_start_date", "")[:4], row.get("all_end_date", "")[:4]
                        if not start.isdigit() or not end.isdigit() or {str(y) for y in range(int(start), int(end) + 1)} != set(score_years):
                            continue
                    metrics = None
                    if score_years:
                        metrics = unprefix_metrics("all", row)
                        if metrics is None:
                            continue
                        score = score_metrics(
                            metrics,
                            score_min_trades,
                            score_target_trades,
                            score_max_trades,
                            score_mode,
                        )
                    elif score_mode != "default":
                        if not has_year_metrics(row, "all"):
                            continue
                        metrics = unprefix_metrics("all", row)
                        score = score_metrics(
                            metrics,
                            score_min_trades,
                            score_target_trades,
                            score_max_trades,
                            score_mode,
                        )
                    else:
                        try:
                            score = float(row.get("score") or -999.0)
                        except (TypeError, ValueError):
                            continue
                    if score <= min_score:
                        continue
                    try:
                        params = coerce_params(row)
                    except (TypeError, ValueError):
                        continue
                    params["score"] = score
                    if metrics is None and has_year_metrics(row, "all"):
                        metrics = unprefix_metrics("all", row)
                    params.update(history_metric_values(metrics))
                    rows.append(params)
        except OSError:
            continue

    if not rows:
        return HistoryLoadResult(pd.DataFrame(), files_scanned, rows_seen, 0)

    frame = pd.DataFrame(rows)
    frame["_param_key"] = frame[PARAM_COLUMNS].apply(lambda item: json.dumps(item.to_dict(), sort_keys=True), axis=1)
    frame = frame.sort_values("score", ascending=False).drop_duplicates("_param_key", keep="first")
    frame = frame.drop(columns=["_param_key"]).reset_index(drop=True)
    return HistoryLoadResult(frame, files_scanned, rows_seen, len(rows))


def parse_score_years(raw: str) -> list[str]:
    years: list[str] = []
    seen: set[str] = set()
    for item in raw.replace("，", ",").split(","):
        year = item.strip()
        if not year:
            continue
        if len(year) != 4 or not year.isdigit():
            raise SystemExit(f"Invalid --score-years item: {year!r}")
        if year in seen:
            continue
        seen.add(year)
        years.append(year)
    return years


def recompute_score_from_years(
    row: dict[str, Any],
    years: list[str],
    min_trades: int,
    target_trades: int = 0,
    max_trades: int = 0,
    score_mode: str = "default",
) -> float | None:
    metrics = aggregate_metrics_from_years(row, years)
    if metrics is None:
        return None
    return score_metrics(metrics, min_trades, target_trades, max_trades, score_mode)


def aggregate_metrics_from_years(row: dict[str, Any], years: list[str]) -> dict[str, Any] | None:
    yearly: dict[str, dict[str, Any]] = {}
    for year in years:
        if not has_year_metrics(row, year):
            return None
        yearly[year] = unprefix_metrics(year, row)
    metrics = aggregate_yearly_metrics(yearly)
    if not metrics:
        return None
    return metrics


def history_metric_values(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {name: 0.0 for name in HISTORY_METRIC_COLUMNS}
    return {
        "hist_cumulative_return": safe_float(metrics.get("cumulative_return")),
        "hist_win_rate": safe_float(metrics.get("win_rate")),
        "hist_trade_count": int(safe_float(metrics.get("trade_count"))),
        "hist_annual_return": safe_float(metrics.get("annual_return")),
        "hist_max_drawdown": safe_float(metrics.get("max_drawdown")),
    }


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def has_year_metrics(row: dict[str, Any], year: str) -> bool:
    return any(row.get(f"{year}_{name}") not in ("", None) for name in YEAR_METRIC_NAMES)


def train_model(frame: pd.DataFrame, args: argparse.Namespace) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    x = frame[PARAM_COLUMNS]
    y = frame["score"].astype(float)
    test_size = 0.2 if len(frame) >= 100 else 0.25
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=int(args.seed))
    device_effective = str(args.device)
    if args.model == "lightgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(
            n_estimators=max(50, int(args.trees)),
            learning_rate=float(args.learning_rate),
            num_leaves=max(8, int(args.num_leaves)),
            min_child_samples=10,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="regression",
            device_type=str(args.device),
            gpu_use_dp=False,
            n_jobs=-1,
            random_state=int(args.seed),
            verbosity=-1,
        )
        try:
            model.fit(x_train, y_train)
        except Exception as exc:
            if args.device != "gpu":
                raise
            print(f"[ml-suggest] LightGBM GPU failed, falling back to CPU: {type(exc).__name__}: {exc}", flush=True)
            device_effective = "cpu"
            model = LGBMRegressor(
                n_estimators=max(50, int(args.trees)),
                learning_rate=float(args.learning_rate),
                num_leaves=max(8, int(args.num_leaves)),
                min_child_samples=10,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                objective="regression",
                device_type="cpu",
                n_jobs=-1,
                random_state=int(args.seed),
                verbosity=-1,
            )
            model.fit(x_train, y_train)
    else:
        model = RandomForestRegressor(
            n_estimators=max(50, int(args.trees)),
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=int(args.seed),
        )
        model.fit(x_train, y_train)
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    metrics = {
        "model": str(args.model),
        "requested_device": str(args.device),
        "effective_device": device_effective,
        "train_r2": round(float(r2_score(y_train, train_pred)), 6),
        "test_r2": round(float(r2_score(y_test, test_pred)), 6),
        "train_mae": round(float(mean_absolute_error(y_train, train_pred)), 6),
        "test_mae": round(float(mean_absolute_error(y_test, test_pred)), 6),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "best_history_score": round(float(y.max()), 6),
        "median_history_score": round(float(y.median()), 6),
    }
    importances = pd.DataFrame(
        {
            "param": PARAM_COLUMNS,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importances["importance"] = importances["importance"].round(8)
    return model, metrics, importances


def generate_candidates(
    history: pd.DataFrame,
    count: int,
    seed: int,
    top_bases: int,
    global_ratio: float,
    local_mode: str,
    allow_seen: bool,
    frequency_relax: bool = False,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    if not allow_seen:
        for _, row in history.iterrows():
            seen.add(json.dumps(coerce_params(row.to_dict()), sort_keys=True))

    bases = select_candidate_bases(history, top_bases)
    global_target = int(count * max(0.0, min(1.0, global_ratio)))
    attempts = 0
    while len(rows) < count and attempts < count * 100:
        attempts += 1
        if len(rows) < global_target:
            params = sample_global_params(rng, BASE_PARAMS)
        elif local_mode == "tight":
            params = sample_tight_local_params(rng, rng.choice(bases))
        else:
            params = sample_local_params(rng, rng.choice(bases))
        if frequency_relax:
            params = relax_frequency_params(rng, params)
        add_params(rows, seen, params)
    return pd.DataFrame(rows, columns=PARAM_COLUMNS)


def select_candidate_bases(history: pd.DataFrame, top_bases: int) -> list[dict[str, Any]]:
    """Use score, high-profit, high-win, and target-near samples as local anchors."""
    target = max(1, int(top_bases))
    frames: list[pd.DataFrame] = [history.sort_values("score", ascending=False).head(target)]
    if all(column in history.columns for column in HISTORY_METRIC_COLUMNS):
        eligible = history[history["hist_trade_count"].astype(float) >= 25].copy()
        if not eligible.empty:
            side = max(1, target // 2)
            frames.append(eligible.sort_values("hist_cumulative_return", ascending=False).head(side))
            frames.append(eligible.sort_values("hist_win_rate", ascending=False).head(side))
            bridge = eligible[
                (eligible["hist_cumulative_return"].astype(float) >= 2.0)
                | (eligible["hist_win_rate"].astype(float) >= 0.55)
            ].copy()
            if not bridge.empty:
                bridge["_target_gap"] = (
                    (4.0 - bridge["hist_cumulative_return"].astype(float)).abs() * 0.55
                    + (0.65 - bridge["hist_win_rate"].astype(float)).abs() * 4.0
                    + (60.0 - bridge["hist_trade_count"].astype(float)).clip(lower=0) / 80.0
                )
                frames.append(bridge.sort_values("_target_gap", ascending=True).head(side))
            high_target = eligible[
                (eligible["hist_cumulative_return"].astype(float) >= 6.0)
                | (
                    (eligible["hist_win_rate"].astype(float) >= 0.72)
                    & (eligible["hist_trade_count"].astype(float) >= 70)
                )
            ].copy()
            if not high_target.empty:
                high_target["_target_gap"] = (
                    (10.0 - high_target["hist_cumulative_return"].astype(float)).clip(lower=0) * 0.32
                    + (0.75 - high_target["hist_win_rate"].astype(float)).clip(lower=0) * 8.0
                    + (90.0 - high_target["hist_trade_count"].astype(float)).clip(lower=0) / 55.0
                    + (high_target["hist_max_drawdown"].astype(float).abs() - 0.08).clip(lower=0) * 18.0
                )
                frames.append(high_target.sort_values("_target_gap", ascending=True).head(side))
            low_drawdown = eligible[
                (eligible["hist_max_drawdown"].astype(float).abs() <= 0.10)
                & (eligible["hist_cumulative_return"].astype(float) >= 3.0)
                & (eligible["hist_win_rate"].astype(float) >= 0.60)
                & (eligible["hist_trade_count"].astype(float) >= 60)
            ].copy()
            if not low_drawdown.empty:
                low_drawdown["_target_gap"] = (
                    (10.0 - low_drawdown["hist_cumulative_return"].astype(float)).clip(lower=0) * 0.40
                    + (0.75 - low_drawdown["hist_win_rate"].astype(float)).clip(lower=0) * 9.0
                    + (90.0 - low_drawdown["hist_trade_count"].astype(float)).clip(lower=0) / 45.0
                    + (low_drawdown["hist_max_drawdown"].astype(float).abs() - 0.08).clip(lower=0) * 24.0
                )
                frames.append(low_drawdown.sort_values("_target_gap", ascending=True).head(side))
    merged = pd.concat(frames, ignore_index=True)
    merged["_param_key"] = merged[PARAM_COLUMNS].apply(lambda item: json.dumps(item.to_dict(), sort_keys=True), axis=1)
    merged = merged.drop_duplicates("_param_key", keep="first").drop(columns=["_param_key"])
    return [coerce_params(row.to_dict()) for _, row in merged.iterrows()]


def select_diverse_top(candidates: pd.DataFrame, top_n: int) -> pd.DataFrame:
    sorted_all = candidates.sort_values("predicted_score", ascending=False)
    buckets = [
        sorted_all,
        candidates[
            (candidates["hold_days"] >= 8)
            & (candidates["entry_min_high_from_open_pct_chg"] >= 2.35)
            & (candidates["entry_min_high_from_open_pct_chg"] <= 3.35)
            & (candidates["min_turnover"] >= 5.0)
            & (candidates["min_turnover"] <= 6.6)
            & (candidates["day2_max_pct_chg"] >= 7.6)
        ].sort_values("predicted_score", ascending=False),
        candidates[
            (candidates["hold_days"] >= 8)
            & (candidates["entry_min_high_from_open_pct_chg"] <= 3.45)
            & (candidates["day2_max_pct_chg"] >= 7.4)
        ].sort_values("predicted_score", ascending=False),
        candidates[
            (candidates["entry_min_high_from_open_pct_chg"] <= 3.25)
            & (candidates["hold_days"] >= 7)
        ].sort_values("predicted_score", ascending=False),
        candidates[candidates["entry_min_high_from_open_pct_chg"] <= 3.25].sort_values(
            "predicted_score", ascending=False
        ),
        candidates[
            (candidates["entry_min_high_from_open_pct_chg"] > 3.25)
            & (candidates["entry_min_high_from_open_pct_chg"] <= 3.85)
        ].sort_values("predicted_score", ascending=False),
        candidates[candidates["hold_days"] >= 8].sort_values("predicted_score", ascending=False),
        candidates[
            (candidates["entry_min_high_from_open_pct_chg"] <= 3.60)
            & (candidates["min_turnover"] <= 6.5)
        ].sort_values("predicted_score", ascending=False),
        sorted_all,
    ]
    positions = [0 for _ in buckets]
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    while len(selected) < top_n:
        made_progress = False
        for index, bucket in enumerate(buckets):
            if len(selected) >= top_n:
                break
            while positions[index] < len(bucket):
                row = bucket.iloc[positions[index]].to_dict()
                positions[index] += 1
                key = json.dumps({column: row[column] for column in PARAM_COLUMNS}, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                selected.append(row)
                made_progress = True
                break
        if not made_progress:
            break
    return pd.DataFrame(selected, columns=[*PARAM_COLUMNS, "predicted_score"])


def relax_frequency_params(rng: random.Random, params: dict[str, Any]) -> dict[str, Any]:
    """Loosen the filters most likely to suppress trade count while preserving the same strategy shape."""
    relaxed = dict(params)

    relaxed["max_positions"] = rng.choice([2, 3, 4])
    relaxed["hold_days"] = rng.choice([4, 5, 6, 7])
    relaxed["stop_loss"] = round(rng.choice([x / 10000 for x in range(-200, -105, 5)]), 4)

    relaxed["min_turnover"] = round(rng.uniform(3.5, 5.8), 1)
    relaxed["max_turnover"] = round(rng.uniform(max(18.0, relaxed["min_turnover"] + 12.0), 48.0), 1)
    relaxed["range_min_amplitude_30"] = round(rng.uniform(0.14, 0.27), 3)
    relaxed["range_min_return_20"] = round(rng.uniform(0.02, 0.105), 3)

    relaxed["day1_min_volume_ratio"] = round(rng.uniform(0.65, 1.05), 2)
    relaxed["day1_max_volume_ratio"] = round(rng.uniform(2.8, 4.6), 2)
    relaxed["day2_min_pct_chg"] = round(rng.uniform(-3.8, -1.2), 1)
    relaxed["day2_max_pct_chg"] = round(rng.uniform(5.5, 7.8), 1)
    relaxed["day2_max_volume_ratio"] = round(rng.uniform(1.75, 2.35), 2)
    relaxed["day2_min_close_position"] = round(rng.uniform(0.50, 0.66), 2)
    relaxed["day2_max_upper_shadow"] = round(rng.uniform(0.065, 0.105), 3)
    relaxed["day2_min_close_vs_day1_close"] = round(rng.uniform(0.985, 1.004), 3)

    relaxed["entry_min_open_gap_pct_chg"] = round(rng.uniform(1.0, 2.0), 2)
    relaxed["entry_max_open_gap_pct_chg"] = round(rng.uniform(4.2, 6.2), 2)
    relaxed["entry_min_high_from_open_pct_chg"] = round(rng.uniform(3.3, 4.35), 2)
    relaxed["profit_protect_trigger"] = round(rng.choice([0.0, rng.uniform(0.035, 0.08)]), 4)
    relaxed["profit_protect_floor"] = round(rng.choice([0.0, rng.uniform(-0.002, 0.012)]), 4)
    relaxed["trailing_stop_trigger"] = round(rng.choice([0.0, rng.uniform(0.08, 0.16)]), 4)
    relaxed["trailing_stop_drawdown"] = round(rng.choice([0.0, rng.uniform(0.035, 0.075)]), 4)
    relaxed["partial_take_profit_trigger"] = round(rng.choice([0.0, rng.uniform(0.06, 0.15)]), 4)
    relaxed["partial_take_profit_ratio"] = round(rng.choice([0.0, rng.uniform(0.25, 0.55)]), 2)
    relaxed["partial_take_profit2_trigger"] = round(rng.choice([0.0, rng.uniform(0.12, 0.24)]), 4)
    relaxed["partial_take_profit2_ratio"] = round(rng.choice([0.0, rng.uniform(0.04, 0.35)]), 2)
    relaxed["entry_day_stop_loss"] = 0.0
    relaxed["entry_confirm_bars"] = rng.choice([0, 0, 1, 1, 2])
    relaxed["entry_confirm_pullback"] = round(rng.choice([0.0, 0.003, 0.005, 0.008, 0.01]), 4)
    if relaxed["entry_max_open_gap_pct_chg"] <= relaxed["entry_min_open_gap_pct_chg"]:
        relaxed["entry_max_open_gap_pct_chg"] = round(relaxed["entry_min_open_gap_pct_chg"] + 2.5, 2)
    if relaxed["day2_max_pct_chg"] <= relaxed["day2_min_pct_chg"]:
        relaxed["day2_max_pct_chg"] = round(relaxed["day2_min_pct_chg"] + 5.0, 1)
    if relaxed["day1_max_volume_ratio"] <= relaxed["day1_min_volume_ratio"]:
        relaxed["day1_max_volume_ratio"] = round(relaxed["day1_min_volume_ratio"] + 2.0, 2)
    return relaxed


def coerce_params(row: dict[str, Any]) -> dict[str, Any]:
    params = dict(BASE_PARAMS)
    for key in PARAM_COLUMNS:
        value = row.get(key, params.get(key))
        if value in ("", None):
            value = params.get(key)
        if isinstance(params.get(key), int):
            params[key] = int(float(value))
        else:
            params[key] = float(value)
    return params


if __name__ == "__main__":
    main()
