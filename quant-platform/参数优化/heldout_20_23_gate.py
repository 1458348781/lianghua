from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PARAM_COLUMNS = [
    "max_positions",
    "hold_days",
    "stop_loss",
    "min_price",
    "max_price",
    "min_turnover",
    "max_turnover",
    "day1_min_volume_ratio",
    "day1_max_volume_ratio",
    "range_min_amplitude_30",
    "range_min_return_20",
    "day2_min_pct_chg",
    "day2_max_pct_chg",
    "day2_max_volume_ratio",
    "day2_min_close_position",
    "day2_max_upper_shadow",
    "day2_min_close_vs_day1_close",
    "entry_min_open_gap_pct_chg",
    "entry_max_open_gap_pct_chg",
    "entry_min_high_from_open_pct_chg",
    "profit_protect_trigger",
    "profit_protect_floor",
    "trailing_stop_trigger",
    "trailing_stop_drawdown",
    "partial_take_profit_trigger",
    "partial_take_profit_ratio",
    "partial_take_profit2_trigger",
    "partial_take_profit2_ratio",
    "entry_day_stop_loss",
    "entry_confirm_bars",
    "entry_confirm_pullback",
    "account_stop_drawdown",
    "account_stop_cooldown_days",
    "large_loss_cooldown_pct",
    "large_loss_cooldown_days",
    "market_min_ret20",
    "market_min_breadth20",
    "market_min_limitup_avg5",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/test gate for the 2024-2026 train and 2020-2023 heldout workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("filter-train", help="Filter frozen train candidates that satisfy train-only targets.")
    train.add_argument("--train-csv", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--min-return", type=float, default=10.0)
    train.add_argument("--min-win-rate", type=float, default=0.80)
    train.add_argument("--min-trades", type=int, default=90)
    train.add_argument("--max-drawdown", type=float, default=0.15)
    train.add_argument("--min-year-return", type=float, default=0.0)
    train.add_argument("--min-year-win-rate", type=float, default=0.60)
    train.add_argument("--min-year-trades", type=int, default=10)
    train.add_argument("--max-year-drawdown", type=float, default=0.20)
    train.add_argument("--limit", type=int, default=100)

    report = subparsers.add_parser("test-report", help="Compare frozen train metrics with heldout test metrics.")
    report.add_argument("--train-csv", required=True)
    report.add_argument("--test-csv", required=True)
    report.add_argument("--output-dir", required=True)
    report.add_argument("--effect-ratio", type=float, default=0.70)
    report.add_argument("--min-test-return", type=float, default=0.0)

    args = parser.parse_args()
    if args.command == "filter-train":
        filter_train(args)
    elif args.command == "test-report":
        test_report(args)


def filter_train(args: argparse.Namespace) -> None:
    train_path = Path(args.train_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(train_path)
    frame = normalize_param_columns(frame)
    mask = (
        (num(frame, "all_cumulative_return") >= float(args.min_return))
        & (num(frame, "all_win_rate") >= float(args.min_win_rate))
        & (num(frame, "all_trade_count") >= int(args.min_trades))
        & (num(frame, "all_max_drawdown").abs() <= float(args.max_drawdown))
    )
    for year in ("2024", "2025", "2026"):
        if f"{year}_cumulative_return" not in frame.columns:
            raise SystemExit(f"Missing required train year column: {year}_cumulative_return")
        mask &= num(frame, f"{year}_cumulative_return") >= float(args.min_year_return)
        mask &= num(frame, f"{year}_win_rate") >= float(args.min_year_win_rate)
        mask &= num(frame, f"{year}_trade_count") >= int(args.min_year_trades)
        mask &= num(frame, f"{year}_max_drawdown").abs() <= float(args.max_year_drawdown)

    passed = frame[mask].copy()
    if not passed.empty:
        passed["_param_key"] = param_key(passed)
        passed = passed.sort_values(
            ["all_cumulative_return", "all_win_rate", "score"],
            ascending=[False, False, False],
        ).drop_duplicates("_param_key", keep="first")
        passed = passed.drop(columns=["_param_key"])
    passed = passed.head(max(1, int(args.limit)))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate_path = output_dir / f"train_pass_candidates_{stamp}.csv"
    summary_path = output_dir / f"train_pass_summary_{stamp}.json"
    output = passed.copy()
    if not output.empty:
        output.insert(0, "rank", range(1, len(output) + 1))
    output.to_csv(candidate_path, index=False, encoding="utf-8-sig")
    summary = {
        "source": str(train_path),
        "rows": int(len(frame)),
        "passed": int(len(passed)),
        "candidate_csv": str(candidate_path),
        "criteria": {
            "min_return": float(args.min_return),
            "min_win_rate": float(args.min_win_rate),
            "min_trades": int(args.min_trades),
            "max_drawdown": float(args.max_drawdown),
            "min_year_return": float(args.min_year_return),
            "min_year_win_rate": float(args.min_year_win_rate),
            "min_year_trades": int(args.min_year_trades),
            "max_year_drawdown": float(args.max_year_drawdown),
        },
        "best": top_metrics(passed.iloc[0].to_dict()) if not passed.empty else {},
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[heldout-gate] train rows={len(frame)} passed={len(passed)} candidates={candidate_path}", flush=True)
    print(f"[heldout-gate] summary={summary_path}", flush=True)


def test_report(args: argparse.Namespace) -> None:
    train_path = Path(args.train_csv)
    test_path = Path(args.test_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train = normalize_param_columns(pd.read_csv(train_path))
    test = normalize_param_columns(pd.read_csv(test_path))
    train["_param_key"] = param_key(train)
    test["_param_key"] = param_key(test)
    train = train.drop_duplicates("_param_key", keep="first")
    test = test.drop_duplicates("_param_key", keep="first")
    merged = train.merge(test, on="_param_key", suffixes=("_train", "_test"))
    ratio = float(args.effect_ratio)
    if merged.empty:
        raise SystemExit("No train/test parameter matches found.")

    merged["test_return_ratio"] = safe_div(num(merged, "all_cumulative_return_test"), num(merged, "all_cumulative_return_train"))
    merged["test_win_ratio"] = safe_div(num(merged, "all_win_rate_test"), num(merged, "all_win_rate_train"))
    merged["test_trade_ratio"] = safe_div(num(merged, "all_trade_count_test"), num(merged, "all_trade_count_train"))
    merged["heldout_pass"] = (
        (num(merged, "all_cumulative_return_test") >= num(merged, "all_cumulative_return_train") * ratio)
        & (num(merged, "all_win_rate_test") >= num(merged, "all_win_rate_train") * ratio)
        & (num(merged, "all_trade_count_test") >= (num(merged, "all_trade_count_train") * ratio).apply(math.ceil))
        & (num(merged, "all_cumulative_return_test") >= float(args.min_test_return))
    )
    merged = merged.sort_values(
        ["heldout_pass", "test_return_ratio", "all_cumulative_return_test"],
        ascending=[False, False, False],
    )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    report_csv = output_dir / f"heldout_test_report_{stamp}.csv"
    report_json = output_dir / f"heldout_test_report_{stamp}.json"
    merged.to_csv(report_csv, index=False, encoding="utf-8-sig")
    best = merged.iloc[0].to_dict()
    summary = {
        "train_csv": str(train_path),
        "test_csv": str(test_path),
        "matched": int(len(merged)),
        "passed": int(merged["heldout_pass"].sum()),
        "effect_ratio": ratio,
        "report_csv": str(report_csv),
        "best": {
            "heldout_pass": bool(best.get("heldout_pass")),
            "train_cumulative_return": to_float(best.get("all_cumulative_return_train")),
            "train_win_rate": to_float(best.get("all_win_rate_train")),
            "train_trade_count": to_float(best.get("all_trade_count_train")),
            "test_cumulative_return": to_float(best.get("all_cumulative_return_test")),
            "test_win_rate": to_float(best.get("all_win_rate_test")),
            "test_trade_count": to_float(best.get("all_trade_count_test")),
            "test_return_ratio": to_float(best.get("test_return_ratio")),
            "test_win_ratio": to_float(best.get("test_win_ratio")),
            "test_trade_ratio": to_float(best.get("test_trade_ratio")),
        },
    }
    report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[heldout-gate] matched={len(merged)} passed={summary['passed']} report={report_csv}", flush=True)
    print(f"[heldout-gate] summary={report_json}", flush=True)


def normalize_param_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in PARAM_COLUMNS:
        if column not in out.columns:
            out[column] = 0.0
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0)
    return out


def param_key(frame: pd.DataFrame) -> pd.Series:
    return frame[PARAM_COLUMNS].round(8).astype(str).agg("|".join, axis=1).rename("_param_key")


def num(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([0.0] * len(frame), index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def safe_div(left: pd.Series, right: pd.Series) -> pd.Series:
    return left.where(right != 0, 0.0) / right.where(right != 0, 1.0)


def top_metrics(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "score": to_float(row.get("score")),
        "cumulative_return": to_float(row.get("all_cumulative_return")),
        "win_rate": to_float(row.get("all_win_rate")),
        "trade_count": to_float(row.get("all_trade_count")),
        "max_drawdown": to_float(row.get("all_max_drawdown")),
    }


def to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    main()
