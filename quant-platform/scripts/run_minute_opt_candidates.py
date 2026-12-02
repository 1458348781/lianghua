from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from optimize_divergence2_minute import (  # noqa: E402
    DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS,
    DEFAULT_MINUTE_PARQUET_ROOT,
    init_worker,
    load_years_data,
    run_combo,
)
from optimize_divergence2_params import (  # noqa: E402
    BASE_PARAMS,
    PARAM_COLUMNS,
    result_fieldnames,
    write_yearly_report,
)


from quant_platform.config import RESULT_DIR, MINUTE_PARQUET_ROOT

DEFAULT_OUTPUT_DIR = RESULT_DIR / 'ml_candidate_verify'


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real minute backtests for params suggested by ML.")
    parser.add_argument("--candidate-csv", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=0, help="Submit this many candidates per batch. 0 means all at once.")
    parser.add_argument(
        "--early-stop-no-improve",
        type=int,
        default=0,
        help="Stop after this many completed candidates fail to beat the running best score. 0 disables.",
    )
    parser.add_argument(
        "--baseline-score",
        type=float,
        default=-999.0,
        help="Initial best score used by --early-stop-no-improve.",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--board", choices=["all", "main", "chinext", "star"], default="all")
    parser.add_argument("--min-trades", type=int, default=40)
    parser.add_argument(
        "--target-trades",
        type=int,
        default=0,
        help="Optional preferred total trade count. Adds a mild frequency penalty/reward when > 0.",
    )
    parser.add_argument(
        "--max-trades",
        type=int,
        default=0,
        help="Optional upper comfort bound for total trade count. Only used with --target-trades.",
    )
    parser.add_argument(
        "--score-mode",
        choices=["default", "winrate65", "profit400_win65", "profit1000_win75_dd8", "profit1000_win80_train"],
        default="default",
        help=(
            "default uses the original score; winrate65 ranks by win rate >= 65%%; "
            "profit400_win65 targets cumulative return > 400%%, win rate > 65%%, and enough trades; "
            "profit1000_win75_dd8 targets cumulative return > 1000%%, win rate > 75%%, "
            "at least 90 trades, and max drawdown <= 8%%; "
            "profit1000_win80_train is the train-only score for >=1000%% return, >=80%% win rate, "
            "and at least 90 trades."
        ),
    )
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--symbol-limit", type=int, default=0)
    parser.add_argument("--initial-cash", type=float, default=1_000_000)
    parser.add_argument("--commission-rate", type=float, default=0.0003)
    parser.add_argument("--slippage-rate", type=float, default=0.001)
    parser.add_argument("--stamp-tax-rate", type=float, default=0.001)
    parser.add_argument("--minute-parquet-root", default=str(DEFAULT_MINUTE_PARQUET_ROOT))
    parser.add_argument("--minute-db-template", default="")
    parser.add_argument(
        "--minute-cache-max-symbol-days",
        type=int,
        default=DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS,
        help="Per worker parquet minute cache size in symbol-days. Use 0 to disable.",
    )
    args = parser.parse_args()
    from research.common import archived_search_cli
    archived_search_cli()

    candidate_path = Path(args.candidate_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = load_candidates(candidate_path, int(args.limit))
    if not candidates:
        raise SystemExit(f"No usable candidates found: {candidate_path}")

    years = list(range(int(args.start_date[:4]), int(args.end_date[:4]) + 1))
    years_data = load_years_data(years, args.start_date, args.end_date, args.board, args.symbol_limit)
    if not years_data:
        raise SystemExit("No daily data loaded.")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    fieldnames = ["candidate_rank", "predicted_score", *result_fieldnames(list(years_data))]
    summary_path = output_dir / f"ml_candidate_verify_{stamp}.csv"
    top_path = output_dir / f"ml_candidate_verify_top_{stamp}.csv"
    yearly_path = output_dir / f"ml_candidate_verify_yearly_top_{stamp}.csv"
    config_path = output_dir / f"ml_candidate_verify_config_{stamp}.json"
    config = {
        "candidate_csv": str(candidate_path),
        "candidate_count": len(candidates),
        "limit": args.limit,
        "batch_size": args.batch_size,
        "early_stop_no_improve": args.early_stop_no_improve,
        "baseline_score": args.baseline_score,
        "workers": args.workers,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "board": args.board,
        "years": list(years_data),
        "symbols_by_year": {year: len(item.symbols) for year, item in years_data.items()},
        "min_trades": args.min_trades,
        "target_trades": args.target_trades,
        "max_trades": args.max_trades,
        "score_mode": args.score_mode,
        "top_n": args.top_n,
        "minute_parquet_root": args.minute_parquet_root,
        "minute_db_template": args.minute_db_template,
        "minute_cache_max_symbol_days": args.minute_cache_max_symbol_days,
        "costs": {
            "initial_cash": args.initial_cash,
            "commission_rate": args.commission_rate,
            "slippage_rate": args.slippage_rate,
            "stamp_tax_rate": args.stamp_tax_rate,
        },
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    worker_args = vars(args).copy()
    worker_args["local_search"] = False
    worker_args["seed"] = 0
    print(
        f"[candidate-verify] candidates={len(candidates)} workers={args.workers} "
        f"{args.start_date}..{args.end_date} output={summary_path}",
        flush=True,
    )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with summary_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers)), initializer=init_worker, initargs=(years_data, worker_args)) as pool:
            batch_size = int(args.batch_size or 0)
            if batch_size <= 0:
                batch_size = len(candidates)
            best_score = float(args.baseline_score)
            no_improve = 0
            completed = 0
            stop_requested = False
            for batch_start in range(0, len(candidates), batch_size):
                batch = candidates[batch_start : batch_start + batch_size]
                print(
                    f"[candidate-verify] batch={batch_start + 1}-{batch_start + len(batch)}/{len(candidates)} "
                    f"best_score={best_score:.6f}",
                    flush=True,
                )
                futures = {}
                for offset, item in enumerate(batch, start=1):
                    combo_id = 9_000_000 + batch_start + offset
                    futures[pool.submit(run_combo, combo_id, item["params"])] = item
                for future in as_completed(futures):
                    meta = futures[future]
                    row = future.result()
                    row["candidate_rank"] = meta.get("candidate_rank", "")
                    row["predicted_score"] = meta.get("predicted_score", "")
                    rows.append(row)
                    writer.writerow({key: row.get(key, "") for key in fieldnames})
                    completed += 1
                    score = float(row.get("score") or -999)
                    if score > best_score:
                        best_score = score
                        no_improve = 0
                    else:
                        no_improve += 1
                    if completed == 1 or completed % 25 == 0 or completed == len(candidates):
                        elapsed = time.perf_counter() - started
                        print(
                            f"[candidate-verify] done={completed}/{len(candidates)} elapsed={elapsed:.1f}s "
                            f"best_score={best_score:.6f} no_improve={no_improve}",
                            flush=True,
                        )
                fh.flush()
                if int(args.early_stop_no_improve or 0) > 0 and no_improve >= int(args.early_stop_no_improve):
                    print(
                        f"[candidate-verify] early stop: no_improve={no_improve} "
                        f">= {int(args.early_stop_no_improve)}",
                        flush=True,
                    )
                    stop_requested = True
                if stop_requested:
                    break

    top_rows = sorted(rows, key=lambda item: float(item.get("score") or -999), reverse=True)[: max(1, int(args.top_n))]
    write_rows(top_path, fieldnames, top_rows)
    write_yearly_report(yearly_path, top_rows, list(years_data))
    print(f"[candidate-verify] top={top_path}", flush=True)
    print(f"[candidate-verify] yearly top={yearly_path}", flush=True)


def load_candidates(path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required_params = {
            "max_positions",
            "hold_days",
            "stop_loss",
            "entry_min_high_from_open_pct_chg",
        }
        if not reader.fieldnames or not required_params.issubset(set(reader.fieldnames)):
            raise ValueError(f"Candidate CSV must contain core parameter columns: {path}")
        for row in reader:
            params = coerce_params(row)
            key = json.dumps(params, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "candidate_rank": row.get("rank") or row.get("candidate_rank", ""),
                    "predicted_score": row.get("predicted_score", ""),
                    "params": params,
                }
            )
            if len(rows) >= limit:
                break
    return rows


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


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


if __name__ == "__main__":
    main()
