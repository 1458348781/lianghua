from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.backtest import BacktestEngine  # noqa: E402
from quant_platform.screener import scan_start_with_buffer  # noqa: E402
from quant_platform.storage import MarketDatabase  # noqa: E402
from quant_platform.strategy import create_strategy  # noqa: E402


RESULT_DIR = Path(r"D:\lianghua\result2")
_WORKER_YEARS_DATA: dict[str, "YearData"] = {}
_WORKER_ARGS: dict[str, Any] = {}

BASE_PARAMS: dict[str, Any] = {
    "max_positions": 2,
    "hold_days": 5,
    "stop_loss": -0.0115,
    "min_price": 3,
    "max_price": 500,
    "min_turnover": 5.7,
    "max_turnover": 40.2,
    "day1_min_volume_ratio": 0.85,
    "day1_max_volume_ratio": 3.26,
    "range_min_amplitude_30": 0.245,
    "range_min_return_20": 0.091,
    "day2_min_pct_chg": -2.6,
    "day2_max_pct_chg": 6.2,
    "day2_max_volume_ratio": 2.03,
    "day2_min_close_position": 0.66,
    "day2_max_upper_shadow": 0.082,
    "day2_min_close_vs_day1_close": 1.002,
    "entry_min_open_gap_pct_chg": 1.55,
    "entry_max_open_gap_pct_chg": 4.5,
    "entry_min_high_from_open_pct_chg": 4.5,
    "profit_protect_trigger": 0.0,
    "profit_protect_floor": 0.0,
    "trailing_stop_trigger": 0.0,
    "trailing_stop_drawdown": 0.0,
    "partial_take_profit_trigger": 0.0,
    "partial_take_profit_ratio": 0.0,
    "partial_take_profit2_trigger": 0.0,
    "partial_take_profit2_ratio": 0.0,
    "entry_day_stop_loss": 0.0,
    "entry_confirm_bars": 0,
    "entry_confirm_pullback": 0.0,
    "account_stop_drawdown": 0.0,
    "account_stop_cooldown_days": 0,
    "large_loss_cooldown_pct": 0.0,
    "large_loss_cooldown_days": 0,
    "market_min_ret20": -1.0,
    "market_min_breadth20": 0.0,
    "market_min_limitup_avg5": 0.0,
}

MODE_DEFAULTS = {
    "smoke": {"trials": 100, "workers": 4},
    "direction": {"trials": 500, "workers": 6},
    "formal": {"trials": 2000, "workers": 8},
    "overnight": {"trials": 8000, "workers": 8},
}

PARAM_COLUMNS = list(BASE_PARAMS)


@dataclass
class YearData:
    year: str
    start_date: str
    end_date: str
    symbols: list[str]
    history: dict[str, list[dict[str, Any]]]
    calendar: list[str]
    names: dict[str, str]


class InMemoryDb:
    def __init__(self, names: dict[str, str]) -> None:
        self._names = names

    def symbol_profiles(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        return {symbol: {"name": self._names.get(symbol, "")} for symbol in symbols}


class InMemoryPortal:
    def __init__(self, data: YearData) -> None:
        self.data = data
        self.db = InMemoryDb(data.names)

    def get_trade_calendar(self, symbols: list[str], start_date: str, end_date: str) -> list[str]:
        return self.data.calendar

    def get_prices(self, symbols: list[str], start_date: str, end_date: str) -> dict[str, list[dict[str, Any]]]:
        wanted = set(symbols)
        return {symbol: rows for symbol, rows in self.data.history.items() if symbol in wanted}


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize divergence2 parameters.")
    parser.add_argument("--mode", choices=list(MODE_DEFAULTS), default="smoke")
    parser.add_argument("--trials", type=int, default=0, help="Override mode trials.")
    parser.add_argument("--workers", type=int, default=0, help="Override mode workers.")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--board", choices=["all", "main", "chinext", "star"], default="all")
    parser.add_argument("--output-dir", default=str(RESULT_DIR))
    parser.add_argument("--seed", type=int, default=20260510)
    parser.add_argument("--min-trades", type=int, default=80)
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
        choices=["default", "winrate65", "profit400_win65", "profit1000_win75_dd8"],
        default="default",
        help=(
            "default optimizes the original score; winrate65 prioritizes win rate >= 65%; "
            "profit400_win65 targets cumulative return > 400%, win rate > 65%, and enough trades; "
            "profit1000_win75_dd8 targets cumulative return > 1000%, win rate > 75%, "
            "at least 90 trades, and max drawdown <= 8%."
        ),
    )
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--symbol-limit", type=int, default=0, help="Only for smoke testing.")
    parser.add_argument("--initial-cash", type=float, default=1_000_000)
    parser.add_argument("--commission-rate", type=float, default=0.0003)
    parser.add_argument("--slippage-rate", type=float, default=0.001)
    parser.add_argument("--stamp-tax-rate", type=float, default=0.001)
    parser.add_argument("--base-params-json", default="", help="JSON with best_params, base_params, or raw params.")
    parser.add_argument("--local-search", action="store_true", help="Sample near --base-params-json instead of broad random search.")
    args = parser.parse_args()

    defaults = MODE_DEFAULTS[args.mode]
    trials = args.trials or defaults["trials"]
    workers = args.workers or defaults["workers"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_params = load_base_params(Path(args.base_params_json)) if args.base_params_json else dict(BASE_PARAMS)
    params_list = sample_params(trials, args.seed, base_params=base_params, local_search=args.local_search)
    years = list(range(int(args.start_date[:4]), int(args.end_date[:4]) + 1))
    years_data = load_years_data(
        years=years,
        start_date=args.start_date,
        end_date=args.end_date,
        board=args.board,
        min_rows=30,
        symbol_limit=args.symbol_limit,
    )
    symbols_count = sum(len(item.symbols) for item in years_data.values())
    if not years_data or symbols_count <= 0:
        raise SystemExit("No symbols found. Please check database and date range.")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = output_dir / f"divergence2_opt_{args.mode}_{stamp}.csv"
    top_path = output_dir / f"divergence2_opt_top_{args.mode}_{stamp}.csv"
    config_path = output_dir / f"divergence2_opt_config_{args.mode}_{stamp}.json"
    yearly_path = output_dir / f"divergence2_opt_yearly_top_{args.mode}_{stamp}.csv"

    config = {
        "mode": args.mode,
        "trials": trials,
        "workers": workers,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "board": args.board,
        "years": list(years_data),
        "symbols_by_year": {year: len(item.symbols) for year, item in years_data.items()},
        "seed": args.seed,
        "min_trades": args.min_trades,
        "target_trades": args.target_trades,
        "max_trades": args.max_trades,
        "score_mode": args.score_mode,
        "top_n": args.top_n,
        "costs": {
            "initial_cash": args.initial_cash,
            "commission_rate": args.commission_rate,
            "slippage_rate": args.slippage_rate,
            "stamp_tax_rate": args.stamp_tax_rate,
        },
        "base_params_json": args.base_params_json,
        "local_search": args.local_search,
        "base_params": base_params,
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[opt] mode={args.mode} trials={trials} workers={workers} years={','.join(years_data)} "
        f"{args.start_date}..{args.end_date} output={summary_path}",
        flush=True,
    )

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    fieldnames = result_fieldnames(list(years_data))
    with summary_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=max(1, workers), initializer=init_worker, initargs=(years_data, vars(args))) as pool:
            futures = [
                pool.submit(run_combo, idx, params)
                for idx, params in enumerate(params_list, start=1)
            ]
            completed = 0
            best_score = None
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                writer.writerow({key: row.get(key, "") for key in fieldnames})
                completed += 1
                score = float(row.get("score") or -999)
                best_score = score if best_score is None else max(best_score, score)
                if completed == 1 or completed % 20 == 0 or completed == len(futures):
                    elapsed = time.perf_counter() - started
                    print(f"[opt] done={completed}/{len(futures)} elapsed={elapsed:.1f}s best_score={best_score:.4f}", flush=True)

    top_rows = sorted(rows, key=lambda item: float(item.get("score") or -999), reverse=True)[: max(1, args.top_n)]
    with top_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in top_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    print(f"[opt] top={top_path}", flush=True)
    print(f"[opt] yearly top -> {yearly_path}", flush=True)
    write_yearly_report(yearly_path, top_rows, list(years_data))
    print(f"[opt] done. summary={summary_path}", flush=True)


def load_base_params(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Base params JSON must contain an object: {path}")
    if isinstance(payload.get("best_params"), dict):
        payload = payload["best_params"]
    elif isinstance(payload.get("base_params"), dict):
        payload = payload["base_params"]

    params = dict(BASE_PARAMS)
    for key in PARAM_COLUMNS:
        if key in payload:
            params[key] = payload[key]
    return params


def sample_params(
    trials: int,
    seed: int,
    base_params: dict[str, Any] | None = None,
    local_search: bool = False,
    local_mode: str = "standard",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    base = dict(base_params or BASE_PARAMS)
    if local_search:
        add_params(rows, seen, base)

    attempts = 0
    while len(rows) < trials and attempts < trials * 50:
        attempts += 1
        if local_search:
            if local_mode == "standard":
                params = sample_local_params(rng, base)
            elif local_mode == "tight":
                params = sample_tight_local_params(rng, base)
            else:
                raise ValueError(f"Unknown local_mode: {local_mode}")
        else:
            params = sample_global_params(rng, base)
        add_params(rows, seen, params)
    return rows


def add_params(rows: list[dict[str, Any]], seen: set[str], params: dict[str, Any]) -> bool:
    if params["min_turnover"] >= params["max_turnover"]:
        return False
    if params["day1_min_volume_ratio"] >= params["day1_max_volume_ratio"]:
        return False
    if params["day2_min_pct_chg"] >= params["day2_max_pct_chg"]:
        return False
    if params["entry_min_open_gap_pct_chg"] >= params["entry_max_open_gap_pct_chg"]:
        return False
    key = json.dumps(params, sort_keys=True)
    if key in seen:
        return False
    seen.add(key)
    rows.append(params)
    return True


def sample_global_params(rng: random.Random, base_params: dict[str, Any]) -> dict[str, Any]:
    params = dict(base_params)
    params.update(
        {
            "max_positions": rng.choice([1, 2, 3, 4, 5, 6, 7, 8]),
            "hold_days": rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
            "stop_loss": sample_float_near_step(rng, -0.035, 0.025, -0.06, -0.01, 0.0025, 4),
            "min_turnover": round(rng.uniform(0.5, 8.0), 1),
            "max_turnover": round(rng.uniform(10.0, 50.0), 1),
            "day1_min_volume_ratio": round(rng.uniform(0.5, 2.5), 2),
            "day1_max_volume_ratio": round(rng.uniform(2.0, 8.0), 2),
            "range_min_amplitude_30": round(rng.uniform(0.05, 0.60), 3),
            "range_min_return_20": round(rng.uniform(-0.15, 0.30), 3),
            "day2_min_pct_chg": round(rng.uniform(-8.0, 2.0), 1),
            "day2_max_pct_chg": round(rng.uniform(3.0, 12.0), 1),
            "day2_max_volume_ratio": round(rng.uniform(1.0, 3.5), 2),
            "day2_min_close_position": round(rng.uniform(0.20, 0.90), 2),
            "day2_max_upper_shadow": round(rng.uniform(0.02, 0.18), 3),
            "day2_min_close_vs_day1_close": round(rng.uniform(0.88, 1.08), 3),
            "entry_min_open_gap_pct_chg": round(rng.uniform(0.0, 3.5), 1),
            "entry_max_open_gap_pct_chg": round(rng.uniform(3.0, 10.0), 1),
            "entry_min_high_from_open_pct_chg": round(rng.uniform(1.5, 7.0), 1),
            "profit_protect_trigger": sample_optional_protect_trigger(rng),
            "profit_protect_floor": sample_optional_protect_floor(rng),
            "trailing_stop_trigger": sample_optional_trailing_trigger(rng),
            "trailing_stop_drawdown": sample_optional_trailing_drawdown(rng),
            "partial_take_profit_trigger": sample_optional_partial_trigger(rng),
            "partial_take_profit_ratio": sample_optional_partial_ratio(rng),
            "partial_take_profit2_trigger": sample_optional_partial2_trigger(rng),
            "partial_take_profit2_ratio": sample_optional_partial2_ratio(rng),
            "entry_day_stop_loss": sample_optional_entry_day_stop(rng),
            "entry_confirm_bars": rng.choice([0, 0, 1, 1, 2, 3]),
            "entry_confirm_pullback": round(rng.choice([0.0, 0.003, 0.005, 0.008, 0.01, 0.015]), 4),
            "account_stop_drawdown": sample_optional_account_stop_drawdown(rng),
            "account_stop_cooldown_days": sample_optional_account_stop_cooldown(rng),
            "large_loss_cooldown_pct": sample_optional_large_loss_cooldown_pct(rng),
            "large_loss_cooldown_days": sample_optional_large_loss_cooldown_days(rng),
            "market_min_ret20": sample_optional_market_ret20(rng),
            "market_min_breadth20": sample_optional_market_breadth20(rng),
            "market_min_limitup_avg5": sample_optional_market_limitup_avg5(rng),
        }
    )
    return params


def sample_local_params(rng: random.Random, base_params: dict[str, Any]) -> dict[str, Any]:
    params = dict(base_params)
    params.update(
        {
            "max_positions": sample_int_near(rng, base_params["max_positions"], 1, 2, 6),
            "hold_days": sample_int_near(rng, base_params["hold_days"], 1, 2, 8),
            "stop_loss": sample_float_near_step(rng, base_params["stop_loss"], 0.005, -0.06, -0.01, 0.001, 4),
            "min_turnover": sample_float_near(rng, base_params["min_turnover"], 0.6, 1.0, 5.0, 1),
            "max_turnover": sample_float_near(rng, base_params["max_turnover"], 2.0, 18.0, 35.0, 1),
            "day1_min_volume_ratio": sample_float_near(rng, base_params["day1_min_volume_ratio"], 0.15, 0.8, 1.8, 2),
            "day1_max_volume_ratio": sample_float_near(rng, base_params["day1_max_volume_ratio"], 0.35, 2.5, 5.0, 2),
            "range_min_amplitude_30": sample_float_near(rng, base_params["range_min_amplitude_30"], 0.025, 0.10, 0.30, 3),
            "range_min_return_20": sample_float_near(rng, base_params["range_min_return_20"], 0.02, -0.05, 0.12, 3),
            "day2_min_pct_chg": sample_float_near(rng, base_params["day2_min_pct_chg"], 0.5, -5.0, -2.0, 1),
            "day2_max_pct_chg": sample_float_near(rng, base_params["day2_max_pct_chg"], 0.5, 6.0, 8.5, 1),
            "day2_max_volume_ratio": sample_float_near(rng, base_params["day2_max_volume_ratio"], 0.12, 1.5, 2.1, 2),
            "day2_min_close_position": sample_float_near(rng, base_params["day2_min_close_position"], 0.05, 0.35, 0.70, 2),
            "day2_max_upper_shadow": sample_float_near(rng, base_params["day2_max_upper_shadow"], 0.012, 0.03, 0.10, 3),
            "day2_min_close_vs_day1_close": sample_float_near(rng, base_params["day2_min_close_vs_day1_close"], 0.012, 0.94, 1.01, 3),
            "entry_min_open_gap_pct_chg": sample_float_near_step(rng, base_params["entry_min_open_gap_pct_chg"], 0.25, 0.8, 2.0, 0.05, 2),
            "entry_max_open_gap_pct_chg": sample_float_near_step(rng, base_params["entry_max_open_gap_pct_chg"], 0.35, 5.0, 7.0, 0.05, 2),
            "entry_min_high_from_open_pct_chg": sample_float_near_step(rng, base_params["entry_min_high_from_open_pct_chg"], 0.30, 2.8, 4.5, 0.05, 2),
            "profit_protect_trigger": sample_optional_near(rng, base_params.get("profit_protect_trigger", 0.0), 0.015, 0.0, 0.12, 4, sample_optional_protect_trigger),
            "profit_protect_floor": sample_optional_near(rng, base_params.get("profit_protect_floor", 0.0), 0.008, -0.005, 0.035, 4, sample_optional_protect_floor),
            "trailing_stop_trigger": sample_optional_near(rng, base_params.get("trailing_stop_trigger", 0.0), 0.02, 0.0, 0.18, 4, sample_optional_trailing_trigger),
            "trailing_stop_drawdown": sample_optional_near(rng, base_params.get("trailing_stop_drawdown", 0.0), 0.012, 0.0, 0.10, 4, sample_optional_trailing_drawdown),
            "partial_take_profit_trigger": sample_optional_near(rng, base_params.get("partial_take_profit_trigger", 0.0), 0.02, 0.0, 0.20, 4, sample_optional_partial_trigger),
            "partial_take_profit_ratio": sample_float_near(rng, base_params.get("partial_take_profit_ratio", 0.0), 0.15, 0.0, 0.75, 2),
            "partial_take_profit2_trigger": sample_optional_near(rng, base_params.get("partial_take_profit2_trigger", 0.0), 0.025, 0.0, 0.28, 4, sample_optional_partial2_trigger),
            "partial_take_profit2_ratio": sample_float_near(rng, base_params.get("partial_take_profit2_ratio", 0.0), 0.12, 0.0, 0.60, 2),
            "entry_day_stop_loss": sample_entry_day_stop_near(rng, base_params.get("entry_day_stop_loss", 0.0), 0.008),
            "entry_confirm_bars": sample_int_near(rng, base_params.get("entry_confirm_bars", 0), 1, 0, 3),
            "entry_confirm_pullback": sample_float_near(rng, base_params.get("entry_confirm_pullback", 0.0), 0.004, 0.0, 0.02, 4),
            "account_stop_drawdown": sample_account_stop_near(rng, base_params.get("account_stop_drawdown", 0.0), 0.012),
            "account_stop_cooldown_days": sample_int_near(rng, base_params.get("account_stop_cooldown_days", 0), 1, 0, 5),
            "large_loss_cooldown_pct": sample_large_loss_cooldown_near(rng, base_params.get("large_loss_cooldown_pct", 0.0), 0.01),
            "large_loss_cooldown_days": sample_int_near(rng, base_params.get("large_loss_cooldown_days", 0), 1, 0, 8),
            "market_min_ret20": sample_market_ret20_near(rng, base_params.get("market_min_ret20", -1.0), 0.035),
            "market_min_breadth20": sample_market_breadth20_near(rng, base_params.get("market_min_breadth20", 0.0), 0.08),
            "market_min_limitup_avg5": sample_market_limitup_avg5_near(rng, base_params.get("market_min_limitup_avg5", 0.0), 12.0),
        }
    )
    return params


def sample_tight_local_params(rng: random.Random, base_params: dict[str, Any]) -> dict[str, Any]:
    params = dict(base_params)
    params.update(
        {
            "max_positions": sample_int_near(rng, base_params["max_positions"], 0, 1, 8),
            "hold_days": sample_int_near(rng, base_params["hold_days"], 1, 1, 12),
            "stop_loss": sample_float_near_step(rng, base_params["stop_loss"], 0.003, -0.06, -0.01, 0.0005, 4),
            "min_turnover": sample_float_near(rng, base_params["min_turnover"], 0.3, 0.5, 8.0, 1),
            "max_turnover": sample_float_near(rng, base_params["max_turnover"], 1.0, 10.0, 50.0, 1),
            "day1_min_volume_ratio": sample_float_near(rng, base_params["day1_min_volume_ratio"], 0.08, 0.5, 2.5, 2),
            "day1_max_volume_ratio": sample_float_near(rng, base_params["day1_max_volume_ratio"], 0.18, 2.0, 8.0, 2),
            "range_min_amplitude_30": sample_float_near(rng, base_params["range_min_amplitude_30"], 0.012, 0.05, 0.60, 3),
            "range_min_return_20": sample_float_near(rng, base_params["range_min_return_20"], 0.01, -0.15, 0.30, 3),
            "day2_min_pct_chg": sample_float_near_step(rng, base_params["day2_min_pct_chg"], 0.3, -8.0, 2.0, 0.1, 1),
            "day2_max_pct_chg": sample_float_near_step(rng, base_params["day2_max_pct_chg"], 0.3, 3.0, 12.0, 0.1, 1),
            "day2_max_volume_ratio": sample_float_near(rng, base_params["day2_max_volume_ratio"], 0.06, 1.0, 3.5, 2),
            "day2_min_close_position": sample_float_near(rng, base_params["day2_min_close_position"], 0.02, 0.20, 0.90, 2),
            "day2_max_upper_shadow": sample_float_near(rng, base_params["day2_max_upper_shadow"], 0.006, 0.02, 0.18, 3),
            "day2_min_close_vs_day1_close": sample_float_near(rng, base_params["day2_min_close_vs_day1_close"], 0.006, 0.88, 1.08, 3),
            "entry_min_open_gap_pct_chg": sample_float_near_step(
                rng, base_params["entry_min_open_gap_pct_chg"], 0.15, 0.0, 3.5, 0.05, 2
            ),
            "entry_max_open_gap_pct_chg": sample_float_near_step(
                rng, base_params["entry_max_open_gap_pct_chg"], 0.25, 3.0, 10.0, 0.05, 2
            ),
            "entry_min_high_from_open_pct_chg": sample_float_near_step(
                rng, base_params["entry_min_high_from_open_pct_chg"], 0.15, 1.5, 7.0, 0.05, 2
            ),
            "profit_protect_trigger": sample_optional_near(rng, base_params.get("profit_protect_trigger", 0.0), 0.008, 0.0, 0.12, 4, sample_optional_protect_trigger),
            "profit_protect_floor": sample_optional_near(rng, base_params.get("profit_protect_floor", 0.0), 0.004, -0.005, 0.035, 4, sample_optional_protect_floor),
            "trailing_stop_trigger": sample_optional_near(rng, base_params.get("trailing_stop_trigger", 0.0), 0.012, 0.0, 0.18, 4, sample_optional_trailing_trigger),
            "trailing_stop_drawdown": sample_optional_near(rng, base_params.get("trailing_stop_drawdown", 0.0), 0.006, 0.0, 0.10, 4, sample_optional_trailing_drawdown),
            "partial_take_profit_trigger": sample_optional_near(rng, base_params.get("partial_take_profit_trigger", 0.0), 0.012, 0.0, 0.20, 4, sample_optional_partial_trigger),
            "partial_take_profit_ratio": sample_float_near(rng, base_params.get("partial_take_profit_ratio", 0.0), 0.10, 0.0, 0.75, 2),
            "partial_take_profit2_trigger": sample_optional_near(rng, base_params.get("partial_take_profit2_trigger", 0.0), 0.015, 0.0, 0.28, 4, sample_optional_partial2_trigger),
            "partial_take_profit2_ratio": sample_float_near(rng, base_params.get("partial_take_profit2_ratio", 0.0), 0.08, 0.0, 0.60, 2),
            "entry_day_stop_loss": sample_entry_day_stop_near(rng, base_params.get("entry_day_stop_loss", 0.0), 0.004),
            "entry_confirm_bars": sample_int_near(rng, base_params.get("entry_confirm_bars", 0), 1, 0, 3),
            "entry_confirm_pullback": sample_float_near(rng, base_params.get("entry_confirm_pullback", 0.0), 0.002, 0.0, 0.02, 4),
            "account_stop_drawdown": sample_account_stop_near(rng, base_params.get("account_stop_drawdown", 0.0), 0.006),
            "account_stop_cooldown_days": sample_int_near(rng, base_params.get("account_stop_cooldown_days", 0), 1, 0, 5),
            "large_loss_cooldown_pct": sample_large_loss_cooldown_near(rng, base_params.get("large_loss_cooldown_pct", 0.0), 0.005),
            "large_loss_cooldown_days": sample_int_near(rng, base_params.get("large_loss_cooldown_days", 0), 1, 0, 8),
            "market_min_ret20": sample_market_ret20_near(rng, base_params.get("market_min_ret20", -1.0), 0.018),
            "market_min_breadth20": sample_market_breadth20_near(rng, base_params.get("market_min_breadth20", 0.0), 0.04),
            "market_min_limitup_avg5": sample_market_limitup_avg5_near(rng, base_params.get("market_min_limitup_avg5", 0.0), 6.0),
        }
    )
    return params


def sample_int_near(rng: random.Random, center: Any, radius: int, low: int, high: int) -> int:
    value = int(center)
    choices = [item for item in range(value - radius, value + radius + 1) if low <= item <= high]
    return rng.choice(choices or [min(max(value, low), high)])


def sample_discrete_near(rng: random.Random, center: float, choices: list[float], radius: int) -> float:
    nearest = min(range(len(choices)), key=lambda idx: abs(choices[idx] - center))
    start = max(0, nearest - radius)
    end = min(len(choices), nearest + radius + 1)
    return round(rng.choice(choices[start:end]), 4)


def sample_float_near(
    rng: random.Random,
    center: Any,
    radius: float,
    low: float,
    high: float,
    digits: int,
) -> float:
    value = float(center)
    sampled = rng.uniform(max(low, value - radius), min(high, value + radius))
    return round(sampled, digits)


def sample_float_near_step(
    rng: random.Random,
    center: Any,
    radius: float,
    low: float,
    high: float,
    step: float,
    digits: int,
) -> float:
    value = float(center)
    lower = max(low, value - radius)
    upper = min(high, value + radius)
    start = math.ceil((lower - 1e-12) / step)
    end = math.floor((upper + 1e-12) / step)
    if start > end:
        return round(min(max(value, low), high), digits)
    return round(rng.randint(start, end) * step, digits)


def sample_optional_near(
    rng: random.Random,
    center: Any,
    radius: float,
    low: float,
    high: float,
    digits: int,
    fallback: Callable[[random.Random], float],
) -> float:
    value = float(center or 0)
    if value <= 0:
        return fallback(rng)
    if rng.random() < 0.15:
        return 0.0
    sampled = rng.uniform(max(low, value - radius), min(high, value + radius))
    return round(sampled, digits)


def sample_optional_protect_trigger(rng: random.Random) -> float:
    if rng.random() < 0.25:
        return 0.0
    return round(rng.uniform(0.035, 0.10), 4)


def sample_optional_protect_floor(rng: random.Random) -> float:
    if rng.random() < 0.20:
        return 0.0
    return round(rng.uniform(-0.003, 0.018), 4)


def sample_optional_trailing_trigger(rng: random.Random) -> float:
    if rng.random() < 0.45:
        return 0.0
    return round(rng.uniform(0.08, 0.18), 4)


def sample_optional_trailing_drawdown(rng: random.Random) -> float:
    if rng.random() < 0.45:
        return 0.0
    return round(rng.uniform(0.035, 0.09), 4)


def sample_optional_partial_trigger(rng: random.Random) -> float:
    if rng.random() < 0.35:
        return 0.0
    return round(rng.uniform(0.055, 0.16), 4)


def sample_optional_partial_ratio(rng: random.Random) -> float:
    if rng.random() < 0.35:
        return 0.0
    return round(rng.uniform(0.25, 0.60), 2)


def sample_optional_partial2_trigger(rng: random.Random) -> float:
    if rng.random() < 0.45:
        return 0.0
    return round(rng.uniform(0.10, 0.24), 4)


def sample_optional_partial2_ratio(rng: random.Random) -> float:
    if rng.random() < 0.45:
        return 0.0
    return round(rng.uniform(0.04, 0.35), 2)


def sample_optional_entry_day_stop(rng: random.Random) -> float:
    return 0.0


def sample_entry_day_stop_near(rng: random.Random, center: Any, radius: float) -> float:
    return 0.0


def sample_optional_account_stop_drawdown(rng: random.Random) -> float:
    if rng.random() < 0.55:
        return 0.0
    return round(rng.uniform(0.06, 0.095), 4)


def sample_optional_account_stop_cooldown(rng: random.Random) -> int:
    if rng.random() < 0.55:
        return 0
    return rng.randint(1, 5)


def sample_account_stop_near(rng: random.Random, center: Any, radius: float) -> float:
    try:
        value = float(center or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0 and rng.random() < 0.35:
        return 0.0
    if value <= 0:
        value = rng.uniform(0.065, 0.09)
    return round(min(0.10, max(0.055, value + rng.uniform(-radius, radius))), 4)


def sample_optional_large_loss_cooldown_pct(rng: random.Random) -> float:
    if rng.random() < 0.60:
        return 0.0
    return round(rng.uniform(0.035, 0.07), 4)


def sample_optional_large_loss_cooldown_days(rng: random.Random) -> int:
    if rng.random() < 0.60:
        return 0
    return rng.randint(2, 8)


def sample_large_loss_cooldown_near(rng: random.Random, center: Any, radius: float) -> float:
    try:
        value = float(center or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0 and rng.random() < 0.35:
        return 0.0
    if value <= 0:
        value = rng.uniform(0.04, 0.06)
    return round(min(0.08, max(0.025, value + rng.uniform(-radius, radius))), 4)


def sample_optional_market_ret20(rng: random.Random) -> float:
    if rng.random() < 0.35:
        return -1.0
    return round(rng.uniform(-0.035, 0.06), 4)


def sample_optional_market_breadth20(rng: random.Random) -> float:
    if rng.random() < 0.35:
        return 0.0
    return round(rng.uniform(0.35, 0.66), 3)


def sample_optional_market_limitup_avg5(rng: random.Random) -> float:
    if rng.random() < 0.40:
        return 0.0
    return round(rng.uniform(25.0, 140.0), 1)


def sample_market_ret20_near(rng: random.Random, center: Any, radius: float) -> float:
    try:
        value = float(center if center not in ("", None) else -1.0)
    except (TypeError, ValueError):
        value = -1.0
    if value <= -0.9:
        if rng.random() < 0.65:
            return -1.0
        value = rng.uniform(-0.02, 0.04)
    return round(rng.uniform(max(-1.0, value - radius), min(0.10, value + radius)), 4)


def sample_market_breadth20_near(rng: random.Random, center: Any, radius: float) -> float:
    try:
        value = float(center or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        if rng.random() < 0.60:
            return 0.0
        value = rng.uniform(0.42, 0.58)
    return round(rng.uniform(max(0.0, value - radius), min(0.75, value + radius)), 3)


def sample_market_limitup_avg5_near(rng: random.Random, center: Any, radius: float) -> float:
    try:
        value = float(center or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        if rng.random() < 0.60:
            return 0.0
        value = rng.uniform(35.0, 100.0)
    return round(rng.uniform(max(0.0, value - radius), min(180.0, value + radius)), 1)


def load_years_data(
    years: list[int],
    start_date: str,
    end_date: str,
    board: str,
    min_rows: int,
    symbol_limit: int,
) -> dict[str, YearData]:
    db = MarketDatabase()
    loaded: dict[str, YearData] = {}
    for year in years:
        year_start = max(start_date, f"{year}-01-01")
        year_end = min(end_date, f"{year}-12-31")
        if year_start > year_end:
            continue
        warmup_start = scan_start_with_buffer(year_start)
        pool = db.list_backtest_symbols(year_start, year_end, min_rows, board)
        symbols = [item["symbol"] for item in pool]
        if symbol_limit > 0:
            symbols = symbols[:symbol_limit]
        print(f"[load] {year} pool={len(symbols)} warmup={warmup_start} backtest={year_start}..{year_end}", flush=True)
        history = db.query_many(symbols, warmup_start, year_end)
        symbols = [symbol for symbol in symbols if symbol in history]
        calendar = db.get_calendar(symbols, year_start, year_end)
        profiles = db.symbol_profiles(symbols)
        loaded[str(year)] = YearData(
            year=str(year),
            start_date=year_start,
            end_date=year_end,
            symbols=symbols,
            history=history,
            calendar=calendar,
            names={symbol: profiles.get(symbol, {}).get("name", "") for symbol in symbols},
        )
    return loaded


def init_worker(years_data: dict[str, YearData], args: dict[str, Any]) -> None:
    global _WORKER_YEARS_DATA, _WORKER_ARGS
    _WORKER_YEARS_DATA = years_data
    _WORKER_ARGS = args


def run_combo(
    combo_id: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {"combo_id": combo_id, **params}
    try:
        yearly: dict[str, dict[str, Any]] = {}
        for year, data in _WORKER_YEARS_DATA.items():
            yearly[year] = run_year_backtest(data, params, _WORKER_ARGS)
            row.update(prefix_metrics(year, yearly[year]))
        metrics = aggregate_yearly_metrics(yearly)
        row.update(prefix_metrics("all", metrics))
        row["score"] = score_metrics(
            metrics,
            int(_WORKER_ARGS.get("min_trades") or 0),
            int(_WORKER_ARGS.get("target_trades") or 0),
            int(_WORKER_ARGS.get("max_trades") or 0),
            str(_WORKER_ARGS.get("score_mode") or "default"),
        )
        row["error"] = ""
    except Exception as exc:
        row.update(prefix_metrics("all", {}))
        row["score"] = -999.0
        row["error"] = repr(exc)
    return row


def run_year_backtest(
    data: YearData,
    params: dict[str, Any],
    args: dict[str, Any],
) -> dict[str, Any]:
    body = {
        "strategy_name": "divergence_tactic",
        "symbols": data.symbols,
        "start_date": data.start_date,
        "end_date": data.end_date,
        "data_start_date": scan_start_with_buffer(data.start_date),
        "initial_cash": float(args.get("initial_cash") or 1_000_000),
        "commission_rate": float(args["commission_rate"]) if "commission_rate" in args else 0.0003,
        "slippage_rate": float(args["slippage_rate"]) if "slippage_rate" in args else 0.001,
        "stamp_tax_rate": float(args["stamp_tax_rate"]) if "stamp_tax_rate" in args else 0.001,
        "params": params,
        "universe": "all",
        "universe_symbol_count": len(data.symbols),
    }
    engine = BacktestEngine(InMemoryPortal(data), create_strategy("divergence_tactic", params), body)
    result = engine.run()
    metrics = dict(result.get("metrics", {}))
    metrics["buy_count"] = sum(1 for trade in result.get("trades", []) if trade.get("side") == "buy")
    metrics["sell_count"] = sum(1 for trade in result.get("trades", []) if trade.get("side") == "sell")
    return metrics


def aggregate_yearly_metrics(yearly: dict[str, dict[str, Any]]) -> dict[str, Any]:
    valid = [metrics for metrics in yearly.values() if metrics]
    if not valid:
        return {}
    cumulative = 1.0
    for metrics in valid:
        cumulative *= 1 + float(metrics.get("cumulative_return") or 0)
    trade_count = sum(int(metrics.get("trade_count") or 0) for metrics in valid)
    buy_count = sum(int(metrics.get("buy_count") or 0) for metrics in valid)
    sell_count = sum(int(metrics.get("sell_count") or 0) for metrics in valid)
    weighted_avg_trade = 0.0
    if sell_count:
        weighted_avg_trade = sum(
            float(metrics.get("avg_trade_return") or 0) * int(metrics.get("sell_count") or 0)
            for metrics in valid
        ) / sell_count
    return {
        "cumulative_return": round(cumulative - 1, 6),
        "annual_return": round(sum(float(metrics.get("annual_return") or 0) for metrics in valid) / len(valid), 6),
        "max_drawdown": round(min(float(metrics.get("max_drawdown") or 0) for metrics in valid), 6),
        "sharpe": round(sum(float(metrics.get("sharpe") or 0) for metrics in valid) / len(valid), 4),
        "win_rate": round(sum(float(metrics.get("win_rate") or 0) for metrics in valid) / len(valid), 6),
        "avg_trade_return": round(weighted_avg_trade, 6),
        "best_trade_return": round(max(float(metrics.get("best_trade_return") or 0) for metrics in valid), 6),
        "worst_trade_return": round(min(float(metrics.get("worst_trade_return") or 0) for metrics in valid), 6),
        "trade_count": trade_count,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "final_value": "",
    }


def score_metrics(
    metrics: dict[str, Any],
    min_trades: int,
    target_trades: int = 0,
    max_trades: int = 0,
    score_mode: str = "default",
) -> float:
    annual = float(metrics.get("annual_return") or 0)
    cumulative = float(metrics.get("cumulative_return") or 0)
    drawdown = abs(float(metrics.get("max_drawdown") or 0))
    sharpe = float(metrics.get("sharpe") or 0)
    win_rate = float(metrics.get("win_rate") or 0)
    avg_trade = float(metrics.get("avg_trade_return") or 0)
    worst_trade = abs(float(metrics.get("worst_trade_return") or 0))
    trades = int(metrics.get("trade_count") or 0)
    if trades <= 0:
        return -999.0
    if score_mode == "winrate65":
        return score_metrics_winrate65(
            annual=annual,
            cumulative=cumulative,
            drawdown=drawdown,
            sharpe=sharpe,
            win_rate=win_rate,
            avg_trade=avg_trade,
            worst_trade=worst_trade,
            trades=trades,
            min_trades=min_trades,
            target_trades=target_trades,
            max_trades=max_trades,
        )
    if score_mode == "profit400_win65":
        return score_metrics_profit400_win65(
            annual=annual,
            cumulative=cumulative,
            drawdown=drawdown,
            sharpe=sharpe,
            win_rate=win_rate,
            avg_trade=avg_trade,
            worst_trade=worst_trade,
            trades=trades,
            min_trades=min_trades,
            target_trades=target_trades,
            max_trades=max_trades,
        )
    if score_mode == "profit1000_win75_dd8":
        return score_metrics_profit1000_win75_dd8(
            annual=annual,
            cumulative=cumulative,
            drawdown=drawdown,
            sharpe=sharpe,
            win_rate=win_rate,
            avg_trade=avg_trade,
            worst_trade=worst_trade,
            trades=trades,
            min_trades=min_trades,
            target_trades=target_trades,
            max_trades=max_trades,
        )
    if score_mode == "profit1000_win80_train":
        return score_metrics_profit1000_win80_train(
            annual=annual,
            cumulative=cumulative,
            drawdown=drawdown,
            sharpe=sharpe,
            win_rate=win_rate,
            avg_trade=avg_trade,
            worst_trade=worst_trade,
            trades=trades,
            min_trades=min_trades,
            target_trades=target_trades,
            max_trades=max_trades,
        )
    trade_penalty = max(0.0, (min_trades - trades) / max(1, min_trades))
    if trades < min_trades / 2:
        trade_penalty += 0.75
    frequency_adjustment = 0.0
    if target_trades > 0:
        target = max(1, int(target_trades))
        upper = max(int(max_trades), target)
        if trades < target:
            frequency_adjustment -= ((target - trades) / target) * 24.0
        elif upper > target:
            frequency_adjustment += min(1.0, (trades - target) / (upper - target)) * 4.0
        else:
            frequency_adjustment += 2.0
        if max_trades > 0 and trades > max_trades:
            frequency_adjustment -= ((trades - max_trades) / max(1, max_trades)) * 8.0
    score = (
        annual * 25
        + cumulative * 8
        + sharpe * 5
        + win_rate * 6
        + avg_trade * 60
        - drawdown * 60
        - worst_trade * 25
        - trade_penalty * 40
        + frequency_adjustment
    )
    return round(score, 6)


def score_metrics_winrate65(
    *,
    annual: float,
    cumulative: float,
    drawdown: float,
    sharpe: float,
    win_rate: float,
    avg_trade: float,
    worst_trade: float,
    trades: int,
    min_trades: int,
    target_trades: int,
    max_trades: int,
) -> float:
    """Score for the high-win-rate phase.

    This deliberately makes win_rate >= 65% a strong gate, then ranks by
    cumulative return and keeps enough trades to avoid one-off lucky samples.
    """
    target = max(1, int(target_trades or min_trades or 40))
    upper = max(int(max_trades or 0), target)
    trade_score = min(1.0, trades / target) * 30.0
    if upper > target and trades > target:
        trade_score += min(1.0, (trades - target) / (upper - target)) * 15.0
    if min_trades > 0 and trades < min_trades:
        trade_score -= ((min_trades - trades) / max(1, min_trades)) * 80.0
    if min_trades > 0 and trades < min_trades / 2:
        trade_score -= 100.0

    win_score = win_rate * 120.0
    if win_rate < 0.65:
        win_score -= 150.0 + (0.65 - win_rate) * 2000.0
    else:
        win_score += (win_rate - 0.65) * 160.0

    score = (
        cumulative * 100.0
        + annual * 15.0
        + sharpe * 4.0
        + avg_trade * 80.0
        - drawdown * 55.0
        - worst_trade * 30.0
        + win_score
        + trade_score
    )
    return round(score, 6)


def score_metrics_profit400_win65(
    *,
    annual: float,
    cumulative: float,
    drawdown: float,
    sharpe: float,
    win_rate: float,
    avg_trade: float,
    worst_trade: float,
    trades: int,
    min_trades: int,
    target_trades: int,
    max_trades: int,
) -> float:
    """Score for the final target: >400% return, >65% win rate, enough trades."""
    target_cumulative = 4.0
    target_win_rate = 0.65
    min_required_trades = max(1, int(min_trades or 40))
    target = max(min_required_trades, int(target_trades or 60))
    upper = max(int(max_trades or 0), target)

    profit_progress = min(1.0, cumulative / target_cumulative) * 360.0
    if cumulative >= target_cumulative:
        profit_progress += min(90.0, (cumulative - target_cumulative) * 45.0)
    else:
        profit_progress -= (target_cumulative - cumulative) * 130.0

    win_progress = min(1.0, win_rate / target_win_rate) * 300.0
    if win_rate >= target_win_rate:
        win_progress += min(180.0, (win_rate - target_win_rate) * 420.0)
    else:
        win_progress -= (target_win_rate - win_rate) * 1300.0

    trade_progress = min(1.0, trades / min_required_trades) * 90.0
    if trades < min_required_trades:
        trade_progress -= ((min_required_trades - trades) / min_required_trades) * 260.0
    elif trades < target:
        trade_progress += ((trades - min_required_trades) / max(1, target - min_required_trades)) * 35.0
    elif upper > target:
        trade_progress += 35.0 + min(1.0, (trades - target) / (upper - target)) * 20.0
    else:
        trade_progress += 35.0
    if max_trades > 0 and trades > max_trades:
        trade_progress -= ((trades - max_trades) / max(1, max_trades)) * 40.0

    score = (
        profit_progress
        + win_progress
        + trade_progress
        + annual * 10.0
        + sharpe * 3.0
        + avg_trade * 60.0
        - drawdown * 70.0
        - worst_trade * 35.0
    )
    return round(score, 6)


def score_metrics_profit1000_win75_dd8(
    *,
    annual: float,
    cumulative: float,
    drawdown: float,
    sharpe: float,
    win_rate: float,
    avg_trade: float,
    worst_trade: float,
    trades: int,
    min_trades: int,
    target_trades: int,
    max_trades: int,
) -> float:
    """Score for an executable high-return target.

    The hard target is cumulative return >= 1000%, win rate >= 75%, at least
    90 trades, and max drawdown <= 8%.  The score still gives near-misses a
    gradient so the ML stage can learn its way toward the constrained region.
    """
    target_cumulative = 10.0
    target_win_rate = 0.75
    target_drawdown = 0.08
    min_required_trades = max(90, int(min_trades or 90))
    target = max(min_required_trades, int(target_trades or 110))
    upper = max(int(max_trades or 0), target)

    profit_progress = min(1.0, max(0.0, cumulative) / target_cumulative) * 520.0
    if cumulative >= target_cumulative:
        profit_progress += 280.0 + min(520.0, (cumulative - target_cumulative) * 70.0)
    else:
        profit_progress -= (target_cumulative - cumulative) * 150.0

    win_progress = min(1.0, max(0.0, win_rate) / target_win_rate) * 360.0
    if win_rate >= target_win_rate:
        win_progress += 220.0 + min(220.0, (win_rate - target_win_rate) * 900.0)
    else:
        win_progress -= (target_win_rate - win_rate) * 2600.0

    trade_progress = min(1.0, trades / min_required_trades) * 170.0
    if trades < min_required_trades:
        trade_progress -= ((min_required_trades - trades) / min_required_trades) * 700.0
    elif trades < target:
        trade_progress += ((trades - min_required_trades) / max(1, target - min_required_trades)) * 80.0
    elif upper > target:
        trade_progress += 80.0 + min(1.0, (trades - target) / (upper - target)) * 50.0
    else:
        trade_progress += 80.0
    if max_trades > 0 and trades > max_trades:
        trade_progress -= ((trades - max_trades) / max(1, max_trades)) * 60.0

    drawdown_progress = max(0.0, target_drawdown - drawdown) * 5600.0
    if drawdown <= target_drawdown:
        drawdown_progress += 520.0
    else:
        drawdown_progress -= (drawdown - target_drawdown) * 36000.0
        if cumulative >= target_cumulative and win_rate >= target_win_rate and trades >= min_required_trades:
            drawdown_progress -= (drawdown - target_drawdown) * 52000.0
        if drawdown > 0.10:
            drawdown_progress -= (drawdown - 0.10) * 24000.0
        if drawdown > 0.12:
            drawdown_progress -= (drawdown - 0.12) * 36000.0

    target_bonus = 0.0
    if (
        cumulative >= target_cumulative
        and win_rate >= target_win_rate
        and trades >= min_required_trades
        and drawdown <= target_drawdown
    ):
        target_bonus = (
            1200.0
            + min(600.0, (cumulative - target_cumulative) * 90.0)
            + min(250.0, (win_rate - target_win_rate) * 1000.0)
            + min(180.0, (trades - min_required_trades) * 3.0)
            + min(240.0, (target_drawdown - drawdown) * 4500.0)
        )

    score = (
        profit_progress
        + win_progress
        + trade_progress
        + drawdown_progress
        + target_bonus
        + annual * 9.0
        + sharpe * 4.0
        + avg_trade * 80.0
        - worst_trade * 45.0
        - drawdown * 220.0
    )
    return round(score, 6)


def score_metrics_profit1000_win80_train(
    *,
    annual: float,
    cumulative: float,
    drawdown: float,
    sharpe: float,
    win_rate: float,
    avg_trade: float,
    worst_trade: float,
    trades: int,
    min_trades: int,
    target_trades: int,
    max_trades: int,
) -> float:
    """Training-only score for the 24-26 / 20-23 heldout workflow.

    The optimizer is allowed to see only 2024-2026 metrics.  The hard train
    target is cumulative return >= 1000%, win rate >= 80%, and at least 90
    trades.  Drawdown remains a strong penalty because paper-high returns with
    fragile equity curves tend to fail out of sample.
    """
    target_cumulative = 10.0
    target_win_rate = 0.80
    target_drawdown = 0.10
    min_required_trades = max(90, int(min_trades or 90))
    target = max(min_required_trades, int(target_trades or 120))
    upper = max(int(max_trades or 0), target)

    profit_progress = min(1.0, max(0.0, cumulative) / target_cumulative) * 540.0
    if cumulative >= target_cumulative:
        profit_progress += 320.0 + min(520.0, (cumulative - target_cumulative) * 65.0)
    else:
        profit_progress -= (target_cumulative - cumulative) * 170.0

    win_progress = min(1.0, max(0.0, win_rate) / target_win_rate) * 430.0
    if win_rate >= target_win_rate:
        win_progress += 340.0 + min(260.0, (win_rate - target_win_rate) * 1100.0)
    else:
        win_progress -= (target_win_rate - win_rate) * 3400.0

    trade_progress = min(1.0, trades / min_required_trades) * 210.0
    if trades < min_required_trades:
        trade_progress -= ((min_required_trades - trades) / min_required_trades) * 900.0
    elif trades < target:
        trade_progress += ((trades - min_required_trades) / max(1, target - min_required_trades)) * 90.0
    elif upper > target:
        trade_progress += 90.0 + min(1.0, (trades - target) / (upper - target)) * 45.0
    else:
        trade_progress += 90.0
    if max_trades > 0 and trades > max_trades:
        trade_progress -= ((trades - max_trades) / max(1, max_trades)) * 75.0

    drawdown_progress = max(0.0, target_drawdown - drawdown) * 4200.0
    if drawdown <= target_drawdown:
        drawdown_progress += 300.0
    else:
        drawdown_progress -= (drawdown - target_drawdown) * 22000.0
        if cumulative >= target_cumulative and win_rate >= target_win_rate and trades >= min_required_trades:
            drawdown_progress -= (drawdown - target_drawdown) * 32000.0
        if drawdown > 0.15:
            drawdown_progress -= (drawdown - 0.15) * 18000.0

    target_bonus = 0.0
    if cumulative >= target_cumulative and win_rate >= target_win_rate and trades >= min_required_trades:
        target_bonus = (
            1300.0
            + min(650.0, (cumulative - target_cumulative) * 80.0)
            + min(320.0, (win_rate - target_win_rate) * 1200.0)
            + min(220.0, (trades - min_required_trades) * 3.5)
            + min(180.0, max(0.0, target_drawdown - drawdown) * 3000.0)
        )

    score = (
        profit_progress
        + win_progress
        + trade_progress
        + drawdown_progress
        + target_bonus
        + annual * 8.0
        + sharpe * 4.0
        + avg_trade * 95.0
        - worst_trade * 55.0
        - drawdown * 260.0
    )
    return round(score, 6)


def write_yearly_report(
    path: Path,
    top_rows: list[dict[str, Any]],
    years: list[str],
) -> None:
    fields = ["rank", "combo_id", *PARAM_COLUMNS]
    for year in years:
        fields.extend([f"{year}_return", f"{year}_drawdown", f"{year}_win_rate", f"{year}_trades", f"{year}_score"])
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rank, row in enumerate(top_rows, start=1):
            out = {"rank": rank, "combo_id": row["combo_id"]}
            out.update({key: row.get(key, "") for key in PARAM_COLUMNS})
            for year in years:
                metrics = unprefix_metrics(year, row)
                out[f"{year}_return"] = metrics.get("cumulative_return", 0)
                out[f"{year}_drawdown"] = metrics.get("max_drawdown", 0)
                out[f"{year}_win_rate"] = metrics.get("win_rate", 0)
                out[f"{year}_trades"] = metrics.get("trade_count", 0)
                out[f"{year}_score"] = score_metrics(metrics, 5)
            writer.writerow(out)


def unprefix_metrics(prefix: str, row: dict[str, Any]) -> dict[str, Any]:
    names = [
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
    return {name: row.get(f"{prefix}_{name}", "") for name in names}


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    names = [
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
    return {f"{prefix}_{name}": metrics.get(name, "") for name in names}


def result_fieldnames(year_prefixes: list[str]) -> list[str]:
    return [
        "combo_id",
        *PARAM_COLUMNS,
        "score",
        *prefix_metrics("all", {}).keys(),
        *(key for year in year_prefixes for key in prefix_metrics(year, {}).keys()),
        "error",
    ]


if __name__ == "__main__":
    main()
