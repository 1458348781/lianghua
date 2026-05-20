from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import OrderedDict
from statistics import median
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from optimize_divergence2_params import (  # noqa: E402
    BASE_PARAMS,
    PARAM_COLUMNS,
    load_base_params,
    prefix_metrics,
    result_fieldnames,
    sample_params,
    score_metrics,
    write_yearly_report,
)
from quant_platform.metrics import calculate_metrics  # noqa: E402
from quant_platform.config import DATABASE_PATH  # noqa: E402
from quant_platform.screener import scan_start_with_buffer  # noqa: E402
from quant_platform.storage import MarketDatabase  # noqa: E402
from quant_platform.strategy import DivergenceStrategy  # noqa: E402


DEFAULT_MINUTE_PARQUET_ROOT = Path(r"D:\BaiduNetdiskDownload\1m_price")
DEFAULT_RESULT_DIR = Path(r"D:\lianghua\result3\minute_opt")
DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS = 5_000
_WORKER_YEARS_DATA: dict[str, "YearData"] = {}
_WORKER_ARGS: dict[str, Any] = {}
_WORKER_SETUP_FEATURES: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
_WORKER_MINUTE_SYMBOL_CACHE: OrderedDict[tuple[str, str, str], list[tuple[Any, ...]]] = OrderedDict()


@dataclass
class YearData:
    year: str
    start_date: str
    end_date: str
    symbols: list[str]
    history: dict[str, list[dict[str, Any]]]
    calendar: list[str]


@dataclass
class Position:
    symbol: str
    entry_date: str
    entry_time: str
    entry_price: float
    amount: float
    quantity: float
    high_watermark: float = 0.0
    partial_taken: bool = False
    partial2_taken: bool = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Minute-level optimizer for divergence2 using realtime-like execution.")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--board", choices=["all", "main", "chinext", "star"], default="all")
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULT_DIR))
    parser.add_argument("--seed", type=int, default=20260512)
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
            "default optimizes the original score; winrate65 prioritizes win rate >= 65%; "
            "profit400_win65 targets cumulative return > 400%, win rate > 65%, and enough trades; "
            "profit1000_win75_dd8 targets cumulative return > 1000%, win rate > 75%, "
            "at least 90 trades, and max drawdown <= 8%; "
            "profit1000_win80_train is the train-only score for >=1000% return, >=80% win rate, "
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
    parser.add_argument("--minute-db-template", default="", help="Optional legacy SQLite template. Parquet root is used by default.")
    parser.add_argument(
        "--minute-cache-max-symbol-days",
        type=int,
        default=DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS,
        help="Per worker parquet minute cache size in symbol-days. Use 0 to disable.",
    )
    parser.add_argument("--base-params-json", default="")
    parser.add_argument("--local-search", action="store_true")
    parser.add_argument("--local-mode", choices=["standard", "tight"], default="standard")
    parser.add_argument("--write-trades", action="store_true", help="Write trades for top rows after optimization.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_params = load_base_params(Path(args.base_params_json)) if args.base_params_json else dict(BASE_PARAMS)
    params_list = sample_params(
        args.trials,
        args.seed,
        base_params=base_params,
        local_search=args.local_search,
        local_mode=args.local_mode,
    )
    years = list(range(int(args.start_date[:4]), int(args.end_date[:4]) + 1))
    years_data = load_years_data(years, args.start_date, args.end_date, args.board, args.symbol_limit)
    if not years_data:
        raise SystemExit("No daily data loaded.")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = output_dir / f"divergence2_minute_opt_{stamp}.csv"
    top_path = output_dir / f"divergence2_minute_opt_top_{stamp}.csv"
    yearly_path = output_dir / f"divergence2_minute_opt_yearly_top_{stamp}.csv"
    config_path = output_dir / f"divergence2_minute_opt_config_{stamp}.json"
    config = {
        "trials": args.trials,
        "workers": args.workers,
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
        "minute_parquet_root": args.minute_parquet_root,
        "minute_db_template": args.minute_db_template,
        "minute_cache_max_symbol_days": args.minute_cache_max_symbol_days,
        "base_params_json": args.base_params_json,
        "local_search": args.local_search,
        "local_mode": args.local_mode,
        "base_params": base_params,
        "costs": {
            "initial_cash": args.initial_cash,
            "commission_rate": args.commission_rate,
            "slippage_rate": args.slippage_rate,
            "stamp_tax_rate": args.stamp_tax_rate,
        },
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[minute-opt] trials={len(params_list)} workers={args.workers} years={','.join(years_data)} "
        f"{args.start_date}..{args.end_date} output={summary_path}",
        flush=True,
    )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    fieldnames = result_fieldnames(list(years_data))
    with summary_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=init_worker, initargs=(years_data, vars(args))) as pool:
            futures = [pool.submit(run_combo, idx, params) for idx, params in enumerate(params_list, start=1)]
            best_score = None
            for completed, future in enumerate(as_completed(futures), start=1):
                row = future.result()
                rows.append(row)
                writer.writerow({key: row.get(key, "") for key in fieldnames})
                score = float(row.get("score") or -999)
                best_score = score if best_score is None else max(best_score, score)
                if completed == 1 or completed % 10 == 0 or completed == len(futures):
                    elapsed = time.perf_counter() - started
                    print(f"[minute-opt] done={completed}/{len(futures)} elapsed={elapsed:.1f}s best_score={best_score:.4f}", flush=True)

    top_rows = sorted(rows, key=lambda item: float(item.get("score") or -999), reverse=True)[: max(1, args.top_n)]
    with top_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in top_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    write_yearly_report(yearly_path, top_rows, list(years_data))
    print(f"[minute-opt] top={top_path}", flush=True)
    print(f"[minute-opt] yearly top={yearly_path}", flush=True)


def load_years_data(
    years: list[int],
    start_date: str,
    end_date: str,
    board: str,
    symbol_limit: int,
) -> dict[str, YearData]:
    db = MarketDatabase()
    loaded: dict[str, YearData] = {}
    for year in years:
        year_start = max(start_date, f"{year}-01-01")
        year_end = min(end_date, f"{year}-12-31")
        if year_start > year_end:
            continue
        pool = db.list_backtest_symbols(year_start, year_end, 30, board)
        symbols = [item["symbol"] for item in pool]
        if symbol_limit > 0:
            symbols = symbols[:symbol_limit]
        warmup_start = scan_start_with_buffer(year_start)
        print(f"[load] {year} pool={len(symbols)} warmup={warmup_start} backtest={year_start}..{year_end}", flush=True)
        history = db.query_many(symbols, warmup_start, year_end)
        symbols = [symbol for symbol in symbols if symbol in history]
        calendar = db.get_calendar(symbols, year_start, year_end)
        loaded[str(year)] = YearData(str(year), year_start, year_end, symbols, history, calendar)
    return loaded


def init_worker(years_data: dict[str, YearData], args: dict[str, Any]) -> None:
    global _WORKER_YEARS_DATA, _WORKER_ARGS, _WORKER_SETUP_FEATURES, _WORKER_MINUTE_SYMBOL_CACHE
    _WORKER_YEARS_DATA = years_data
    _WORKER_ARGS = args
    _WORKER_SETUP_FEATURES = {}
    _WORKER_MINUTE_SYMBOL_CACHE = OrderedDict()


def run_combo(combo_id: int, params: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"combo_id": combo_id, **params}
    try:
        yearly: dict[str, dict[str, Any]] = {}
        for year, data in _WORKER_YEARS_DATA.items():
            result = run_year_minute_backtest(data, params, _WORKER_ARGS)
            yearly[year] = result["metrics"]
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


def run_year_minute_backtest(
    data: YearData,
    params: dict[str, Any],
    args: dict[str, Any],
) -> dict[str, Any]:
    minute_source_ok = bool(args.get("minute_db_template")) or Path(str(args.get("minute_parquet_root") or "")).exists()
    if not minute_source_ok:
        return {"metrics": {}, "trades": [], "equity_curve": []}
    strategy = DivergenceStrategy(**params)
    candidates_by_date = build_candidates_by_date(data, strategy)
    if not candidates_by_date:
        return empty_result(float(args.get("initial_cash") or 1_000_000))

    cash = float(args.get("initial_cash") or 1_000_000)
    commission_rate = float(args["commission_rate"]) if "commission_rate" in args else 0.0003
    slippage_rate = float(args["slippage_rate"]) if "slippage_rate" in args else 0.001
    stamp_tax_rate = float(args["stamp_tax_rate"]) if "stamp_tax_rate" in args else 0.001
    max_positions = max(1, int(params.get("max_positions") or 4))
    hold_days = int(params.get("hold_days") or 0)
    positions: dict[str, Position] = {}
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    calendar_index = {trade_date: index for index, trade_date in enumerate(data.calendar)}
    daily_rows = {symbol: {row["trade_date"]: row for row in rows} for symbol, rows in data.history.items()}

    account_state: dict[str, Any] = {"peak_equity": cash, "cooldown_until_index": -1, "last_prices": {}}

    for trade_index, trade_date in enumerate(data.calendar):
        raw_day_candidates = candidates_by_date.get(trade_date, {})
        if int(account_state.get("cooldown_until_index") or -1) >= trade_index:
            day_candidates = {}
        else:
            day_candidates = raw_day_candidates
        minute_symbols = sorted(set(day_candidates) | set(positions))
        minute_rows = query_minutes(args, data.year, trade_date, minute_symbols)
        cash = process_intraday_events(
            minute_rows=minute_rows,
            candidates=day_candidates,
            positions=positions,
            trades=trades,
            trade_date=trade_date,
            daily_rows=daily_rows,
            strategy=strategy,
            params=params,
            calendar_index=calendar_index,
            trade_index=trade_index,
            account_state=account_state,
            hold_days=hold_days,
            max_positions=max_positions,
            cash=cash,
            commission_rate=commission_rate,
            stamp_tax_rate=stamp_tax_rate,
            slippage_rate=slippage_rate,
        )

        close_prices = close_prices_for_date(daily_rows, trade_date, positions)
        total_value = cash + sum(pos.quantity * close_prices.get(symbol, pos.entry_price) for symbol, pos in positions.items())
        account_state["peak_equity"] = max(float(account_state.get("peak_equity") or 0.0), total_value)
        previous = equity_curve[-1]["total_value"] if equity_curve else float(args.get("initial_cash") or 1_000_000)
        equity_curve.append(
            {
                "trade_date": trade_date,
                "cash": round(cash, 2),
                "market_value": round(total_value - cash, 2),
                "total_value": round(total_value, 2),
                "daily_return": total_value / previous - 1 if previous else 0.0,
            }
        )
    metrics = calculate_metrics(equity_curve, trades)
    metrics["buy_count"] = sum(1 for trade in trades if trade.get("side") == "buy")
    metrics["sell_count"] = sum(1 for trade in trades if trade.get("side") == "sell")
    return {"metrics": metrics, "trades": trades, "equity_curve": equity_curve}


def build_candidates_by_date(data: YearData, strategy: DivergenceStrategy) -> dict[str, dict[str, dict[str, Any]]]:
    candidates: dict[str, dict[str, dict[str, Any]]] = {}
    params = strategy.params
    features_by_date = setup_features_for_year(data)
    for trade_date, day_features in features_by_date.items():
        day_candidates: dict[str, dict[str, Any]] = {}
        for symbol, feature in day_features.items():
            if setup_feature_ok(feature, params):
                day_candidates[symbol] = {"previous_row": feature["previous_row"]}
        if day_candidates:
            candidates[trade_date] = day_candidates
    return candidates


def setup_features_for_year(data: YearData) -> dict[str, dict[str, dict[str, Any]]]:
    cached = _WORKER_SETUP_FEATURES.get(data.year)
    if cached is None:
        cached = build_setup_features_by_date(data)
        _WORKER_SETUP_FEATURES[data.year] = cached
    return cached


def build_setup_features_by_date(data: YearData) -> dict[str, dict[str, dict[str, Any]]]:
    features: dict[str, dict[str, dict[str, Any]]] = {}
    strategy = DivergenceStrategy()
    market_features = build_market_features_by_date(data, strategy)
    for symbol, rows in data.history.items():
        if len(rows) < 35:
            continue
        for index in range(34, len(rows)):
            t = rows[index - 2]
            t1 = rows[index - 1]
            t2 = rows[index]
            trade_date = str(t2["trade_date"])
            if trade_date < data.start_date or trade_date > data.end_date:
                continue
            if int(safe_float(t.get("is_st", 0))) == 1 or int(safe_float(t1.get("is_st", 0))) == 1:
                continue
            if not strategy._is_limit_up(symbol, t):  # type: ignore[attr-defined]
                continue
            if strategy._is_one_price_board(t):  # type: ignore[attr-defined]
                continue

            pre_five = rows[index - 7 : index - 2]
            last_30 = rows[index - 32 : index - 2]
            last_20 = rows[index - 22 : index - 2]
            if len(pre_five) < 5 or len(last_30) < 30 or len(last_20) < 20:
                continue
            avg_vol_5 = sum(safe_float(row["volume"]) for row in pre_five) / 5
            high_30 = max(safe_float(row["high"]) for row in last_30)
            low_30 = min(safe_float(row["low"]) for row in last_30)
            if low_30 <= 0:
                continue
            ret_20_base = safe_float(last_20[0]["close"])
            close = safe_float(t["close"])
            t_volume = safe_float(t["volume"])
            t1_volume = safe_float(t1["volume"])
            features.setdefault(trade_date, {})[symbol] = {
                "previous_row": t1,
                "close": close,
                "turnover": safe_float(t.get("turnover", 0)),
                "day1_volume_ratio": t_volume / avg_vol_5 if avg_vol_5 else 0.0,
                "range_amplitude_30": high_30 / low_30 - 1,
                "range_return_20": close / ret_20_base - 1 if ret_20_base else 0.0,
                "day2_pct_chg": pct_chg(t1),
                "day1_volume": t_volume,
                "day2_volume": t1_volume,
                "day2_close_position": close_position(t1),
                "day2_upper_shadow": upper_shadow(t1),
                "day2_close": safe_float(t1["close"]),
                **market_features.get(str(t1["trade_date"]), {}),
            }
    return features


def build_market_features_by_date(data: YearData, strategy: DivergenceStrategy) -> dict[str, dict[str, float]]:
    by_date: dict[str, dict[str, list[float]]] = {}
    limitup_by_date: dict[str, int] = {}
    for symbol, rows in data.history.items():
        if len(rows) < 21:
            continue
        for index in range(20, len(rows)):
            row = rows[index]
            trade_date = str(row["trade_date"])
            close = safe_float(row.get("close"))
            if close <= 0:
                continue
            prior_close = safe_float(rows[index - 20].get("close"))
            ma20 = sum(safe_float(item.get("close")) for item in rows[index - 19 : index + 1]) / 20
            bucket = by_date.setdefault(trade_date, {"ret20": [], "above20": []})
            if prior_close > 0:
                bucket["ret20"].append(close / prior_close - 1)
            bucket["above20"].append(1.0 if close >= ma20 else 0.0)
            if strategy._is_limit_up(symbol, row):  # type: ignore[attr-defined]
                limitup_by_date[trade_date] = limitup_by_date.get(trade_date, 0) + 1

    dates = sorted(by_date)
    features: dict[str, dict[str, float]] = {}
    for offset, trade_date in enumerate(dates):
        bucket = by_date[trade_date]
        ret_values = bucket.get("ret20") or [0.0]
        breadth_values = bucket.get("above20") or [0.0]
        recent_dates = dates[max(0, offset - 4) : offset + 1]
        limitup_avg5 = sum(limitup_by_date.get(day, 0) for day in recent_dates) / max(1, len(recent_dates))
        features[trade_date] = {
            "market_ret20": float(median(ret_values)),
            "market_breadth20": sum(breadth_values) / max(1, len(breadth_values)),
            "market_limitup_avg5": float(limitup_avg5),
        }
    return features


def setup_feature_ok(feature: dict[str, Any], params: dict[str, Any]) -> bool:
    close = float(feature["close"])
    if float(params.get("market_min_ret20", -1.0)) > -0.99:
        if float(feature.get("market_ret20", 0.0)) < float(params.get("market_min_ret20", -1.0)):
            return False
    if float(params.get("market_min_breadth20", 0.0)) > 0:
        if float(feature.get("market_breadth20", 0.0)) < float(params.get("market_min_breadth20", 0.0)):
            return False
    if float(params.get("market_min_limitup_avg5", 0.0)) > 0:
        if float(feature.get("market_limitup_avg5", 0.0)) < float(params.get("market_min_limitup_avg5", 0.0)):
            return False
    if not (float(params["min_price"]) <= close <= float(params["max_price"])):
        return False
    if not (
        float(params["day1_min_volume_ratio"])
        <= float(feature["day1_volume_ratio"])
        <= float(params["day1_max_volume_ratio"])
    ):
        return False
    if not (float(params["min_turnover"]) <= float(feature["turnover"]) <= float(params["max_turnover"])):
        return False
    if float(feature["range_amplitude_30"]) < float(params["range_min_amplitude_30"]):
        return False
    if float(feature["range_return_20"]) < float(params["range_min_return_20"]):
        return False
    return (
        float(params["day2_min_pct_chg"])
        <= float(feature["day2_pct_chg"])
        <= float(params["day2_max_pct_chg"])
        and float(feature["day2_volume"]) <= float(feature["day1_volume"]) * float(params["day2_max_volume_ratio"])
        and float(feature["day2_close_position"]) >= float(params["day2_min_close_position"])
        and float(feature["day2_upper_shadow"]) <= float(params["day2_max_upper_shadow"])
        and float(feature["day2_close"]) >= close * float(params["day2_min_close_vs_day1_close"])
    )


def query_minutes(args: dict[str, Any], year: str, trade_date: str, symbols: list[str]) -> list[dict[str, Any]]:
    if not symbols:
        return []
    db_template = str(args.get("minute_db_template") or "")
    db_path = Path(db_template.format(year=year)) if db_template else DATABASE_PATH
    sqlite_rows = query_minutes_sqlite(db_path, trade_date, symbols)
    cache_limit = int(args.get("minute_cache_max_symbol_days", DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS) or 0)
    parquet_rows = query_minutes_parquet(
        Path(str(args.get("minute_parquet_root") or DEFAULT_MINUTE_PARQUET_ROOT)),
        trade_date,
        symbols,
        cache_limit,
    )
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sqlite_rows:
        rows_by_key[(str(row["symbol"]), str(row["trade_time"]))] = row
    for row in parquet_rows:
        rows_by_key.setdefault((str(row["symbol"]), str(row["trade_time"])), row)
    return sorted(rows_by_key.values(), key=lambda item: (str(item["trade_time"]), str(item["symbol"])))


def account_equity(cash: float, positions: dict[str, Position], prices: dict[str, float]) -> float:
    return cash + sum(position.quantity * float(prices.get(symbol) or position.entry_price) for symbol, position in positions.items())


def force_exit_positions(
    *,
    positions: dict[str, Position],
    trades: list[dict[str, Any]],
    trade_date: str,
    current_time: str,
    prices: dict[str, float],
    cash: float,
    commission_rate: float,
    stamp_tax_rate: float,
    slippage_rate: float,
    reason: str,
) -> float:
    for symbol, position in list(positions.items()):
        if trade_date == position.entry_date:
            continue
        raw_price = float(prices.get(symbol) or position.entry_price)
        if raw_price <= 0:
            continue
        exit_price = raw_price * (1 - slippage_rate)
        gross = position.quantity * exit_price
        commission = gross * commission_rate
        tax = gross * stamp_tax_rate
        proceeds = gross - commission - tax
        pnl = proceeds - position.amount
        trades.append(
            {
                "trade_date": trade_date,
                "trade_time": current_time,
                "symbol": symbol,
                "side": "sell",
                "quantity": position.quantity,
                "price": round(exit_price, 4),
                "amount": gross,
                "commission": commission,
                "tax": tax,
                "reason": reason,
                "pnl": pnl,
                "pnl_pct": pnl / position.amount if position.amount else 0.0,
                "price_return": exit_price / position.entry_price - 1 if position.entry_price else 0.0,
            }
        )
        cash += proceeds
        positions.pop(symbol, None)
    return cash


def query_minutes_sqlite(db_path: Path, trade_date: str, symbols: list[str]) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        for chunk in chunks(sorted(set(symbols)), 700):
            marks = ",".join("?" for _ in chunk)
            sql = f"""
                select symbol, trade_time, trade_date, open, high, low, close, volume, amount
                from stock_minute
                where trade_date = ? and symbol in ({marks})
                order by trade_time, symbol
            """
            rows.extend(dict(row) for row in conn.execute(sql, [trade_date, *chunk]))
    return rows


def query_minutes_parquet(root: Path, trade_date: str, symbols: list[str], cache_limit: int = DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS) -> list[dict[str, Any]]:
    if cache_limit <= 0:
        return read_minutes_parquet(root, trade_date, symbols)
    root_key = str(root)
    wanted = sorted(set(symbols))
    missing = [symbol for symbol in wanted if (root_key, trade_date, symbol) not in _WORKER_MINUTE_SYMBOL_CACHE]
    if missing:
        rows_by_symbol = read_minutes_parquet_by_symbol(root, trade_date, missing)
        for symbol in missing:
            cache_key = (root_key, trade_date, symbol)
            _WORKER_MINUTE_SYMBOL_CACHE[cache_key] = rows_by_symbol.get(symbol, [])
            _WORKER_MINUTE_SYMBOL_CACHE.move_to_end(cache_key)
        while len(_WORKER_MINUTE_SYMBOL_CACHE) > cache_limit:
            _WORKER_MINUTE_SYMBOL_CACHE.popitem(last=False)

    tuples: list[tuple[Any, ...]] = []
    for symbol in wanted:
        cache_key = (root_key, trade_date, symbol)
        symbol_rows = _WORKER_MINUTE_SYMBOL_CACHE.get(cache_key)
        if symbol_rows is None:
            continue
        _WORKER_MINUTE_SYMBOL_CACHE.move_to_end(cache_key)
        tuples.extend(symbol_rows)
    tuples.sort(key=lambda item: (str(item[1]), str(item[0])))
    return [minute_tuple_to_dict(row) for row in tuples]


def read_minutes_parquet(root: Path, trade_date: str, symbols: list[str]) -> list[dict[str, Any]]:
    tuples_by_symbol = read_minutes_parquet_by_symbol(root, trade_date, symbols)
    tuples = [row for symbol in sorted(tuples_by_symbol) for row in tuples_by_symbol[symbol]]
    tuples.sort(key=lambda item: (str(item[1]), str(item[0])))
    return [minute_tuple_to_dict(row) for row in tuples]


def read_minutes_parquet_by_symbol(root: Path, trade_date: str, symbols: list[str]) -> dict[str, list[tuple[Any, ...]]]:
    date_key = trade_date.replace("-", "")
    path = root / trade_date[:4] / f"{date_key}.parquet"
    if not path.exists():
        return {}
    wanted = sorted(set(symbols))
    columns = ["code", "trade_time", "date", "open", "high", "low", "close", "vol", "amount"]
    try:
        frame = pd.read_parquet(path, columns=columns, filters=[("code", "in", wanted)])
    except Exception:
        frame = pd.read_parquet(path, columns=columns)
        frame = frame[frame["code"].isin(wanted)]
    if frame.empty:
        return {}
    frame = frame.rename(columns={"code": "symbol", "vol": "volume"})
    frame["trade_date"] = (
        frame["date"].astype(str).str.slice(0, 4)
        + "-"
        + frame["date"].astype(str).str.slice(4, 6)
        + "-"
        + frame["date"].astype(str).str.slice(6, 8)
    )
    frame = frame[["symbol", "trade_time", "trade_date", "open", "high", "low", "close", "volume", "amount"]]
    frame = frame.sort_values(["trade_time", "symbol"])
    rows_by_symbol: dict[str, list[tuple[Any, ...]]] = {symbol: [] for symbol in wanted}
    for row in frame.itertuples(index=False, name=None):
        rows_by_symbol.setdefault(str(row[0]), []).append(row)
    return rows_by_symbol


def minute_tuple_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "symbol": row[0],
        "trade_time": row[1],
        "trade_date": row[2],
        "open": row[3],
        "high": row[4],
        "low": row[5],
        "close": row[6],
        "volume": row[7],
        "amount": row[8],
    }


def process_intraday_events(
    minute_rows: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    positions: dict[str, Position],
    trades: list[dict[str, Any]],
    trade_date: str,
    daily_rows: dict[str, dict[str, dict[str, Any]]],
    strategy: DivergenceStrategy,
    params: dict[str, Any],
    calendar_index: dict[str, int],
    trade_index: int,
    account_state: dict[str, Any],
    hold_days: int,
    max_positions: int,
    cash: float,
    commission_rate: float,
    stamp_tax_rate: float,
    slippage_rate: float,
) -> float:
    exit_state: dict[str, dict[str, float]] = {}
    entry_state: dict[str, dict[str, float]] = {}
    triggered_symbols: set[str] = set()
    account_stop_drawdown = float(params.get("account_stop_drawdown") or 0.0)
    account_stop_cooldown_days = int(float(params.get("account_stop_cooldown_days") or 0))
    large_loss_cooldown_pct = float(params.get("large_loss_cooldown_pct") or 0.0)
    large_loss_cooldown_days = int(float(params.get("large_loss_cooldown_days") or 0))
    account_stop_triggered = False
    last_prices = account_state.setdefault("last_prices", {})
    for row in minute_rows:
        symbol = str(row["symbol"])
        current_time = str(row["trade_time"])
        close_price = float(row.get("close") or row.get("open") or 0)
        if close_price > 0:
            last_prices[symbol] = close_price

        position = positions.get(symbol)
        if position is not None:
            row_high = float(row["high"] or 0)
            item = exit_state.setdefault(
                symbol,
                {
                    "high": row_high,
                    "low": float(row["low"] or 0),
                    "first_open": float(row["open"] or 0),
                    "first_seen": 1.0,
                },
            )
            prior_peak = max(float(position.high_watermark or 0), position.entry_price)
            item["high"] = max(float(item["high"]), row_high)
            row_low = float(row["low"] or 0)
            item["low"] = min(float(item["low"]), row_low) if item["low"] else row_low
            exit_price = 0.0
            reason = ""
            if trade_date == position.entry_date:
                item["first_seen"] = 0.0
            else:
                stop_price, stop_reason, open_reason = dynamic_stop_price(position, params, prior_peak)
                if item.get("first_seen") == 1.0 and float(item.get("first_open") or 0) > 0 and float(item["first_open"]) <= stop_price:
                    exit_price = float(item["first_open"])
                    reason = open_reason
                elif row_low <= stop_price:
                    exit_price = stop_price
                    reason = stop_reason
                elif current_time[-8:] < "14:55:00":
                    partial_levels = [
                        (
                            "partial_take_profit",
                            "partial_taken",
                            float(params.get("partial_take_profit_trigger") or 0.0),
                            max(0.0, min(0.95, float(params.get("partial_take_profit_ratio") or 0.0))),
                        ),
                        (
                            "partial_take_profit2",
                            "partial2_taken",
                            float(params.get("partial_take_profit2_trigger") or 0.0),
                            max(0.0, min(0.95, float(params.get("partial_take_profit2_ratio") or 0.0))),
                        ),
                    ]
                    for partial_reason, partial_flag, partial_trigger, partial_ratio in partial_levels:
                        partial_price = position.entry_price * (1 + partial_trigger)
                        if (
                            bool(getattr(position, partial_flag))
                            or partial_trigger <= 0
                            or partial_ratio <= 0
                            or row_high < partial_price
                        ):
                            continue
                        lot_size = board_lot_size(symbol)
                        sell_quantity = int(position.quantity * partial_ratio / lot_size) * lot_size
                        if sell_quantity >= position.quantity:
                            sell_quantity = int((position.quantity - lot_size) / lot_size) * lot_size
                        if sell_quantity > 0:
                            part_exit_price = partial_price * (1 - slippage_rate)
                            gross = sell_quantity * part_exit_price
                            commission = gross * commission_rate
                            tax = gross * stamp_tax_rate
                            basis_ratio = sell_quantity / position.quantity if position.quantity else 0.0
                            cost_basis = position.amount * basis_ratio
                            proceeds = gross - commission - tax
                            pnl = proceeds - cost_basis
                            trades.append(
                                {
                                    "trade_date": trade_date,
                                    "trade_time": current_time,
                                    "symbol": symbol,
                                    "side": "sell",
                                    "quantity": sell_quantity,
                                    "price": round(part_exit_price, 4),
                                    "amount": gross,
                                    "commission": commission,
                                    "tax": tax,
                                    "reason": partial_reason,
                                    "pnl": pnl,
                                    "pnl_pct": pnl / cost_basis if cost_basis else 0.0,
                                    "price_return": part_exit_price / position.entry_price - 1 if position.entry_price else 0.0,
                                }
                            )
                            cash += proceeds
                            position.amount -= cost_basis
                            position.quantity -= sell_quantity
                            setattr(position, partial_flag, True)
                elif current_time[-8:] >= "14:55:00":
                    daily_row = daily_rows.get(symbol, {}).get(trade_date, {})
                    pre_close = float(daily_row.get("pre_close") or daily_row.get("open") or 0)
                    minute_day = {
                        "trade_date": trade_date,
                        "open": 0,
                        "high": item["high"],
                        "low": item["low"],
                        "close": float(row["close"] or 0),
                        "pre_close": pre_close,
                        "pct_chg": float(row["close"] or 0) / pre_close * 100 - 100 if pre_close else 0.0,
                    }
                    if strategy._is_limit_up(symbol, minute_day):  # type: ignore[attr-defined]
                        item["first_seen"] = 0.0
                        position.high_watermark = max(prior_peak, float(item["high"]), row_high)
                        continue
                    if strategy._hit_limit_up(symbol, minute_day):  # type: ignore[attr-defined]
                        exit_price = float(row["close"] or 0)
                        reason = "limit_failed"
                    elif hold_days > 0 and held_days_after_entry(calendar_index, position.entry_date, trade_date) >= hold_days:
                        exit_price = float(row["close"] or 0)
                        reason = "expiry"
                item["first_seen"] = 0.0
            if exit_price > 0:
                exit_price *= 1 - slippage_rate
                gross = position.quantity * exit_price
                commission = gross * commission_rate
                tax = gross * stamp_tax_rate
                proceeds = gross - commission - tax
                pnl = proceeds - position.amount
                trades.append(
                    {
                        "trade_date": trade_date,
                        "trade_time": current_time,
                        "symbol": symbol,
                        "side": "sell",
                        "quantity": position.quantity,
                        "price": round(exit_price, 4),
                        "amount": gross,
                        "commission": commission,
                        "tax": tax,
                        "reason": reason,
                        "pnl": pnl,
                        "pnl_pct": pnl / position.amount if position.amount else 0.0,
                        "price_return": exit_price / position.entry_price - 1 if position.entry_price else 0.0,
                    }
                )
                cash += proceeds
                positions.pop(symbol, None)
                pnl_pct = pnl / position.amount if position.amount else 0.0
                if large_loss_cooldown_pct > 0 and large_loss_cooldown_days > 0 and pnl_pct <= -large_loss_cooldown_pct:
                    account_state["cooldown_until_index"] = max(
                        int(account_state.get("cooldown_until_index") or -1),
                        trade_index + large_loss_cooldown_days,
                    )
            if symbol in positions:
                position.high_watermark = max(prior_peak, float(item["high"]), row_high)

            if (
                account_stop_drawdown > 0
                and not account_stop_triggered
                and positions
            ):
                peak_equity = max(float(account_state.get("peak_equity") or 0.0), cash)
                current_equity = account_equity(cash, positions, last_prices)
                if peak_equity > 0 and current_equity / peak_equity - 1 <= -account_stop_drawdown:
                    cash = force_exit_positions(
                        positions=positions,
                        trades=trades,
                        trade_date=trade_date,
                        current_time=current_time,
                        prices=last_prices,
                        cash=cash,
                        commission_rate=commission_rate,
                        stamp_tax_rate=stamp_tax_rate,
                        slippage_rate=slippage_rate,
                        reason="account_stop",
                    )
                    account_state["cooldown_until_index"] = max(
                        int(account_state.get("cooldown_until_index") or -1),
                        trade_index + max(0, account_stop_cooldown_days),
                    )
                    account_stop_triggered = True

        if symbol not in candidates or symbol in triggered_symbols:
            continue
        if account_stop_triggered or int(account_state.get("cooldown_until_index") or -1) >= trade_index:
            continue
        previous = candidates[symbol]["previous_row"]
        item = entry_state.setdefault(
            symbol,
            {
                "open": float(row["open"] or 0),
                "high": float(row["high"] or 0),
                "low": float(row["low"] or 0),
                "volume": 0.0,
                "amount": 0.0,
                "triggered": 0.0,
                "trigger_price": 0.0,
                "confirm_count": 0.0,
            },
        )
        item["high"] = max(float(item["high"]), float(row["high"] or 0))
        row_low = float(row["low"] or 0)
        item["low"] = min(float(item["low"]), row_low) if item["low"] else row_low
        item["volume"] += float(row.get("volume") or 0)
        item["amount"] += float(row.get("amount") or 0)
        pre_close = float(previous.get("close") or 0)
        close = float(row["close"] or 0)
        entry_row = {
            "symbol": symbol,
            "trade_date": trade_date,
            "open": item["open"],
            "high": item["high"],
            "low": item["low"],
            "close": close,
            "pre_close": pre_close,
            "volume": item["volume"],
            "amount": item["amount"],
            "turnover": 0.0,
            "pct_chg": close / pre_close * 100 - 100 if pre_close else 0.0,
            "is_st": 0,
        }
        if not strategy._entry_day_ok(previous, entry_row):  # type: ignore[attr-defined]
            continue
        raw_entry_price = strategy._entry_price(previous, entry_row)  # type: ignore[attr-defined]
        confirm_bars = int(float(params.get("entry_confirm_bars") or 0))
        confirm_pullback = max(0.0, float(params.get("entry_confirm_pullback") or 0.0))
        if confirm_bars > 0:
            if item.get("triggered") != 1.0:
                item["triggered"] = 1.0
                item["trigger_price"] = raw_entry_price
                item["confirm_count"] = 0.0
            raw_entry_price = float(item.get("trigger_price") or raw_entry_price)
            if row_low <= raw_entry_price * (1 - confirm_pullback):
                item["confirm_count"] = 0.0
                continue
            if close < raw_entry_price:
                continue
            item["confirm_count"] = float(item.get("confirm_count") or 0.0) + 1.0
            if item["confirm_count"] < confirm_bars:
                continue
            raw_entry_price = max(raw_entry_price, close)
        triggered_symbols.add(symbol)
        if symbol in positions or len(positions) >= max_positions:
            continue
        remaining_slots = max(1, max_positions - len(positions))
        budget = cash / remaining_slots
        entry_price = raw_entry_price * (1 + slippage_rate)
        lot_size = board_lot_size(symbol)
        quantity = int(budget / entry_price / lot_size) * lot_size if entry_price > 0 else 0
        if quantity <= 0:
            continue
        gross = quantity * entry_price
        commission = gross * commission_rate
        if gross + commission > cash and entry_price > 0:
            quantity = int(cash / (entry_price * (1 + commission_rate)) / lot_size) * lot_size
            gross = quantity * entry_price
            commission = gross * commission_rate
        if quantity <= 0:
            continue
        cash -= gross + commission
        positions[symbol] = Position(symbol, trade_date, current_time, entry_price, gross + commission, quantity)
        trades.append(
            {
                "trade_date": trade_date,
                "trade_time": current_time,
                "symbol": symbol,
                "side": "buy",
                "quantity": quantity,
                "price": round(entry_price, 4),
                "amount": gross,
                "commission": commission,
                "tax": 0.0,
                "reason": "minute breakout entry",
            }
        )
    return cash


def close_prices_for_date(
    daily_rows: dict[str, dict[str, dict[str, Any]]],
    trade_date: str,
    positions: dict[str, Position],
) -> dict[str, float]:
    prices: dict[str, float] = {}
    for symbol, position in positions.items():
        row = daily_rows.get(symbol, {}).get(trade_date)
        prices[symbol] = float(row["close"]) if row else position.entry_price
    return prices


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


def empty_result(initial_cash: float) -> dict[str, Any]:
    equity_curve = [{"trade_date": "", "cash": initial_cash, "market_value": 0.0, "total_value": initial_cash, "daily_return": 0.0}]
    return {"metrics": calculate_metrics(equity_curve, []), "trades": [], "equity_curve": equity_curve}


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def pct_chg(row: dict[str, Any]) -> float:
    pct = safe_float(row.get("pct_chg", 0))
    if pct:
        return pct
    pre_close = safe_float(row.get("pre_close", 0))
    close = safe_float(row.get("close", 0))
    return close / pre_close * 100 - 100 if pre_close else 0.0


def close_position(row: dict[str, Any]) -> float:
    high = safe_float(row.get("high", 0))
    low = safe_float(row.get("low", 0))
    close = safe_float(row.get("close", 0))
    return (close - low) / (high - low) if high > low else 0.0


def upper_shadow(row: dict[str, Any]) -> float:
    close = safe_float(row.get("close", 0))
    return (safe_float(row.get("high", 0)) - close) / close if close else 1.0


def held_days_after_entry(calendar_index: dict[str, int], entry_date: str, trade_date: str) -> int:
    return max(0, int(calendar_index.get(trade_date, 0)) - int(calendar_index.get(entry_date, 0)))


def dynamic_stop_price(position: Position, params: dict[str, Any], peak_price: float) -> tuple[float, str, str]:
    base_stop = position.entry_price * (1 + float(params["stop_loss"]))
    stop_price = base_stop
    stop_reason = "stop"
    open_reason = "stop_open"
    if position.entry_price <= 0:
        return stop_price, stop_reason, open_reason

    peak_return = peak_price / position.entry_price - 1 if peak_price > 0 else 0.0
    protect_trigger = float(params.get("profit_protect_trigger") or 0.0)
    protect_floor = float(params.get("profit_protect_floor") or 0.0)
    if protect_trigger > 0 and peak_return >= protect_trigger:
        protect_stop = position.entry_price * (1 + protect_floor)
        if protect_stop > stop_price:
            stop_price = protect_stop
            stop_reason = "profit_protect"
            open_reason = "profit_protect_open"

    trailing_trigger = float(params.get("trailing_stop_trigger") or 0.0)
    trailing_drawdown = float(params.get("trailing_stop_drawdown") or 0.0)
    if trailing_trigger > 0 and trailing_drawdown > 0 and peak_return >= trailing_trigger:
        trailing_stop = peak_price * (1 - trailing_drawdown)
        if trailing_stop > stop_price:
            stop_price = trailing_stop
            stop_reason = "trailing_stop"
            open_reason = "trailing_stop_open"
    return stop_price, stop_reason, open_reason


def board_lot_size(symbol: str) -> int:
    normalized = str(symbol).upper()
    if "." in normalized:
        code, exchange = normalized.split(".", 1)
    else:
        code, exchange = normalized[:6], ""
    return 200 if exchange == "SZ" and code.startswith(("300", "301")) else 100


if __name__ == "__main__":
    main()
