from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import OrderedDict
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
    aggregate_yearly_metrics,
    PARAM_COLUMNS,
    load_base_params,
    prefix_metrics,
    result_fieldnames,
    sample_params,
    score_metrics,
    write_yearly_report,
)
from quant_platform.metrics import calculate_metrics  # noqa: E402
from quant_platform.minute_data import complete_symbols, require_coverage
from quant_platform.config import DATABASE_PATH  # noqa: E402
from quant_platform.screener import scan_start_with_buffer  # noqa: E402
from quant_platform.storage import MarketDatabase  # noqa: E402
from quant_platform.strategy import DivergenceStrategy  # noqa: E402


from quant_platform.candidate_features import build_setup_features_by_date, build_market_features_by_date, setup_feature_ok, safe_float, pct_chg, close_position, upper_shadow
from quant_platform.execution import Position, account_equity, force_exit_positions, process_intraday_events, held_days_after_entry, dynamic_stop_price, board_lot_size
from quant_platform.config import MINUTE_PARQUET_ROOT as DEFAULT_MINUTE_PARQUET_ROOT, RESULT_DIR

DEFAULT_RESULT_DIR = RESULT_DIR / "minute_opt"
DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS = 5_000
_WORKER_YEARS_DATA: dict[str, "YearData"] = {}
_WORKER_ARGS: dict[str, Any] = {}
_WORKER_CONTINUOUS_DATA: "YearData | None" = None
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
            "default optimizes the original score; winrate65 prioritizes win rate >= 65%%; "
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
    from research.common import archived_search_cli
    archived_search_cli()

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
    global _WORKER_YEARS_DATA, _WORKER_ARGS, _WORKER_SETUP_FEATURES, _WORKER_MINUTE_SYMBOL_CACHE, _WORKER_CONTINUOUS_DATA
    _WORKER_YEARS_DATA = years_data
    _WORKER_ARGS = args
    _WORKER_SETUP_FEATURES = {}
    _WORKER_MINUTE_SYMBOL_CACHE = OrderedDict()
    _WORKER_CONTINUOUS_DATA = merge_years(years_data)


def merge_years(years_data: dict[str, YearData]) -> YearData:
    history = {}
    calendar = set()
    for data in years_data.values():
        calendar.update(data.calendar)
        for symbol, rows in data.history.items():
            history.setdefault(symbol, {}).update({row["trade_date"]: row for row in rows})
    if not calendar:
        raise ValueError("没有可用交易日期")
    return YearData("continuous", min(calendar), max(calendar), sorted(history), {symbol: [rows[day] for day in sorted(rows)] for symbol, rows in history.items()}, sorted(calendar))


def run_combo(combo_id: int, params: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"combo_id": combo_id, **params}
    try:
        yearly: dict[str, dict[str, Any]] = {}
        for year, data in _WORKER_YEARS_DATA.items():
            result = run_year_minute_backtest(data, params, _WORKER_ARGS)
            yearly[year] = result["metrics"]
            row.update(prefix_metrics(year, yearly[year]))
        if _WORKER_CONTINUOUS_DATA is None:
            raise ValueError("请先初始化优化器数据")
        metrics = run_year_minute_backtest(_WORKER_CONTINUOUS_DATA, params, _WORKER_ARGS)["metrics"]
        metrics["aggregation_mode"] = "continuous"
        metrics["start_date"] = _WORKER_CONTINUOUS_DATA.start_date
        metrics["end_date"] = _WORKER_CONTINUOUS_DATA.end_date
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
    minute_source_ok = DATABASE_PATH.exists() or bool(args.get("minute_db_template")) or Path(str(args.get("minute_parquet_root") or DEFAULT_MINUTE_PARQUET_ROOT)).exists()
    if not minute_source_ok:
        raise ValueError("分钟数据源不存在，请配置QUANT_MINUTE_ROOT或导入SQLite")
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
        if int(account_state.get("cooldown_until_index", -1)) >= trade_index:
            day_candidates = {}
        else:
            day_candidates = raw_day_candidates
        minute_symbols = sorted(set(day_candidates) | set(positions))
        minute_rows = query_minutes(args, trade_date[:4], trade_date, minute_symbols)
        required = [symbol for symbol in minute_symbols if float(daily_rows.get(symbol, {}).get(trade_date, {}).get("volume", 1)) > 0]
        require_coverage(minute_rows, required, trade_date)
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
    metrics = calculate_metrics(equity_curve, trades, float(args.get("initial_cash") or 1_000_000))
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


def query_minutes(args: dict[str, Any], year: str, trade_date: str, symbols: list[str]) -> list[dict[str, Any]]:
    if not symbols:
        return []
    db_template = str(args.get("minute_db_template") or "")
    db_path = Path(db_template.format(year=year)) if db_template else DATABASE_PATH
    sqlite_rows = query_minutes_sqlite(db_path, trade_date, symbols)
    complete = complete_symbols(sqlite_rows)
    missing = [symbol for symbol in symbols if symbol not in complete]
    cache_limit = int(args.get("minute_cache_max_symbol_days", DEFAULT_MINUTE_CACHE_MAX_SYMBOL_DAYS) or 0)
    parquet_rows = query_minutes_parquet(
        Path(str(args.get("minute_parquet_root") or DEFAULT_MINUTE_PARQUET_ROOT)),
        trade_date,
        missing,
        cache_limit,
    ) if missing else []
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sqlite_rows:
        rows_by_key[(str(row["symbol"]), str(row["trade_time"]))] = row
    for row in parquet_rows:
        rows_by_key.setdefault((str(row["symbol"]), str(row["trade_time"])), row)
    return sorted(rows_by_key.values(), key=lambda item: (str(item["trade_time"]), str(item["symbol"])))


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




def empty_result(initial_cash: float) -> dict[str, Any]:
    equity_curve = [{"trade_date": "", "cash": initial_cash, "market_value": 0.0, "total_value": initial_cash, "daily_return": 0.0}]
    return {"metrics": calculate_metrics(equity_curve, []), "trades": [], "equity_curve": equity_curve}


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


if __name__ == "__main__":
    main()
