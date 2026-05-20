from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_platform.data_sources import get_source, normalize_symbol
from quant_platform.storage import MarketDatabase


def configure_network_env() -> None:
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"


def load_symbols(db: MarketDatabase, use_all: bool, raw_symbols: str, limit: int) -> list[str]:
    if use_all:
        with db.connect() as conn:
            rows = conn.execute(
                """
                select symbol
                from stock_basic
                where is_st = 0
                order by symbol
                """
            ).fetchall()
        symbols = [row["symbol"] for row in rows]
    else:
        symbols = [normalize_symbol(raw_symbol) for raw_symbol in raw_symbols.split(",") if raw_symbol.strip()]
    if limit > 0:
        symbols = symbols[:limit]
    return symbols


def fetch_daily(symbol: str, start_date: str, end_date: str, source_name: str):
    if source_name.lower() in {"sina", "akshare_sina"}:
        from scripts.download_missing_akshare_sina import fetch_daily as fetch_sina_daily

        return fetch_sina_daily(symbol, start_date, end_date)
    source = get_source(source_name)
    return source.fetch_daily(symbol, start_date, end_date)


def fetch_symbol(symbol: str, start_date: str, end_date: str, source_name: str, retries: int, sleep_seconds: float) -> dict:
    configure_network_env()
    last_error = ""
    for attempt in range(max(1, retries + 1)):
        try:
            bars = fetch_daily(symbol, start_date, end_date, source_name)
            return {"ok": True, "symbol": symbol, "bars": bars}
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(max(0.0, sleep_seconds) + 0.2 * (attempt + 1))
    return {"ok": False, "symbol": symbol, "error": last_error}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="000001.SZ,600519.SH,000300.SH")
    parser.add_argument("--all", action="store_true", help="Download all non-ST symbols from stock_basic.")
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--end-date", default="2024-12-31")
    parser.add_argument("--source", default="sina")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    configure_network_env()
    db = MarketDatabase()
    symbols = load_symbols(db, args.all, args.symbols, args.limit)
    print(
        f"download daily symbols={len(symbols)} range={args.start_date}..{args.end_date} "
        f"source={args.source} workers={args.workers} retries={args.retries}",
        flush=True,
    )

    ok = 0
    failed = 0
    rows = 0
    failed_samples: list[dict] = []

    if args.workers <= 1:
        for index, symbol in enumerate(symbols, start=1):
            result = fetch_symbol(symbol, args.start_date, args.end_date, args.source, args.retries, args.sleep)
            if result["ok"]:
                bars = result["bars"]
                count = db.upsert_daily(bars)
                ok += 1
                rows += count
                print(f"{symbol}: {count} rows from {bars[0].source if bars else args.source}", flush=True)
            else:
                failed += 1
                failed_samples.append(result)
                print(f"{symbol}: failed {result['error']}", flush=True)
            if args.sleep > 0:
                time.sleep(args.sleep)
            if args.all and (index % 100 == 0 or index == len(symbols)):
                print(f"progress {index}/{len(symbols)} ok={ok} failed={failed} rows={rows}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = [
                executor.submit(fetch_symbol, symbol, args.start_date, args.end_date, args.source, args.retries, args.sleep)
                for symbol in symbols
            ]
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                symbol = result["symbol"]
                if result["ok"]:
                    bars = result["bars"]
                    count = db.upsert_daily(bars)
                    ok += 1
                    rows += count
                    if not args.all:
                        print(f"{symbol}: {count} rows from {bars[0].source if bars else args.source}", flush=True)
                else:
                    failed += 1
                    if len(failed_samples) < 30:
                        failed_samples.append(result)
                    print(f"{symbol}: failed {result['error']}", flush=True)
                if args.sleep > 0:
                    time.sleep(args.sleep)
                if index % 100 == 0 or index == len(futures):
                    print(f"progress {index}/{len(futures)} ok={ok} failed={failed} rows={rows}", flush=True)

    print(f"done ok={ok} failed={failed} rows={rows}", flush=True)
    if failed_samples:
        print("failed samples:", flush=True)
        for item in failed_samples[:30]:
            print(f"{item['symbol']}: {item['error']}", flush=True)


if __name__ == "__main__":
    main()
