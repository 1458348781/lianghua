"""Add verified historical turnover to imported daily bars without changing strategy rules."""
import argparse
import json
import socket
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import baostock as bs

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'data' / 'database' / 'market.sqlite'
STATE = ROOT / 'data' / 'database' / 'turnover_import.json'
QUALITY = ROOT / 'web' / 'data-quality.json'
LOCAL_SOURCE = 'local_daily_unverified_st_turnover'
IMPORTED_SOURCE = 'local_daily_baostock_turnover_st_unverified'


class GuardedSocket(socket.socket):
    """BaoStock's receiver otherwise loops indefinitely after a clean EOF."""
    def recv(self, *args, **kwargs):
        data = super().recv(*args, **kwargs)
        if not data:
            raise ConnectionError('历史行情连接已断开')
        return data


def connect_source():
    socket.setdefaulttimeout(20)
    socket.socket = GuardedSocket
    result = bs.login()
    if result.error_code != '0':
        raise RuntimeError(f'Baostock 登录失败: {result.error_msg}')


def fetch(symbol, start, end):
    code, exchange = symbol.split('.')
    for attempt in range(2):
        try:
            result = bs.query_history_k_data_plus(f'{exchange.lower()}.{code}', 'date,open,close,turn',
                                                  start_date=start, end_date=end, frequency='d', adjustflag='3')
            if result is None or result.error_code != '0':
                raise ConnectionError(f'{symbol} 数据源错误: {getattr(result, "error_msg", "无响应")}')
            break
        except Exception:
            if attempt:
                raise
            from baostock.common import context
            current = getattr(context, 'default_socket', None)
            if current:
                current.close()
            connect_source()
    rows = []
    while result.next():
        parts = result.get_row_data()
        try:
            day, opening, closing, rate = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        except (ValueError, IndexError):
            continue
        if 0 <= rate <= 100:
            rows.append((rate, IMPORTED_SOURCE, symbol, day, opening, closing, LOCAL_SOURCE, IMPORTED_SOURCE))
    return rows


def save_status(state):
    state['complete'] = state['processed'] == state['total']
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(STATE)
    temp = QUALITY.with_suffix('.tmp')
    temp.write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')
    temp.replace(QUALITY)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='2020-01-01')
    parser.add_argument('--end', default='2026-03-13')
    parser.add_argument('--symbols', default='', help='Comma-separated codes; empty uses the local directory')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with sqlite3.connect(DB, timeout=60) as conn:
        symbols = [s.strip() for s in args.symbols.split(',') if s.strip()] if args.symbols else [r[0] for r in conn.execute('select symbol from stock_basic order by symbol')]
        ready = {r[0] for r in conn.execute('select distinct symbol from stock_daily indexed by idx_daily_display_cover where source=?', (IMPORTED_SOURCE,))}
    symbols = [s for s in symbols if s.endswith(('.SZ', '.SH'))]
    pending = [symbol for symbol in symbols if symbol not in ready]
    state = {'processed': len(symbols) - len(pending), 'total': len(symbols), 'updated_rows': 0, 'empty_symbols': 0, 'failed_symbols': [], 'ready_symbols': sorted(ready), 'start_date': args.start, 'end_date': args.end, 'source': 'baostock_unadjusted_price_checked', 'historical_st_available': False, 'scope': 'subset' if args.symbols else 'all'}
    save_status(state)
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 4)), initializer=connect_source) as pool, sqlite3.connect(DB, timeout=60) as conn:
        futures = {pool.submit(fetch, symbol, args.start, args.end): symbol for symbol in pending}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                rows = future.result()
                before = conn.total_changes
                conn.executemany('''update stock_daily set turnover=?,source=?
                    where symbol=? and trade_date=? and abs(open-?)<0.011 and abs(close-?)<0.011
                      and source in (?,?)''', rows)
                state['updated_rows'] += conn.total_changes - before
                if conn.total_changes > before:
                    ready.add(symbol)
                    state['ready_symbols'] = sorted(ready)
                if not rows:
                    state['empty_symbols'] += 1
            except Exception as exc:
                state['failed_symbols'].append({'symbol': symbol, 'error': str(exc)})
            state['processed'] += 1
            if state['processed'] % 10 == 0 or state['processed'] == state['total']:
                conn.commit()
                save_status(state)
            if state['processed'] % 100 == 0 or state['processed'] == state['total']:
                print(f"{state['processed']}/{state['total']} stocks; {state['updated_rows']:,} matched rows; {len(state['failed_symbols'])} failed", flush=True)


if __name__ == '__main__':
    main()
