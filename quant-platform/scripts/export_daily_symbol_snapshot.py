"""Export a fast, date-limited stock directory for the local frontend."""
import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_platform.config import DATABASE_PATH, WEB_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='2020-01-01')
    parser.add_argument('--end', default='2026-12-31')
    args = parser.parse_args()
    with sqlite3.connect(DATABASE_PATH, timeout=60) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute('''
            select symbol, min(trade_date) as start_date, max(trade_date) as end_date,
                   count(*) as rows
            from stock_daily indexed by idx_daily_display_cover
            where trade_date between ? and ? group by symbol order by symbol
        ''', (args.start, args.end))]
        names = {row['symbol']: row['name'] for row in conn.execute('select symbol,name from stock_basic')}
        minute_end = conn.execute('select max(trade_date) from stock_minute').fetchone()[0]
    cache = DATABASE_PATH.parent / 'stock_display_names.json'
    display_names = json.loads(cache.read_text(encoding='utf-8')) if cache.exists() else {}
    for row in rows:
        row['name'] = display_names.get(row['symbol']) or names.get(row['symbol'], '')
        row['sources'] = 'local_daily'
    target = WEB_DIR / 'local-symbols.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps({'symbols': rows, 'start_date': args.start, 'end_date': args.end, 'minute_end_date': minute_end,
                                     'generated_at': datetime.now().isoformat(timespec='seconds')},
                                    ensure_ascii=False), encoding='utf-8')
    temporary.replace(target)
    print(f'{len(rows)} symbols, {sum(row["rows"] for row in rows):,} rows, {args.start} through {args.end}', flush=True)


if __name__ == '__main__':
    main()
