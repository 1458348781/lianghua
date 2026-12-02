"""Populate the display database without overwriting existing observations.

ST and turnover are absent in this source. Schema defaults are legacy placeholders;
this import does not certify historical eligibility or pass research data gates.
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_platform.storage import MarketDatabase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=r'D:\BaiduNetdiskDownload\lianghua\1d_price')
    parser.add_argument('--db', default=str(Path(__file__).resolve().parents[1] / 'data/database/market.sqlite'))
    parser.add_argument('--start-date', default='', help='First inclusive date, YYYY-MM-DD')
    parser.add_argument('--end-date', default='', help='Last inclusive date, YYYY-MM-DD')
    args = parser.parse_args()
    database = MarketDatabase(Path(args.db))
    files = sorted(Path(args.root).glob('*.parquet'), reverse=True)
    if args.start_date:
        files = [p for p in files if p.stem >= args.start_date.replace('-', '')]
    if args.end_date:
        files = [p for p in files if p.stem <= args.end_date.replace('-', '')]
    if not files:
        raise SystemExit('No daily parquet files found')
    report = database.path.parent / ('daily_import_incremental.json' if args.start_date or args.end_date else 'daily_import.json')
    rows = 0
    inserted = 0
    symbols = set()
    with sqlite3.connect(database.path, timeout=60) as conn:
        conn.execute('pragma journal_mode=WAL')
        conn.execute('pragma synchronous=NORMAL')
        for index, path in enumerate(files, 1):
            frame = pd.read_parquet(path, columns=['code','date','open','high','low','close','pre_close','vol','amount','pct_chg'])
            frame = frame.rename(columns={'code':'symbol','date':'trade_date','vol':'volume'})
            frame['trade_date'] = pd.to_datetime(frame['trade_date'], format='%Y%m%d').dt.strftime('%Y-%m-%d')
            frame['pct_chg'] *= 100
            frame = frame.dropna(subset=['symbol','trade_date','open','high','low','close','pre_close'])
            before = conn.total_changes
            conn.executemany('''insert or ignore into stock_daily
                (symbol,trade_date,open,high,low,close,pre_close,volume,amount,pct_chg,source)
                values (?,?,?,?,?,?,?,?,?,?,'local_daily_unverified_st_turnover')''',
                frame[['symbol','trade_date','open','high','low','close','pre_close','volume','amount','pct_chg']].fillna(0).itertuples(index=False, name=None))
            inserted += conn.total_changes - before
            symbols.update(frame['symbol'])
            rows += len(frame)
            if index % 10 == 0 or index == len(files):
                conn.executemany('insert or ignore into stock_basic(symbol,exchange) values (?,?)',[(s,s.rsplit('.',1)[-1]) for s in symbols])
                conn.commit()
                report.write_text(json.dumps({'complete':index==len(files),'files':index,'total_files':len(files),'processed_rows':rows,'inserted_rows':inserted,'symbols':len(symbols),'latest_date':files[0].stem,'earliest_imported_date':path.stem,'missing_fields':['historical_is_st','turnover','historical_float_mv'],'note':'Display import only; research gates unchanged.'},indent=2),encoding='utf-8')
            if index % 100 == 0 or index == len(files):
                print(f'{index}/{len(files)} files; {rows:,} rows; oldest {path.stem}',flush=True)
    print(f'Daily import complete: {inserted:,} new rows',flush=True)


if __name__ == '__main__':
    main()
