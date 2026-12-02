from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from research.common import read_events, read_json, update_gate, write_json


def audit_minutes(events, root):
    required = {}
    for row in events.to_dict('records'):
        for day in [row['t2_date'], *[row.get(f'path_date_d{d}') for d in range(1, 11)]]:
            if day and day >= '2020-01-01':
                required.setdefault(day, set()).add(row['symbol'])
    yearly = {}
    for index, (day, symbols) in enumerate(sorted(required.items()), 1):
        year = day[:4]
        bucket = yearly.setdefault(year, {'symbol_days': 0, 'complete_symbol_days': 0, 'missing_files': 0})
        bucket['symbol_days'] += len(symbols)
        path = Path(root) / year / f'{day.replace("-", "")}.parquet'
        if not path.exists():
            bucket['missing_files'] += 1
            continue
        frame = pd.read_parquet(path, columns=['code', 'trade_time'], filters=[('code', 'in', sorted(symbols))])
        times = frame.assign(time=frame['trade_time'].str[-8:]).groupby('code')['time'].agg(['nunique', 'min', 'max'])
        bucket['complete_symbol_days'] += int(((times['nunique'] >= 240) & (times['min'] <= '09:31:00') & (times['max'] >= '15:00:00')).sum())
        if index % 100 == 0:
            print(f'分钟覆盖审计{index}/{len(required)}个日期', flush=True)
    for bucket in yearly.values():
        bucket['coverage'] = bucket['complete_symbol_days'] / bucket['symbol_days'] if bucket['symbol_days'] else 0
    return yearly


def main():
    parser = argparse.ArgumentParser(description='G0证据核对，文件数量不能代替事件股票分钟覆盖')
    parser.add_argument('--events', required=True)
    parser.add_argument('--universe-reference', help='独立历史证券全集parquet，必须含symbol；不接受当前存活池')
    parser.add_argument('--check-minutes', action='store_true', help='读取事件相关分钟文件核对逐股票日覆盖，可能较慢')
    args = parser.parse_args()
    events, manifest = read_events(args.events)
    report = read_json(Path(args.events) / 'audit.json')
    reasons = []
    if not events.empty and not events['st_known'].all():
        reasons.append('历史ST状态仍有未知')
    if report.get('source_snapshot_filter_used'):
        reasons.append('使用了当前快照筛选历史')
    if events.empty:
        reasons.append('事件样本为空')
    if args.universe_reference:
        reference = pd.read_parquet(args.universe_reference)
        if not {'symbol', 'list_date', 'delist_date'}.issubset(reference):
            raise ValueError('历史全集须含symbol/list_date/delist_date，不接受仅当前股票名单')
        reference = reference[(pd.to_datetime(reference['list_date']) <= pd.Timestamp(manifest['calendar'][-1])) & (reference['delist_date'].isna() | (pd.to_datetime(reference['delist_date']) >= pd.Timestamp(manifest['calendar'][0])))]
        source = set(report.get('observed_symbols', []))
        missing = set(reference['symbol']) - source
        report['universe_missing_ratio'] = len(missing) / max(1, len(reference))
        if report['universe_missing_ratio'] > .20 or not source:
            reasons.append('历史证券全集缺失超过20%或源证券清单缺失')
    else:
        reasons.append('缺独立历史上市/退市全集核对证据')
    if args.check_minutes:
        report['event_minute_coverage'] = audit_minutes(events, manifest['root'])
    coverage = report.get('event_minute_coverage', {})
    expected_years = {str(y) for y in range(2020, min(2026, int(manifest['calendar'][-1][:4])) + 1)}
    if not expected_years.issubset(coverage) or any(v['coverage'] < .95 for v in coverage.values()):
        reasons.append('事件级分钟年度覆盖未核对或低于95%')
    report['minute_coverage_verified'] = bool(coverage) and expected_years.issubset(coverage) and all(v['coverage'] >= .95 for v in coverage.values())
    report['gate_reasons'] = reasons
    write_json(Path(args.events) / 'audit.json', report)
    update_gate(args.events, 'G0', not reasons, reasons, {'data_version': manifest['data_version'], 'audit': str(Path(args.events) / 'audit.json')})
    print({'G0': not reasons, 'reasons': reasons})


if __name__ == '__main__':
    main()
