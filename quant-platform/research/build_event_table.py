from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from quant_platform.price_limits import limit_ratio
from research.common import FEATURE_VERSION, config, digest, load_daily, source_version, update_gate, write_json


FACTORS = ['volume_ratio5', 'amount_pct60', 'board_count', 'days_since_last_limit_up', 'atr20_pct', 'dist_high250', 'ret20', 'ret60', 'amp30', 'pct_chg_t1', 'vol_ratio_t1', 'close_position_t1', 'upper_shadow_t1', 'open_gap', 'mkt_ret20', 'mkt_breadth20', 'mkt_limitup_cnt', 'mkt_max_board']


def features(group):
    g = group.copy()
    c, h, low, prev = (g[k].astype(float) for k in ['close', 'high', 'low', 'pre_close'])
    dates = g['trade_date'].dt.strftime('%Y-%m-%d')
    ratios = np.array([limit_ratio(str(g['symbol'].iloc[0]), d, bool(s) if pd.notna(s) else False) for d, s in zip(dates, g.get('is_st', pd.Series(np.nan, index=g.index)))])
    # Integer cents with half-up rounding; float32 inputs need tolerance at half-cent boundaries.
    upper = np.floor(np.round(prev.to_numpy() * (1 + ratios) * 100, 5) + .5) / 100
    is_limit = (c.to_numpy() >= upper - .005) & (c.to_numpy() >= h.to_numpy() - .005) & (prev.to_numpy() > 0)
    g['is_limit'] = is_limit
    g['board_code'] = (ratios * 100).astype(int)
    g['board_count'] = pd.Series(is_limit, index=g.index).groupby((~pd.Series(is_limit, index=g.index)).cumsum()).cumsum().astype(int)
    indices = np.arange(len(g))
    last = np.maximum.accumulate(np.where(is_limit, indices, -10000))
    previous_last = np.r_[-10000, last[:-1]]
    g['days_since_last_limit_up'] = np.where(previous_last < 0, 999, indices - previous_last)
    g['atr20_pct'] = pd.concat([h - low, (h - prev).abs(), (low - prev).abs()], axis=1).max(axis=1).rolling(20, min_periods=20).mean() / c
    g['volume_ratio5'] = g['volume'] / g['volume'].shift(1).rolling(5).mean().replace(0, np.nan)
    g['amount_pct60'] = g['amount'].rolling(60, min_periods=60).rank(pct=True)
    g['prior_amount5'] = g['amount'].rolling(5).mean()
    g['ret20'] = c / c.shift(20) - 1
    g['ret60'] = c / c.shift(60) - 1
    g['amp30'] = h.shift(1).rolling(30).max() / low.shift(1).rolling(30).min() - 1
    g['dist_high250'] = c / h.rolling(250, min_periods=60).max() - 1
    g['above_ma20'] = c >= c.rolling(20).mean()
    g['action'] = ((prev / c.shift(1) - 1).abs() > config()['rules']['corporate_action_tolerance']).fillna(False)
    g['observed_days'] = indices + 1
    return g


def build_events(frame, start, end, data_version, settings=None):
    settings = settings or config()
    rules = settings['rules']
    horizon = rules['max_horizon']
    calendar = sorted(frame['trade_date'].unique())
    calendar_index = {pd.Timestamp(day): i for i, day in enumerate(calendar)}
    staged = [features(g.reset_index(drop=True)) for _, g in frame.groupby('symbol', observed=True, sort=False)]
    market = {}
    # 市场宽度取 T+1 收盘，对 T+2 开盘仍是已知信息。
    market_frame = pd.concat([g[['trade_date', 'ret20', 'above_ma20', 'is_limit', 'board_count']] for g in staged], ignore_index=True)
    for day, g in market_frame.groupby('trade_date'):
        market[pd.Timestamp(day)] = {'mkt_ret20': float(g['ret20'].median()), 'mkt_breadth20': float(g['above_ma20'].mean()), 'mkt_limitup_cnt': int(g['is_limit'].sum()), 'mkt_max_board': int(g['board_count'].max())}
    del market_frame
    events = []
    for g in staged:
        symbol = str(g['symbol'].iloc[0])
        if rules['exclude_bj'] and (symbol.endswith('.BJ') or symbol.startswith(('4', '8', '920'))):
            continue
        days = g['trade_date'].tolist()
        day_to_row = {day: idx for idx, day in enumerate(days)}
        arrays = {col: g[col].to_numpy() for col in g.columns if col not in ['symbol', 'trade_date']}
        candidates = np.flatnonzero(g['is_limit'].to_numpy() & g['close'].between(rules['min_price'], rules['max_price']).to_numpy() & (g['high'].to_numpy() > g['low'].to_numpy()))
        for i in candidates:
            t = pd.Timestamp(days[i])
            if not pd.Timestamp(start) <= t <= pd.Timestamp(end) or arrays['observed_days'][i] < rules['min_observed_days']:
                continue
            ti = calendar_index[t]
            if ti + 2 >= len(calendar):
                continue
            t1, t2 = pd.Timestamp(calendar[ti + 1]), pd.Timestamp(calendar[ti + 2])
            i1, i2 = day_to_row.get(t1), day_to_row.get(t2)
            if i1 is None or i2 is None:
                continue
            get = lambda col, idx, default=np.nan: arrays[col][idx] if col in arrays else default
            price, previous_close = float(get('close', i)), float(get('pre_close', i2))
            open2, high1 = float(get('open', i2)), float(get('high', i1))
            gap = (open2 / previous_close - 1) * 100 if previous_close > 0 else np.nan
            diagnostic = settings['diagnostic_trigger']
            trigger = max(high1, open2 * (1 + diagnostic['high_from_open_pct'] / 100))
            known_st = pd.notna(get('is_st', i)) and pd.notna(get('is_st', i1))
            st_ok = known_st and not bool(get('is_st', i)) and not bool(get('is_st', i1))
            action = any(bool(get('action', k)) for k in [i, i1, i2])
            rng = float(get('high', i1) - get('low', i1))
            event = {
                'symbol': symbol, 't_date': t.strftime('%Y-%m-%d'), 't1_date': t1.strftime('%Y-%m-%d'), 't2_date': t2.strftime('%Y-%m-%d'),
                'board_code': int(get('board_code', i)), 'is_st_t': get('is_st', i), 'is_st_t1': get('is_st', i1),
                'observed_days_lower_bound': int(get('observed_days', i)), 'industry': None, 'float_mv_pit': np.nan,
                'eligible_strict': bool(st_ok and not action), 'st_known': known_st, 'corporate_action': action,
                'close': price, 'turnover': get('turnover', i), 'close_t1': get('close', i1), 'high_t1': high1, 'pre_close_t2': previous_close,
                'amplitude_t': float((get('high', i) - get('low', i)) / get('pre_close', i)) if get('pre_close', i) > 0 else np.nan,
                'close_position_t': float((price - get('low', i)) / (get('high', i) - get('low', i))),
                'open_t2': open2, 'open_gap': gap, 'pct_chg_t1': float(get('pct_chg', i1)),
                'vol_ratio_t1': float(get('volume', i1) / get('volume', i)) if get('volume', i) > 0 else np.nan,
                'close_position_t1': float((get('close', i1) - get('low', i1)) / rng) if rng > 0 else 0.0,
                'upper_shadow_t1': float((get('high', i1) - get('close', i1)) / get('close', i1)),
                'trigger_price': trigger, 'filled_proxy': bool(diagnostic['open_gap_min_pct'] <= gap <= diagnostic['open_gap_max_pct'] and get('high', i2) >= trigger and get('high', i2) > high1),
                'filled': None, 'fill_time': None, 'fill_price': None,
                'observed_high_t2': float(get('high', i2)), 'observed_low_t2': float(get('low', i2)), 'observed_close_t2': float(get('close', i2)),
                'amount_t': float(get('amount', i)), 'prior_amount5': float(get('prior_amount5', i1)),
                'label_end_date': None, 'data_version': data_version, 'feature_version': FEATURE_VERSION,
            }
            for factor in FACTORS:
                if factor in arrays:
                    event[factor] = float(get(factor, i))
            event.update(market.get(t1, {}))
            factor2 = float(get('adj_factor', i2))
            previous_px = float(get('close', i2))
            for d in range(1, horizon + 1):
                ci = ti + 2 + d
                if ci >= len(calendar):
                    break
                future_day = pd.Timestamp(calendar[ci])
                fi = day_to_row.get(future_day)
                event[f'path_date_d{d}'] = future_day.strftime('%Y-%m-%d')
                if fi is None:
                    o = h = low = c = previous_px
                    volume = 0.0
                else:
                    factor = float(get('adj_factor', fi)) / factor2 if factor2 > 0 else np.nan
                    o, h, low, c = [float(get(k, fi)) * factor for k in ['open', 'high', 'low', 'close']]
                    volume = float(get('volume', fi))
                for kind, value in [('open', o), ('high', h), ('low', low), ('close', c)]:
                    event[f'path_{kind}_d{d}'] = value
                    event[f'ret_{kind}_d{d}'] = value / trigger - 1
                event[f'path_volume_d{d}'] = volume
                previous_px = c
                if d == horizon:
                    event['label_end_date'] = future_day.strftime('%Y-%m-%d')
            events.append(event)
    return pd.DataFrame(events), [pd.Timestamp(d).strftime('%Y-%m-%d') for d in calendar]


def main():
    parser = argparse.ArgumentParser(description='构建含未触发样本、严格时点标记及未来路径的事件表')
    parser.add_argument('--root', default=config()['source_root'])
    parser.add_argument('--start', default='2016-01-01')
    parser.add_argument('--end', default='2026-03-13')
    parser.add_argument('--out', default=str(Path(__file__).parents[1] / 'reports/research/events'))
    parser.add_argument('--pit-metadata', help='逐symbol/trade_date的历史is_st等字段，不接受当前快照')
    parser.add_argument('--symbols', default='')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    settings = config()
    warmup = (pd.Timestamp(args.start) - pd.Timedelta(days=550)).strftime('%Y-%m-%d')
    print('读取日线及历史预热区间...', flush=True)
    frame, files = load_daily(args.root, warmup, args.end, args.symbols.split(',') if args.symbols else None)
    version_files = list(files)
    if args.pit_metadata:
        path = Path(args.pit_metadata)
        metadata = pd.read_parquet(path)
        if not {'symbol', 'trade_date', 'is_st'}.issubset(metadata.columns):
            raise ValueError('时点资料必须含symbol/trade_date/is_st')
        metadata['trade_date'] = pd.to_datetime(metadata['trade_date'])
        metadata = metadata.drop(columns=['name', 'industry'], errors='ignore')
        frame = frame.drop(columns=[c for c in metadata.columns if c in frame and c not in ['symbol', 'trade_date']]).merge(metadata, on=['symbol', 'trade_date'], how='left', validate='one_to_one')
        version_files.append(path)
    version = source_version(version_files)
    print(f'日线{len(frame):,}行，构建事件及路径...', flush=True)
    events, calendar = build_events(frame, args.start, args.end, version, settings)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    minute_dates = {p.stem for year in range(2020, 2027) for p in (Path(args.root) / str(year)).glob('*.parquet')}
    availability = {str(year): {'daily_dates': sum(d.startswith(str(year)) for d in calendar), 'minute_files': sum(d.startswith(str(year)) for d in minute_dates)} for year in range(2016, 2027)}
    unknown = int((~events['st_known']).sum()) if not events.empty else 0
    reasons = []
    if unknown:
        reasons.append(f'{unknown}个事件缺历史ST信息，保留未知，不伪装成非ST')
    if args.symbols:
        reasons.append('当前为股票子样本，不能代表全市场审计')
    if events.empty:
        reasons.append('事件样本为空')
    report = {'data_version': version, 'feature_version': FEATURE_VERSION, 'rows': len(frame), 'events': len(events), 'strict_events': int(events['eligible_strict'].sum()) if not events.empty else 0, 'source_range': [calendar[0], calendar[-1]], 'missing_fields': [c for c in ['is_st', 'turnover', 'industry', 'float_mv_pit'] if c not in frame], 'calendar_availability': availability, 'minute_coverage_verified': False, 'source_snapshot_filter_used': False, 'corporate_actions': 'entry windows excluded; forward paths factor adjusted; minute holdings stop on unhandled action', 'reasons': reasons}
    report['observed_symbols'] = sorted(str(s) for s in frame['symbol'].unique())
    # Counts of files are not evidence of event-level minute coverage or delisted-universe completeness.
    reasons += ['事件级分钟覆盖和退市全集核对尚未完成']
    write_json(out / 'audit.json', report)
    partitions = []
    if not args.audit_only and not events.empty:
        for year, subset in events.groupby(events['t_date'].str[:4]):
            filename = f'part-{year}.parquet'
            subset.to_parquet(out / filename, index=False)
            partitions.append(filename)
    manifest = {'data_version': version, 'feature_version': FEATURE_VERSION, 'config_version': digest(settings), 'diagnostic_trigger': settings['diagnostic_trigger'], 'root': str(Path(args.root)), 'partitions': partitions, 'calendar': calendar, 'built_at': datetime.now(timezone.utc).isoformat(), 'factor_columns': FACTORS, 'availability': {'T': ['close', 'amount_pct60', 'atr20_pct', 'board_count'], 'T+1 close': ['pct_chg_t1', 'vol_ratio_t1', 'close_position_t1'], 'T+2 open': ['open_gap', 'open_t2'], 'future_not_features': ['observed_high_t2', 'observed_low_t2', 'observed_close_t2', 'filled_proxy', 'path_*', 'ret_*_d*']}}
    write_json(out / 'manifest.json', manifest)
    update_gate(out, 'G0', False, reasons, {'data_version': version, 'audit': str(out / 'audit.json')})
    update_gate(out, 'G0.5', False, ['缺少可逐笔核对的历史基线成交记录，不能用文档汇总数字代替'], {'data_version': version})
    print(f'事件表{len(events):,}条，严格符合时点要求{report["strict_events"]:,}条；审计门禁未放行。输出: {out}', flush=True)


if __name__ == '__main__':
    main()
