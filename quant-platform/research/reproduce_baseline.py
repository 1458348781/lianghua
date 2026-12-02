from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.common import config, read_json, update_gate, write_json


def compare(reference, actual, tolerance=.1):
    errors = []
    if reference.get('engine') != 'minute' or actual.get('engine') != 'minute':
        errors.append('基线与复现均须为同一口径分钟回测')
    for key in ['data_version', 'execution_version', 'params', 'cost', 'start_date', 'end_date', 'universe_rule']:
        if reference.get(key) is None or reference.get(key) != actual.get(key):
            errors.append(f'复现口径不一致: {key}')
    identity = lambda r: [(t.get('symbol'), t.get('trade_time'), t.get('side'), t.get('quantity'), round(float(t.get('price', 0)), 4)) for t in r.get('trades', [])]
    if not reference.get('trades') or identity(reference) != identity(actual):
        errors.append('逐笔交易不匹配或原始交易账本缺失')
    deviation = {}
    for key in ['avg_trade_return', 'win_rate', 'max_drawdown']:
        expected = reference.get('metrics', {}).get(key)
        observed = actual.get('metrics', {}).get(key)
        if expected is None or observed is None:
            errors.append(f'缺少指标: {key}')
            continue
        diff = abs(observed - expected) / max(abs(expected), 1e-9)
        deviation[key] = diff
        if diff >= tolerance:
            errors.append(f'{key}偏差未小于{tolerance:.0%}')
    return {'passed': not errors, 'reasons': errors, 'relative_deviation': deviation}


def main():
    parser = argparse.ArgumentParser(description='G0.5逐笔基线复现核对；缺原账本不得通过')
    parser.add_argument('--events', required=True)
    parser.add_argument('--reference')
    parser.add_argument('--actual')
    args = parser.parse_args()
    replication = read_json(Path(__file__).with_name('params_replication.yaml'))
    if replication.get('profile') != 'replication_g05' or replication.get('fixed', {}).get('day2_min_close_vs_day1_close') != .998:
        raise ValueError('基线复现 profile 不符合预注册口径')
    manifest = read_json(Path(args.events) / 'manifest.json')
    if not args.reference or not args.actual:
        result = {'passed': False, 'reasons': ['缺少原始基线和同口径复现账本；文档30笔/72.8%等汇总不能代替逐笔证据', '本地日线仅到2026-03-13，原文历史结果到2026年5月；还缺历史换手率和时点市值资料']}
    else:
        reference, actual = read_json(args.reference), read_json(args.actual)
        result = compare(reference, actual, config()['baseline']['relative_tolerance'])
        if actual.get('params', {}).get('day2_min_close_vs_day1_close') != replication['fixed']['day2_min_close_vs_day1_close']:
            result['passed'] = False
            result['reasons'].append('复现参数未使用预注册的0.998收盘强度条件')
        if actual.get('data_version') != manifest['data_version']:
            result['passed'] = False
            result['reasons'].append('实际复现不属于当前事件数据版本')
    gate = update_gate(args.events, 'G0.5', result['passed'], result['reasons'], {'data_version': manifest['data_version'], 'replication_profile': replication['profile'], **result})
    write_json(Path(args.events) / 'baseline_reproduction.json', gate)
    print(gate)
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
