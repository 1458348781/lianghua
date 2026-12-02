"""Isolated diagnostic research: no formal gates or live strategy promotion."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.common import code_version, config, digest, read_events, read_json, select_split, write_json
from research.eval_fast import evaluate
from research.ledger import Ledger, behavior_hash
from research.robust import yearly_diagnostics
from research.search import sample_params


def main():
    parser = argparse.ArgumentParser(description='隔离的探索性因子和日线代理参数初筛，不放行正式门禁')
    parser.add_argument('--events', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--trials', type=int, default=100)
    args = parser.parse_args()
    if args.trials < 1:
        raise ValueError('试验数必须大于0')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    events, manifest = read_events(args.events)
    settings = config()
    sample = select_split(events, 'dev')
    spec = settings['splits']['dev']
    calendar = [d for d in manifest['calendar'] if spec['start'] <= d <= spec['end']]
    space = read_json(Path(__file__).with_name('params_v2.yaml'))
    ledger = Ledger(out / 'exploration.sqlite')
    if ledger.rows():
        raise ValueError('输出目录已有探索台账，请选择新的目录以保留原记录')
    note = '探索性日线代理：忽略历史ST、换手率；未校准分钟成交、未通过正式门禁，不用于实盘。'
    wide = {**space['fixed'], 'amount_pct60_min': 0, 'day2_max_pct_chg': 100,
            'entry_min_open_gap_pct_chg': 0, 'entry_max_open_gap_pct_chg': 10,
            'entry_min_high_from_open_pct_chg': 0, 'stop_atr_k': 3, 'max_positions': 3}
    scenarios = {}
    for positions in (3, 1):
        params = {**wide, 'max_positions': positions}
        result = evaluate(sample, params, calendar, diagnostic=True)
        scenarios[str(positions)] = {'metrics': result['metrics'], 'yearly': yearly_diagnostics(result)}
        ledger.record(params, 'dev', 'explore-feasibility', manifest['data_version'], digest(settings), result,
                      diagnostics={'note': note})
    report = {'scope': note, 'split': spec, 'event_count': len(sample), 'st_unknown': int((~sample['st_known']).sum()),
              'data_version': manifest['data_version'], 'config_version': digest(settings), 'code_version': code_version(),
              'seed': settings['seed'], 'requested_trials': args.trials, 'grid': space['space'],
              'factor_note': '成交额分位是预设待检验假设，不代表因子已通过正式筛选。',
              'scenarios': scenarios, 'trade_floor_reference': settings['decisions']['trade_count_absolute_floor'],
              'limitations': ['宽松情景不是理论最大可成交数', '2024-2025曾被历史搜索使用',
                              '2026-04以后留给未来观察；本探索不参与筛选或排名',
                              '历史上市退市全集与ST未知，分钟数据覆盖未按事件核验',
                              '代理忽略分钟顺序、分批退出和容量；未做样本外验证']}
    write_json(out / 'scope_and_feasibility.json', report)
    print('宽松情景成交笔数:', {k: v['metrics']['trade_count'] for k, v in scenarios.items()}, flush=True)
    for index, params in enumerate(sample_params(space, args.trials, settings['seed']), 1):
        result = evaluate(sample, params, calendar, diagnostic=True)
        m = result['metrics']
        ledger.record(params, 'dev', 'explore-A', manifest['data_version'], digest(settings), result,
                      score=m['sharpe'], diagnostics={'note': note, 'yearly': yearly_diagnostics(result)})
        if index == 1 or index % 25 == 0:
            print(f'探索性代理初筛 {index} 组', flush=True)
    rows = ledger.rows('dev', 'explore-A')
    results = [{'trial_id': r['trial_id'], 'params': json.loads(r['params']), 'metrics': json.loads(r['metrics']),
                'behavior_hash': r['behavior_hash'], 'yearly': json.loads(r['diagnostics'])['yearly']} for r in rows]
    ranked = sorted(results, key=lambda r: r['metrics']['sharpe'], reverse=True)
    write_json(out / 'exploratory_trials.json', {'scope': note, 'data_version': manifest['data_version'],
               'count': len(results), 'distinct_behaviors': len({r['behavior_hash'] for r in results}),
               'ranking_note': '仅按开发期代理夏普排序，未做正式筛选或样本外验证，不代表最优参数。',
               'trials': ranked})
    print(f'探索性代理初筛完成 {len(results)} 组；输出 {out}', flush=True)


if __name__ == '__main__':
    main()
