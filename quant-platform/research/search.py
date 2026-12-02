from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from research.common import config, code_version, digest, read_events, read_json, require_gates, select_split, update_gate, write_json
from research.eval_fast import evaluate
from research.ledger import Ledger, canonical_params, behavior_hash
from research.minute_eval import evaluate_minute
from research.robust import score_result, yearly_diagnostics


def validate_space(space, approved, bounds_spec):
    if bounds_spec.get('digest') != digest(bounds_spec.get('bounds', {})):
        raise ValueError('因子区间摘要不匹配，请预注册新版本')
    if config()['decisions']['factor_bounds_digest'] != bounds_spec['digest'] or config()['decisions']['search_space_digest'] != digest(space):
        raise ValueError('研究空间不符合已锁定的预注册摘要')
    if space.get('profile') != 'research_default_v1':
        raise ValueError('search.py 只接受预注册的研究 profile；复现请用 reproduce_baseline.py')
    if 'day2_min_close_vs_day1_close' in space['fixed']:
        raise ValueError('研究 profile 必须移除收盘强度约束')
    structural = set(space.get('structural_space', []))
    hypotheses = space.get('hypothesis_space', {})
    unknown = set(space['space']) - structural - set(hypotheses)
    if unknown or structural & set(hypotheses):
        raise ValueError(f'存在未声明或重复归属的参数: {sorted(unknown | (structural & set(hypotheses)))}')
    unapproved = [key for key, factor in hypotheses.items() if key in space['space'] and factor not in approved]
    if unapproved:
        raise ValueError('搜索空间含未通过G1的因子假设: ' + ', '.join(unapproved))
    choices = {factor: bounds_spec['bounds'][factor] for factor in approved if factor in bounds_spec['bounds']}
    if not choices:
        raise ValueError('G1未选出可映射的预注册因子，禁止搜索')
    return choices


def sample_params(space, count, seed, factor_choices=None):
    rng = random.Random(seed)
    factor_choices = factor_choices or {}
    keys = list(space['space'])
    factor_keys = sorted(factor_choices)
    choices = [space['space'][key] for key in keys] + [factor_choices[key] for key in factor_keys]
    total = 1
    for values in choices:
        total *= len(values)
    if len(keys) > 10:
        raise ValueError('联合搜索维度超过10')
    for number in rng.sample(range(total), min(count, total)):
        values = []
        for options in reversed(choices):
            values.append(options[number % len(options)])
            number //= len(options)
        values.reverse()
        p = canonical_params({**space['fixed'], **dict(zip(keys, values[:len(keys)]))})
        if factor_keys:
            p['factor_bounds'] = dict(zip(factor_keys, values[len(keys):]))
        if p.get('entry_min_open_gap_pct_chg', 0) > p.get('entry_max_open_gap_pct_chg', 0):
            continue
        yield p


def expand_stage_b(candidates, expansion):
    keys = sorted(expansion)
    for parent, parent_behavior in candidates:
        for values in itertools.product(*(expansion[key] for key in keys)):
            yield {**parent, **dict(zip(keys, values))}, parent_behavior


def validate_frozen_candidate(params, space, factor_choices):
    expected = set(space['fixed']) | set(space['space']) | {'factor_bounds'}
    if set(params) != expected:
        raise ValueError('Stage A 候选参数与预注册空间不一致')
    if any(params[key] != value for key, value in space['fixed'].items()):
        raise ValueError('Stage A 候选修改了固定参数')
    if any(params[key] not in values for key, values in space['space'].items()):
        raise ValueError('Stage A 候选包含未预注册的参数值')
    bounds = params['factor_bounds']
    if set(bounds) != set(factor_choices) or any(bounds[key] not in values for key, values in factor_choices.items()):
        raise ValueError('Stage A 候选因子区间与预注册空间不一致')


def feasibility(events, manifest, space, ledger, out):
    settings = config()
    subset = select_split(events, 'dev')
    if subset.empty or not subset['eligible_strict'].any():
        raise ValueError('严格合格事件为空，无法估算交易笔数；先补足数据证据')
    params = {**space['fixed'], 'amount_pct60_min': 0, 'day2_max_pct_chg': 100,
              'entry_min_open_gap_pct_chg': 0, 'entry_max_open_gap_pct_chg': 10,
              'entry_min_high_from_open_pct_chg': 0, 'stop_atr_k': 3, 'max_positions': 3}
    calendar = [d for d in manifest['calendar'] if settings['splits']['dev']['start'] <= d <= settings['splits']['dev']['end']]
    runs = {}
    for count in [3, 1]:
        trial = {**params, 'max_positions': count}
        run = evaluate(subset, trial, calendar)
        runs[str(count)] = {'completed_positions': run['metrics'].get('trade_count', 0), 'yearly': yearly_diagnostics(run)}
        ledger.record(trial, 'dev', 'feasibility', manifest['data_version'], digest(settings), run, diagnostics={'note': '预注册宽松情景，非数学上的全空间上界'})
    report = {'data_version': manifest['data_version'], 'config_version': digest(settings), 'code_version': code_version(),
              'scenarios': runs, 'trade_count_threshold': max(settings['constraints']['min_trades'],20*len(space['space']),settings['decisions']['trade_count_absolute_floor']),
              'note': '预注册宽松情景的观测笔数；不是所有止损/持仓组合的数学上界。低于门槛时须审议并记录后续预注册决策，不得宣称策略无效。'}
    write_json(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description='门禁保护的事件快筛与分钟精算')
    parser.add_argument('--events', required=True)
    parser.add_argument('--space', default=str(Path(__file__).with_name('params_v2.yaml')))
    parser.add_argument('--constraints', default=str(Path(__file__).with_name('robust_v2.yaml')))
    parser.add_argument('--trials', type=int, default=50000)
    parser.add_argument('--top-k', type=int, default=400)
    parser.add_argument('--engine', choices=['event', 'minute'], default='event')
    parser.add_argument('--candidates')
    parser.add_argument('--out', default='reports/research/search')
    parser.add_argument('--ledger', default='reports/research/ledger.sqlite')
    parser.add_argument('--feasibility', action='store_true')
    args = parser.parse_args()
    space = read_json(args.space)
    if space.get('profile') != 'research_default_v1':
        raise SystemExit('search.py 只接受预注册的研究 profile；复现请用 reproduce_baseline.py')
    events, manifest = read_events(args.events)
    require_gates(args.events, ['G0', 'G0.5'] if args.feasibility else ['G0', 'G0.5', 'G1'], manifest['data_version'])
    settings = config()
    constraint_spec = read_json(args.constraints)
    if constraint_spec.get('score_mode') != 'robust_v2' or constraint_spec.get('extends') != 'config.json':
        raise ValueError('约束文件必须引用统一config.json的robust_v2口径')
    ledger = Ledger(args.ledger)
    feasibility_path = Path(args.events) / 'feasibility.json'
    if args.feasibility:
        print(json.dumps(feasibility(events, manifest, space, ledger, feasibility_path), ensure_ascii=False))
        return
    evidence = read_json(feasibility_path) if feasibility_path.exists() else {}
    if any(evidence.get(k) != v for k, v in {'data_version':manifest['data_version'],'config_version':digest(settings),'code_version':code_version()}.items()):
        raise ValueError('请先对当前版本运行 --feasibility')
    if evidence['scenarios']['3']['completed_positions'] < evidence['trade_count_threshold']:
        raise ValueError('宽松情景交易数未达门槛；须审议并记录后续方案，不得直接判定策略无效')
    factors = read_json(Path(args.events) / 'gates.json')['G1']['evidence'].get('selected', [])
    bounds_spec = read_json(Path(__file__).with_name('factor_bounds_space.json'))
    factor_choices = validate_space(space, factors, bounds_spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = 'dev' if args.engine == 'event' else 'valid'
    sample = select_split(events, split)
    calendar = [d for d in manifest['calendar'] if settings['splits'][split]['start'] <= d <= settings['splits'][split]['end']]
    if args.engine == 'minute':
        if not args.candidates:
            raise ValueError('分钟精算需要冻结的Stage A候选文件')
        frame = pd.read_csv(args.candidates)
        for column, value in [('data_version',manifest['data_version']),('config_version',digest(settings)),('code_version',code_version())]:
            if column not in frame or not frame[column].eq(value).all():
                raise ValueError(f'候选 {column} 缺失或版本不匹配')
        if 'behavior_hash' not in frame or 'constraints_ok' not in frame:
            raise ValueError('Stage A候选缺少行为哈希或约束结果')
        eligible = frame[frame['constraints_ok'].astype(str).str.lower().eq('true')]
        selected = eligible.sort_values('score',ascending=False).drop_duplicates('behavior_hash').head(args.top_k)
        recorded = {r['trial_id']: r for r in ledger.rows('dev', 'A') if r['data_version'] == manifest['data_version'] and r['config_version'] == digest(settings) and r['code_version'] == code_version()}
        parents = []
        for _, candidate in selected.iterrows():
            params = json.loads(candidate['params'])
            row = recorded.get(int(candidate['trial_id']))
            if not row or row['params_hash'] != digest(canonical_params(params)) or row['behavior_hash'] != candidate['behavior_hash'] or not json.loads(row['diagnostics']).get('constraints_ok') or row['score'] is None or not math.isclose(float(row['score']), float(candidate['score']), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Stage A 候选与当前台账记录不一致或未通过约束')
            validate_frozen_candidate(params, space, factor_choices)
            parents.append((params, row['behavior_hash']))
        candidates = expand_stage_b(parents, space['stage_b_expansion'])
    else:
        candidates = ((p, None) for p in sample_params(space, args.trials, settings['seed'], factor_choices))
    calibration_path = Path(args.events) / 'calibration.json'
    calibration = read_json(calibration_path) if calibration_path.exists() else {}
    calibrated = calibration.get('passed') and calibration.get('data_version') == manifest['data_version'] and calibration.get('config_version') == digest(settings) and calibration.get('code_version') == code_version()
    results = []
    for index, (params, parent_behavior) in enumerate(candidates, 1):
        stage = 'A' if args.engine == 'event' else 'B'
        info = {'factor_bounds_version': bounds_spec['version'], 'factor_bounds_space_digest':digest(bounds_spec['bounds']),
                'factor_bounds_digest': digest(params.get('factor_bounds', {})), 'stage_a_behavior_hash':parent_behavior,
                'decisions':settings['decisions'], 'stop_grid_note':'止损下限从0.5 ATR上调为1.0 ATR'}
        try:
            if stage == 'A':
                result = evaluate(sample, params, calendar)
                double = evaluate(sample, params, calendar, {k: v * 2 for k, v in settings['cost'].items()})
            else:
                result = evaluate_minute(sample, params, manifest, split)
                double = evaluate_minute(sample, params, manifest, split, {k: v * 2 for k, v in settings['cost'].items()})
            ledger.record(params, split, stage+'-cost2', manifest['data_version'], digest(settings), double, diagnostics={**info, 'cost_multiplier':2})
            score, diagnostics = score_result(result, double, len(space['space']), bool(calibrated))
            diagnostics.update(info)
            passed = diagnostics['constraints_ok'] and diagnostics['calibration_ok']
            artifact = (out / f'{stage}-{digest({"params":params,"split":split,"data":manifest["data_version"],"code":code_version(),"config":digest(settings)})[:24]}.json').resolve()
            write_json(artifact, result)
            trial_id = ledger.record(params, split, stage, manifest['data_version'], digest(settings), result, score, passed, diagnostics, artifact)
            results.append({'trial_id':trial_id,'params':json.dumps(params,sort_keys=True),'behavior_hash':behavior_hash(result['trades']),
                            'data_version':manifest['data_version'],'config_version':digest(settings),'code_version':code_version(),
                            'score':score,'constraints_ok':diagnostics['constraints_ok'],'calibration_ok':diagnostics['calibration_ok'],
                            'passed':passed,'artifact':str(artifact),'engine':result['engine']})
        except Exception as exc:
            ledger.record(params, split, stage, manifest['data_version'], digest(settings), {}, diagnostics={**info,'error':str(exc)})
            raise
        if index == 1 or index % 25 == 0:
            print(f'{stage}完成{index}组', flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(out / 'trials.csv', index=False, encoding='utf-8-sig')
    passing = int(frame.loc[frame['passed'], 'behavior_hash'].nunique()) if not frame.empty else 0
    if args.engine == 'minute':
        update_gate(args.events, 'G2', passing >= settings['constraints']['min_passing_candidates'], [f'分钟严格通过候选{passing}组，要求至少200组'], {'data_version':manifest['data_version'],'passing':passing,'ledger':str(ledger.path)})


if __name__ == '__main__':
    main()
