from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from research.common import code_version, config, digest, read_events, read_json, require_gates, select_split, update_gate, write_json
from research.eval_fast import evaluate, event_outcomes
from research.ledger import Ledger
from research.minute_eval import evaluate_minute
from research.robust import block_bootstrap_sharpe, sharpe


def dsr(returns, trial_sharpes, effective_n):
    if effective_n < 2 or len(trial_sharpes) < 2 or len(returns) < 120:
        return None
    r = np.asarray(returns, dtype=float)
    daily_sr = sharpe(r) / math.sqrt(252)
    dispersion = np.std(trial_sharpes, ddof=1) / math.sqrt(252)
    euler = .5772156649015329
    benchmark = dispersion * ((1 - euler) * norm.ppf(1 - 1 / effective_n) + euler * norm.ppf(1 - 1 / (effective_n * math.e)))
    denominator = 1 - skew(r, bias=False) * daily_sr + (kurtosis(r, fisher=False, bias=False) - 1) * daily_sr ** 2 / 4
    if denominator <= 0 or not np.isfinite(denominator):
        return None
    return float(norm.cdf((daily_sr - benchmark) * math.sqrt(len(r) - 1) / math.sqrt(denominator)))


def pbo(matrix, blocks=10):
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or len(values) < blocks * 5 or not np.isfinite(values).all():
        return None
    chunks = np.array_split(np.arange(len(values)), blocks)
    logits = []
    for is_blocks in itertools.combinations(range(blocks), blocks // 2):
        train = np.concatenate([chunks[i] for i in is_blocks])
        test = np.concatenate([chunks[i] for i in range(blocks) if i not in is_blocks])
        train_values = values[train]
        train_std = train_values.std(axis=0, ddof=1)
        train_scores = np.divide(train_values.mean(axis=0)*np.sqrt(252), train_std, out=np.zeros_like(train_std), where=train_std>1e-12)
        winner = int(np.argmax(train_scores))
        test_values = values[test]
        test_std = test_values.std(axis=0, ddof=1)
        oos_scores = np.divide(test_values.mean(axis=0)*np.sqrt(252), test_std, out=np.zeros_like(test_std), where=test_std>1e-12)
        rank = pd.Series(oos_scores).rank(method='average').iloc[winner]
        omega = float(rank / (values.shape[1] + 1))
        logits.append(math.log(omega / (1 - omega)))
    return {'pbo': float(np.mean(np.asarray(logits) <= 0)), 'splits': len(logits), 'logits': logits}


def calibration(events, manifest, params_list, ledger=None):
    if len({digest(p) for p in params_list}) < 5:
        raise ValueError('一致性校准至少需要5组不同参数')
    subset = select_split(events, 'valid')
    spec = config()['splits']['valid']
    calendar = [d for d in manifest['calendar'] if spec['start'] <= d <= spec['end']]
    rows = []
    for params in params_list:
        fast, minute = evaluate(subset, params, calendar), evaluate_minute(subset, params, manifest, 'valid')
        if ledger is not None:
            for stage, run in [('calibration-A', fast), ('calibration-B', minute)]:
                ledger.record(params, 'valid', stage, manifest['data_version'], digest(config()), run)
        annual_a, annual_b = fast['metrics']['annual_return'], minute['metrics']['annual_return']
        count_a, count_b = fast['metrics']['trade_count'], minute['metrics']['trade_count']
        annual_error = abs(annual_a - annual_b) / max(abs(annual_b), 1e-9) if annual_a is not None and annual_b is not None else None
        count_error = abs(count_a - count_b) / max(count_b, 1)
        rows.append({'params': params, 'annual_relative_error': annual_error, 'trade_count_relative_error': count_error, 'passed': count_b > 0 and annual_error is not None and annual_error < .15 and count_error < .10})
    return {'passed': all(r['passed'] for r in rows), 'data_version': manifest['data_version'], 'config_version': digest(config()), 'code_version': code_version(), 'rows': rows}


def sensitivity(base_params, evaluator, steps):
    base = evaluator(base_params)
    base_sharpe = float(base['metrics']['sharpe'])
    reports = {}
    for key, step in steps.items():
        grid = []
        for delta in [-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2]:
            candidate = {**base_params, key: base_params[key] + delta * step}
            if key in ['max_positions', 'hold_days']:
                candidate[key] = int(round(candidate[key]))
            if key in ['max_positions', 'hold_days', 'stop_atr_k', 'partial_atr_k'] and candidate[key] <= 0:
                grid.append({'delta': delta, 'score': None, 'error': '邻域超出定义域'})
                continue
            value = float(evaluator(candidate)['metrics']['sharpe'])
            grid.append({'delta': delta, 'score': value})
        scores = [v['score'] for v in grid if v['score'] is not None]
        passed = len(scores) == 9 and base_sharpe > 0 and np.median(scores) >= .6 * base_sharpe and min(scores) >= .3 * base_sharpe and all(v['score'] is not None and v['score'] > 0 for v in grid if abs(v['delta']) <= 1)
        reports[key] = {'points': grid, 'passed': bool(passed)}
    return reports


def validate_paper(evidence, params, in_sample_sharpe):
    from quant_platform.metrics import calculate_metrics
    from research.ledger import canonical_params
    if not evidence:
        return {'passed': False, 'execution_passed': False, 'reasons': ['缺少冻结参数后真正前推的paper账本']}
    reasons = []
    if evidence.get('kind') != 'paper_forward' or canonical_params(evidence.get('params', {})) != canonical_params(params):
        reasons.append('前推账本类型或冻结参数不匹配')
    frozen = pd.Timestamp(evidence.get('frozen_at')) if evidence.get('frozen_at') else None
    if frozen is None or not evidence.get('trades'):
        reasons.append('缺少冻结时间或真实paper成交记录')
    else:
        frozen = frozen.tz_localize('Asia/Shanghai') if frozen.tzinfo is None else frozen
        for trade in evidence['trades']:
            observed = pd.Timestamp(trade.get('observed_at')) if trade.get('observed_at') else None
            if observed is None:
                reasons.append('成交缺少不可回填的观察时间')
                break
            observed = observed.tz_localize('Asia/Shanghai') if observed.tzinfo is None else observed
            if observed <= frozen:
                reasons.append('前推成交发生于冻结前')
                break
        errors = [abs(float(t['price']) / float(t.get('assumed_price') or 0) - 1) if float(t.get('assumed_price') or 0) > 0 else math.inf for t in evidence['trades']]
        if max(errors, default=math.inf) >= .005:
            reasons.append('实际与假设成交价偏差未小于0.5%')
    metrics = calculate_metrics(evidence.get('equity_curve', []), evidence.get('trades', [])) if not reasons else {}
    if metrics.get('trade_count', 0) < 20:
        reasons.append('前推完整持仓不足20笔')
    execution_passed = not reasons
    if (metrics.get('annual_return') or 0) <= 0 or metrics.get('sharpe', 0) < .5 * in_sample_sharpe:
        reasons.append('前推收益/夏普未达标或时间不足以年化')
    return {'passed': not reasons, 'execution_passed': execution_passed, 'reasons': reasons, 'metrics': metrics}


def screening_evidence(ledger, data_version):
    current = [row for row in ledger.rows('dev', 'A') if row['data_version'] == data_version and row['config_version'] == digest(config()) and row['code_version'] == code_version() and row['behavior_hash']]
    unique = {row['behavior_hash']: row for row in current}
    sharpes, curves, missing = [], [], []
    import json
    for row in unique.values():
        metrics = json.loads(row['metrics'])
        value = metrics.get('sharpe')
        if value is not None and math.isfinite(float(value)):
            sharpes.append(float(value))
        if not row['artifact'] or not Path(row['artifact']).exists():
            missing.append(row['trial_id'])
            continue
        try:
            artifact = read_json(row['artifact'])
            curve = pd.DataFrame(artifact.get('equity_curve', []))
        except (OSError, ValueError, TypeError):
            missing.append(row['trial_id'])
            continue
        if curve.empty or not {'trade_date', 'daily_return'}.issubset(curve) or curve['trade_date'].duplicated().any():
            missing.append(row['trial_id'])
            continue
        curves.append(curve.set_index('trade_date')['daily_return'].rename(str(row['trial_id'])))
    pbo_result = None
    if not missing and len(curves) == len(unique) and len(curves) >= 2 and all(curve.index.equals(curves[0].index) for curve in curves[1:]):
        matrix = pd.concat(curves, axis=1, join='inner')
        pbo_result = pbo(matrix.to_numpy())
    return {'n': len(unique), 'sharpes': sharpes, 'pbo': pbo_result, 'missing_artifacts': missing,
            'reason': 'Stage A 曲线缺失、日期不一致或样本不足，无法计算 PBO' if pbo_result is None else ''}


def gate_outcomes(checks, capacity_passed, forward):
    g3_checks = {key: value for key, value in checks.items() if key != 'prospective_oos'}
    g3 = bool(g3_checks) and all(g3_checks.values())
    return g3, bool(g3 and capacity_passed and forward.get('passed', False))


def conservative_capacity_passed(capacity, settings=None):
    settings = settings or config()
    conservative = max(settings['capacity']['impact_scenarios'])
    multiple = settings['capacity']['required_multiple']
    return any(c['multiple'] == multiple and c['impact_coefficient'] == conservative and (c['metrics'].get('annual_return') or 0) > 0 for c in capacity)


def validate_candidate(result, trials, ledger, events, manifest, params, steps, paper=None, screening=None, random_trials=200, run_minute_random=True):
    settings = config()
    subset = select_split(events, 'valid')
    returns = [r['daily_return'] for r in result['equity_curve']]
    samples = settings['bootstrap']
    lower = float(np.quantile(block_bootstrap_sharpe(returns, samples['samples'], samples['block'], settings['seed']), .05))
    costs = {}
    for multiplier in [1.5, 2, 3, 5]:
        scenario_cost = {key: value * multiplier for key, value in settings['cost'].items()}
        run = evaluate_minute(subset, params, manifest, 'valid', scenario_cost)
        costs[str(multiplier)] = run['metrics']
        ledger.record(params, 'valid', 'C-cost', manifest['data_version'], digest(settings), run, diagnostics={'multiplier': multiplier})
    unique = {row['behavior_hash']: row for row in trials if row['behavior_hash']}
    trial_sharpes = [read_json(row['artifact'])['metrics']['sharpe'] for row in unique.values() if row['artifact'] and Path(row['artifact']).exists()]
    n = len(unique)
    probability = dsr(returns, trial_sharpes, n) if len(trial_sharpes) == n else None
    screening = screening if screening is not None else screening_evidence(ledger, manifest['data_version'])
    screening_n = screening['n']
    unconditional = dsr(returns, screening['sharpes'], screening_n) if len(screening['sharpes']) == screening_n else None
    pbo_result = screening['pbo']
    def evaluator(candidate):
        run = evaluate_minute(subset, candidate, manifest, 'valid')
        ledger.record(candidate, 'valid', 'C-sensitivity', manifest['data_version'], digest(settings), run)
        return run
    neighbor = sensitivity(params, evaluator, steps)
    # Random-entry baseline uses all strict eligible events under the same proxy holding/stop rules.
    baseline_params = {**params, 'amount_pct60_min': 0, 'day2_min_pct_chg': -100, 'day2_max_pct_chg': 100, 'day2_min_close_vs_day1_close': 0}
    baseline_params.pop('factor_bounds', None)
    population = event_outcomes(subset, baseline_params)
    observed = event_outcomes(subset, params)
    random_p = None
    if len(population) >= len(observed) >= 1:
        rng = np.random.default_rng(settings['seed'])
        means = [rng.choice(population['net_return'], len(observed), replace=False).mean() for _ in range(1000)]
        random_p = float((1 + np.sum(np.asarray(means) >= observed['net_return'].mean())) / 1001)
    minute_random_p = None
    random_diagnostics = []
    draw_count = sum(t['side'] == 'buy' for t in result['trades'])
    if run_minute_random and len(population) >= draw_count > 0:
        rng = np.random.default_rng(settings['seed'])
        for trial in range(random_trials):
            chosen = population.iloc[rng.choice(len(population), draw_count, replace=False)]
            run = evaluate_minute(subset, params, manifest, 'valid', candidate_override=chosen)
            random_diagnostics.append({'complete_trades': run['metrics']['trade_count'], 'avg_return': run['metrics']['avg_trade_return']})
            ledger.record(params, 'valid', 'C-random', manifest['data_version'], digest(settings), run, diagnostics={'random_trial': trial, 'sampled_events': draw_count})
        if all(r['complete_trades'] > 0 for r in random_diagnostics):
            minute_random_p = float((1 + sum(r['avg_return'] >= result['metrics']['avg_trade_return'] for r in random_diagnostics)) / (random_trials + 1))
    # A contaminated 2024-25 regression is explicitly not an out-of-sample pass.
    forward = validate_paper(paper, params, result['metrics']['sharpe'])
    import json
    represented = {json.loads(row['diagnostics']).get('stage_a_behavior_hash') for row in trials}
    represented.discard(None)
    coverage = len(represented) / screening_n if screening_n else None
    checks = {'bootstrap': lower > 0, 'sensitivity': bool(neighbor) and all(v['passed'] for v in neighbor.values()),
              'dsr': unconditional is not None and unconditional >= .95,
              'pbo': pbo_result is not None and pbo_result['pbo'] <= .30,
              'random_minute_baseline': minute_random_p is not None and minute_random_p < .05,
              'costs': costs['2']['annual_return'] is not None and costs['2']['annual_return'] > 0 and costs['3']['sharpe'] > 0,
              'prospective_oos': forward['passed']}
    g3, _ = gate_outcomes(checks, False, forward)
    return {'checks': checks, 'bootstrap_p05': lower, 'dsr_unconditional': unconditional,
            'dsr_conditional_on_stage_b': probability, 'effective_trial_count': n, 'screening_effective_trials': screening_n,
            'screening_coverage': coverage, 'screening_missing_artifacts': screening['missing_artifacts'],
            'pbo_evidence_reason': screening['reason'], 'pbo': pbo_result, 'sensitivity': neighbor,
            'cost_sensitivity': costs, 'random_entry_p_proxy_only': random_p, 'minute_random_p': minute_random_p,
            'minute_random_trials': random_diagnostics, 'random_scope_note': '日线代理与分钟逐笔口径不同；分钟随机只对最终候选运行',
            'prospective_oos': forward, 'g3_passed': g3, 'g5_passed': False, 'passed': g3}



def main():
    parser = argparse.ArgumentParser(description='五组校准、稳健性检验、台账DSR/PBO与容量门禁')
    parser.add_argument('--events', required=True)
    parser.add_argument('--ledger', default='reports/research/ledger.sqlite')
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--random-trials', type=int, default=200)
    parser.add_argument('--out', default='reports/research/validate')
    parser.add_argument('--calibrate', help='包含至少5组冻结参数的JSON数组')
    parser.add_argument('--steps', help='敏感性参数步长JSON对象')
    parser.add_argument('--paper', help='冻结参数后记录的paper_forward账本，历史回填不能代替')
    args = parser.parse_args()
    if args.random_trials < 1:
        raise ValueError('random-trials 必须为正数')
    events, manifest = read_events(args.events)
    require_gates(args.events, ['G0', 'G0.5', 'G1'], manifest['data_version'])
    if args.calibrate:
        result = calibration(events, manifest, read_json(args.calibrate), Ledger(args.ledger))
        write_json(Path(args.events) / 'calibration.json', result)
        print(result)
        return
    require_gates(args.events, ['G2'], manifest['data_version'])
    ledger = Ledger(args.ledger)
    all_rows = [r for r in ledger.rows('valid', 'B') if r['data_version'] == manifest['data_version'] and r['config_version'] == digest(config()) and r['code_version'] == code_version()]
    rows = [r for r in all_rows if r['passed']]
    rows.sort(key=lambda r: r['score'], reverse=True)
    if not rows:
        raise ValueError('台账中没有通过约束的分钟候选')
    if not args.steps:
        raise ValueError('缺少冻结的逐参数敏感性步长，不能跳过敏感性检验')
    steps = read_json(args.steps)
    reports = []
    import json
    screening = screening_evidence(ledger, manifest['data_version'])
    for candidate_index, row in enumerate(rows[:args.top_k]):
        result, params = read_json(row['artifact']), json.loads(row['params'])
        report = validate_candidate(result, all_rows, ledger, events, manifest, params, steps, read_json(args.paper) if args.paper else None, screening=screening, random_trials=args.random_trials, run_minute_random=candidate_index < 3)
        concentration = []
        if result.get('max_single_name_weight', 0) > .8:
            for count in [2, 3]:
                control_params = {**params, 'max_positions': count}
                run = evaluate_minute(select_split(events, 'valid'), control_params, manifest, 'valid')
                concentration.append({'max_positions': count, 'metrics': run['metrics'], 'max_single_name_weight': run['max_single_name_weight']})
                ledger.record(control_params, 'valid', 'C-concentration', manifest['data_version'], digest(config()), run)
        report['concentration_controls'] = concentration
        capacity = []
        for coefficient in config()['capacity']['impact_scenarios']:
            for multiple in [1, 2, 3, 5, 10]:
                settings_cash = config()['initial_cash'] * multiple
                run = evaluate_minute(select_split(events, 'valid'), params, manifest, 'valid', initial_cash=settings_cash, impact_coefficient=coefficient)
                capacity.append({'capital': settings_cash, 'multiple': multiple, 'impact_coefficient': coefficient, 'metrics': run['metrics']})
                ledger.record(params, 'valid', 'C-capacity', manifest['data_version'], digest(config()), run, diagnostics={'capital': settings_cash, 'impact_coefficient': coefficient})
        capacity_passed = conservative_capacity_passed(capacity)
        g3, g5 = gate_outcomes(report['checks'], capacity_passed, report['prospective_oos'])
        report.update(trial_id=row['trial_id'], capacity=capacity, capacity_passed=capacity_passed, g3_passed=g3, g5_passed=g5)
        reports.append(report)
    write_json(Path(args.out) / 'report.json', {'data_version': manifest['data_version'], 'decisions': config()['decisions'], 'stop_grid_note': '止损下限从0.5 ATR上调为1.0 ATR；交易数绝对下限保持160', 'impact_scenarios': config()['capacity']['impact_scenarios'], 'candidates': reports})
    update_gate(args.events, 'G3', any(r['g3_passed'] for r in reports), ['统计证据不完整或未通过'], {'data_version': manifest['data_version'], 'report': str(Path(args.out) / 'report.json')})
    update_gate(args.events, 'G4', any(r['g3_passed'] and r['capacity_passed'] for r in reports), ['需先通过G3，容量至少目标资金3倍且成本后年化正'], {'data_version': manifest['data_version']})
    update_gate(args.events, 'G5', any(r['g5_passed'] for r in reports), ['需先通过前序门禁；paper完整持仓不少于20，成交偏差小于0.5%'], {'data_version': manifest['data_version']})


if __name__ == '__main__':
    main()
