"""Independent past-only annual validation for completed fixed risk rounds.

Uses their registered candidates and existing annual forecasts; does not fit models,
change thresholds, or choose a candidate after inspecting its test-year return.
"""
from __future__ import annotations
import importlib
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from research.common import read_json, write_json, digest
from research.trial16_risk_review import load_data
from research.target_return_research import stats
from research.stage20_validation import export
from research.staggered_research import aggregate_capacity
from research.p0_constants import DEFECTS

MODULES = ['risk_continuation_20261106', 'shared_rotation_20261106',
           'rank_refill_20261106']


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_from_training(rows, allowed_ids=None):
    """No test-year columns or returns enter this deterministic decision."""
    baseline = next(row for row in rows if row['trial_id'] == 0)
    threshold = .9 * baseline['cagr']
    eligible = []
    for row in rows:
        row['required_cagr'] = threshold
        row['allowed_for_selection'] = allowed_ids is None or row['trial_id'] in allowed_ids
        row['eligible'] = bool(row['allowed_for_selection'] and row['cagr'] >= threshold
                               and row['drawdown'] >= -.2
                               and row['complete_holdings'] >= 120
                               and row['min_year_holdings'] >= 12
                               and row['capacity_excesses'] == 0
                               and not row['bankrupt'])
        if row['eligible']:
            eligible.append(row)
    if not eligible:
        return 0, 'no eligible candidate; registered baseline fallback'
    winner = sorted(eligible, key=lambda x: (-x['drawdown'], -x['cagr'], x['trial_id']))[0]
    return int(winner['trial_id']), 'least training drawdown, then higher CAGR, then smaller trial_id'


def main():
    modules = []
    for name in MODULES:
        path = Path('research') / (name + '.py')
        if not path.exists():
            continue
        mod = importlib.import_module('research.' + name)
        result = mod.OUT / 'result.json'
        if result.exists() and read_json(result).get('complete'):
            modules.append(mod)
    if not modules:
        raise FileNotFoundError('No completed registered risk round is ready for validation')

    meta, a, dates, _ = load_data()
    a['budget'] = {}
    train_start = int(np.searchsorted(dates, '2018-01-01'))
    historical_version = read_json('reports/iter-v2/target-return/frozen.json')['data_version']
    recent_version = read_json('reports/iter-v2/long-horizon-2026-trial16/frozen.json')['source_version_2026']
    validation_source = Path(__file__)
    engine_path = Path('research/target_return_research.py')

    for mod in modules:
        folder = mod.OUT
        spec_path = folder / 'frozen.json'
        spec = read_json(spec_path)
        parameters = mod.configurations()
        allowed_ids = {3, 4} if spec['round'] == 'R50' else None
        calls = {'training_candidate': 0, 'selected_test_base': 0,
                 'selected_test_cost2': 0, 'selected_test_minfee5': 0,
                 'baseline_test_control': 0, 'causal_shadow_budget': 0}

        def ensure_budget(lo):
            if not hasattr(mod, 'ensure_budget'):
                return
            key = (lo, 'vol', .2)
            if key not in a['budget']:
                mod.ensure_budget(a, lo)
                calls['causal_shadow_budget'] += 1

        frozen_fingerprints = {
            'frozen_spec': file_hash(spec_path),
            'research_module': file_hash(mod.__file__),
            'execution_engine': file_hash(engine_path),
            'validation_module': file_hash(validation_source),
        }
        write_json(folder / 'walkforward-protocol.json', {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'round': spec['round'], 'already_registered_rule': spec.get('annual_walk', spec.get('validation')),
            'folds': list(range(2021, 2026)),
            'selection': 'training2018..prior year ONLY; CAGR>=90%baseline, DD<=20%, 120 complete holdings, each training year>=12, aggregate gross share/amount capacity valid; least DD then higher CAGR then smaller ID; otherwise original baseline',
            'allowed_candidate_ids': sorted(allowed_ids) if allowed_ids is not None else [p['trial_id'] for p in parameters],
            'selection_boundary': 'The year selection is written before any strategy test execution for that year; previous folds never alter candidates or thresholds.',
            'prediction_models': 'existing fixed annually purged models; no model refit or factor selection performed by this validation module',
            'cash_restart': 'Each test year starts with100,000 cash, no inherited positions; concatenated percentage returns describe annual capital restarts, not a seamless funded live wallet.',
            'shadow': 'For R48 each fresh test-year start receives its own causal baseline shadow; rolling budgets use only completed prices. Shadow starts are not chosen by future performance.',
            'source_fingerprints_at_validation_start': frozen_fingerprints,
            'data_version_daily_history': historical_version,
            'data_version_2026': recent_version,
            'not_clean_out_of_sample': True, 'parameters_modified': False,
            'no2026_evaluation_or_annualization': True,
            'defects': DEFECTS,
        })

        training_rows, selection_rows, test_rows, return_rows, behavior_rows = [], [], [], [], []
        for year in range(2021, 2026):
            begin = int(np.searchsorted(dates, f'{year}-01-01'))
            end = int(np.searchsorted(dates, f'{year + 1}-01-01'))
            assert dates[begin - 1] < dates[begin]
            ensure_budget(train_start)
            train = []
            for p in parameters:
                z = mod.execute(a, p, train_start, begin, record=True)
                calls['training_candidate'] += 1
                closed_each_year = [int(z[9][np.char.startswith(dates[train_start:begin], str(y))].sum())
                                    for y in range(2018, year)]
                train.append({
                    'test_year': year, 'trial_id': p['trial_id'],
                    'training_start': dates[train_start], 'training_end': dates[begin - 1],
                    **stats(z[0]), 'complete_holdings': int(z[4][0]),
                    'min_year_holdings': min(closed_each_year),
                    'capacity_excesses': aggregate_capacity(z[5], a, train_start, begin),
                    'bankrupt': bool(z[4][7]),
                    'behavior_hash': digest(np.round(z[5][:, :7], 8).tolist()),
                    'parameters': json.dumps(p, ensure_ascii=False, sort_keys=True),
                })
            selected, reason = select_from_training(train, allowed_ids)
            training_rows.extend(train)
            chosen = parameters[selected]
            assert chosen['trial_id'] == selected
            selection_rows.append({
                'test_year': year, 'selected_trial_id': selected, 'reason': reason,
                'training_end': dates[begin - 1], 'first_test_day': dates[begin],
                'selection_locked_at': datetime.now(timezone.utc).isoformat(),
                'test_outcomes_used_in_selection': False,
                'selected_parameters': json.dumps(chosen, ensure_ascii=False, sort_keys=True),
            })
            # Persist the decision before any selected or baseline test-year execution.
            pd.DataFrame(training_rows).to_csv(folder / 'walkforward-training-candidates.csv', index=False, encoding='utf-8-sig')
            pd.DataFrame(selection_rows).to_csv(folder / 'walkforward-selections.csv', index=False, encoding='utf-8-sig')
            ensure_budget(begin)

            runs = {}
            for label, multiple, fee in [('base', 1., 0.), ('cost2', 2., 0.), ('minfee5', 1., 5.)]:
                z, _ = export(f'walkforward-{year}-{label}', chosen, mod.execute,
                              meta, a, begin, end, mult=multiple, minfee=fee, out=folder)
                calls['selected_test_' + label] += 1
                runs[label] = z
                behavior_rows.append({
                    'round': spec['round'], 'scope': 'annual_test', 'test_year': year,
                    'trial_id': selected, 'cost_scenario': label,
                    'parameters': json.dumps(chosen, ensure_ascii=False, sort_keys=True),
                    'behavior_hash': digest(np.round(z[5][:, :7], 8).tolist()),
                    'seed': 20261030, 'data_version_daily_history': json.dumps(historical_version, sort_keys=True),
                    'data_version_2026': recent_version,
                    'code_version_completion': frozen_fingerprints['research_module'],
                    'engine_version_completion': frozen_fingerprints['execution_engine'],
                    'validation_version_completion': frozen_fingerprints['validation_module'],
                    'frozen_spec_fingerprint': frozen_fingerprints['frozen_spec'],
                })
            if selected == 0:
                benchmark = runs['base']
            else:
                benchmark = mod.execute(a, parameters[0], begin, end, record=True)
                calls['baseline_test_control'] += 1
            z = runs['base']
            cap = aggregate_capacity(z[5], a, begin, end)
            test_rows.append({
                'test_year': year, 'selected_trial_id': selected,
                'start': dates[begin], 'end': dates[end - 1], 'days': end - begin,
                **stats(z[0]), 'initial_cash': 100000., 'ending_equity': float(z[1][-1]),
                'complete_holdings': int(z[4][0]), 'capacity_excesses': cap,
                'cost2_return': stats(runs['cost2'][0])['total_return'],
                'minfee5_return': stats(runs['minfee5'][0])['total_return'],
                'same_year_baseline_return': stats(benchmark[0])['total_return'],
                'same_year_baseline_drawdown': stats(benchmark[0])['drawdown'],
                'mean_exposure': float(z[2].mean()),
                'capital_restarts_each_year': True,
            })
            for j, day in enumerate(dates[begin:end]):
                return_rows.append({'date': day, 'test_year': year, 'trial_id': selected,
                                    'return': z[0][j], 'cost2_return': runs['cost2'][0][j],
                                    'minfee5_return': runs['minfee5'][0][j],
                                    'baseline_return': benchmark[0][j],
                                    'year_account_equity': z[1][j]})
            print('annual-validation', spec['round'], year, 'selected', selected,
                  'return', round(test_rows[-1]['total_return'], 4), flush=True)

        test = pd.DataFrame(test_rows)
        returns = pd.DataFrame(return_rows)
        returns['linked_return_index'] = np.cumprod(1 + returns['return'])
        test.to_csv(folder / 'walkforward-years.csv', index=False, encoding='utf-8-sig')
        returns.to_csv(folder / 'walkforward-equity.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(behavior_rows).to_csv(folder / 'walkforward-test-ledger.csv', index=False, encoding='utf-8-sig')
        total_calls = sum(calls.values())
        result = {
            'complete': True, 'round': spec['round'], 'test_range': ['2021-01-01', '2025-12-31'],
            'existing_candidate_count': len(parameters), 'folds': 5,
            'linked_restarted_returns': stats(returns['return']),
            'linked_cost2_restarted_returns': stats(returns['cost2_return']),
            'linked_minfee5_restarted_returns': stats(returns['minfee5_return']),
            'linked_original_baseline_restarted_returns': stats(returns['baseline_return']),
            'positive_test_years': int(test.total_return.gt(0).sum()),
            'capacity_valid_test_years': int(test.capacity_excesses.eq(0).sum()),
            'baseline_selected_years': int(test.selected_trial_id.eq(0).sum()),
            'actual_engine_calls_by_kind': calls, 'actual_engine_calls_total': total_calls,
            'new_independent_hypotheses': 0,
            'source_fingerprints_at_validation_start': frozen_fingerprints,
            'fingerprints_at_completion': {
                'frozen_spec': file_hash(spec_path), 'research_module': file_hash(mod.__file__),
                'execution_engine': file_hash(engine_path), 'validation_module': file_hash(validation_source)},
            'data_version_daily_history': historical_version,
            'not_clean_out_of_sample': True,
            'cash_restart_not_seamless_live_wealth': True,
            'model_pipeline_refitted_per_fold': False,
            'selection_uses_only_earlier_strategy_paths': True,
            '2026_included_or_annualized': False, 'goal_confirmed': False,
            'defects': DEFECTS,
        }
        assert result['source_fingerprints_at_validation_start']['frozen_spec'] == result['fingerprints_at_completion']['frozen_spec']
        write_json(folder / 'walkforward-result.json', result)
        display = test[['test_year', 'selected_trial_id', 'total_return', 'drawdown',
                        'cost2_return', 'minfee5_return', 'same_year_baseline_return', 'complete_holdings']].copy()
        display.iloc[:, 2:7] *= 100
        report = f'''# {spec['round']}：预登记年度选择流程复核

2021—2025每年仅按2018年至前一年已经到期的策略记录选择。训练收益至少为同期原基线的90%，回撤不超过20%，至少120笔完整持仓、每个训练年不少于12笔、汇总日线容量合规；按训练回撤最小、收益较高、ID较小排序。没有合格候选则原基线。每年选定ID先写入walkforward-selections.csv，再计算该年的测试成交，未查看测试收益后改选。

本轮允许参与选择的ID：{sorted(allowed_ids) if allowed_ids is not None else [p['trial_id'] for p in parameters]}。R50的等待补仓重复对照不参与选择，基线只作为无合格候选时的回退。

{display.to_markdown(index=False, floatfmt='.2f')}

收益／回撤列为百分数，complete_holdings为当年完整持仓数。原有年度预测模型和参数都固定，此处重新选择交易规则，未重新拟合模型或发明因子。五年连接收益指数的净复合年化{result['linked_restarted_returns']['cagr']:.2%}、回撤{result['linked_restarted_returns']['drawdown']:.2%}；双倍成本净年化{result['linked_cost2_restarted_returns']['cagr']:.2%}。这组数值不能替代原连续2018账户曲线。

**每个测试年均重新以10万元现金起跑，清空持仓并重置调仓日。** 连接收益率只是年度重启策略的比例收益指数，没有模拟跨年资金与持仓继承，不是可无缝执行的实际财富方案。全部年份已经反复研究，按过去选择不能恢复清洁样本外；不声称25%收益或20%回撤得到保证。2026不包含在此年度统计，未对部分年份外推全年。

本补充验证实际调用引擎{total_calls}次，分类为{json.dumps(calls, ensure_ascii=False)}。候选规则数{len(parameters)}，执行次数不等于独立新alpha数。训练候选、年度锁定、测试逐笔、权益、费用压力、成交行为hash和真实历史数据版本均保留；代码与冻结文件的开始／结束指纹在walkforward-result.json。历史数据版本取原target-return/frozen.json的data_version，没有用日期区间冒充版本。

{DEFECTS}

历史ST未知、退市全集不完整、复权数量近似、开盘竞价排队与实际容量未得到完整证明。本验证沿用固定的保守撮合和成本，没有放宽成交假设。
'''
        (folder / 'walkforward-结论.md').write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
