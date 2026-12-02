"""R91 frozen training, dual-axis replay and 2021-06-30 prefix audit."""

import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NUMBA_CACHE = str(ROOT / 'reports/iter-v2/opt-20261202-r91/cache/numba')
os.environ['NUMBA_CACHE_DIR'] = NUMBA_CACHE

import joblib
import numpy as np
from numba import config
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from research import opt_20261202_r87_engine as r87
from research import opt_20261202_r89_run as r89
from research import opt_20261202_r90_run as r90
from research import opt_20261202_r91_volscale as volscale
from research.opt_20261202_r91_prep import CACHE, CUTOFF, CUTOFF_IDX, OUT, PREFIX_CACHE
from research.target_return_research import stats

os.environ['NUMBA_CACHE_DIR'] = config.CACHE_DIR = NUMBA_CACHE
REFS = ('BASE', 'BAG5', 'ADVMIN')
TRAINED = ('BAG5_ADVMIN', 'BAG5_L1', 'MIN12_BAG5')
BAG, L1, MIN12 = TRAINED
DYNAMIC, DIAG = 'VOLSCALE', 'DIAG_L1_L2_BLEND'
TRIALS = (*TRAINED, DYNAMIC)
FORMAL = (*REFS, *TRIALS)
AXES, YEARS, INTERVAL, SEEDS = r90.AXES, r90.YEARS, r90.INTERVAL, r90.SEED_NAMES
AUDIT_YEAR = int(CUTOFF[:4])
equal, write_json = r90.equal, r90.write_json


def path_for(arm, year, *, prefix=False, seed=None):
    if arm == DYNAMIC:
        arm = BAG
    if arm in REFS and not prefix:
        return r90.prediction_path(arm, year)
    directory = CACHE / arm / 'prefix' if prefix else CACHE / arm
    name = f'prediction-{year}.npz' if seed is None else f'model-{year}-{seed}.joblib'
    return directory / name


def design(inputs, extra, arm, rows, ids):
    values = r90.design(inputs, 'ADVMIN', rows, ids)
    return np.concatenate((values, extra[rows, ids]), axis=1) if arm == MIN12 else values


def fit(inputs, extra, arm, year, frozen, budget, *, prefix):
    paths = [path_for(arm, year, prefix=prefix, seed=seed) for seed in SEEDS]
    if not all(path.is_file() for path in paths):
        budget.check()
        purge = frozen['evaluation']['purge_sessions']
        first, _, _ = r89.fold(inputs.dates, year)
        stop = first - purge
        target = inputs.targets['H20'][:stop]
        rows, ids = np.nonzero(np.isfinite(target))
        assert len(rows) and rows[-1] + purge < first and inputs.common.valid[rows, ids].all()
        labels = target[rows, ids]
        weights = np.where(np.abs(labels) >= .35, 3., 1.)
        totals = np.bincount(rows, weights=weights, minlength=stop)
        weights /= totals[rows]
        weights *= len(weights) / np.count_nonzero(totals)
        spec = frozen['arms'][arm]
        matrix = np.empty((len(rows), spec['dimensions']), dtype=np.float32)
        for start in range(0, len(rows), 100_000):
            part = slice(start, start + 100_000)
            matrix[part] = design(inputs, extra, arm, rows[part], ids[part])
        bagging = frozen['models']['bagging']
        params = dict(frozen['models']['HGB'], loss=spec['loss'], max_features=bagging['max_features'])
        for path, seed in zip(paths, bagging['seeds']):
            if path.is_file():
                continue
            budget.check()
            started = time.monotonic()
            model = HistGradientBoostingRegressor(**dict(params, random_state=seed))
            model.fit(matrix, labels, sample_weight=weights)
            training = dict(seed=seed, horizon='H20', purge_sessions=purge, train_stop=stop,
                            training_rows=len(rows), last_training_signal=str(inputs.dates[rows[-1]]),
                            last_training_exit=str(inputs.dates[rows[-1] + purge]))
            r89.save_model(path, (model, training))
            budget.saved()
            print(f'{arm} {year}: saved {path} ({len(rows):,} rows, {time.monotonic() - started:.2f}s)', flush=True)
    return [joblib.load(path) for path in paths]


def percentiles(scores):
    assert np.isfinite(scores).all()
    return (rankdata(scores, method='average') - .5) / len(scores)


def predict(inputs, extra, arm, year, *, models=(), sources=()):
    first, stop, _ = r89.fold(inputs.dates, year)
    shape = (stop - first, inputs.common.valid.shape[1])
    ranks = np.full(shape, 32767, dtype=np.int16)
    orders = np.full((len(ranks), 120), -1, dtype=np.int16)
    blend = np.full(shape, np.nan)
    for offset, day in enumerate(range(first, stop)):
        ids = np.flatnonzero(inputs.common.valid[day])
        if not len(ids):
            continue
        if sources:
            scores = [percentiles(source[offset, ids]) for source in sources]
        else:
            matrix = design(inputs, extra, arm, day, ids)
            scores = [percentiles(model.predict(matrix)) for model in models]
        blend[offset, ids] = sum(scores) / len(scores)
        r90.rank_day(ids, blend[offset, ids], ranks[offset], orders[offset])
    return dict(boundary=first, ranks=ranks, orders=orders, blend_score=blend)


def train_year(inputs, extra, arm, year, frozen, budget, *, prefix=False):
    path = path_for(arm, year, prefix=prefix)
    if path.is_file():
        return
    budget.check()
    if arm in REFS:
        components = SEEDS if arm == 'BAG5' else ('H20',)
        models = ([r90.reference_model(arm, year)] if arm == 'BASE' else
                  [joblib.load(r90.model_path(arm, seed, year))[0] for seed in components])
        values = r90.day_predictions(inputs, arm, models, year)
    elif arm == DIAG:
        with (np.load(path_for(BAG, year), allow_pickle=False) as left,
              np.load(path_for(L1, year), allow_pickle=False) as right):
            first, _, _ = r89.fold(inputs.dates, year)
            assert int(left['boundary']) == int(right['boundary']) == first
            values = predict(inputs, extra, arm, year, sources=(left['blend_score'], right['blend_score']))
    else:
        fitted = fit(inputs, extra, arm, year, frozen, budget, prefix=prefix and year == AUDIT_YEAR)
        budget.check()
        values = predict(inputs, extra, arm, year, models=[model for model, _ in fitted])
        for seed, (_, training) in zip(SEEDS, fitted):
            values.update({f'{seed}_{key}': value for key, value in training.items()})
    r89.save_npz(path, values)
    budget.saved()
    print(f'{arm} {year}: saved {path}', flush=True)


def prediction_pool(inputs, arm, *, prefix=False):
    ranks = np.full(inputs.common.valid.shape, 32767, dtype=np.int16)
    orders = np.full((len(ranks), 120), -1, dtype=np.int16)
    for year in YEARS:
        first, stop, _ = r89.fold(inputs.dates, year)
        if first < stop:
            with np.load(path_for(arm, year, prefix=prefix), allow_pickle=False) as saved:
                assert int(saved['boundary']) == first, (arm, year)
                ranks[first:stop], orders[first:stop] = saved['ranks'], saved['orders']
    return ranks, orders


def three_asset(portfolio, arm, targets, lo, hi, fee, reserve):
    if arm == DYNAMIC:
        return volscale.run_volscale(portfolio, targets, lo, hi, fee, reserve)
    return r87.run_r87_arm(portfolio, 'E_EQ3', lo, hi, fee)


def checkpoint(path, jobs, calculate, budget):
    saved = r89.read_json(path) if path.is_file() else {}
    for axis, fee, phase in jobs:
        key = f'{axis}-{fee:g}x-{phase}'
        if key not in saved:
            budget.check()
            saved[key] = calculate(axis, fee, phase)
            write_json(path, saved)
            budget.saved()
    return list(saved.values())


def replay_arm(arm, universe, execution, signals, static_signals, windows, targets, rv20, frozen, budget):
    portfolio = replace(universe, ranks=signals[0], orders=signals[1], _legacy=None)
    dates = universe.dates
    first, hi = windows['full']
    reserve = frozen['volscale']['cash']

    def calculate(axis, fee, phase):
        lo = first + phase
        identity = dict(axis=axis, arm=arm, cost_mult=fee, phase=phase)
        rows, parity, diagnostics = [], {}, None
        if axis == 'three_asset':
            result = three_asset(portfolio, arm, targets, lo, hi, fee, reserve)
            cash_error = (volscale.audit_dynamic(portfolio, result, lo, fee, reserve) if arm == DYNAMIC
                          else r87._audit(portfolio, 'E_EQ3', result, lo, fee))
            returns = np.r_[np.zeros(phase), result.returns]
            for period, (start, stop) in windows.items():
                rows.append(dict(**identity, period=period, interval=INTERVAL[period], first_trade_session=str(dates[lo]),
                                 **stats(returns[start - first:stop - first]), mean_exposure=None, annual_turnover=None,
                                 audit_violations=0, cash_max_abs_error=cash_error))
            if arm == DYNAMIC:
                diagnostics = volscale.volscale_diagnostics(result, dates, rv20, lo)
                stress = np.char.startswith(dates[lo:hi], '2024-')
                diagnostics['drawdown_2024'] = -stats(result.returns[stress])['drawdown']
                if (fee, phase) != (2., 0):
                    del diagnostics['daily_2024']
                else:
                    assert len(diagnostics['daily_2024']) == int(stress.sum())
                    diagnostics['daily_2024'] = [[row[0], *(value if np.isfinite(value) else None for value in row[1:])]
                                                 for row in diagnostics['daily_2024']]
            annual = r89.stats_rows(returns, dates)
        else:
            for period, (start, stop) in windows.items():
                lo = start + phase
                result = r90.R81.account(execution, *signals, lo, stop, fee, record=(arm == DYNAMIC))
                returns = np.r_[np.zeros(phase), result[0]]
                rows.append(dict(**identity, period=period, interval=INTERVAL[period], first_trade_session=str(dates[lo]),
                                 **stats(returns), mean_exposure=float(result[2].mean()),
                                 annual_turnover=float(result[3].mean() * 252), audit_violations=None, cash_max_abs_error=None))
                if period == 'full':
                    annual = r89.stats_rows(returns, dates)
                if arm == DYNAMIC:
                    reference = r90.R81.account(execution, *static_signals, lo, stop, fee, record=True)
                    for expected, actual in zip(reference, result):
                        np.testing.assert_array_equal(expected, actual, err_msg=f'VOLSCALE pure stock {fee}x/{phase}/{period}')
                    parity[period] = 0.
        return dict(rows=rows, annual=[{**identity, **row} for row in annual], parity=parity, diagnostics=diagnostics)

    evaluation = frozen['evaluation']
    path = CACHE / arm / 'replay.json'
    return checkpoint(path, product(AXES, evaluation['cost_multipliers'], evaluation['phase_offsets']), calculate, budget)


def prefix_audit(meta, inputs, extra, universe, execution, targets, rv20, windows, frozen, budget):
    budget.check()
    spec = frozen['prefix_audit']
    cut = int(inputs.dates.searchsorted(CUTOFF, side='right'))
    assert cut == CUTOFF_IDX == spec['cutoff_idx'] and spec['date'] == CUTOFF == inputs.dates[cut - 1]
    assert spec['includes_cutoff_day'] and spec['required_max_abs_error'] == 0.
    r90_spec = r89.read_json(r90.OUT / 'frozen.json')['prefix_audit']
    short, evidence = r90.prefix_features(inputs, r90_spec)
    if short is None:
        raise FileNotFoundError(f'AdvMin6 prefix archive incomplete: {evidence["missing"]}')
    short_extra = r89.mmap(PREFIX_CACHE / 'minext6_prefix_ranked.npy')
    audit = r89.read_json(PREFIX_CACHE / 'minext6_prefix_audit.json')
    assert audit['status'] == 'passed' and audit['mode'] == 'full_prefix'
    assert audit['cutoff'] == audit['last_date'] == CUTOFF and audit['cutoff_idx'] == cut
    assert audit['first_date'] == short.dates[0] and audit['shape'] == list(short_extra.shape)
    assert audit['dtype'] == str(short_extra.dtype) == 'float32' and audit['verified_parquet_sha256'] == 2 * cut
    assert audit['missing_masks_equal'] and audit['max_abs_errors'] == dict.fromkeys(('raw', 'smooth', 'rank'), 0.)
    with np.load(PREFIX_CACHE / 'volscale_prefix.npz', allow_pickle=False) as archive:
        assert str(archive['cutoff']) == CUTOFF and int(archive['cutoff_idx']) == cut
        short_targets, short_rv = archive['targets'], archive['rv20']
    known = cut - frozen['evaluation']['purge_sessions']
    assert np.isnan(short.common.neutral[known:]).all()
    errors = evidence['feature_and_target_max_abs_errors']
    errors.update(minext6=equal(extra[:cut], short_extra, 'MinExt6 prefix ranks'),
                  neutral=equal(inputs.common.neutral[:known], short.common.neutral[:known], 'neutral H20 prefix'),
                  targets=equal(targets[:cut], short_targets, 'VOLSCALE prefix targets'),
                  rv20=equal(rv20[:cut], short_rv, 'VOLSCALE prefix rv20'))
    short_universe = r87.load_r87_universe(cutoff=CUTOFF)
    np.testing.assert_array_equal(short_universe.dates, short.dates)
    short_execution = r89.stock_execution(meta['start'], cut)
    trace, state = r89.stock_order_simulator(), r90.stock_state_simulator()
    first, hi = windows['full']
    reserve = frozen['volscale']['cash']
    evaluation = frozen['evaluation']
    trials = {}
    for arm in FORMAL:
        predictions = {}
        for year in range(YEARS[0], AUDIT_YEAR + 1):
            model_arm = BAG if arm == DYNAMIC else arm
            train_year(short, short_extra, model_arm, year, frozen, budget, prefix=True)
            start, stop, _ = r89.fold(short.dates, year)
            with (np.load(path_for(arm, year), allow_pickle=False) as full,
                  np.load(path_for(arm, year, prefix=True), allow_pickle=False) as truncated):
                assert int(truncated['boundary']) == start
                error = r90.compare_prediction(full, truncated, f'{arm} {year} prefix', days=stop - start)
                refit = year == AUDIT_YEAR and model_arm in TRAINED
                seeds = [int(truncated[f'{seed}_seed']) for seed in SEEDS] if refit else []
                assert not refit or seeds == frozen['models']['bagging']['seeds']
                predictions[str(year)] = dict(days=stop - start, independent_seeds=seeds if arm != DYNAMIC else [],
                                              max_abs_errors=error)

        ranks, orders = prediction_pool(inputs, arm)
        short_ranks, short_orders = prediction_pool(short, arm, prefix=True)
        full_stock, short_stock = (execution, ranks, orders), (short_execution, short_ranks, short_orders)
        portfolio = replace(universe, ranks=ranks, orders=orders, _legacy=None)
        short_portfolio = replace(short_universe, ranks=short_ranks, orders=short_orders, _legacy=None)

        def calculate(axis, fee, phase):
            lo = first + phase
            if axis == 'pure_stock':
                error = r89.audit_stock_prefix(trace, full_stock, short_stock, lo, hi, cut, fee)
                error.update(r90.audit_stock_state(state, full_stock, short_stock, lo, hi, cut, fee))
            else:
                full = three_asset(portfolio, arm, targets, lo, hi, fee, reserve)
                truncated = three_asset(short_portfolio, arm, short_targets, lo, cut, fee, reserve)
                r87._test_prefix(full, truncated, cut, arm)
                error = dict.fromkeys((name for name, value in vars(truncated).items() if value is not None), 0.)
            assert all(value == 0. for value in error.values())
            return dict(axis=axis, cost_mult=fee, phase=phase, days=cut - lo, max_abs_errors=error)

        jobs = product(AXES, evaluation['cost_multipliers'], evaluation['phase_offsets'])
        accounts = checkpoint(CACHE / arm / 'prefix/accounts.json', jobs, calculate, budget)
        assert len(accounts) == 80
        trials[arm] = dict(predictions=predictions, accounts=accounts)
        print(f'{arm}: {len(accounts)} prefix accounts matched exactly', flush=True)
    count = sum(len(item['accounts']) for item in trials.values())
    refits = sum(len(row['independent_seeds']) for item in trials.values() for row in item['predictions'].values())
    assert count == 560 and refits == 15
    return dict(status='passed', cutoff=CUTOFF, cutoff_idx=cut, accounts=count, independent_models=refits,
                maximum_absolute_error=0., minext6_source_audit=audit, trials=trials, **evidence)


def summarize(rows, annual, frozen, stock_parity):
    fees, phases = (frozen['evaluation'][name] for name in ('cost_multipliers', 'phase_offsets'))
    gates, target = frozen['promotion'], frozen['attainment']
    primary, auxiliary = gates['primary_cost'], gates['auxiliary_cost']
    assert set(fees) == {primary, auxiliary} and len(phases) == gates['each_axis']['total_phases'] == target['total_phases']
    assert gates['require_both_axes'] and gates['require_both_references'] and gates['require_all_paired_gates_for_each_comparison']
    assert gates['full_period'] == target['period'] == INTERVAL['full'] and target['require_both']
    assert gates['pure_stock']['development_period'] == INTERVAL['development'] and gates['three_asset']['drawdown_is_positive_magnitude']
    median = r89.median
    index, years = defaultdict(dict), defaultdict(dict)
    for source, table, field in ((rows, index, 'period'), (annual, years, 'year')):
        for row in source:
            group = table[row['axis'], row['arm'], row[field], row['cost_mult']]
            assert row['phase'] not in group
            group[row['phase']] = row
        assert all(set(group) == set(phases) for group in table.values())

    def paired(arm, ref, axis, fee):
        reference = {'E_EQ3': 'BASE', 'BAG5_ADVMIN_static_E_EQ3': BAG}.get(ref, ref)
        return r90.paired_gates(index[axis, arm, 'full', fee], index[axis, reference, 'full', fee], phases, gates['each_axis'])

    def drawdowns(arm, fee, limit):
        return sum(-row['drawdown'] <= limit / 100. for row in index['three_asset', arm, 'full', fee].values())

    aggregates, yearly, phase_rows = [], [], []
    for (axis, arm, period, fee), group in index.items():
        sample = list(group.values())
        aggregates.append(dict(axis=axis, arm=arm, period=period, cost_mult=fee, phases=len(sample),
                               median_cagr=median([row['cagr'] for row in sample]),
                               median_sharpe=median([row['sharpe'] for row in sample]),
                               worst_drawdown=max(-row['drawdown'] for row in sample)))
        if period == 'full':
            cagr = [group[phase]['cagr'] for phase in phases]
            blocks = [[cagr[position] for position, phase in enumerate(phases) if phase % 5 == remainder]
                      for remainder in range(5)]
            means, medians = [float(np.mean(block)) for block in blocks], [median(block) for block in blocks]
            phase_rows.extend(dict(axis=axis, arm=arm, cost_mult=fee, phase_mod5=remainder, phases=len(block),
                                   mean_cagr=means[remainder], median_cagr=medians[remainder], cagr_range=float(np.ptp(block)),
                                   group_mean_cagr_range=float(np.ptp(means)), group_median_cagr_range=float(np.ptp(medians)),
                                   all_phase_cagr_range=float(np.ptp(cagr)), all_phase_cagr_variance=float(np.var(cagr)))
                              for remainder, block in enumerate(blocks))
    for (axis, arm, year, fee), group in years.items():
        sample = list(group.values())
        yearly.append(dict(axis=axis, arm=arm, cost_mult=fee, year=year, phases=len(sample),
                           median_annual_return=median([row['total_return'] for row in sample]),
                           median_max_drawdown=median([-row['drawdown'] for row in sample]),
                           median_cagr=median([row['cagr'] for row in sample])))

    promotion, attainment = {}, {}
    assert target['axis'] == 'three_asset' and set(gates['comparisons']) == set(TRIALS)
    for arm in FORMAL:
        fee = target['cost_multiplier']
        cagr = median([row['cagr'] for row in index[target['axis'], arm, 'full', fee].values()])
        count = drawdowns(arm, fee, target['max_drawdown_pct_each_phase'])
        attainment[arm] = dict(median_cagr=cagr, phases_within_drawdown_limit=count, target_30_15_attained=(
            cagr >= target['min_median_net_cagr_pct'] / 100. and count == target['required_phases']))
        if arm not in TRIALS:
            continue
        comparisons = {axis: {ref: paired(arm, ref, axis, primary) for ref in gates['comparisons'][arm][axis]} for axis in AXES}
        auxiliary_comparisons = {axis: {ref: paired(arm, ref, axis, auxiliary) for ref in comparisons[axis]} for axis in AXES}
        dev = median([row['cagr'] for row in index['pure_stock', arm, 'development', primary].values()])
        count = drawdowns(arm, primary, gates['three_asset']['max_drawdown_pct_each_phase'])
        checks = dict(three_asset_drawdown=count == gates['three_asset']['required_phases'])
        required_axes = ('three_asset',) if arm == DYNAMIC else AXES
        if arm == DYNAMIC:
            checks['pure_stock_exact_parity'] = stock_parity['maximum_absolute_error'] == 0.
        else:
            checks['development_cagr'] = dev > gates['pure_stock']['development_2x_cagr_pct_strictly_greater_than'] / 100.
        approved = all(checks.values()) and all(row['passed'] for axis in required_axes for row in comparisons[axis].values())
        promotion[arm] = dict(promoted=approved, gate_axes=required_axes,
                              comparisons=comparisons, auxiliary_comparisons=auxiliary_comparisons, checks=checks,
                              development_pure_stock_cagr=dev, phases_within_drawdown_limit=count,
                              pure_stock_2018_cagr=median([row['cagr'] for row in years['pure_stock', arm, 2018, primary].values()]))
    bagging = [dict(axis=axis, cost_mult=fee, reference='ADVMIN', **paired(BAG, 'ADVMIN', axis, fee))
               for axis, fee in product(AXES, fees)]
    return yearly, phase_rows, dict(promotion=promotion, attainment=attainment, bagging_increment=bagging,
                                   promotion_thresholds=gates, attainment_thresholds=target,
                                   replay_summary=[row for row in aggregates if row['arm'] != DIAG],
                                   diagnostics={DIAG: [row for row in aggregates if row['arm'] == DIAG]})


def report(summary):
    lines = ['# R91 双轴配对回放', '', '2024 年波动参与了 VOLSCALE 设计，仅为已知压力检验，不是未见样本。',
             '20 个交错起点共享同一历史，按起点配对，不视作独立样本。', '', '## 归档与前缀核验']
    for arm, axes in summary['reference_replay_parity'].items():
        for axis, metrics in axes.items():
            lines.append(f'- {arm} / {axis}：{metrics["rows"]} 行，最大误差 {metrics["maximum_absolute_error"]:.3g}。')
    audit = summary['prefix_audit']
    lines += [f'- {CUTOFF}：{audit["independent_models"]} 个独立重训模型、{audit["accounts"]} 个截断账户通过，误差 0.0。',
              '- VOLSCALE 与 BAG5_ADVMIN 纯股逐点误差 0.0；动态三资产账户违规数 0。', '', '## 晋级与收益回撤目标']
    ref = summary['promotion_thresholds']['pure_stock']['report_2018_reference_cagr_pct']
    lines.append(f'- 2018 年纯股报告参考 CAGR：{ref:.2f}%。')
    for arm, row in summary['promotion'].items():
        attained = summary['attainment'][arm]['target_30_15_attained']
        lines.append(f'- **{arm}**：晋级={row["promoted"]}，30%／15%达标={attained}，'
                     f'开发期纯股 CAGR={row["development_pure_stock_cagr"]:.2%}，2018 CAGR={row["pure_stock_2018_cagr"]:.2%}，'
                     f'三资产 2× 回撤达标起点={row["phases_within_drawdown_limit"]}/20。')
        for axis, comparisons in row['comparisons'].items():
            for reference, pair in comparisons.items():
                role = '门槛' if axis in row['gate_axes'] else '仅报告'
                lines.append(f'  - 2× {axis} 对 {reference}（{role}）：CAGR {pair["median_cagr_gain_pp"]:+.2f} pp，'
                             f'胜场 {pair["winning_phases"]}/20，夏普 {pair["median_sharpe_gain"]:+.4f}，通过={pair["passed"]}。')
    lines += ['', '## 装袋配对增量（对单种子 ADVMIN）']
    for row in summary['bagging_increment']:
        lines.append(f'- {row["axis"]} {row["cost_mult"]:g}×：CAGR {row["median_cagr_gain_pp"]:+.2f} pp，'
                     f'胜场 {row["winning_phases"]}/20，夏普 {row["median_sharpe_gain"]:+.4f}。')
    lines += ['', '## VOLSCALE 账户诊断（每费率 20 起点）']
    for row in summary['volscale']:
        lines.append(f'- {row["cost_mult"]:g}×：现金占比中位 {row["median_cash_ratio"]:.2%}，'
                     f'年化换手中位 {row["median_annual_turnover"]:.2%}，累计费用中位 {row["median_total_trade_fees"]:,.2f} 元，'
                     f'2024 最差回撤 {row["worst_drawdown_2024"]:.2%}。')
    lines += ['', '## DIAG_L1_L2_BLEND（仅诊断，不参加晋级）']
    for row in summary['diagnostics'][DIAG]:
        lines.append(f'- {row["axis"]} {INTERVAL[row["period"]]} {row["cost_mult"]:g}×：CAGR 中位 {row["median_cagr"]:.2%}，'
                     f'最差回撤 {row["worst_drawdown"]:.2%}，夏普中位 {row["median_sharpe"]:.4f}。')
    lines += ['', '## MinExt6 相关性摘要']
    for name, block in summary['minext6_correlations'].items():
        lines.append(f'- 对 {name}，最大绝对日均 Spearman：{block["max_abs_mean_spearman"]:.4f} '
                     f'（{block["factor"]} 对 {block["reference_factor"]}，同一对的日中位数 {block["median"]:.4f}）。')
    lines += ['', '完整配对、逐年、起点分组和 2024 逐日数据见同目录 CSV。']
    return '\n'.join(lines) + '\n'


def run(budget):
    frozen = r89.read_json(OUT / 'frozen.json')
    evaluation = frozen['evaluation']
    fees, phases = evaluation['cost_multipliers'], evaluation['phase_offsets']
    assert frozen['round'] == 'R91' and tuple(fees) == r89.FEES and tuple(phases) == r89.PHASES
    assert evaluation['period_end_exclusive'] and evaluation['purge_sessions'] == 21
    bagging = frozen['models']['bagging']
    assert bagging['n_models'] == len(SEEDS) and bagging['seeds'] == list(range(len(SEEDS))) and bagging['max_features'] == .7
    meta = r89.read_json(r90.FEATURES.IDENTITY)
    dates = np.asarray(meta['calendar'][meta['start']:], dtype='U10')
    inputs = r90.load_inputs(dates)
    extra, targets, rv20 = (r89.mmap(CACHE / f'{name}.npy') for name in ('minext6_ranked', 'volscale_targets', 'volscale_rv20'))
    assert extra.shape == (*inputs.common.valid.shape, 6) and extra.dtype == np.float32
    assert targets.shape == (len(dates), 4) and rv20.shape == (len(dates),)
    print(f'R91 inputs ready: {len(dates)} sessions, {inputs.common.valid.shape[1]} symbols; training starts', flush=True)
    for arm, year in product((*TRAINED, DIAG), YEARS):
        train_year(inputs, extra, arm, year, frozen, budget)

    budget.check()
    universe = r87.load_r87_universe()
    np.testing.assert_array_equal(universe.dates, dates)
    execution = r89.stock_execution(meta['start'], len(dates))
    bounds = {**r90.R81.PERIODS, **evaluation['periods']}
    windows = {period: tuple(map(int, dates.searchsorted(bounds[period]))) for period in INTERVAL}
    with (r90.OUT / 'paired.csv').open(encoding='utf-8-sig', newline='') as stream:
        archive = list(csv.DictReader(stream))
    static_signals = prediction_pool(inputs, BAG)
    rows, annual, references = [], [], {}
    for arm in (*FORMAL, DIAG):
        signals = prediction_pool(inputs, arm)
        accounts = replay_arm(arm, universe, execution, signals, static_signals, windows, targets, rv20, frozen, budget)
        current = [row for account in accounts for row in account['rows']]
        assert len(current) == len(AXES) * len(fees) * len(phases) * len(INTERVAL)
        rows.extend(current)
        annual.extend(row for account in accounts for row in account['annual'])
        if arm in REFS:
            references[arm] = r90.compare_rows(current, [row for row in archive if row['arm'] == arm],
                                               arm, AXES, fees, phases, tolerance=r89.TOL)
        if arm == DYNAMIC:
            dynamic = [account for account in accounts if account['diagnostics'] is not None]
            exact = [account['parity'] for account in accounts if account['diagnostics'] is None]
            parity_spec = frozen['arms'][DYNAMIC]['pure_stock_parity']
            assert parity_spec['reference'] == BAG and len(exact) == len(fees) * len(phases)
            assert all(errors == dict.fromkeys(INTERVAL, parity_spec['max_abs_error']) for errors in exact)
            stock_parity = dict(reference=BAG, intervals=len(exact) * len(INTERVAL),
                                maximum_absolute_error=max(max(errors.values()) for errors in exact))
        print(f'{arm}: {len(current)} paired rows complete', flush=True)

    daily, dynamic_summary = [], []
    fields = ('date', 'rv20', 'target_stock', 'target_gold', 'target_nasdaq', 'actual_stock', 'actual_gold',
              'actual_nasdaq', 'cash_ratio', 'nav')
    for fee in fees:
        sample = [account['diagnostics'] for account in dynamic if account['rows'][0]['cost_mult'] == fee]
        assert len(sample) == len(phases)
        dynamic_summary.append(dict(cost_mult=fee, phases=len(sample), audit_violations=0,
                                    median_cash_ratio=r89.median([row['mean_cash_ratio'] for row in sample]),
                                    median_annual_turnover=r89.median([row['annual_turnover'] for row in sample]),
                                    median_total_trade_fees=r89.median([row['total_trade_fees'] for row in sample]),
                                    worst_drawdown_2024=max(row['drawdown_2024'] for row in sample)))
        for item in sample:
            daily.extend(dict(cost_mult=fee, phase=0, **dict(zip(fields, row))) for row in item.get('daily_2024', ()))
    correlations = r89.read_json(CACHE / 'minext6_correlations.json')
    correlation_summary = {}
    for name in ('Min6', 'AdvMin6'):
        entry = correlations[name]
        means = np.asarray(entry['mean'], dtype=float)
        row, column = np.unravel_index(np.nanargmax(np.abs(means)), means.shape)
        correlation_summary[name] = dict(factor=correlations['rows'][row], reference_factor=entry['columns'][column],
                                         max_abs_mean_spearman=float(abs(means[row, column])), median=entry['median'][row][column])
    yearly, phase, summary = summarize(rows, annual, frozen, stock_parity)
    for name, table in (('paired', rows), ('yearly-performance', yearly), ('phase-mod5', phase), ('volscale_2024_daily', daily)):
        r89.save_csv(OUT / f'{name}.csv', table)
    audit = prefix_audit(meta, inputs, extra, universe, execution, targets, rv20, windows, frozen, budget)
    write_json(OUT / 'prefix-audit.json', audit)
    summary.update(round='R91', disclosure=frozen['disclosure'], reference_replay_parity=references,
                   volscale=dynamic_summary, volscale_pure_stock_parity=stock_parity, minext6_correlations=correlation_summary,
                   prefix_audit={key: value for key, value in audit.items() if key != 'trials'})
    r90.FEATURES._atomic(OUT / 'report.md', lambda stream: stream.write(report(summary).encode('utf-8')))
    write_json(OUT / 'summary.json', summary)
    print(f'R91 complete: reports in {OUT}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, help='Soft budget checked between atomic checkpoints')
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0.):
        parser.error('--seconds must be finite and positive')
    deadline = math.inf if args.seconds is None else time.monotonic() + args.seconds
    try:
        with threadpool_limits(limits=2):
            run(r89.Budget(deadline))
    except (r89.Paused, KeyboardInterrupt):
        print(f'R91 paused safely; resume from atomic checkpoints in {CACHE}', flush=True)


if __name__ == '__main__':
    main()
