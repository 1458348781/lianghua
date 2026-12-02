"""R90 frozen training, paired replay and independent 2021-06-30 audit."""

import argparse
import csv
import inspect
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['NUMBA_CACHE_DIR'] = str(Path('reports/iter-v2/opt-20261202-r90/cache/numba').absolute())

import joblib
import numpy as np
from numba import njit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from research import opt_20261202_r87_engine as r87
from research import opt_20261202_r88_engine as r88
from research import opt_20261202_r89_run as r89
from research.opt_20261202_r90_prep import CACHE, CUTOFF, CUTOFF_IDX, OUT, PREFIX_CACHE
from research.target_return_research import simulate, stats


BASE, ADD, TILT = 'BASE', 'A_ADD6', 'TILT_ADD6'
TRIALS = ('MULTIH', 'ADVMIN', 'BAG5', TILT)
ARMS = (BASE, ADD, *TRIALS)
AXES, YEARS, INTERVAL = r89.AXES, r89.YEARS, r89.INTERVAL
SEED_NAMES = tuple(f'seed-{seed}' for seed in range(5))
COMPONENTS = {ADD: ('H20',), 'MULTIH': ('H10', 'H20', 'H40'),
              'ADVMIN': ('H20',), 'BAG5': SEED_NAMES}
PURGE = {'H10': 11, 'H20': 21, 'H40': 41}
SIGNALS = ('ranks', 'orders')
FEATURES, R81 = r89.features, r89.r81
equal = FEATURES._max_equal_error
write_json = FEATURES._write_json


@dataclass
class Inputs:
    common: r89.Inputs
    targets: dict
    advmin: np.ndarray

    @property
    def dates(self):
        return self.common.dates


def load_inputs(dates, *, prefix=False):
    if prefix:
        directory = r89.CACHE / 'prefix-inputs'
        with np.load(directory / 'targets.npz', allow_pickle=False) as archive:
            common = r89.load_inputs(dates, r89.mmap(directory / 'resid6.npy'),
                                     archive['tail'], archive['neutral'], prefix=True)
        path = PREFIX_CACHE / 'targets_h10_h40_prefix.npz'
        advmin_path = PREFIX_CACHE / 'advmin6_prefix_ranked.npy'
    else:
        common = r89.full_inputs(dates)
        path = CACHE / 'targets_h10_h40.npz'
        advmin_path = CACHE / 'advmin6_ranked.npy'
    with np.load(path, allow_pickle=False) as archive:
        targets = {'H10': archive['tail_h10'], 'H20': common.tail, 'H40': archive['tail_h40']}
    advmin = r89.mmap(advmin_path)
    shape = common.valid.shape
    if advmin.shape != (*shape, 6) or advmin.dtype != np.float32:
        raise ValueError(f'Unexpected AdvMin6 shape or dtype in {advmin_path}')
    for name, target in targets.items():
        if target.shape != shape or target.dtype != np.float32 or not np.isnan(target[-PURGE[name]:]).all():
            raise ValueError(f'Unexpected {name} target layout or terminal purge')
    return Inputs(common, targets, advmin)


def design(inputs, arm, rows, ids):
    matrix = r89.design(inputs.common, BASE if arm == BASE else ADD, rows, ids)
    if arm == 'ADVMIN':
        matrix = np.concatenate((matrix, inputs.advmin[rows, ids]), axis=1)
    return matrix


def fit(inputs, arm, component, year, params, seed_max_features):
    horizon = component if arm == 'MULTIH' else 'H20'
    purge = PURGE[horizon]
    first, _, _ = r89.fold(inputs.dates, year)
    train_stop = first - purge
    target = inputs.targets[horizon][:train_stop]
    rows, ids = np.nonzero(np.isfinite(target))
    if not len(rows) or rows[-1] + purge >= first or not inputs.common.valid[rows, ids].all():
        raise AssertionError(f'{arm} {component} {year}: invalid or noncausal training rows')

    y = target[rows, ids]
    weights = np.where(np.abs(y) >= .35, 3., 1.)
    totals = np.bincount(rows, weights=weights, minlength=train_stop)
    weights /= totals[rows]
    weights *= len(weights) / np.count_nonzero(totals)
    training = dict(horizon=horizon, purge_sessions=purge, train_stop=train_stop,
                    training_rows=len(rows), last_training_signal=str(inputs.dates[rows[-1]]),
                    last_training_exit=str(inputs.dates[rows[-1] + purge]))
    x = np.empty((len(rows), 46 if arm == 'ADVMIN' else 40), dtype=np.float32)
    for start in range(0, len(rows), 100_000):
        part = slice(start, start + 100_000)
        x[part] = design(inputs, arm, rows[part], ids[part])
    if arm == 'BAG5':
        params = {**params, 'random_state': SEED_NAMES.index(component), 'max_features': seed_max_features}
    model = HistGradientBoostingRegressor(**params)
    model.fit(x, y, sample_weight=weights)
    return model, training


def reference_model(arm, year):
    if arm == BASE:
        return r89.frozen_model(year)
    model, _training = joblib.load(r89.CACHE / ADD / f'model-{year}.joblib')
    return model


def model_path(arm, component, year, *, prefix=False):
    directory = CACHE / arm / 'prefix' if prefix else CACHE / arm
    suffix = '' if arm in (ADD, 'ADVMIN') else f'-{component}'
    return directory / f'model-{year}{suffix}.joblib'


def prediction_path(arm, year, *, prefix=False):
    if arm == TILT:
        arm = ADD
    root = r89.CACHE if arm in (BASE, ADD) and not prefix else CACHE
    directory = root / arm / 'prefix' if prefix else root / arm
    return directory / f'prediction-{year}.npz'


def model_for(inputs, arm, component, year, frozen, budget, *, prefix=False):
    refit = prefix and year == int(CUTOFF[:4])
    if arm == 'MULTIH' and component == 'H20':
        arm = ADD
    if arm == BASE or (arm == ADD and not refit):
        return reference_model(arm, year), None
    path = model_path(arm, component, year, prefix=refit)
    if not path.is_file():
        budget.check()
        started = time.monotonic()
        params = frozen['models']['HGB'].copy()
        del params['class_name']
        model, training = fit(inputs, arm, component, year, params, frozen['arms']['BAG5']['max_features'])
        r89.save_model(path, (model, training))
        budget.saved()
        print(f'{arm} {year} {component}: {training["training_rows"]:,} samples; '
              f'last exit {training["last_training_exit"]}; saved {path.name} '
              f'({time.monotonic() - started:.2f}s)', flush=True)
        return model, training
    return joblib.load(path)


def day_predictions(inputs, arm, models, year, *, h20_reference=None):
    first, stop, _ = r89.fold(inputs.dates, year)
    shape = (stop - first, inputs.common.valid.shape[1])
    ranks = np.full(shape, 32767, dtype=np.int16)
    orders = np.full((shape[0], 120), -1, dtype=np.int16)
    result = dict(boundary=first, ranks=ranks, orders=orders)
    blend = len(models) > 1
    if blend:
        result['blend_score'] = np.full(shape, np.nan, dtype=np.float64)
    if h20_reference is not None:
        assert len(models) == 3 and int(h20_reference['boundary']) == first
        h20_ranks, h20_orders = np.full_like(ranks, 32767), np.full_like(orders, -1)
    for offset, day in enumerate(range(first, stop)):
        ids = np.flatnonzero(inputs.common.valid[day])
        if not len(ids):
            continue
        x = design(inputs, arm, day, ids)
        raw = [model.predict(x) for model in models]
        if h20_reference is not None:
            rank_day(ids, raw[1], h20_ranks[offset], h20_orders[offset])
        if blend:
            percentiles = [(rankdata(values, method='average') - .5) / len(ids) for values in raw]
            score = sum(percentiles) / len(models)
            result['blend_score'][offset, ids] = score
        else:
            score = raw[0]
        rank_day(ids, score, ranks[offset], orders[offset])
    if h20_reference is not None:
        equal(h20_reference['ranks'][:len(ranks)], h20_ranks, f'MULTIH {year} H20 ranks')
        equal(h20_reference['orders'][:len(orders)], h20_orders, f'MULTIH {year} H20 orders')
    return result


def rank_day(ids, score, ranks, orders):
    ordered = ids[np.argsort(-score, kind='stable')]
    ranks[ordered] = np.arange(1, len(ordered) + 1)
    orders[:min(len(orders), len(ordered))] = ordered[:len(orders)]


def compare_prediction(expected, actual, context, *, days=None):
    assert int(expected['boundary']) == int(actual['boundary']), (context, 'boundary')
    fields = (*SIGNALS, 'blend_score') if 'blend_score' in actual else SIGNALS
    return {name: equal(expected[name][:days], actual[name], f'{context} {name}')
            for name in fields}


def verify_references(inputs):
    """Reproduce every archived annual reference before starting new fits."""
    evidence = {arm: {} for arm in (BASE, ADD)}
    for arm, year in product(evidence, YEARS):
        model = reference_model(arm, year)
        path = prediction_path(arm, year)
        with np.load(path, allow_pickle=False) as expected:
            actual = day_predictions(inputs, arm, (model,), year)
            evidence[arm][str(year)] = compare_prediction(expected, actual, f'{arm} {year}')
        print(f'{arm} {year}: frozen model ranks/orders max abs error=0.0', flush=True)
    write_json(CACHE / 'reference-predictions.json', evidence)
    return evidence


def train_year(inputs, arm, year, frozen, budget, *, prefix=False):
    path = prediction_path(arm, year, prefix=prefix)
    if path.is_file():
        return
    budget.check()
    components = COMPONENTS.get(arm, ('BASE',))
    fitted = [model_for(inputs, arm, name, year, frozen, budget, prefix=prefix) for name in components]
    models = [model for model, _ in fitted]
    training = {name: info for name, (_, info) in zip(components, fitted) if info is not None}
    budget.check()
    if arm == 'MULTIH':
        with np.load(prediction_path(ADD, year, prefix=prefix), allow_pickle=False) as reference:
            values = day_predictions(inputs, arm, models, year, h20_reference=reference)
    else:
        values = day_predictions(inputs, arm, models, year)
    for name, info in training.items():
        values.update({f'{name}_{field}': value for field, value in info.items()})
    r89.save_npz(path, values)
    budget.saved()
    print(f'{arm} {year}: {"prefix " if prefix else ""}prediction checkpoint saved', flush=True)


def prediction_pool(inputs, arm, *, prefix=False):
    ranks = np.full(inputs.common.valid.shape, 32767, dtype=np.int16)
    orders = np.full((len(ranks), 120), -1, dtype=np.int16)
    for year in range(YEARS[0], int(inputs.dates[-1][:4]) + 1):
        first, stop, _ = r89.fold(inputs.dates, year)
        with np.load(prediction_path(arm, year, prefix=prefix), allow_pickle=False) as saved:
            assert int(saved['boundary']) == first, (arm, year, 'boundary')
            ranks[first:stop], orders[first:stop] = saved['ranks'], saved['orders']
    return ranks, orders


def three_asset(portfolio, arm, lo, hi, fee, frozen):
    if arm != TILT:
        return r87.run_r87_arm(portfolio, 'E_EQ3', lo, hi, fee)
    weights = frozen['arms'][TILT]['weights']
    assert r87.ETF_CODES == ('518880', '513100', '511010')
    target = np.array([weights['stock'], weights['gold'], weights['nasdaq'], 0.])
    state, ledger, holdings, units, marks, orders, actions, actual, rebalance, _, _ = r88._simulate(
        portfolio.stock, portfolio.etf, portfolio.ranks, portfolio.orders, portfolio.splits,
        portfolio.dividends, portfolio.pay_days, lo, hi, float(fee), target, weights['cash'], False, False)
    returns, nav, cash, receivables = state.T
    return r87.Replay(returns, ledger, holdings, units, marks, cash, nav, receivables, orders,
                      actions, np.tile(target, (hi - lo, 1)), actual, rebalance,
                      r87._diagnostics(orders, lo, cash, nav, receivables))


def replay_arm(arm, universe, execution, signals, add_signals, windows, frozen, budget):
    ranks, orders = signals
    dates = universe.dates
    inception, hi = windows['full']
    portfolio = replace(universe, ranks=ranks, orders=orders, _legacy=None)
    rows, annual = [], []
    evaluation = frozen['evaluation']
    for axis in AXES:
        path = CACHE / arm / f'replay-{axis}.json'
        saved = r89.read_json(path) if path.is_file() else {}
        for fee, phase in product(evaluation['cost_multipliers'], evaluation['phase_offsets']):
            key = f'{fee:g}x-{phase}'
            if key in saved:
                continue
            budget.check()
            identity = dict(axis=axis, arm=arm, cost_mult=fee, phase=phase)
            metrics, tilt_errors = [], {}
            if axis == 'pure_stock':
                for period, (first, stop) in windows.items():
                    lo = first + phase
                    result = R81.account(execution, ranks, orders, lo, stop, fee, record=(arm == TILT))
                    returns = np.r_[np.zeros(phase), result[0]]
                    metrics.append({**identity, 'period': period, 'interval': INTERVAL[period],
                                    'first_trade_session': str(dates[lo]), **stats(returns),
                                    'mean_exposure': float(result[2].mean()),
                                    'annual_turnover': float(result[3].mean() * 252),
                                    'audit_violations': None, 'cash_max_abs_error': None})
                    if period == 'full':
                        yearly = r89.stats_rows(returns, dates)
                    if arm == TILT:
                        reference = R81.account(execution, *add_signals, lo, stop, fee, record=True)
                        for name, expected, actual in zip(
                            ('returns', 'nav', 'exposure', 'turnover', 'metrics', 'ledger',
                             'final_holdings', 'final_units', 'final_marks', 'daily_closures'), reference, result
                        ):
                            np.testing.assert_array_equal(expected, actual, err_msg=f'TILT {period} {name}')
                        tilt_errors[period] = 0.
            else:
                lo = inception + phase
                result = three_asset(portfolio, arm, lo, hi, fee, frozen)
                cash_error = r87._audit(portfolio, 'E_EQ3', result, lo, fee)
                returns = np.r_[np.zeros(phase), result.returns]
                metrics = [{**identity, 'period': period, 'interval': INTERVAL[period],
                            'first_trade_session': str(dates[lo]),
                            **stats(returns[first - inception:stop - inception]),
                            'mean_exposure': None, 'annual_turnover': None, 'audit_violations': 0,
                            'cash_max_abs_error': cash_error}
                           for period, (first, stop) in windows.items()]
                yearly = r89.stats_rows(returns, dates)
            saved[key] = dict(rows=metrics, annual=[{**identity, **row} for row in yearly],
                              tilt_stock_max_abs_errors=tilt_errors)
            write_json(path, saved)
            budget.saved()
        for account in saved.values():
            rows.extend(account['rows'])
            annual.extend(account['annual'])
        print(f'{arm} {axis}: {len(saved)} phase/fee combinations, three intervals each', flush=True)
    return rows, annual


def compare_rows(actual, expected, arm, axes, fees, phases, *, tolerance):
    evidence = {}
    keys = set(product(fees, phases, INTERVAL.values()))
    for axis in axes:
        new = [row for row in actual if row['axis'] == axis and row['arm'] == arm]
        old = [row for row in expected if row['axis'] == axis]
        a, b = ({r89.replay_key(row): row for row in group} for group in (new, old))
        assert a.keys() == b.keys() == keys and len(new) == len(old) == len(keys), (arm, axis)
        fields = (*r89.METRICS, 'mean_exposure', 'annual_turnover') if axis == 'pure_stock' else (
            *r89.METRICS, 'audit_violations', 'cash_max_abs_error')
        maxima = {period: dict.fromkeys(fields, 0.) for period in INTERVAL}
        for key, row in a.items():
            prior = b[key]
            for field in ('period', 'first_trade_session'):
                assert row[field] == prior[field], (arm, axis, key, field)
            for field in fields:
                error = abs(row[field] - float(prior[field]))
                assert (error < tolerance if tolerance else error == 0.), (arm, axis, key, field, error)
                period = row['period']
                maxima[period][field] = max(maxima[period][field], error)
        evidence[axis] = dict(rows=len(a), by_period=maxima,
                              maximum_absolute_error=max(max(row.values()) for row in maxima.values()))
    return evidence


def stock_state_simulator():
    """Observe daily account state at the same close as the R89 order tracer."""
    source = inspect.getsource(simulate.py_func).split('\n', 1)[1]
    insertions = (
        ('    held=np.full', '    held_daily = np.empty((n, slots), dtype=np.int32)\n'
         '    units_daily = np.empty((n, slots))\n    marks_daily = np.empty((n, slots))\n'
         '    cash_daily = np.empty(n)\n    held=np.full'),
        ('        occupied_slot_days+=', '        held_daily[k, :] = held\n'
         '        units_daily[k, :] = units\n        marks_daily[k, :] = marks\n'
         '        cash_daily[k] = cash\n        occupied_slot_days+='),
        ('    return returns,navs,exposure,turns,metrics,trades[:nt],held,units,marks,closed_daily',
         '    return returns, navs, cash_daily, held_daily, units_daily, marks_daily'),
    )
    for old, new in insertions:
        if source.count(old) != 1:
            raise RuntimeError(f'Pure-stock simulator no longer matches state instrumentation: {old!r}')
        source = source.replace(old, new)
    namespace = simulate.py_func.__globals__.copy()
    exec(compile(source, '<R90 daily stock state>', 'exec'), namespace)
    return njit(namespace['simulate'])


def audit_stock_state(trace, full, short, lo, hi, cut, fee):
    def account(args, end, allow_final_open):
        execution, ranks, orders = args
        return trace(*execution[:6], ranks, orders, execution[6], lo, end, cost_mult=fee,
                     allow_final_open=allow_final_open, **R81.TRADE)

    full_state, short_state = account(full, hi, False), account(short, cut, True)
    return {name: equal(a[:cut - lo], b, f'pure-stock daily {name}')
            for name, a, b in zip(('returns', 'nav', 'cash', 'holdings', 'units', 'marks'),
                                  full_state, short_state)}


def prefix_features(inputs, spec):
    adv_path = PREFIX_CACHE / 'advmin6_prefix_ranked.npy'
    audit_path = PREFIX_CACHE / 'advmin6_prefix_audit.json'
    missing = [path.name for path in (adv_path, audit_path) if not path.is_file()]
    if missing:
        return None, dict(status='pending_advmin6', cutoff=CUTOFF, missing=missing)
    audit = r89.read_json(audit_path)
    adv_spec = spec['advmin6']
    cut = int(inputs.dates.searchsorted(CUTOFF, side='right'))
    assert cut == CUTOFF_IDX == spec['cutoff_idx'] and inputs.dates[cut - 1] == spec['date'] == CUTOFF
    assert spec['includes_cutoff_day'] and adv_spec['required'] and adv_spec['independent']
    expected = dict(status='passed', mode='full_prefix', cutoff=CUTOFF, cutoff_idx=cut,
                    first_date=inputs.dates[0], last_date=adv_spec['max_source_date'],
                    shape=[cut, inputs.common.valid.shape[1], 6], dtype='float32',
                    source=adv_spec['source'], verified_parquet_sha256=2 * cut, missing_masks_equal=True,
                    max_abs_errors=dict.fromkeys(adv_spec['stages'], adv_spec['required_max_abs_error']))
    for key, value in expected.items():
        assert audit[key] == value, ('AdvMin6 prefix audit', key, audit[key], value)

    short = load_inputs(inputs.dates[:cut], prefix=True)
    errors = {}
    for name in ('original', 'peer', 'residual', 'valid'):
        a, b = getattr(inputs.common, name)[:cut], getattr(short.common, name)
        if name == 'valid':
            np.testing.assert_array_equal(a, b)
            errors[name] = 0.
        else:
            errors[name] = equal(a, b, f'prefix {name}')
    for index, (a, b) in enumerate(zip(inputs.common.minute, short.common.minute)):
        errors[f'minute-{index}'] = equal(a[:cut], b, f'prefix minute-{index}')
    errors['advmin6'] = equal(inputs.advmin[:cut], short.advmin, 'prefix AdvMin6')
    for name, purge in PURGE.items():
        known = cut - purge
        assert spec['label_training_rows'].get(name, known) == known
        errors[name] = equal(inputs.targets[name][:known], short.targets[name][:known], f'prefix {name}')
    return short, dict(advmin6_source_audit=audit, feature_and_target_max_abs_errors=errors)


def prefix_predictions(inputs, arm, frozen, budget):
    evidence = {}
    for year in range(YEARS[0], int(CUTOFF[:4]) + 1):
        if arm != TILT:
            train_year(inputs, arm, year, frozen, budget, prefix=True)
        first, stop, _ = r89.fold(inputs.dates, year)
        with (np.load(prediction_path(arm, year), allow_pickle=False) as full,
              np.load(prediction_path(arm, year, prefix=True), allow_pickle=False) as short):
            assert int(short['boundary']) == first
            errors = compare_prediction(full, short, f'{arm} {year} prefix', days=stop - first)
            components = COMPONENTS.get(arm, ())
            training = {name: {key[len(name) + 1:]: short[key].item()
                               for key in short.files if key.startswith(f'{name}_')}
                        for name in components}
            if arm == 'MULTIH':
                errors.update(H20_ranks=0., H20_orders=0.)
            refit = year == int(CUTOFF[:4]) and bool(components)
            if refit:
                assert all(training.values()), (arm, year, 'missing independent model evidence')
            evidence[str(year)] = dict(independently_refit=refit, training=training,
                                       first_prediction=str(inputs.dates[first]),
                                       last_prediction=str(inputs.dates[stop - 1]), days=stop - first,
                                       max_abs_errors=errors)
    return evidence


def prefix_audit(meta, inputs, universe, execution, frozen, inception, hi, budget):
    short, input_evidence = prefix_features(inputs, frozen['prefix_audit'])
    if short is None:
        return input_evidence
    cut = len(short.dates)
    short_universe = r87.load_r87_universe(cutoff=CUTOFF)
    np.testing.assert_array_equal(short_universe.dates, short.dates)
    short_execution = r89.stock_execution(meta['start'], cut)
    order_trace, state_trace = r89.stock_order_simulator(), stock_state_simulator()
    evaluation = frozen['evaluation']
    trials = {}
    for arm in ARMS:
        predictions = prefix_predictions(short, arm, frozen, budget)
        ranks, orders = prediction_pool(inputs, arm)
        short_ranks, short_orders = prediction_pool(short, arm, prefix=True)
        full_stock, short_stock = (execution, ranks, orders), (short_execution, short_ranks, short_orders)
        portfolio = replace(universe, ranks=ranks, orders=orders, _legacy=None)
        short_portfolio = replace(short_universe, ranks=short_ranks, orders=short_orders, _legacy=None)
        path = CACHE / arm / 'prefix' / 'accounts.json'
        saved = r89.read_json(path) if path.is_file() else {}
        for axis, fee, phase in product(AXES, evaluation['cost_multipliers'], evaluation['phase_offsets']):
            key = f'{axis}-{fee:g}x-{phase}'
            if key in saved:
                continue
            budget.check()
            lo = inception + phase
            if axis == 'pure_stock':
                errors = r89.audit_stock_prefix(order_trace, full_stock, short_stock, lo, hi, cut, fee)
                errors.update(audit_stock_state(state_trace, full_stock, short_stock, lo, hi, cut, fee))
            else:
                full = three_asset(portfolio, arm, lo, hi, fee, frozen)
                truncated = three_asset(short_portfolio, arm, lo, cut, fee, frozen)
                r87._test_prefix(full, truncated, cut, 'E_EQ3')
                errors = dict.fromkeys((*r88.DAILY_FIELDS, *r88.EVENT_FIELDS, 'diagnostics'), 0.)
            saved[key] = dict(axis=axis, cost_mult=fee, phase=phase, days=cut - lo, max_abs_errors=errors)
            write_json(path, saved)
            budget.saved()
        trials[arm] = dict(predictions=predictions, accounts=list(saved.values()))
        print(f'{arm}: prefix verified through {CUTOFF}, {len(saved)} accounts', flush=True)
    count = sum(len(trial['accounts']) for trial in trials.values())
    assert count == 480
    return dict(status='passed', cutoff=CUTOFF, cutoff_idx=cut, accounts=count,
                maximum_absolute_error=0., trials=trials, **input_evidence)


def yearly_statistics(annual, fees, phases):
    groups = defaultdict(list)
    for row in annual:
        groups[row['axis'], row['arm'], row['cost_mult'], row['year']].append(row)
    result = []
    for axis, arm, fee, year in product(AXES, ARMS, fees, YEARS):
        rows = groups[axis, arm, fee, year]
        assert len(rows) == len(phases) and {r['phase'] for r in rows} == set(phases)
        result.append(dict(axis=axis, arm=arm, cost_mult=fee, year=year, phases=len(rows),
                           median_annual_return=r89.median([r['total_return'] for r in rows]),
                           median_max_drawdown=r89.median([-r['drawdown'] for r in rows]),
                           median_cagr=r89.median([r['cagr'] for r in rows])))
    return result


def phase_statistics(index, fees, phases):
    table, ranges = [], []
    for axis, arm, fee in product(AXES, ARMS, fees):
        rows = index[axis, arm, 'full', fee]
        groups = []
        for remainder in range(5):
            cagr = [rows[phase]['cagr'] for phase in phases if phase % 5 == remainder]
            groups.append(dict(axis=axis, arm=arm, cost_mult=fee, phase_mod5=remainder,
                               phases=len(cagr), mean_cagr=float(np.mean(cagr)),
                               median_cagr=r89.median(cagr), cagr_range=float(np.ptp(cagr))))
        cagr = [rows[phase]['cagr'] for phase in phases]
        spread = dict(group_mean_cagr_range=float(np.ptp([row['mean_cagr'] for row in groups])),
                      group_median_cagr_range=float(np.ptp([row['median_cagr'] for row in groups])),
                      all_phase_cagr_range=float(np.ptp(cagr)), all_phase_cagr_variance=float(np.var(cagr)))
        table.extend({**row, **spread} for row in groups)
        ranges.append(dict(axis=axis, arm=arm, cost_mult=fee, **spread))
    return table, ranges


def paired_gates(rows, reference, phases, gates):
    cagr = [rows[k]['cagr'] - reference[k]['cagr'] for k in phases]
    sharpe = [rows[k]['sharpe'] - reference[k]['sharpe'] for k in phases]
    gain = 100. * r89.median(cagr)
    wins = sum(value > 0. for value in cagr)
    sharpe_gain = r89.median(sharpe)
    checks = dict(median_cagr_gain=gain >= gates['min_paired_median_cagr_gain_pp'],
                  winning_phases=wins >= gates['min_winning_phases'],
                  median_sharpe_gain=sharpe_gain >= gates['min_paired_median_sharpe_gain'])
    return dict(median_cagr_gain_pp=gain, winning_phases=wins, median_sharpe_gain=sharpe_gain,
                checks=checks, passed=all(checks.values()))


def summarize(rows, frozen, fees, phases, tilt_parity):
    index = defaultdict(dict)
    for row in rows:
        group = index[row['axis'], row['arm'], row['period'], row['cost_mult']]
        assert row['phase'] not in group
        group[row['phase']] = row
    gates, target = frozen['promotion'], frozen['attainment']
    assert (gates['require_both_axes'] and gates['require_both_references']
            and gates['require_all_paired_gates_for_each_comparison'])
    assert gates['full_period'] == target['period'] == INTERVAL['full']
    assert gates['pure_stock']['development_period'] == INTERVAL['development']
    assert gates['each_axis']['total_phases'] == target['total_phases'] == len(phases)
    assert target['axis'] == 'three_asset' and target['require_both']
    primary, max_dd = gates['primary_cost'], gates['three_asset']['max_drawdown_pct_each_phase'] / 100.
    aggregates = []
    for axis, arm, period, fee in product(AXES, ARMS, INTERVAL, fees):
        group = index[axis, arm, period, fee]
        assert set(group) == set(phases)
        sample = list(group.values())
        aggregate = dict(axis=axis, arm=arm, period=period, cost_mult=fee, phases=len(sample),
                         median_cagr=r89.median([r['cagr'] for r in sample]),
                         median_sharpe=r89.median([r['sharpe'] for r in sample]),
                         worst_drawdown=max(-r['drawdown'] for r in sample))
        if axis == 'three_asset':
            aggregate['phases_within_drawdown_limit'] = sum(-row['drawdown'] <= max_dd for row in sample)
        aggregates.append(aggregate)
    aggregate_index = {(r['axis'], r['arm'], r['period'], r['cost_mult']): r for r in aggregates}

    decisions, attainment = {}, {}
    for arm in ARMS:
        key = target['axis'], arm, 'full', target['cost_multiplier']
        limit = target['max_drawdown_pct_each_phase'] / 100.
        count = sum(-row['drawdown'] <= limit for row in index[key].values())
        cagr = aggregate_index[key]['median_cagr']
        attainment[arm] = dict(median_cagr=cagr, phases_within_drawdown_limit=count,
                               target_30_15_attained=cagr >= target['min_median_net_cagr_pct'] / 100.
                               and count == target['required_phases'])
    for arm in TRIALS:
        comparisons = {}
        for axis in (('three_asset',) if arm == TILT else AXES):
            current = index[axis, arm, 'full', primary]
            comparisons[axis] = {
                ref: paired_gates(current, index[axis, BASE if ref == 'E_EQ3' else ref,
                                                 'full', primary], phases, gates['each_axis'])
                for ref in gates['comparisons'][axis]
            }
        within_limit = aggregate_index['three_asset', arm, 'full', primary]['phases_within_drawdown_limit']
        checks = dict(three_asset_drawdown=within_limit == gates['three_asset']['required_phases'])
        dev = aggregate_index['pure_stock', arm, 'development', primary]['median_cagr']
        if arm == TILT:
            checks['pure_stock_exact_parity'] = tilt_parity['maximum_absolute_error'] == 0.
        else:
            checks['pure_stock_development_cagr'] = (
                dev > gates['pure_stock']['development_2x_cagr_pct_strictly_greater_than'] / 100.)
        approved = all(checks.values()) and all(item['passed'] for axis in comparisons.values()
                                                for item in axis.values())
        decisions[arm] = dict(promoted=approved, comparisons=comparisons, checks=checks,
                              development_pure_stock_cagr=dev, phases_within_drawdown_limit=within_limit)
    table, ranges = phase_statistics(index, fees, phases)
    phase_index = {(r['axis'], r['arm'], r['cost_mult']): r for r in ranges}
    bag5 = []
    for axis, fee, ref in product(AXES, fees, (BASE, ADD)):
        bag, other = (phase_index[axis, arm, fee] for arm in ('BAG5', ref))
        deltas = {field: bag[field] - other[field] for field in (
            'group_mean_cagr_range', 'group_median_cagr_range', 'all_phase_cagr_range', 'all_phase_cagr_variance')}
        bag5.append(dict(axis=axis, cost_mult=fee, reference=ref, deltas=deltas,
                         variance_reduced=deltas['all_phase_cagr_variance'] < 0.))
    return table, dict(replay_summary=aggregates, promotion=decisions, attainment=attainment,
                       phase_mod5_ranges=ranges, bag5_phase_comparisons=bag5,
                       promotion_thresholds=gates, attainment_thresholds=target)


def report_markdown(summary, yearly, phase):
    axes = dict(pure_stock='纯股', three_asset='三资产')
    lines = ['# R90 双参考双轴报告', '',
             '纯股三区间分别以 10 万元起步。三资产 2018 年建仓后连续运行，按日收益切分区间。'
             '逐年回撤按自然年重新计算峰值。', '', '## 双参考与实施审计', '']
    for arm, evidence in summary['reference_replay_parity'].items():
        for axis, info in evidence.items():
            lines.append(f"- {arm} {axes[axis]}核对 {info['rows']} 行，最大绝对误差 "
                         f"{info['maximum_absolute_error']:.3g}。")
    audit = summary['prefix_audit']
    lines.extend([f"- 三资产全期账户违规数 {summary['three_asset_audit_violations']}。",
                  '- TILT_ADD6 纯股与 A_ADD6 双费率三区间逐点误差为 0.0。'])
    if audit['status'] == 'passed':
        lines.append(f"- {CUTOFF} 的 {audit['accounts']} 个截断账户及年度模型预测最大绝对误差为 0.0。")
    else:
        lines.append(f'- {CUTOFF} 独立前缀审计等待 AdvMin6 截断归档。')
    lines.extend(['', '## 全期 2× 双参考晋级及 30%／15% 达标', '',
                  '| 试验臂 | 轴 | 参考 | CAGR 增益（百分点） | 胜场 | 夏普增益 | 配对通过 |',
                  '| --- | --- | --- | ---: | ---: | ---: | --- |'])
    for arm, decision in summary['promotion'].items():
        for axis, comparisons in decision['comparisons'].items():
            for ref, row in comparisons.items():
                lines.append(f"| {arm} | {axes[axis]} | {ref} | {row['median_cagr_gain_pp']:+.2f} | "
                             f"{row['winning_phases']}/20 | {row['median_sharpe_gain']:+.4f} | "
                             f"{'是' if row['passed'] else '否'} |")
    lines.extend(['', '| 试验臂 | 晋级 | 纯股开发期 CAGR | 三资产回撤达标起点 | 30%／15% 达标 |',
                  '| --- | --- | ---: | ---: | --- |'])
    for arm, target in summary['attainment'].items():
        row = summary['promotion'].get(arm)
        promoted = '—' if row is None else ('是' if row['promoted'] else '否')
        dev = '—' if row is None else f"{row['development_pure_stock_cagr']:.2%}"
        lines.append(f"| {arm} | {promoted} | {dev} | {target['phases_within_drawdown_limit']}/20 | "
                     f"{'是' if target['target_30_15_attained'] else '否'} |")
    lines.extend(['', '## 三区间 1×／2× 回放', '',
                  '| 轴 | 组别 | 时期 | 费率 | CAGR 中位数 | 最差最大回撤 | 夏普中位数 |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: |'])
    for row in summary['replay_summary']:
        lines.append(f"| {axes[row['axis']]} | {row['arm']} | {INTERVAL[row['period']]} | {row['cost_mult']:g}× | "
                     f"{row['median_cagr']:.2%} | {row['worst_drawdown']:.2%} | {row['median_sharpe']:.4f} |")
    for year in (2018, 2020, 2023, 2024, 2025):
        lines.extend(['', f'## {year} 年度 1×／2×', '',
                      '| 轴 | 组别 | 费率 | 年度收益中位数 | 最大回撤中位数 |',
                      '| --- | --- | ---: | ---: | ---: |'])
        for row in yearly:
            if row['year'] == year:
                lines.append(f"| {axes[row['axis']]} | {row['arm']} | {row['cost_mult']:g}× | "
                             f"{row['median_annual_return']:.2%} | {row['median_max_drawdown']:.2%} |")
    lines.extend(['', '## 全期 k mod 5 相位分组', '',
                  '各格依次为净 CAGR 均值／中位数。极差为五组最大值减最小值。', '',
                  '| 轴 | 组别 | 费率 | 0 | 1 | 2 | 3 | 4 | 组均值极差 | 组中位数极差 |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for spread in summary['phase_mod5_ranges']:
        axis, arm, fee = (spread[k] for k in ('axis', 'arm', 'cost_mult'))
        groups = [r for r in phase if (r['axis'], r['arm'], r['cost_mult']) == (axis, arm, fee)]
        cells = ' | '.join(f"{r['mean_cagr']:.2%}／{r['median_cagr']:.2%}" for r in groups)
        lines.append(f"| {axes[axis]} | {arm} | {fee:g}× | {cells} | "
                     f"{spread['group_mean_cagr_range']:.2%} | {spread['group_median_cagr_range']:.2%} |")
    lines.extend(['', '### BAG5 相位方差', '',
                  '| 轴 | 费率 | 参考 | 20 起点 CAGR 方差变化 | 方差下降 |',
                  '| --- | ---: | --- | ---: | --- |'])
    for row in summary['bag5_phase_comparisons']:
        lines.append(f"| {axes[row['axis']]} | {row['cost_mult']:g}× | {row['reference']} | "
                     f"{row['deltas']['all_phase_cagr_variance']:+.6g} | "
                     f"{'是' if row['variance_reduced'] else '否'} |")
    return '\n'.join(lines) + '\n'


def run(budget):
    frozen = r89.read_json(OUT / 'frozen.json')
    meta = r89.read_json(FEATURES.IDENTITY)
    dates = np.asarray(meta['calendar'][meta['start']:], dtype='U10')
    inputs = load_inputs(dates)
    evaluation = frozen['evaluation']
    fees, phases = evaluation['cost_multipliers'], evaluation['phase_offsets']
    assert frozen['round'] == 'R90' and tuple(fees) == r89.FEES and tuple(phases) == r89.PHASES
    assert evaluation['period_end_exclusive'] and int(dates[0][:4]) == evaluation['annual_expanding_train_from']
    assert (frozen['arms']['BAG5']['seeds'] == list(range(len(SEED_NAMES)))
            and {name: config['purge_sessions']
                 for name, config in frozen['arms']['MULTIH']['horizons'].items()} == PURGE)
    print(f'R90 full inputs loaded: {len(dates)} sessions, {inputs.common.valid.shape[1]} symbols; '
          'H10/H20/H40 targets and AdvMin6 ready', flush=True)
    reference_predictions = verify_references(inputs)
    for year, arm in product(YEARS, ('MULTIH', 'ADVMIN', 'BAG5')):
        train_year(inputs, arm, year, frozen, budget)

    budget.check()
    universe = r87.load_r87_universe()
    np.testing.assert_array_equal(universe.dates, dates)
    execution = r89.stock_execution(meta['start'], len(dates))
    bounds = {**R81.PERIODS, **evaluation['periods']}
    windows = {period: tuple(map(int, dates.searchsorted(bounds[period]))) for period in INTERVAL}
    add_signals = prediction_pool(inputs, ADD)
    with Path(frozen['references']['source']).open(encoding='utf-8-sig', newline='') as stream:
        archive = list(csv.DictReader(stream))
    rows, annual, parity = [], [], {}
    for arm in ARMS:
        signals = prediction_pool(inputs, arm)
        if arm == BASE:
            for actual, expected in zip(signals, (universe.ranks, universe.orders)):
                np.testing.assert_array_equal(actual, expected)
        if arm == TILT:
            for actual, expected in zip(signals, add_signals):
                np.testing.assert_array_equal(actual, expected)
        arm_rows, arm_annual = replay_arm(arm, universe, execution, signals, add_signals, windows, frozen, budget)
        rows.extend(arm_rows)
        annual.extend(arm_annual)
        if arm in (BASE, ADD):
            parity[arm] = compare_rows(arm_rows, [row for row in archive if row['arm'] == arm],
                                       arm, AXES, fees, phases, tolerance=r89.TOL)
            for axis, info in parity[arm].items():
                print(f'{arm} {axis}: {info["rows"]} R89 reference rows, '
                      f'max abs error={info["maximum_absolute_error"]:.3g}', flush=True)
    assert len(rows) == 1440
    assert all(row['audit_violations'] == 0 for row in rows if row['axis'] == 'three_asset')
    tilt_parity = compare_rows(rows, [row for row in rows if row['arm'] == ADD], TILT,
                               ('pure_stock',), fees, phases, tolerance=0.)['pure_stock']
    tilt_replays = r89.read_json(CACHE / TILT / 'replay-pure_stock.json')
    assert len(tilt_replays) == len(fees) * len(phases)
    for account in tilt_replays.values():
        assert account['tilt_stock_max_abs_errors'] == dict.fromkeys(INTERVAL, 0.)
    tilt_parity['pointwise_verified_accounts_or_intervals'] = len(tilt_replays) * len(INTERVAL)
    yearly = yearly_statistics(annual, fees, phases)
    phase, summary = summarize(rows, frozen, fees, phases, tilt_parity)
    r89.save_csv(OUT / 'paired.csv', rows)
    r89.save_csv(OUT / 'yearly-performance.csv', yearly)
    r89.save_csv(OUT / 'phase-mod5.csv', phase)

    audit = prefix_audit(meta, inputs, universe, execution, frozen, *windows['full'], budget)
    write_json(OUT / 'prefix-audit.json', audit)
    summary.update(round='R90', reference_prediction_parity=reference_predictions,
                   reference_replay_parity=parity, tilt_pure_stock_parity=tilt_parity,
                   three_asset_audited_accounts=len(ARMS) * len(fees) * len(phases),
                   three_asset_audit_violations=0,
                   prefix_audit={k: v for k, v in audit.items() if k != 'trials'})
    report = report_markdown(summary, yearly, phase).encode('utf-8')
    FEATURES._atomic(OUT / 'report.md', lambda stream: stream.write(report))
    write_json(OUT / 'summary.json', summary)
    print(f'R90 prefix audit {audit["status"]}; reports in {OUT}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, help='Soft time budget checked between atomic work units')
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0.):
        parser.error('--seconds must be finite and positive')
    deadline = time.monotonic() + args.seconds if args.seconds is not None else math.inf
    try:
        with threadpool_limits(limits=2):
            run(r89.Budget(deadline))
    except (r89.Paused, KeyboardInterrupt):
        print(f'R90 paused safely; resume from atomic checkpoints in {CACHE}', flush=True)


if __name__ == '__main__':
    main()
