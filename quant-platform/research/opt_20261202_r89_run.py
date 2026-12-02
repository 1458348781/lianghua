"""R89 frozen annual training, two-axis replay and independent cutoff audit."""

import argparse
import ast
import csv
import inspect
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('NUMBA_CACHE_DIR', str(Path('reports/iter-v2/opt-20261202-r89/cache/numba').absolute()))

import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from research import opt_20261202_r81 as r81
from research import opt_20261202_r89_features as features


CACHE, OUT, CUTOFF = features.CACHE, features.OUT, features.CUTOFF
BASE, FROZEN_BASE, RIDGE = 'BASE', 'R77_A3_full', 'A_RIDGE_ENS'
ARMS = (BASE, 'A_ADD6', 'A_SWAP6', 'A_NEUT_Y', RIDGE)
AXES = ('pure_stock', 'three_asset')
INTERVAL = {'development': '2018-2022', 'continuation': '2023-2025', 'full': '2018-2025'}
METRICS = ('cagr', 'drawdown', 'sharpe', 'total_return')
YEARS = tuple(r81.YEARS)
FEES, PHASES = r81.FEES, tuple(r81.PHASES)
TOL = 1e-12


class Paused(Exception):
    pass


class Budget:
    def __init__(self, deadline):
        self.deadline = deadline
        self.completed = False

    def check(self, reserve=0.):
        if self.completed and time.monotonic() + reserve >= self.deadline:
            raise Paused

    def saved(self):
        self.completed = True


@dataclass
class Inputs:
    dates: np.ndarray
    valid: np.ndarray
    original: np.ndarray
    minute: tuple
    peer: np.ndarray
    residual: np.ndarray
    tail: np.ndarray
    neutral: np.ndarray


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def mmap(path):
    return np.load(path, mmap_mode='r', allow_pickle=False)


def save_npz(path, values):
    features._atomic(path, lambda stream: np.savez(stream, **values))


def save_model(path, model):
    features._atomic(path, lambda stream: joblib.dump(model, stream))


def save_csv(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    features._atomic(path, lambda target: target.write(stream.getvalue().encode('utf-8-sig')))


def load_inputs(dates, residual, tail, neutral, *, prefix=False):
    days = len(dates)
    valid = mmap(features.LINEAR / 'valid.npy')[:days]
    original = mmap(features.LINEAR / 'rank-features.npy')[:days]
    minute_dir = features.PREFIX if prefix else features.R81
    minute = tuple(mmap(minute_dir / f'minute-{i}.npy') for i in range(6))
    shape = (days, 5432)
    if (valid.shape != shape or valid.dtype != np.bool_
            or original.shape != (*shape, 27) or residual.shape != (*shape, 6)
            or any(channel.shape != shape for channel in (*minute, tail, neutral))
            or any(array.dtype != np.float32 for array in (original, residual, *minute, tail, neutral))):
        raise ValueError('R89 feature/target arrays do not match the frozen layout')
    peer = np.empty(shape, dtype=np.float32)
    for month, first, stop in features._month_blocks(dates):
        path = features._peer_path(month, prefix)
        with np.load(path, allow_pickle=False) as saved:
            block = saved['feature']
            if (int(saved['first']) != first or int(saved['stop']) != stop
                    or str(saved['cutoff']) >= dates[first] or block.shape != (stop - first, shape[1])):
                raise ValueError(f'Misaligned or noncausal Peer1: {path}')
            peer[first:stop] = block
    return Inputs(dates, valid, original, minute, peer, residual, tail, neutral)


def full_inputs(dates):
    if len(dates) != 2430 or dates[0] < '2016-01-01' or dates[-1] != '2025-12-31':
        raise ValueError('Unexpected frozen R89 trading calendar')
    with np.load(features.R81 / 'targets.npz', allow_pickle=False) as saved:
        tail = saved['tail']
    return load_inputs(dates, mmap(CACHE / 'resid6.npy'), tail, mmap(CACHE / 'neut_tail.npy'))


def design(inputs, arm, row, ids):
    original = inputs.original[row, ids]
    parts = [original]
    if arm == 'A_SWAP6':
        parts = [inputs.residual[row, ids], original[:, 6:]]
    parts.extend(channel[row, ids, None] for channel in inputs.minute)
    parts.append(inputs.peer[row, ids, None])
    if arm == 'A_ADD6':
        parts.append(inputs.residual[row, ids])
    return np.concatenate(parts, axis=1)


def fold(dates, year):
    first, stop = map(int, dates.searchsorted([f'{year}-01-01', f'{year + 1}-01-01']))
    return first, stop, first - features.HORIZON


def frozen_model(year):
    parent = features.R77 if year <= 2022 else features.R81 / FROZEN_BASE
    return joblib.load(parent / f'model-{year}.joblib')


def standardize(matrix, mean, std):
    matrix -= mean
    np.divide(matrix, std, out=matrix, where=std != 0.)
    matrix[:, std == 0.] = 0.


def fit(inputs, arm, year):
    first, _, train_stop = fold(inputs.dates, year)
    labels = inputs.neutral if arm == 'A_NEUT_Y' else inputs.tail
    target = labels[:train_stop]
    rows, ids = np.nonzero(np.isfinite(target))
    if len(rows) == 0 or rows[-1] + features.HORIZON >= first or not inputs.valid[rows, ids].all():
        raise AssertionError(f'{arm} {year}: invalid or noncausal training rows')
    y = target[rows, ids]
    weights = np.where(np.abs(y) >= .35, 3., 1.)
    day_totals = np.bincount(rows, weights=weights, minlength=train_stop)
    weights /= day_totals[rows]
    weights *= len(weights) / np.count_nonzero(day_totals)
    training = dict(train_stop=train_stop, training_rows=len(rows),
                    last_training_signal=str(inputs.dates[rows[-1]]),
                    last_training_exit=str(inputs.dates[rows[-1] + features.HORIZON]))
    width = 40 if arm == 'A_ADD6' else 34
    x = np.empty((len(rows), width), dtype=np.float64 if arm == RIDGE else np.float32)
    for start in range(0, len(x), 100_000):
        part = slice(start, start + 100_000)
        x[part] = design(inputs, arm, rows[part], ids[part])
    del rows, ids
    if arm == RIDGE:
        mean, std = x.mean(axis=0), x.std(axis=0, ddof=0)
        standardize(x, mean, std)
        model = Ridge(alpha=10000., fit_intercept=True, solver='cholesky', copy_X=False)
        model.fit(x, y, sample_weight=weights)
        return dict(model=model, mean=mean, std=std), training
    model = HistGradientBoostingRegressor(**features.MODEL)
    model.fit(x, y, sample_weight=weights)
    return model, training


def signals(inputs, arm, model, year, hgb=None):
    first, stop, _ = fold(inputs.dates, year)
    ranks = np.full((stop - first, inputs.valid.shape[1]), 32767, dtype=np.int16)
    orders = np.full((stop - first, 120), -1, dtype=np.int16)
    values = dict(ranks=ranks, orders=orders, boundary=first)
    if arm == RIDGE:
        raw_ridge = np.full(ranks.shape, np.nan)
        rho = np.full(len(ranks), np.nan)
        values.update(ridge_pred=raw_ridge, spearman=rho)
    for offset, day in enumerate(range(first, stop)):
        ids = np.flatnonzero(inputs.valid[day])
        if not len(ids):
            continue
        x = design(inputs, arm, day, ids)
        if arm == RIDGE:
            hgb_pred = hgb.predict(x)
            xx = x.astype(np.float64)
            standardize(xx, model['mean'], model['std'])
            ridge_pred = model['model'].predict(xx)
            raw_ridge[offset, ids] = ridge_pred
            hgb_pct = (rankdata(hgb_pred, method='average') - .5) / len(ids)
            ridge_pct = (rankdata(ridge_pred, method='average') - .5) / len(ids)
            if np.ptp(hgb_pct) and np.ptp(ridge_pct):
                rho[offset] = np.corrcoef(hgb_pct, ridge_pct)[0, 1]
            prediction = .5 * hgb_pct + .5 * ridge_pct
        else:
            prediction = model.predict(x)
        ordered = ids[np.argsort(-prediction, kind='stable')]
        ranks[offset, ordered] = np.arange(1, len(ordered) + 1)
        orders[offset, :min(120, len(ordered))] = ordered[:120]
    return values


def fit_year(inputs, arm, year, budget):
    directory = CACHE / arm
    model_path = directory / f'model-{year}.joblib'
    prediction_path = directory / f'prediction-{year}.npz'
    if model_path.is_file() and prediction_path.is_file():
        return
    budget.check(reserve=15. if arm in ('A_ADD6', 'A_SWAP6', 'A_NEUT_Y') else 0.)
    started = time.monotonic()
    if arm == BASE:
        model = frozen_model(year)
        frozen_path = features.R81 / FROZEN_BASE / prediction_path.name
        with np.load(frozen_path, allow_pickle=False) as saved:
            archived = dict(saved)
        predicted = signals(inputs, arm, model, year)
        assert int(archived['boundary']) == predicted['boundary']
        for name in ('ranks', 'orders'):
            np.testing.assert_array_equal(predicted[name], archived[name], err_msg=f'BASE {year} {name}')
        save_model(model_path, model)
        save_npz(prediction_path, archived)
        description = 'frozen model ranks/orders max abs error=0.0'
    else:
        if model_path.is_file():
            model, training = joblib.load(model_path)
        else:
            model, training = fit(inputs, arm, year)
            save_model(model_path, (model, training))
        predicted = signals(inputs, arm, model, year, frozen_model(year) if arm == RIDGE else None)
        save_npz(prediction_path, {**predicted, **training})
        description = f"{training['training_rows']:,} samples; last target exit {training['last_training_exit']}"
    budget.saved()
    print(f'{arm} {year}: {description}; checkpoint saved ({time.monotonic() - started:.2f}s)', flush=True)


def prediction_pool(dates, symbols, arm, *, prefix=False):
    ranks = np.full((len(dates), symbols), 32767, dtype=np.int16)
    orders = np.full((len(dates), 120), -1, dtype=np.int16)
    directory = CACHE / arm / 'prefix' if prefix else CACHE / arm
    for year in range(YEARS[0], int(dates[-1][:4]) + 1):
        first, stop, _ = fold(dates, year)
        with np.load(directory / f'prediction-{year}.npz', allow_pickle=False) as saved:
            assert int(saved['boundary']) == first, (arm, year, 'boundary')
            ranks[first:stop], orders[first:stop] = saved['ranks'], saved['orders']
    return ranks, orders


def stock_execution(start, days):
    prices = tuple(np.ascontiguousarray(mmap(r81.CENSUS / 'cache' / f'{field}.npy')[start:start + days])
                   for field in ('open', 'close'))
    return prices + tuple(mmap(r81.EXECUTION / f'{field}.npy')[:days] for field in r81.EXEC_KEYS)


def stats_rows(returns, dates):
    from research.target_return_research import stats

    edges = dates.searchsorted([f'{year}-01-01' for year in (*YEARS, YEARS[-1] + 1)])
    offset = edges[0]
    return [dict(year=year, **stats(returns[a - offset:b - offset]))
            for year, a, b in zip(YEARS, edges[:-1], edges[1:])]


def replay_arm(arm, universe, execution, ranks, orders, budget):
    from research import opt_20261202_r87_engine as r87
    from research.target_return_research import stats

    dates = universe.dates
    windows = {period: tuple(map(int, dates.searchsorted(bounds)))
               for period, bounds in r81.PERIODS.items()}
    inception, hi = windows['full']
    portfolio = replace(universe, ranks=ranks, orders=orders, _legacy=None)
    rows, annual = [], []
    for axis in AXES:
        path = CACHE / arm / f'replay-{axis}.json'
        saved = read_json(path) if path.exists() else {}
        for fee, phase in product(FEES, PHASES):
            key = f'{fee:g}x-{phase}'
            if key in saved:
                continue
            budget.check()
            identity = dict(axis=axis, arm=arm, cost_mult=fee, phase=phase)
            if axis == 'pure_stock':
                metrics, yearly = [], None
                for period, (first, stop) in windows.items():
                    result = r81.account(execution, ranks, orders, first + phase, stop, fee)
                    returns = np.r_[np.zeros(phase), result[0]]
                    metrics.append({**identity, 'period': period, 'interval': INTERVAL[period],
                                    'first_trade_session': str(dates[first + phase]), **stats(returns),
                                    'mean_exposure': float(np.mean(result[2])),
                                    'annual_turnover': float(np.mean(result[3]) * 252),
                                    'audit_violations': None, 'cash_max_abs_error': None})
                    if period == 'full':
                        yearly = stats_rows(returns, dates)
            else:
                lo = inception + phase
                result = r87.run_r87_arm(portfolio, 'E_EQ3', lo, hi, fee)
                cash_error = r87._audit(portfolio, 'E_EQ3', result, lo, fee)
                returns = np.r_[np.zeros(phase), result.returns]
                metrics = [
                    {**identity, 'period': period, 'interval': INTERVAL[period],
                     'first_trade_session': str(dates[lo]), **stats(returns[first - inception:stop - inception]),
                     'mean_exposure': None, 'annual_turnover': None,
                     'audit_violations': 0, 'cash_max_abs_error': cash_error}
                    for period, (first, stop) in windows.items()
                ]
                yearly = stats_rows(returns, dates)
            saved[key] = dict(rows=metrics, annual=[{**identity, **row} for row in yearly])
            features._write_json(path, saved)
            budget.saved()
        for row in saved.values():
            rows.extend(row['rows'])
            annual.extend(row['annual'])
        print(f'{arm} {axis}: {len(saved)} phase/fee combinations, three intervals each', flush=True)
    return rows, annual


def replay_key(row):
    return (float(row['cost_mult']), int(row['phase']), row['interval'])


def compare_baseline(rows):
    pure = {}
    for period in r81.PERIODS:
        path = features.R81 / FROZEN_BASE / f'replay-{period}.json'
        for row in read_json(path):
            pure[replay_key({**row, 'interval': INTERVAL[period]})] = row
    reference_path = features.ROOT / 'opt-20261202-r88' / 'paired.csv'
    with reference_path.open(encoding='utf-8-sig', newline='') as stream:
        three = {replay_key(row): row for row in csv.DictReader(stream) if row['arm'] == 'E_EQ3'}
    expected = set(product(FEES, PHASES, INTERVAL.values()))
    errors = {}
    for axis, reference in zip(AXES, (pure, three)):
        actual = {replay_key(row): row for row in rows if row['axis'] == axis}
        assert actual.keys() == reference.keys() == expected, (axis, 'baseline row keys')
        fields = (*METRICS, 'mean_exposure', 'annual_turnover') if axis == 'pure_stock' else METRICS
        maxima = dict.fromkeys(fields, 0.)
        for key, row in actual.items():
            prior = reference[key]
            assert row['first_trade_session'] == prior['first_trade_session'], (axis, key, 'inception')
            for field in fields:
                error = abs(row[field] - float(prior[field]))
                assert error < TOL, (axis, key, field, row[field], prior[field], error)
                maxima[field] = max(maxima[field], error)
        errors[axis] = dict(accounts_or_intervals=len(actual), metric_max_abs_errors=maxima,
                            maximum_absolute_error=max(maxima.values()))
        print(f'BASE {axis}: {len(actual)} reference rows, max abs error={max(maxima.values()):.3g}', flush=True)
    return errors


def prefix_inputs(meta, dates, whole_inputs, budget):
    directory = CACHE / 'prefix-inputs'
    residue_path, targets_path = directory / 'resid6.npy', directory / 'targets.npz'
    start, cut = meta['start'], len(dates)
    valid = mmap(features.LINEAR / 'valid.npy')[:cut]
    prices = {name: mmap(features.CENSUS / 'cache' / f'{name}.npy')[:start + cut]
              for name in ('open', 'close', 'vol')}
    if not residue_path.exists():
        budget.check()
        residue, raw = features.compute_resid6(prices['close'], prices['vol'], valid, dates,
                                               features._file_peer_loader(dates, prefix=True), start, cut)
        del raw
        features._max_equal_error(whole_inputs.residual[:cut], residue, 'independent Resid6')
        features._atomic(residue_path, lambda stream: np.save(stream, residue, allow_pickle=False))
        budget.saved()
        print(f'{CUTOFF}: independent Resid6 checkpoint saved', flush=True)
    if not targets_path.exists():
        budget.check()
        liq = mmap(features.CENSUS / 'cache' / 'log_amount_20.npy')[:cut]
        truncated = {'start': start}
        neutral = features.compute_neutralized_tail(truncated, prices, valid, liq, end_len=cut)
        tail = np.full(valid.shape, np.nan, dtype=np.float32)
        for day, ids, values in features._tailvol_daily(truncated, prices, valid):
            tail[day, ids] = features._centered_rank(values)
        save_npz(targets_path, dict(tail=tail, neutral=neutral))
        budget.saved()
        print(f'{CUTOFF}: independent TailVol target checkpoints saved', flush=True)
    with np.load(targets_path, allow_pickle=False) as saved:
        short = load_inputs(dates, mmap(residue_path), saved['tail'], saved['neutral'], prefix=True)
    known = cut - features.HORIZON
    assert np.isnan(short.tail[known:]).all() and np.isnan(short.neutral[known:]).all()
    errors = dict(resid6=features._max_equal_error(whole_inputs.residual[:cut], short.residual, 'prefix Resid6'),
                  tail=features._max_equal_error(whole_inputs.tail[:known], short.tail[:known], 'prefix TailVol'),
                  neutral_tail=features._max_equal_error(whole_inputs.neutral[:known], short.neutral[:known],
                                                         'prefix neutral TailVol'))
    return short, errors


def prefix_signals(inputs, arm, budget):
    directory = CACHE / arm / 'prefix'
    audit_year = int(CUTOFF[:4])
    evidence = {}
    for year in range(YEARS[0], audit_year + 1):
        filename = f'prediction-{year}.npz'
        output = directory / filename
        first, stop, train_stop = fold(inputs.dates, year)
        refit = year == audit_year and arm != BASE
        if not output.exists():
            budget.check(reserve=15. if refit and arm != RIDGE else 0.)
            if arm == BASE:
                model = frozen_model(year)
            elif refit:
                path = directory / f'model-{year}.joblib'
                if path.exists():
                    model, training = joblib.load(path)
                else:
                    model, training = fit(inputs, arm, year)
                    save_model(path, (model, training))
            else:
                model, _ = joblib.load(CACHE / arm / f'model-{year}.joblib')
            predicted = signals(inputs, arm, model, year, frozen_model(year) if arm == RIDGE else None)
            save_npz(output, {name: predicted[name] for name in ('boundary', 'ranks', 'orders')})
            budget.saved()
        with (np.load(output, allow_pickle=False) as short,
              np.load(CACHE / arm / filename, allow_pickle=False) as full):
            assert int(short['boundary']) == int(full['boundary']) == first
            errors = {name: features._max_equal_error(full[name][:stop - first], short[name],
                                                      f'{arm} {year} {name}')
                      for name in ('ranks', 'orders')}
        evidence[str(year)] = dict(independently_refit=refit, train_stop_exclusive=train_stop,
                                   first_prediction=str(inputs.dates[first]),
                                   last_prediction=str(inputs.dates[stop - 1]), days=stop - first,
                                   max_abs_errors=errors)
    print(f'{arm}: cutoff predictions verified bit-for-bit through {CUTOFF}', flush=True)
    return evidence


def stock_order_simulator():
    """Use the frozen simulator with an extra observed order-attempt output for the audit."""
    from numba import njit
    from research.target_return_research import simulate

    # A pure-stock order has day, security, side, slot and filled raw quantity.
    # Log attempts immediately before the engine tests their executable quotes.
    source = inspect.getsource(simulate.py_func)
    insertions = (
        ('    held=np.full', '    trace = np.zeros((2*n*slots, 5))\n    order_count = 0\n    held=np.full'),
        ('            if (desired_sell or trim) and bought[j]<t:\n',
         '            if (desired_sell or trim) and bought[j]<t:\n'
         '                trace[order_count, 0] = t; trace[order_count, 1] = sid; trace[order_count, 2] = -1.; trace[order_count, 3] = j; trace[order_count, 4] = 0.\n'
         '                order_count += 1\n'),
        ('                cash+=value-fee;', '                trace[order_count-1, 4] = qty*price/rp\n'
         '                cash+=value-fee;'),
        ('                price=op[t,sid];rp=rawop[t,sid];pc=pre[t,sid]\n                if entry_execution',
         '                trace[order_count, 0] = t; trace[order_count, 1] = sid; trace[order_count, 2] = 1.; trace[order_count, 3] = empty; trace[order_count, 4] = 0.\n'
         '                order_count += 1\n'
         '                price=op[t,sid];rp=rawop[t,sid];pc=pre[t,sid]\n                if entry_execution'),
        ('                cash-=value+fee;', '                trace[order_count-1, 4] = rawshares\n'
         '                cash-=value+fee;'),
        ('held,units,marks,closed_daily\n', 'held,units,marks,closed_daily,trace[:order_count]\n'),
    )
    for before, after in insertions:
        if source.count(before) != 1:
            raise RuntimeError(f'Frozen pure-stock simulator no longer matches order instrumentation: {before!r}')
        source = source.replace(before, after)
    tree = ast.parse(source)
    tree.body[0].decorator_list.clear()
    compiled = {}
    exec(compile(tree, '<R89 order trace>', 'exec'), simulate.py_func.__globals__.copy(), compiled)
    return njit(compiled['simulate'])


def audit_stock_prefix(trace, full, short, lo, hi, cut, fee):
    def account(args, end, allow_final_open):
        execution, ranks, orders = args
        return trace(*execution[:6], ranks, orders, execution[6], lo, end, cost_mult=fee,
                     record=True, allow_final_open=allow_final_open, **r81.TRADE)

    full_run, short_run = account(full, hi, False), account(short, cut, True)
    execution, ranks, orders = full
    reference = r81.account(execution, ranks, orders, lo, hi, fee, record=True)
    for index, name in ((0, 'returns'), (1, 'nav'), (5, 'ledger')):
        np.testing.assert_array_equal(full_run[index], reference[index], err_msg=f'order tracing: {name}')
    for result in (full_run, short_run):
        fills = result[10][result[10][:, 4] > 0.]
        np.testing.assert_array_equal(fills[:, [0, 1, 2, 4]], result[5][:, :4], err_msg='order fills vs ledger')
    return dict(
        nav=features._max_equal_error(full_run[1][:cut - lo], short_run[1], 'pure-stock NAV'),
        returns=features._max_equal_error(full_run[0][:cut - lo], short_run[0], 'pure-stock returns'),
        ledger=features._max_equal_error(full_run[5][full_run[5][:, 0] < cut], short_run[5], 'pure-stock ledger'),
        orders=features._max_equal_error(full_run[10][full_run[10][:, 0] < cut], short_run[10], 'pure-stock orders'),
    )


def prefix_audit(meta, inputs, universe, execution, audit_spec, budget):
    from research import opt_20261202_r87_engine as r87

    cut = int(inputs.dates.searchsorted(CUTOFF, side='right'))
    if cut != audit_spec['cutoff_idx'] or inputs.dates[cut - 1] != CUTOFF:
        raise ValueError('Frozen cutoff is missing or misaligned')
    short_inputs, feature_errors = prefix_inputs(meta, inputs.dates[:cut], inputs, budget)
    short_universe = r87.load_r87_universe(cutoff=CUTOFF)
    np.testing.assert_array_equal(short_universe.dates, short_inputs.dates)
    short_execution = stock_execution(meta['start'], cut)
    trace = stock_order_simulator()
    evidence = {}
    first = int(inputs.dates.searchsorted(r81.PERIODS['full'][0]))
    hi = len(inputs.dates)
    for arm in ARMS:
        predictions = prefix_signals(short_inputs, arm, budget)
        ranks, orders = prediction_pool(inputs.dates, inputs.valid.shape[1], arm)
        short_ranks, short_orders = prediction_pool(short_inputs.dates, short_inputs.valid.shape[1], arm, prefix=True)
        full_stock = execution, ranks, orders
        short_stock = short_execution, short_ranks, short_orders
        full_portfolio = replace(universe, ranks=ranks, orders=orders, _legacy=None)
        short_portfolio = replace(short_universe, ranks=short_ranks, orders=short_orders, _legacy=None)
        path = CACHE / arm / 'prefix' / 'accounts.json'
        accounts = read_json(path) if path.exists() else {}
        for axis, fee, phase in product(AXES, FEES, PHASES):
            key = f'{axis}-{fee:g}x-{phase}'
            if key in accounts:
                continue
            budget.check()
            lo = first + phase
            if axis == 'pure_stock':
                errors = audit_stock_prefix(trace, full_stock, short_stock, lo, hi, cut, fee)
            else:
                full = r87.run_r87_arm(full_portfolio, 'E_EQ3', lo, hi, fee)
                short = r87.run_r87_arm(short_portfolio, 'E_EQ3', lo, cut, fee)
                r87._test_prefix(full, short, cut, 'E_EQ3')
                errors = dict.fromkeys(('nav', 'returns', 'ledger', 'orders', 'actions', 'other_state'), 0.)
            accounts[key] = dict(axis=axis, cost_mult=fee, phase=phase, days=cut - lo, max_abs_errors=errors)
            features._write_json(path, accounts)
            budget.saved()
        evidence[arm] = dict(predictions=predictions, accounts=list(accounts.values()))
        print(f'{arm}: {len(accounts)} cutoff accounts, NAV, ledger and order log max abs error=0.0', flush=True)
    return dict(status='passed', cutoff=CUTOFF, cutoff_idx=cut, feature_and_target_max_abs_errors=feature_errors,
                accounts=sum(len(arm['accounts']) for arm in evidence.values()), maximum_absolute_error=0.,
                trials=evidence)


def median(values):
    return float(np.median(values))


def summarize_years(annual):
    groups = {}
    for row in annual:
        key = row['axis'], row['arm'], row['cost_mult'], row['year']
        groups.setdefault(key, []).append(row)
    years = []
    for axis, arm, fee, year in product(AXES, ARMS, FEES, YEARS):
        rows = groups[axis, arm, fee, year]
        assert {r['phase'] for r in rows} == set(PHASES) and len(rows) == len(PHASES)
        years.append(dict(axis=axis, arm=arm, cost_mult=fee, year=year, phases=len(rows),
                          median_cagr=median([r['cagr'] for r in rows]),
                          median_annual_return=median([r['total_return'] for r in rows]),
                          median_max_drawdown=median([-r['drawdown'] for r in rows])))
    return years


def spearman_summary():
    def describe(values):
        finite = values[np.isfinite(values)]
        return dict(days=len(finite), mean=float(finite.mean()) if len(finite) else None,
                    median=median(finite) if len(finite) else None)

    correlations = {}
    for year in YEARS:
        with np.load(CACHE / RIDGE / f'prediction-{year}.npz', allow_pickle=False) as saved:
            correlations[str(year)] = saved['spearman']
    return dict(**describe(np.concatenate(list(correlations.values()))),
                by_year={year: describe(values) for year, values in correlations.items()})


def summarize(rows, yearly, gates, baseline, audit):
    index = {}
    for row in rows:
        key = row['axis'], row['arm'], row['period'], row['cost_mult']
        by_phase = index.setdefault(key, {})
        assert row['phase'] not in by_phase, (key, row['phase'], 'duplicate replay')
        by_phase[row['phase']] = row
    aggregates = []
    for axis, arm, period, fee in product(AXES, ARMS, INTERVAL, FEES):
        actual, base = (index[axis, a, period, fee] for a in (arm, BASE))
        assert set(actual) == set(base) == set(PHASES)
        sample = [actual[k] for k in PHASES]
        cagr_gains = [actual[k]['cagr'] - base[k]['cagr'] for k in PHASES]
        sharpe_gains = [actual[k]['sharpe'] - base[k]['sharpe'] for k in PHASES]
        max_mdd = gates['three_asset']['max_drawdown_pct_each_phase'] / 100.
        aggregates.append(dict(axis=axis, arm=arm, period=period, cost_mult=fee, phases=len(sample),
                               median_cagr=median([r['cagr'] for r in sample]),
                               median_sharpe=median([r['sharpe'] for r in sample]),
                               median_drawdown=median([-r['drawdown'] for r in sample]),
                               worst_drawdown=max(-r['drawdown'] for r in sample),
                               median_paired_cagr_gain_pp=100. * median(cagr_gains),
                               winning_phases=sum(gain > 0. for gain in cagr_gains),
                               median_paired_sharpe_gain=median(sharpe_gains),
                               phases_within_three_asset_mdd_limit=sum(-r['drawdown'] <= max_mdd for r in sample)))

    primary = gates['primary_cost']
    config = gates['each_axis']
    assert gates['require_both_axes'] and gates['full_period'] == INTERVAL['full']
    assert gates['pure_stock']['development_period'] == INTERVAL['development']
    reference = gates['pure_stock']['report_2018_reference_cagr_pct']
    decisions = {}
    for arm in ARMS[1:]:
        checks = {}
        for axis in AXES:
            row, = (r for r in aggregates if (r['arm'], r['axis'], r['period'], r['cost_mult']) ==
                    (arm, axis, 'full', primary))
            checks[axis] = dict(
                phase_count=row['phases'] == config['total_phases'],
                median_paired_cagr_gain=row['median_paired_cagr_gain_pp'] >= config['min_paired_median_cagr_gain_pp'],
                winning_phases=row['winning_phases'] >= config['min_winning_phases'],
                median_paired_sharpe_gain=row['median_paired_sharpe_gain'] >= config['min_paired_median_sharpe_gain'],
            )
            if axis == 'three_asset':
                checks[axis]['all_phase_drawdown'] = (row['phases_within_three_asset_mdd_limit'] ==
                                                       gates['three_asset']['required_phases'])
            else:
                dev, = (r for r in aggregates if (r['arm'], r['axis'], r['period'], r['cost_mult']) ==
                        (arm, axis, 'development', primary))
                checks[axis]['development_cagr'] = (100. * dev['median_cagr'] >
                    gates['pure_stock']['development_2x_cagr_pct_strictly_greater_than'])
        promoted = all(passed for axis in checks.values() for passed in axis.values())
        decisions[arm] = dict(decision='promote' if promoted else 'do_not_promote', checks=checks)
    early = [{**r, 'reference_cagr_pct': reference, 'delta_vs_reference_pp': 100. * r['median_cagr'] - reference}
             for r in yearly if r['year'] == 2018 and r['axis'] == 'pure_stock' and r['cost_mult'] == primary]
    return dict(round='R89', status='complete', python=sys.executable,
                accounts=dict(pure_stock=600, three_asset=200, three_asset_interval_rows=600),
                baseline_parity=baseline, three_asset_audit_violations=0,
                three_asset_max_cash_error=max(r['cash_max_abs_error'] for r in rows if r['axis'] == 'three_asset'),
                prefix_audit=dict(cutoff=audit['cutoff'], accounts=audit['accounts'],
                                  max_abs_error=audit['maximum_absolute_error']),
                promotion_gates=gates, promotion=decisions,
                decision='promote' if any(r['decision'] == 'promote' for r in decisions.values()) else 'do_not_promote',
                replay_summary=aggregates, pure_stock_2018_vs_frozen_reference=early,
                ridge_hgb_daily_spearman=spearman_summary())


def report_markdown(summary):
    axes = dict(pure_stock='纯股', three_asset='三资产 E_EQ3')
    periods = dict(development='开发期', continuation='延续期', full='全期')
    lines = [
        '# R89 双轴训练与回放报告', '',
        f"**晋级结论** `{summary['decision']}`", '',
        '纯股各区间独立以 10 万元起步。三资产由 2018 年各起点起步，按全期账户日收益切分三个区间。'
        '逐年数据按全期账户自然年切分，并在每年年初重置回撤峰值。', '',
        '两轴分别核对冻结基线 120 行。', '',
    ]
    for axis, parity in summary['baseline_parity'].items():
        lines.append(f"- {axes[axis]}基线最大绝对误差 {parity['maximum_absolute_error']:.3g}")
    audit = summary['prefix_audit']
    lines.extend([
        f"- 三资产 200 个全期账户违规数为 {summary['three_asset_audit_violations']}。",
        f"- {audit['cutoff']} 独立截断重训 4 个 2021 年模型，预测 ranks、orders 完全相等。"
        f"双轴 {audit['accounts']} 个截断账户的净值、成交台账及订单日志最大绝对误差为 {audit['max_abs_error']:.1f}。",
        '', '## 冻结晋级门槛', '',
        '以 2× 费率为准。两轴全期各需达到配对 CAGR 增益中位数至少 0.5 个百分点、'
        '20 个起点至少 14 胜且配对夏普增益中位数 ≥ 0。三资产各起点最大回撤均须 ≤ 15%，'
        '纯股开发期 CAGR 中位数须严格高于 13.22%。', '',
        '| 试验臂 | 晋级 | 纯股未通过项 | 三资产未通过项 |',
        '| --- | --- | --- | --- |',
    ])
    labels = dict(phase_count='起点数', median_paired_cagr_gain='配对 CAGR 增益', winning_phases='胜出起点数',
                  median_paired_sharpe_gain='配对夏普增益', all_phase_drawdown='各起点最大回撤',
                  development_cagr='开发期 CAGR')
    for arm, value in summary['promotion'].items():
        failures = ['、'.join(labels[k] for k, passed in value['checks'][axis].items() if not passed) or '无'
                    for axis in AXES]
        lines.append(f"| {arm} | `{value['decision']}` | {failures[0]} | {failures[1]} |")
    lines.extend(['', '## 回放统计', '',
                  '| 轴 | 试验臂 | 时期 | 费率 | CAGR 中位数 | 最大回撤最差值 | 夏普中位数 | 配对增益（百分点） | 胜出起点 |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for row in summary['replay_summary']:
        lines.append(f"| {axes[row['axis']]} | {row['arm']} | {periods[row['period']]} | {row['cost_mult']:g}× | "
                     f"{row['median_cagr']:.2%} | {row['worst_drawdown']:.2%} | {row['median_sharpe']:.4f} | "
                     f"{row['median_paired_cagr_gain_pp']:+.2f} | {row['winning_phases']}/20 |")
    lines.extend(['', '## 2018 年纯股 2× 单独对照', '',
                  '冻结参考 CAGR 为 −21.78%。', '',
                  '| 试验臂 | CAGR 中位数 | 年度收益中位数 | 最大回撤中位数 | 较参考 CAGR（百分点） |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for row in summary['pure_stock_2018_vs_frozen_reference']:
        lines.append(f"| {row['arm']} | {row['median_cagr']:.2%} | {row['median_annual_return']:.2%} | "
                     f"{row['median_max_drawdown']:.2%} | {row['delta_vs_reference_pp']:+.2f} |")
    lines.extend(['', '## A_RIDGE_ENS 日截面 Spearman 秩相关', '',
                  '| 年份 | 有效交易日 | 均值 | 中位数 |', '| --- | ---: | ---: | ---: |'])
    corr = summary['ridge_hgb_daily_spearman']
    for year, row in [('全部', corr), *corr['by_year'].items()]:
        mean = f"{row['mean']:.6f}" if row['mean'] is not None else '—'
        middle = f"{row['median']:.6f}" if row['median'] is not None else '—'
        lines.append(f"| {year} | {row['days']} | {mean} | {middle} |")
    lines.extend(['', '各阶段明细见 `paired.csv`、`yearly-performance.csv` 和 `prefix-audit.json`。'])
    return '\n'.join(lines) + '\n'


def run(budget):
    frozen = read_json(OUT / 'frozen.json')
    meta = read_json(features.IDENTITY)
    dates = np.asarray(meta['calendar'][meta['start']:], dtype='U10')
    inputs = full_inputs(dates)
    print(f'R89 inputs loaded: {len(dates)} sessions, {inputs.valid.shape[1]} symbols', flush=True)
    training_queue = [(BASE, YEARS[0]), (RIDGE, YEARS[0])]
    training_queue.extend((BASE, year) for year in YEARS[1:])
    training_queue.extend((arm, year) for year in YEARS for arm in ARMS[1:]
                          if (arm, year) != (RIDGE, YEARS[0]))
    for arm, year in training_queue:
        fit_year(inputs, arm, year, budget)

    budget.check()
    from research import opt_20261202_r87_engine as r87

    universe = r87.load_r87_universe()
    np.testing.assert_array_equal(universe.dates, dates)
    execution = stock_execution(meta['start'], len(dates))
    rows, annual = [], []
    for arm in ARMS:
        ranks, orders = prediction_pool(dates, inputs.valid.shape[1], arm)
        if arm == BASE:
            np.testing.assert_array_equal(ranks, universe.ranks)
            np.testing.assert_array_equal(orders, universe.orders)
        arm_rows, arm_annual = replay_arm(arm, universe, execution, ranks, orders, budget)
        if arm == BASE:
            baseline = compare_baseline(arm_rows)
        rows.extend(arm_rows)
        annual.extend(arm_annual)
    assert len(rows) == 1200
    yearly = summarize_years(annual)
    audit = prefix_audit(meta, inputs, universe, execution, frozen['prefix_audit'], budget)
    assert audit['accounts'] == 400
    summary = summarize(rows, yearly, frozen['promotion'], baseline, audit)
    save_csv(OUT / 'paired.csv', rows)
    save_csv(OUT / 'yearly-performance.csv', yearly)
    features._write_json(OUT / 'prefix-audit.json', audit)
    report = report_markdown(summary).encode('utf-8')
    features._atomic(OUT / 'report.md', lambda stream: stream.write(report))
    features._write_json(OUT / 'summary.json', summary)
    print(f"R89 complete: {summary['decision']}; reports in {OUT}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, help='Time budget in seconds, checked between atomic work units')
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0.):
        parser.error('--seconds must be finite and positive')
    deadline = time.monotonic() + args.seconds if args.seconds is not None else math.inf
    try:
        with threadpool_limits(limits=2):
            run(Budget(deadline))
    except Paused:
        print(f'R89 time budget reached; resume from atomic checkpoints in {CACHE}', flush=True)


if __name__ == '__main__':
    main()
