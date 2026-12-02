"""R89 frozen Resid6 features, liquidity-neutral TailVol, and prefix audit."""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.stats import rankdata


ROOT = Path('reports/iter-v2')
OUT = ROOT / 'opt-20261202-r89'
CACHE = OUT / 'cache'
CENSUS = ROOT / 'factor-census'
IDENTITY = CENSUS / 'input_identity.json'
LINEAR = ROOT / 'regularized-factor/cache'
R77 = ROOT / 'opt-20261202/r77-cache'
R81 = ROOT / 'opt-20261202-r81/cache'
PREFIX = ROOT / 'opt-20261202/prefix-audit-20210630'
CUTOFF = '2021-06-30'
HORIZON = 21
FEATURE_NAMES = ('beta_60', 'ivol_60', 'resid_mom_60', 'resid_mom_120',
                 'resid_rev_20', 'peer_rel_60')
MODEL = dict(max_iter=100, max_leaf_nodes=7, max_depth=3, learning_rate=.05,
             min_samples_leaf=200, l2_regularization=1., max_bins=63,
             early_stopping=False, random_state=20261030)
BASE_FEATURES = ['Orig27', 'Min6', 'Peer1']
TAIL_WEIGHTS = dict(tail_abs_rank_min=.35, tail_weight=3., other_weight=1.,
                    normalize_equal_total_per_day=True, normalize_global_mean=1.)


def _atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + '.',
                            suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('wb') as stream:
            writer(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    _atomic(path, lambda stream: stream.write(payload.encode('utf-8')))


def _month_blocks(dates):
    months = np.asarray(dates, dtype='datetime64[M]')
    if not len(months):
        return []
    breaks = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, len(months)]
    return [(str(months[first]), int(first), int(stop))
            for first, stop in zip(breaks[:-1], breaks[1:])]


def _peer_path(month, prefix=False):
    directory = PREFIX if prefix else R77 if month < '2023-01' else R81
    return directory / f'month-{month}.npz'


def _input_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def write_frozen():
    """Register immutable inputs, formulas, and the subsequent experiment contract."""
    meta = json.loads(IDENTITY.read_text(encoding='utf-8'))
    dates = np.asarray(meta['calendar'][meta['start']:])
    cutoff_idx = int(np.searchsorted(dates, CUTOFF, side='right'))
    files = [IDENTITY, *(CENSUS / 'cache' / f'{key}.npy'
                         for key in ('open', 'close', 'vol', 'log_amount_20')),
             LINEAR / 'rank-features.npy', LINEAR / 'valid.npy', R81 / 'targets.npz',
             *(R81 / f'minute-{index}.npy' for index in range(6)),
             *(_peer_path(month) for month, _, _ in _month_blocks(dates)),
             *(_peer_path(month, prefix=True) for month, _, _ in _month_blocks(dates[:cutoff_idx]))]
    signatures = {path: _input_signature(path) for path in files}
    hashes = {}
    for path in files:
        with path.open('rb') as stream:
            hashes[path.as_posix()] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if any(_input_signature(path) != previous for path, previous in signatures.items()):
        raise RuntimeError('An R89 input changed while computing SHA-256')

    spec = dict(
        round='R89', python=r'D:\anconda3\python.exe', sha256=hashes,
        upstream_data_version=meta['data_version'], upstream_code_version=meta['code_version'],
        features=dict(
            order=list(FEATURE_NAMES), dtype='float32 ranks, float64 arithmetic',
            price='where(close>0 & vol>0, close, NaN)',
            returns='r[k,i]=price[k,i]/price[k-1,i]-1; k>=1',
            market='equal mean of finite r[k] on valid[k-start] if k>=start and that row '
                   'contains any valid names; otherwise equal mean of all finite r[k]',
            peers='P[u,i]=mean of finite r[start+u,j] for the ten frozen month(u) peers; '
                  'all ten IDs must exist and at least five returns must be finite; no 2015 peers',
            beta_60='intercept OLS slope of r on M on inclusive [start+t-59,start+t]; '
                    'at least 40 finite pairs, centered S_MM>1e-18',
            residual='e[s,i]=r_s-(a+b*M_s+c*(P_s-M_s)); current r,M,P finite; fit intercept '
                     'OLS on joint finite rows in [max(0,s-60),s), using each row\'s own month P; '
                     'at least 40 rows; eliminate intercept from 3x3 normal equations and '
                     'Cholesky solve centered 2x2; each pivot > max(1e-18,1e-12*its raw sum of squares)',
            ivol_60='sample std(e), ddof=1, on inclusive [max(0,t-59),t]; >=40 finite, std>1e-12',
            resid_mom_60='sum(e)/std(e) on the ivol_60 window with identical constraints',
            resid_mom_120='sum(e)/sample std(e) on inclusive [max(0,t-119),t]; >=80 finite, std>1e-12',
            resid_rev_20='sum(e) on inclusive [t-19,t]; all 20 finite and t>=19',
            peer_rel_60='ret60[k,i]-mean(finite peer ret60[k,j]); k=start+t; ret60[k,j]='
                        'price[k,j]/price[k-60,j]-1; all ten month(t) IDs exist, >=5 finite peers '
                        'and finite own ret60',
            rank='daily average ties on valid[t] & isfinite(raw); (rank-0.5)/n-0.5; all others zero'),
        labels=dict(
            tailvol='Exact R81 float32 continuous (close[T+21]/open[T+1]-1)/max(std20,p10); '
                    'std20 is pandas rolling sample std of 20 consecutive finite positive-close '
                    'simple returns (no volume mask); p10 over valid finite std20, including zeros; '
                    'require p10>0, valid, finite positive std20, and positive entry and exit prices; '
                    'no endpoint volume mask',
            neutral_tailvol='For t<len(valid)-21, intersect R81 TailVol samples with finite '
                             'log_amount_20; stable ascending (liquidity,sid), numpy.array_split '
                             'into five; rank raw continuous TailVol per group via '
                             '(average_rank-0.5)/group_size-0.5; other entries NaN; float32',
            tail_weights=TAIL_WEIGHTS),
        models=dict(HGB=dict(class_name='HistGradientBoostingRegressor', **MODEL)),
        arms=dict(
            A_ADD6=dict(change='features', baseline='R77_A3_full', feature_count=40,
                        features=BASE_FEATURES + ['Resid6'], model='HGB', label='TailVol',
                        weights='R77_tail_weights'),
            A_SWAP6=dict(change='features', baseline='R77_A3_full', feature_count=34,
                         features=BASE_FEATURES, model='HGB', label='TailVol', weights='R77_tail_weights',
                         replace_indices=list(range(6)),
                         replace_features=['ret_5', 'ret_10', 'ret_20', 'ret_60', 'ret_120', 'ret_250'],
                         replacements=list(FEATURE_NAMES)),
            A_NEUT_Y=dict(change='label', baseline='R77_A3_full', feature_count=34,
                          features=BASE_FEATURES, model='HGB', label='neutral_tailvol',
                          weights='R77_tail_weights applied to neutral_tailvol ranks'),
            A_RIDGE_ENS=dict(change='model', baseline='R77_A3_full', feature_count=34,
                             features=BASE_FEATURES, label='TailVol', weights='R77_tail_weights',
                             ridge=dict(class_name='Ridge', alpha=10000., fit_intercept=True,
                                        standardization='fit on training fold only'),
                             ensemble=dict(weight_ridge=.5, weight_frozen_hgb=.5,
                                           hgb_source='R77_A3_full frozen predictions',
                                           input='each model daily average percentile rank on valid pool'))),
        evaluation=dict(
            periods=dict(full=['2018-01-01', '2026-01-01'], development=['2018-01-01', '2023-01-01']),
            period_end_exclusive=True, annual_expanding_train_from=2016, purge_sessions=21,
            phase_offsets=list(range(20)), cost_multipliers=[1., 2.],
            axes=dict(pure_stock=dict(baseline='R77_A3_full', slots=12,
                                      staggered_slot_groups=4, holding_sessions=20),
                      three_asset=dict(baseline='E_EQ3', weights=dict(stock=.95/3, gold=.95/3,
                                                                     nasdaq=.95/3, cash=.05),
                                       gold_symbol='518880', nasdaq_symbol='513100',
                                       rebalance_band_pp=2.))),
        promotion=dict(primary_cost=2., auxiliary_cost=1., full_period='2018-2025',
                       require_both_axes=True,
                       each_axis=dict(min_paired_median_cagr_gain_pp=.5, min_winning_phases=14,
                                      total_phases=20, win='paired phase CAGR > baseline',
                                      min_paired_median_sharpe_gain=0.),
                       three_asset=dict(max_drawdown_pct_each_phase=15., required_phases=20),
                       pure_stock=dict(development_period='2018-2022',
                                       development_2x_cagr_pct_strictly_greater_than=13.22,
                                       development_cagr_statistic='median across the 20 phases',
                                       report_2018_reference_cagr_pct=-21.78)),
        prefix_audit=dict(date=CUTOFF, cutoff_idx=cutoff_idx, includes_cutoff_day=True,
                          peer_source=PREFIX.as_posix(),
                          truncate='close, open, vol [:start+cutoff_idx]; valid, dates, '
                                   'liquidity [:cutoff_idx]; independent monthly peer files only',
                          feature_rows='[0,cutoff_idx)', label_training_rows='[0,cutoff_idx-21)',
                          required_max_abs_error=0.,
                          feature_label_stage=['Resid6 raw and ranks', 'neutral_tailvol training labels'],
                          later_training_replay_stage=['independently refit 2021 predictions',
                                                       'all accounts trades and NAV']))
    path = OUT / 'frozen.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        previous.pop('timestamp_utc')
        if previous != spec:
            raise RuntimeError(f'R89 frozen registration or inputs changed: {path}')
    else:
        _write_json(path, dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), **spec))
    return spec


@njit(parallel=True)
def _returns_and_market(prices, valid, start):
    days, symbols = prices.shape
    returns = np.full((days, symbols), np.nan, dtype=np.float64)
    market = np.full(days, np.nan, dtype=np.float64)
    for row in prange(1, days):
        use_valid = row >= start and valid[row - start].any()
        total = 0.
        count = 0
        for sid in range(symbols):
            value = prices[row, sid] / prices[row - 1, sid] - 1.
            returns[row, sid] = value
            if (not use_valid or valid[row - start, sid]) and np.isfinite(value):
                total += value
                count += 1
        if count:
            market[row] = total / count
    return returns, market


@njit(parallel=True)
def _peer_returns(prices, returns, peer_tables, month_ids, start):
    days, symbols = len(month_ids), prices.shape[1]
    peer = np.full((days, symbols), np.nan, dtype=np.float64)
    relative = np.full_like(peer, np.nan)
    for day in prange(days):
        row = start + day
        table = peer_tables[month_ids[day]]
        horizon = np.full(symbols, np.nan, dtype=np.float64)
        if row >= 60:
            for sid in range(symbols):
                horizon[sid] = prices[row, sid] / prices[row - 60, sid] - 1.
        for sid in range(symbols):
            total, total60 = 0., 0.
            count, count60 = 0, 0
            for other in table[sid]:
                if other < 0:
                    break
                value = returns[row, other]
                if np.isfinite(value):
                    count += 1
                    total += value
                value60 = horizon[other]
                if np.isfinite(value60):
                    count60 += 1
                    total60 += value60
            else:
                if count >= 5:
                    peer[day, sid] = total / count
                if count60 >= 5 and np.isfinite(horizon[sid]):
                    relative[day, sid] = horizon[sid] - total60 / count60
    return peer, relative


@njit
def _beta(returns, market, row):
    count = 0
    sum_m, sum_r, sum_mm, sum_mr = 0., 0., 0., 0.
    for prev in range(max(0, row - 59), row + 1):
        market_value, value = market[prev], returns[prev]
        if np.isfinite(market_value) and np.isfinite(value):
            count += 1
            sum_m += market_value
            sum_r += value
            sum_mm += market_value * market_value
            sum_mr += market_value * value
    if count >= 40:
        smm = sum_mm - sum_m * sum_m / count
        if smm > 1e-18:
            return (sum_mr - sum_m * sum_r / count) / smm
    return np.nan


@njit
def _oos_residual(returns, market, peer, day):
    current, current_m, current_p = returns[day], market[day], peer[day]
    if not (np.isfinite(current) and np.isfinite(current_m) and np.isfinite(current_p)):
        return np.nan
    count = 0
    sum_m, sum_p, sum_r = 0., 0., 0.
    sum_mm, sum_mp, sum_pp, sum_mr, sum_pr = 0., 0., 0., 0., 0.
    for prev in range(max(0, day - 60), day):
        value, market_value, peer_value = returns[prev], market[prev], peer[prev]
        if np.isfinite(value) and np.isfinite(market_value) and np.isfinite(peer_value):
            spread = peer_value - market_value
            count += 1
            sum_m += market_value
            sum_p += spread
            sum_r += value
            sum_mm += market_value * market_value
            sum_mp += market_value * spread
            sum_pp += spread * spread
            sum_mr += market_value * value
            sum_pr += spread * value
    if count < 40:
        return np.nan
    mean_m, mean_p, mean_r = sum_m / count, sum_p / count, sum_r / count
    smm = sum_mm - sum_m * mean_m
    if smm <= max(1e-18, 1e-12 * sum_mm):
        return np.nan
    l00 = np.sqrt(smm)
    l10 = (sum_mp - sum_m * mean_p) / l00
    pivot = sum_pp - sum_p * mean_p - l10 * l10
    if pivot <= max(1e-18, 1e-12 * sum_pp):
        return np.nan
    l11 = np.sqrt(pivot)
    rhs_m = (sum_mr - sum_m * mean_r) / l00
    rhs_p = (sum_pr - sum_p * mean_r - l10 * rhs_m) / l11
    coef_p = rhs_p / l11
    coef_m = (rhs_m - l10 * coef_p) / l00
    return current - (mean_r + coef_m * (current_m - mean_m)
                      + coef_p * (current_p - current_m - mean_p))


@njit(parallel=True)
def _residuals_and_beta(returns_by_sid, market, peer_by_sid, start):
    symbols, days = peer_by_sid.shape
    residual = np.empty((symbols, days), dtype=np.float64)
    beta = np.empty_like(residual)
    market_train = market[start:]
    for sid in prange(symbols):
        returns = returns_by_sid[sid]
        signal_returns = returns[start:]
        peer = peer_by_sid[sid]
        for day in range(days):
            beta[sid, day] = _beta(returns, market, start + day)
            residual[sid, day] = _oos_residual(signal_returns, market_train, peer, day)
    return residual, beta


@njit
def _residual_stats(values, day, window):
    count = 0
    mean, centered_ss, total = 0., 0., 0.
    for prev in range(max(0, day - window + 1), day + 1):
        value = values[prev]
        if np.isfinite(value):
            total += value
            count += 1
            delta = value - mean
            mean += delta / count
            centered_ss += delta * (value - mean)
    deviation = np.sqrt(max(0., centered_ss) / (count - 1)) if count > 1 else np.nan
    return count, total, deviation


@njit(parallel=True)
def _aggregate_residuals(residual, beta, relative):
    symbols, days = residual.shape
    raw = np.full((symbols, days, 6), np.nan, dtype=np.float64)
    for sid in prange(symbols):
        values = residual[sid]
        for day in range(days):
            raw[sid, day, 0] = beta[sid, day]
            raw[sid, day, 5] = relative[sid, day]
            if day >= 19:
                total = 0.
                for prev in range(day - 19, day + 1):
                    if not np.isfinite(values[prev]):
                        break
                    total += values[prev]
                else:
                    raw[sid, day, 4] = total
            if day >= 39:
                count, total, deviation = _residual_stats(values, day, 60)
                if count >= 40 and deviation > 1e-12:
                    raw[sid, day, 1] = deviation
                    raw[sid, day, 2] = total / deviation
            if day >= 79:
                count, total, deviation = _residual_stats(values, day, 120)
                if count >= 80 and deviation > 1e-12:
                    raw[sid, day, 3] = total / deviation
    return raw


def _centered_rank(values):
    return (rankdata(values, method='average') - .5) / len(values) - .5


def _rank_features(raw, valid):
    ranks = np.zeros(raw.shape, dtype=np.float32)
    for day, (row, mask) in enumerate(zip(raw, valid)):
        good = mask[:, None] & np.isfinite(row)
        for channel in range(row.shape[1]):
            selected = good[:, channel]
            if selected.any():
                ranks[day, selected, channel] = _centered_rank(row[selected, channel])
    return ranks


def _peer_arrays(dates, symbols, peer_loader):
    blocks = _month_blocks(dates)
    month_ids = np.empty(len(dates), dtype=np.int32)
    tables = np.empty((len(blocks), symbols, 10), dtype=np.int32)
    for index, (month, first, stop) in enumerate(blocks):
        table = np.asarray(peer_loader(month))
        if (table.shape != (symbols, 10) or not np.issubdtype(table.dtype, np.integer)
                or np.any((table < -1) | (table >= symbols))
                or np.any(table == np.arange(symbols)[:, None])):
            raise ValueError(f'Invalid frozen peer IDs: {month}')
        tables[index] = table
        month_ids[first:stop] = index
    return tables, month_ids


def _truncated_len(value, default):
    if value is None:
        return default
    if not isinstance(value, (int, np.integer)) or not 0 <= value <= default:
        raise ValueError(f'Invalid exclusive cut length {value}, expected 0..{default}')
    return int(value)


def compute_resid6(close, vol, valid, dates, peer_loader, start, cutoff_idx=None):
    """Return (ranked float32, raw float64) in FEATURE_NAMES order, using only the cut inputs.

    dates are aligned to valid; cutoff_idx is the number of signal days including the cutoff.
    peer_loader takes a YYYY-MM key and returns that month's (symbols, 10) peer array.
    """
    days = _truncated_len(cutoff_idx, len(valid))
    close, vol = close[:start + days], vol[:start + days]
    valid, dates = np.asarray(valid[:days]), dates[:days]
    if (start < 0 or valid.ndim != 2 or valid.dtype != np.bool_
            or close.shape != (start + days, valid.shape[1]) or vol.shape != close.shape
            or len(dates) != days):
        raise ValueError('Inconsistent Resid6 data dimensions')
    if not days:
        shape = (*valid.shape, len(FEATURE_NAMES))
        return np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.float64)
    tables, month_ids = _peer_arrays(dates, valid.shape[1], peer_loader)
    prices = np.where((close > 0) & (vol > 0), np.asarray(close, dtype=np.float64), np.nan)
    returns, market = _returns_and_market(prices, valid, start)
    peer, relative = _peer_returns(prices, returns, tables, month_ids, start)
    del prices
    residual, beta = _residuals_and_beta(np.ascontiguousarray(returns.T), market,
                                         np.ascontiguousarray(peer.T), start)
    del returns, peer
    raw = _aggregate_residuals(residual, beta, np.ascontiguousarray(relative.T)).transpose(1, 0, 2)
    return _rank_features(raw, valid), raw


def _tailvol_daily(meta, data, valid):
    """Yield R81 TailVol eligible IDs and float32 continuous values before any rank."""
    days = len(valid)
    if days <= HORIZON:
        return
    start = meta['start']
    prices = data['close'][:start + days]
    entry_prices = data['open'][:start + days]
    if prices.shape != (start + days, valid.shape[1]) or entry_prices.shape != prices.shape:
        raise ValueError('Inconsistent TailVol price dimensions')
    base = max(0, start - 20)
    close = np.asarray(prices[base:], dtype=np.float32)
    daily = np.full(close.shape, np.nan, dtype=np.float32)
    if base:
        prior = prices[base - 1]
        np.divide(close[0], prior, out=daily[0], where=(close[0] > 0) & (prior > 0))
    np.divide(close[1:], close[:-1], out=daily[1:], where=(close[1:] > 0) & (close[:-1] > 0))
    daily -= 1
    std = pd.DataFrame(daily).rolling(20, min_periods=20).std(ddof=1).to_numpy(
        dtype=np.float32)[start - base:]
    for day in range(days - HORIZON):
        deviation = std[day]
        eligible = valid[day] & np.isfinite(deviation)
        if not eligible.any():
            continue
        floor = np.percentile(deviation[eligible], 10)
        if not np.isfinite(floor) or floor <= 0:
            continue
        entry, exit_price = entry_prices[start + day + 1], prices[start + day + HORIZON]
        ids = np.flatnonzero(eligible & (deviation > 0) & (entry > 0) & (exit_price > 0))
        if len(ids):
            values = (exit_price[ids] / entry[ids] - 1) / np.maximum(deviation[ids], floor)
            yield day, ids, values


def _liquidity_groups(ids, liquidity):
    order = np.argsort(liquidity[ids], kind='stable')
    return np.array_split(order, 5)


def compute_neutralized_tail(meta, data, valid, log_amount_20, end_len=None):
    """Rank continuous R81 TailVol within each day's five stable liquidity groups."""
    days = _truncated_len(end_len, len(valid))
    valid, liquidity = np.asarray(valid[:days]), log_amount_20[:days]
    if valid.ndim != 2 or valid.dtype != np.bool_ or liquidity.shape != valid.shape:
        raise ValueError('Inconsistent TailVol valid/liquidity dimensions')
    result = np.full(valid.shape, np.nan, dtype=np.float32)
    for day, ids, values in _tailvol_daily(meta, data, valid):
        liquid = np.isfinite(liquidity[day, ids])
        ids, values = ids[liquid], values[liquid]
        for group in _liquidity_groups(ids, liquidity[day]):
            if len(group):
                result[day, ids[group]] = _centered_rank(values[group])
    return result


def _max_equal_error(expected, actual, context):
    if expected.shape != actual.shape:
        raise AssertionError(f'{context}: shapes differ: {expected.shape}, {actual.shape}')
    maximum = 0.
    for first in range(0, len(expected), 32):
        reference, candidate = expected[first:first + 32], actual[first:first + 32]
        present = np.isfinite(reference)
        if not np.array_equal(present, np.isfinite(candidate)):
            raise AssertionError(f'{context}: finite masks differ in block starting at {first}')
        if not np.array_equal(reference[~present], candidate[~present], equal_nan=True):
            raise AssertionError(f'{context}: nonfinite values differ in block starting at {first}')
        if present.any():
            maximum = max(maximum, float(np.max(np.abs(reference[present] - candidate[present]))))
    if maximum != 0.:
        raise AssertionError(f'{context}: nonzero prefix max error {maximum:.17g}')
    return maximum


def _test_resid6():
    seed = np.random.default_rng(89)
    start, days, symbols = 72, 155, 16
    dates = np.datetime64('2020-01-20') + np.arange(days)
    noise = seed.normal(0, .012, (start + days, symbols))
    noise += seed.normal(0, .01, (start + days, 1))
    close = 100 * np.cumprod(1 + noise, axis=0)
    vol = np.ones_like(close)
    vol[95:99, 3] = 0.
    close[120, 7] = 0.
    valid = np.ones((days, symbols), dtype=bool)
    valid[:19] = False
    valid[19:, -3:] = False
    tables = {month: (np.arange(symbols)[:, None] + np.arange(1, 11)[None, :] + (index % 3))
              % symbols for index, (month, _, _) in enumerate(_month_blocks(dates))}
    ranks, raw = compute_resid6(close, vol, valid, dates, tables.__getitem__, start)
    prices = np.where((close > 0) & (vol > 0), close, np.nan)
    returns, market = _returns_and_market(prices, valid, start)
    peer_arrays, months = _peer_arrays(dates, symbols, tables.__getitem__)
    peer, relative = _peer_returns(prices, returns, peer_arrays, months, start)
    residual, _ = _residuals_and_beta(np.ascontiguousarray(returns.T), market,
                                      np.ascontiguousarray(peer.T), start)

    ref_returns = np.vstack([np.full(symbols, np.nan), prices[1:] / prices[:-1] - 1])
    ref_market = np.full(len(prices), np.nan)
    for row in range(1, len(prices)):
        mask = valid[row - start] if row >= start and valid[row - start].any() else slice(None)
        ref_market[row] = np.nanmean(ref_returns[row, mask])
    np.testing.assert_allclose(returns, ref_returns, atol=0., rtol=0.)
    np.testing.assert_allclose(market, ref_market, atol=1e-15, rtol=0.)
    reference = np.full_like(residual, np.nan)
    expected_raw = np.full_like(raw, np.nan)
    for sid in range(symbols):
        daily = ref_returns[start:, sid]
        peer_ref = np.array([np.nanmean(ref_returns[start + day, tables[str(month)][sid]])
                             for day, month in enumerate(dates.astype('datetime64[M]'))])
        np.testing.assert_allclose(peer[:, sid], peer_ref, atol=1e-15, rtol=0.)
        design = np.column_stack((np.ones(days), ref_market[start:], peer_ref - ref_market[start:]))
        joint = np.isfinite(daily) & np.isfinite(design).all(axis=1)
        for day in range(days):
            before = slice(max(0, day - 60), day)
            sample = joint[before]
            if joint[day] and sample.sum() >= 40:
                fit = np.linalg.lstsq(design[before][sample], daily[before][sample], rcond=None)[0]
                reference[sid, day] = daily[day] - design[day] @ fit
            row = start + day
            sample = slice(row - 59, row + 1)
            market_window, own = ref_market[sample], ref_returns[sample, sid]
            good = np.isfinite(market_window) & np.isfinite(own)
            if good.sum() >= 40:
                fit = np.linalg.lstsq(np.column_stack((np.ones(good.sum()), market_window[good])),
                                      own[good], rcond=None)[0]
                expected_raw[day, sid, 0] = fit[1]
            returns60 = prices[row] / prices[row - 60] - 1.
            expected_raw[day, sid, 5] = returns60[sid] - np.nanmean(returns60[peer_arrays[months[day], sid]])
            for window, minimum, channel in ((60, 40, 2), (120, 80, 3), (20, 20, 4)):
                values = reference[sid, max(0, day - window + 1):day + 1]
                values = values[np.isfinite(values)]
                if len(values) >= minimum:
                    if window == 20:
                        expected_raw[day, sid, channel] = values.sum()
                    else:
                        deviation = values.std(ddof=1)
                        expected_raw[day, sid, channel] = values.sum() / deviation
                        if window == 60:
                            expected_raw[day, sid, 1] = deviation

    np.testing.assert_array_equal(np.isnan(residual), np.isnan(reference))
    residual_error = float(np.nanmax(np.abs(residual - reference)))
    assert residual_error < 1e-11 and np.nanstd(residual) > 1e-4
    np.testing.assert_allclose(raw, expected_raw, atol=5e-11, rtol=0.)
    np.testing.assert_allclose(raw[:, :, 5], relative, atol=0., rtol=0.)
    assert np.isnan(residual[:, :40]).all() and np.isfinite(residual[0, 40])
    assert np.isnan(raw[:59, :, 4]).all() and np.isfinite(raw[59, 0, 4])
    assert np.isnan(raw[:79, :, 1:3]).all() and np.isfinite(raw[79, 0, 1:3]).all()
    assert np.isnan(raw[:119, :, 3]).all() and np.isfinite(raw[119, 0, 3])
    assert np.all(ranks[:19] == 0.) and np.all(ranks[~np.isfinite(raw)] == 0.)
    tie_fixture = np.array([[[2.], [1.], [2.], [np.nan], [3.]]])
    tie_valid = np.array([[True, True, True, True, False]])
    np.testing.assert_array_equal(_rank_features(tie_fixture, tie_valid).ravel(),
                                  np.array([1/6, -1/3, 1/6, 0, 0], dtype=np.float32))

    fixed = (np.arange(symbols)[:, None] + np.arange(1, 11)) % symbols
    thin = vol.copy()
    thin[:, 1:7] = 0.
    thin_ranks, thin_raw = compute_resid6(close, thin, valid, dates, lambda month: fixed, start)
    assert np.isnan(thin_raw[:, 0, 1:]).all() and np.all(thin_ranks[:, 0, 1:] == 0.)
    thin[:, 6] = 1.
    _, enough = compute_resid6(close, thin, valid, dates, lambda month: fixed, start)
    assert np.isfinite(enough[-1, 0, 5])
    fixed[0, 0] = -1
    missing_rank, missing_raw = compute_resid6(close, vol, valid, dates, lambda month: fixed, start)
    assert np.isnan(missing_raw[:, 0, 1:]).all() and np.all(missing_rank[:, 0, 1:] == 0.)

    singular_prices = np.repeat(close[:, :1], symbols, axis=1)
    singular_ranks, singular_raw = compute_resid6(singular_prices, np.ones_like(vol), valid,
                                                  dates, tables.__getitem__, start)
    assert np.isnan(singular_raw[:, :, 1:5]).all() and np.all(singular_ranks[:, :, 1:5] == 0.)
    partial_ranks, partial_raw = compute_resid6(close[:39], vol[:39], valid[:39],
                                                dates[:39], tables.__getitem__, 0)
    assert np.isnan(partial_raw).all() and np.all(partial_ranks == 0.)

    cut = 85
    prefix_dates = dates[:cut]
    prefix_tables = {month: tables[month] for month, _, _ in _month_blocks(prefix_dates)}
    cut_ranks, cut_raw = compute_resid6(close, vol, valid, dates, prefix_tables.__getitem__, start, cut)
    _max_equal_error(ranks[:cut], cut_ranks, 'synthetic rank cutoff')
    _max_equal_error(raw[:cut], cut_raw, 'synthetic raw cutoff')
    return residual_error


def _test_neutral_labels():
    rng = np.random.default_rng(20261202)
    start, length, symbols = 35, 95, 24
    close = (50 * np.cumprod(1 + rng.normal(.001, .01, (start + length, symbols)), axis=0)).astype(np.float32)
    entry = close * np.float32(1.01)
    meta, data = {'start': start}, {'open': entry, 'close': close}
    valid = np.ones((length, symbols), dtype=bool)
    valid[:, -1] = False
    liquidity = np.broadcast_to(np.arange(symbols, dtype=np.float32) % 3, valid.shape).copy()
    liquidity[:, 1] = np.nan
    entry[start + 4, 2] = 0.
    close[start + 24, 3] = 0.
    neutral = compute_neutralized_tail(meta, data, valid, liquidity)
    assert neutral.dtype == np.float32 and np.isnan(neutral[-HORIZON:]).all()
    assert np.isnan(neutral[:, [1, symbols - 1]]).all() and np.isnan(neutral[3, [2, 3]]).all()
    maximum_mean = 0.
    for day in range(length - HORIZON):
        row = start + day
        history = close[row - 20:row + 1]
        deviation = (history[1:] / np.where(history[:-1] > 0, history[:-1], np.nan) - 1)
        deviation[(history[1:] <= 0)] = np.nan
        deviation = deviation.astype(np.float64).std(axis=0, ddof=1).astype(np.float32)
        good = valid[day] & np.isfinite(deviation)
        floor = np.percentile(deviation[good], 10)
        good &= (deviation > 0) & (entry[row + 1] > 0) & (close[row + HORIZON] > 0)
        good &= np.isfinite(liquidity[day])
        order = sorted(np.flatnonzero(good), key=lambda sid: (liquidity[day, sid], sid))
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(neutral[day])), np.flatnonzero(good))
        for ids in np.array_split(order, 5):
            ratios = (close[row + HORIZON, ids] / entry[row + 1, ids] - 1) / np.maximum(deviation[ids], floor)
            np.testing.assert_array_equal(neutral[day, ids], _centered_rank(ratios).astype(np.float32))
            maximum_mean = max(maximum_mean, abs(float(neutral[day, ids].mean(dtype=np.float64))))
    assert maximum_mean < 1e-8
    cut = 61
    partial = compute_neutralized_tail(meta, data, valid, liquidity, end_len=cut)
    error = _max_equal_error(neutral[:cut - HORIZON], partial[:cut - HORIZON], 'synthetic TailVol cutoff')
    assert np.isnan(partial[-HORIZON:]).all()
    return maximum_mean, error


def _file_peer_loader(dates, prefix=False):
    bounds = {month: (first, stop) for month, first, stop in _month_blocks(dates)}

    def load(month):
        first, stop = bounds[month]
        path = _peer_path(month, prefix)
        with np.load(path, allow_pickle=False) as saved:
            if (int(saved['first']) != first or int(saved['stop']) != stop
                    or str(saved['cutoff']) >= str(dates[first])):
                raise ValueError(f'Unaligned or noncausal frozen peer table: {path}')
            return saved['peers']

    return load


def _assert_archived_tail(meta, data, valid):
    with np.load(R81 / 'targets.npz', allow_pickle=False) as saved:
        archived = saved['tail']
    if archived.shape != valid.shape or archived.dtype != np.float32:
        raise ValueError('Unexpected archived R81 tail dimensions or dtype')
    matched = 0
    for day, ids, values in _tailvol_daily(meta, data, valid):
        np.testing.assert_array_equal(ids, np.flatnonzero(np.isfinite(archived[day])), err_msg=f'R81 day {day}')
        np.testing.assert_array_equal(_centered_rank(values).astype(np.float32), archived[day, ids],
                                      err_msg=f'R81 day {day}')
        matched += len(ids)
    assert matched == np.count_nonzero(np.isfinite(archived))
    return matched


def _coverage_by_year(raw, valid, dates):
    result = {}
    years = dates.astype('datetime64[Y]')
    for year in np.unique(years):
        first = int(np.searchsorted(years, year))
        stop = int(np.searchsorted(years, year, side='right'))
        mask = valid[first:stop]
        total = int(mask.sum())
        factors = {}
        for index, name in enumerate(FEATURE_NAMES):
            finite = int(np.count_nonzero(mask & np.isfinite(raw[first:stop, :, index])))
            factors[name] = dict(finite=finite, coverage=finite / total if total else None)
        result[str(year)] = dict(days=stop - first, eligible=total, features=factors)
    return result


def _daily_spearman(left, right, mask):
    if np.count_nonzero(mask) < 2:
        return np.nan
    left, right = _centered_rank(left[mask]), _centered_rank(right[mask])
    scale = np.sqrt(np.dot(left, left) * np.dot(right, right))
    return float(np.dot(left, right) / scale) if scale else np.nan


def _correlations(data, start, dates, valid, raw, ranks):
    pairs = ('peer_rel_60_vs_Peer1', 'peer_rel_60_vs_resid_mom_60')
    modes = ('pairwise_nonmissing', 'valid_pool_zero_filled')
    values = {mode: {pair: [] for pair in pairs} for mode in modes}
    close, vol = data['close'][:start + len(dates)], data['vol'][:start + len(dates)]
    prices = np.where((close > 0) & (vol > 0), close, np.nan)
    for month, first, stop in _month_blocks(dates):
        with np.load(_peer_path(month), allow_pickle=False) as saved:
            peer1, peers = saved['feature'], saved['peers']
        assert peer1.shape == (stop - first, valid.shape[1])
        has_peers = (peers >= 0).all(axis=1)
        peer_ids = peers[has_peers]
        for day in range(first, stop):
            old = peer1[day - first]
            row = start + day
            horizon = prices[row] / prices[row - 20] - 1.
            archived_raw = np.mean(horizon[peer_ids], axis=1) - horizon[has_peers]
            peer1_present = has_peers.copy()
            peer1_present[has_peers] = np.isfinite(archived_raw)
            eligible = valid[day]
            peer_rel = raw[day, :, 5]
            momentum = raw[day, :, 2]
            usable = eligible & np.isfinite(peer_rel)
            values[modes[0]][pairs[0]].append(_daily_spearman(peer_rel, old, usable & peer1_present))
            values[modes[0]][pairs[1]].append(_daily_spearman(peer_rel, momentum, usable & np.isfinite(momentum)))
            values[modes[1]][pairs[0]].append(_daily_spearman(ranks[day, :, 5], old, eligible))
            values[modes[1]][pairs[1]].append(_daily_spearman(ranks[day, :, 5], ranks[day, :, 2], eligible))
    summaries = {}
    for mode, comparisons in values.items():
        summaries[mode] = {}
        for pair, daily in comparisons.items():
            finite = np.asarray(daily)[np.isfinite(daily)]
            summaries[mode][pair] = dict(days=len(finite), mean=float(finite.mean()) if len(finite) else None,
                                         median=float(np.median(finite)) if len(finite) else None)
    return summaries


def _run_test():
    started = time.perf_counter()
    timings = {}

    def stage(name, previous):
        now = time.perf_counter()
        timings[name] = round(now - previous, 3)
        print(f'{name}: {timings[name]:.3f}s', flush=True)
        return now

    frozen = write_frozen()
    print(f"Frozen {len(frozen['sha256'])} input hashes", flush=True)
    mark = stage('registration', started)
    residual_error = _test_resid6()
    group_mean, synthetic_label_error = _test_neutral_labels()
    print(f'Synthetic PASS: residual lstsq max={residual_error:.3g}; singular/missing/minimums/ranks PASS; '
          f'liquidity max abs mean={group_mean:.3g}; label prefix max={synthetic_label_error:.1f}', flush=True)
    mark = stage('synthetic_tests', mark)

    meta = json.loads(IDENTITY.read_text(encoding='utf-8'))
    start = meta['start']
    dates = np.asarray(meta['calendar'][start:], dtype='datetime64[D]')
    days, symbols = len(dates), len(meta['symbols'])
    data = {key: np.load(CENSUS / 'cache' / f'{key}.npy', mmap_mode='r')
            for key in ('open', 'close', 'vol')}
    liquidity = np.load(CENSUS / 'cache' / 'log_amount_20.npy', mmap_mode='r')
    valid = np.load(LINEAR / 'valid.npy', mmap_mode='r')
    if ((start, days, symbols) != (1456, 2430, 5432) or valid.shape != (days, symbols)
            or valid.dtype != np.bool_ or liquidity.shape != valid.shape or liquidity.dtype != np.float32
            or any(values.shape != (start + days, symbols) or values.dtype != np.float32
                   for values in data.values())):
        raise ValueError('R89 upstream arrays do not match the frozen layout')
    assert not valid[:19].any() and valid[19].any()
    cut = frozen['prefix_audit']['cutoff_idx']
    assert cut > HORIZON and str(dates[cut - 1]) == CUTOFF
    ranks, raw = compute_resid6(data['close'], data['vol'], valid, dates, _file_peer_loader(dates), start)
    mark = stage('full_resid6', mark)
    label = compute_neutralized_tail(meta, data, valid, liquidity)
    archived_count = _assert_archived_tail(meta, data, valid)
    print(f'R81 TailVol eligibility and global ranks exactly reproduced: {archived_count} samples', flush=True)
    mark = stage('full_labels_and_r81_parity', mark)

    prefix_data = {key: values[:start + cut].copy() for key, values in data.items()}
    prefix_dates, prefix_valid = dates[:cut].copy(), valid[:cut].copy()
    prefix_ranks, prefix_raw = compute_resid6(prefix_data['close'], prefix_data['vol'], prefix_valid,
                                              prefix_dates, _file_peer_loader(prefix_dates, True), start, cut)
    prefix_label = compute_neutralized_tail({'start': start}, prefix_data, prefix_valid,
                                             liquidity[:cut].copy(), end_len=cut)
    errors = dict(resid6_rank=_max_equal_error(ranks[:cut], prefix_ranks, 'real Resid6 ranks'),
                  resid6_raw=_max_equal_error(raw[:cut], prefix_raw, 'real Resid6 raw'),
                  neutral_tail=_max_equal_error(label[:cut - HORIZON], prefix_label[:cut - HORIZON],
                                                'real neutral TailVol'))
    assert np.isnan(prefix_label[-HORIZON:]).all() and np.isnan(label[-HORIZON:]).all()
    del prefix_ranks, prefix_raw, prefix_label, prefix_data
    print(f'Real prefix PASS {CUTOFF}: {cut} feature days, {cut - HORIZON} training label days; '
          f'max errors={errors}', flush=True)
    mark = stage('independent_prefix', mark)

    coverage = _coverage_by_year(raw, valid, dates)
    correlations = _correlations(data, start, dates, valid, raw, ranks)
    mark = stage('diagnostics', mark)
    _atomic(CACHE / 'resid6.npy', lambda stream: np.save(stream, ranks, allow_pickle=False))
    _atomic(CACHE / 'neut_tail.npy', lambda stream: np.save(stream, label, allow_pickle=False))
    mark = stage('save_arrays', mark)
    diagnostics = dict(
        round='R89', python=sys.executable, features=list(FEATURE_NAMES),
        resid6_shape=list(ranks.shape), neut_tail_shape=list(label.shape),
        coverage_definition='finite pre-fill raw among valid stock-days; count / valid stock-days',
        coverage_by_year=coverage, daily_cross_sectional_spearman=correlations,
        spearman_definition='average ties on each daily intersection; pairwise_nonmissing uses '
                            'finite raw signals; Peer1 support restores the archived valid-price '
                            '20-day definition (all ten peer returns required); valid_pool_zero_filled '
                            'uses model-input ranks on the entire valid pool; constant days excluded',
        tests=dict(status='passed', singular_missing_minimums_and_ranks='passed',
                   synthetic_residual_lstsq_max_abs_error=residual_error,
                   synthetic_liquidity_group_max_abs_mean=group_mean,
                   synthetic_neutral_tail_prefix_max_abs_error=synthetic_label_error,
                   r81_exact_eligible_and_rank_samples=archived_count),
        prefix_audit=dict(date=CUTOFF, status='passed', cutoff_idx=cut, label_days=cut - HORIZON,
                          max_abs_errors=errors, later_training_and_replay='not run in feature stage'),
        timings_seconds=timings, elapsed_seconds=round(time.perf_counter() - started, 3))
    _write_json(CACHE / 'feature_diagnostics.json', diagnostics)
    print('Yearly coverage (%) in stored feature order:', ', '.join(FEATURE_NAMES), flush=True)
    for year, report in coverage.items():
        print(year, ' '.join(f'{value["coverage"]:.2%}' for value in report['features'].values()), flush=True)
    print('Daily Spearman:', json.dumps(correlations), flush=True)
    print(f'Total: {time.perf_counter() - started:.3f}s; results in {OUT}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Run synthetic and real prefix tests and save all caches')
    args = parser.parse_args()
    if args.test:
        _run_test()
    else:
        write_frozen()


if __name__ == '__main__':
    main()
