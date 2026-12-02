"""R85 defense signals, input registration and acceptance checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.opt_20261202_r80_freeze import GOLD, sha256


def d1_defense(close, valid):
    defense = np.zeros(len(close), dtype=bool)
    d, r, p = (np.full(len(close), np.nan) for _ in range(3))
    active, streak = False, 0
    for t in range(1, len(close)):
        pool = valid[t] & (close[t] > 0) & (close[t-1] > 0)
        if pool.any():
            ret = close[t, pool] / close[t-1, pool] - 1
            d[t], p[t] = ret.mean(), (ret <= -.095).mean()
        window = d[t-9:t+1]
        if t >= 10 and np.isfinite(window).all():
            r[t] = np.prod(1 + window) - 1
        finite = np.isfinite(r[t]) and np.isfinite(p[t])
        if finite and (r[t] <= -.06 or p[t] >= .05):
            active, streak = True, 0
        elif active:
            streak = streak + 1 if finite and r[t] > -.02 and p[t] < .02 else 0
            if streak == 5:
                active, streak = False, 0
        defense[t] = active
    return defense, r, p


def d2_defense(shadow_nav):
    defense = np.zeros(len(shadow_nav), dtype=bool)
    active, streak = False, 0
    for i in range(59, len(shadow_nav)):
        peak = np.max(shadow_nav[i-59:i+1])
        # Equivalent drawdown formula that preserves the inclusive 92/100 boundary.
        dd = (peak - shadow_nav[i]) / peak
        if dd >= .08:
            active, streak = True, 0
        elif active:
            streak = streak + 1 if shadow_nav[i] > np.mean(shadow_nav[i-19:i+1]) else 0
            if streak == 3:
                active, streak = False, 0
        defense[i] = active
    return defense


def weights_from_defense(defense_open):
    return np.stack((np.where(defense_open, .15, .80), np.where(defense_open, .80, .15)), axis=-1)


def defense_at_open(close, valid, shadow_nav, lo, hi, *, d1_close=None, d2_close=None):
    if len(shadow_nav) != hi - lo:
        raise ValueError('shadow_nav must contain one close per replay session')
    if d1_close is None:
        d1_close, _, _ = d1_defense(close[:hi], valid[:hi])
    if d2_close is None:
        d2_close = d2_defense(shadow_nav)
    d1_open = np.r_[False, d1_close][lo:hi]
    d2_open = np.r_[False, d2_close][:hi-lo]
    return d1_open, d2_open, d1_open | d2_open


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _identity(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def register(out):
    from research.opt_20261202_r81 import YEARS, prediction_path

    root = out.parent
    r82_path = root / 'opt-20261202-r82/frozen.json'
    r83_path = root / 'opt-20261202-r83/frozen.json'
    paired = r82_path.with_name('module-c-paired.csv')
    r83 = _read_json(r83_path)
    identities, hashes = {}, {}

    def record(path, approved=None, prefix=''):
        name = path.as_posix()
        identity = _identity(path)
        if approved is not None and identity != approved[prefix + 'identity'][name]:
            raise RuntimeError(f'Frozen input metadata mismatch: {name}')
        digest = sha256(path)
        if _identity(path) != identity:
            raise RuntimeError(f'Frozen input changed while hashing: {name}')
        if approved is not None and digest != approved[prefix + 'sha256'][name]:
            raise RuntimeError(f'Frozen input SHA-256 mismatch: {name}')
        identities[name], hashes[name] = identity, digest

    record(r82_path, r83, 'cache_')
    r82 = _read_json(r82_path)
    inputs = [GOLD, root / 'factor-census/input_identity.json',
              *(root / f'factor-census/cache/{key}.npy' for key in ('open', 'close')),
              root / 'regularized-factor/cache/valid.npy',
              *(root / f'target-return/cache/{key}.npy'
                for key in ('raw_open', 'pre_close', 'amount20', 'volume20'))]
    for path in [*inputs, *(prediction_path('R77_A3_full', y) for y in YEARS)]:
        record(path, r82)
    for year in YEARS:
        record(r82_path.parent / f'cache/A_OMT/prediction-{year}.npz', r83, 'cache_')
    record(paired)
    r80_path = root / 'opt-20261202-r80/frozen.json'
    record(r80_path, r82)
    baseline, alternative = 'R77_A3_full', 'A_OMT'
    spec = dict(
        round='R85', identity=identities, sha256=hashes,
        identity_sources=[r82_path.as_posix(), r83_path.as_posix()],
        initial_cash=100000, slots=12, staggered_groups=4, phases=list(range(20)), fees=[1., 2.],
        intervals=r82['module_c']['intervals'],
        arms=dict(C0=dict(prediction=baseline, weights=[.475, .475]),
                  C0_O=dict(prediction=alternative, weights=[.475, .475]),
                  C80=dict(prediction=baseline, weights=[.80, .15]),
                  **{arm: dict(prediction=baseline, signal=arm) for arm in ('D1', 'D2', 'D3')}),
        states=dict(timing='T close determines the T+1 open target',
                    normal=[.80, .15], defense=[.15, .80], initial=False,
                    D1=dict(window=10, pool='T valid, both adjusted closes positive',
                            near_limit_return_lte=-.095, trigger_return_lte=-.06, trigger_fraction_gte=.05,
                            recovery_return_gt=-.02, recovery_fraction_lt=.02, recovery_streak=5,
                            missing='carry defense state, reset recovery streak'),
                    D2=dict(peak_window=60, trigger_drawdown_gte=.08, recovery_ma=20, recovery_streak=3,
                            recovery='close NAV strictly above MA20',
                            shadow=dict(prediction=baseline, weights=[.95, 0.], slots=12, fee=2.,
                                        cash=100000, independent_by_start=True, sell_limit=True)),
                    D3='D1 open OR D2 open', same_day_priority='trigger before recovery'),
        execution={**r82['module_c']['execution'], 'engine': 'run_r85_engine',
                   'sell_limit_default': 'blocked', 'sell_exception': '[lo, hi), disabled when lo == -1',
                   'sell_limit_diagnostic_column': 15},
        promotion=dict(interval='2018-2025', cost_mult=2., starts=20,
                       mdd_depth_max=.15, mdd_le_15_min_starts=16,
                       cagr_delta_vs_C0_median_min=.02,
                       dynamic=dict(arms=['D1', 'D2', 'D3'], cagr_delta_vs_C80_median_min=0.,
                                    drawdown_depth_reduction_vs_C80_median_gt=0.),
                       audit=dict(cost_mults=[1., 2.], violations=0, cash_conservation_error_lt=1e-4)),
        final_acceptance=dict(interval='2018-2025', cost_mult=2., starts=20, cagr_median_min=.30,
                              mdd_depth_max=.15, mdd_le_15_min_starts=20),
        baseline_equivalence=dict(path=paired.as_posix(), rows=120, phases=list(range(20)),
                                  cost_mults=[1., 2.], metrics=['cagr', 'drawdown', 'sharpe'],
                                  atol=0., rtol=0.),
    )
    path = out / 'frozen.json'
    if path.exists():
        existing = _read_json(path)
        if existing == spec:
            return spec
        legacy = dict(spec, promotion=dict(r85_thresholds=None, status='R85-specific thresholds were not supplied'),
                      final_acceptance=dict(baseline=paired.as_posix(),
                                            historical_r80_gate=_read_json(r80_path)['promotion'],
                                            equivalence=dict(phase=0, fee=2., atol=0., rtol=0.)))
        del legacy['baseline_equivalence']
        if existing != legacy:
            raise RuntimeError(f'Existing R85 freeze differs: {path}')
    out.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(spec, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    return spec


def _test_states():
    close = np.full((26, 20), 100.)
    valid = np.ones_like(close, dtype=bool)
    close[10], close[11:] = 94., 100.
    state, r, p = d1_defense(close, valid)
    assert np.isnan(r[:10]).all() and r[10] <= -.06 and p[10] == 0.
    np.testing.assert_array_equal(np.flatnonzero(state), np.arange(10, 15))

    close[:] = 100.
    close[9:, 0], close[10:, 1], close[15:, 2] = 90., 90., 90.
    state, r, p = d1_defense(close, valid)
    assert p[9] == p[10] == p[15] == .05 and r[10] > -.02
    np.testing.assert_array_equal(np.flatnonzero(state), np.arange(10, 20))
    close[15] *= .97
    close[15, 2] = 97.
    close[16:, 2] = 100.
    state, r, p = d1_defense(close, valid)
    assert -.06 < r[15] <= -.02 and p[15] < .02
    np.testing.assert_array_equal(np.flatnonzero(state), np.arange(10, 20))
    valid[15] = False
    state, r, p = d1_defense(close, valid)
    assert state[24] and np.isnan(r[24]) and np.isnan(p[15])

    nav = np.full(66, 90.)
    nav[20], nav[58:66] = 100., [91., 92., 93., 94., 92., 93., 94., 95.]
    state = d2_defense(nav)
    assert nav[62] > nav[43:63].mean()
    np.testing.assert_array_equal(np.flatnonzero(state), np.arange(59, 65))
    nav[:] = 93.
    nav[20], nav[59:65] = 100., [92., 94., 93., 94., 95., 96.]
    assert nav[61] == nav[42:62].mean()
    np.testing.assert_array_equal(np.flatnonzero(d2_defense(nav)), np.arange(59, 64))

    close = np.full((80, 20), 100.)
    close[10:, 0] = 90.
    valid = np.ones_like(close, dtype=bool)
    d1, d2, d3 = defense_at_open(close, valid, nav, 10, 76)
    assert not d1[0] and d1[1] and not d2[59] and d2[60]
    np.testing.assert_array_equal(d3, d1 | d2)
    prefix = defense_at_open(close[:71], valid[:71], nav[:61], 10, 71)
    for actual, shorter in zip((d1, d2, d3), prefix):
        np.testing.assert_array_equal(actual[:61], shorter)
    np.testing.assert_array_equal(weights_from_defense([False, True]), [[.80, .15], [.15, .80]])


def _test_limit(run):
    raw = np.full((5, 2), 10.)
    raw[2:4, 0] = 9.52
    pre = np.full_like(raw, 10.)
    am, vol = np.full_like(raw, 2e6), np.full_like(raw, 2e5)
    ranks, orders = np.ones((5, 1), dtype=np.int16), np.zeros((5, 1), dtype=np.int16)
    args = (raw, raw, raw, pre, am, vol, ranks, orders,
            np.array([[.8, 0.], [0., 0.], [0., 0.]]), np.full(3, 12), 1, 4, 2.)
    blocked = run(*args, -1, 4)
    np.testing.assert_array_equal(blocked[2][:, 15], [0, 1, 1])
    np.testing.assert_array_equal(blocked[2][:, 8], [0, 1, 1])
    opened = run(*args, 3, 4)
    np.testing.assert_array_equal(opened[2][:, 15], [0, 1, 0])
    assert len(blocked[1]) == 1 and len(opened[1]) == 2
    assert opened[1][-1, 0] == 3 and opened[1][-1, 2] == -1


def _test_c0(run):
    import pandas as pd

    from research.opt_20261202_r80 import execution
    from research.opt_20261202_r80_engine import run_r80_engine
    from research.opt_20261202_r81 import YEARS, prediction_path

    root = GOLD.parents[2]
    census = root / 'factor-census'
    meta = _read_json(census / 'input_identity.json')
    dates = np.asarray(meta['calendar'][meta['start']:])
    lo, hi = map(int, dates.searchsorted(['2018-01-01', '2026-01-01']))
    dates = dates[:hi]
    source = {key: np.load(census / f'cache/{key}.npy', mmap_mode='r')[meta['start']:]
              for key in ('open', 'close')}
    source.update({key: np.load(root / f'target-return/cache/{key}.npy', mmap_mode='r')
                   for key in ('raw_open', 'pre_close', 'amount20', 'volume20')})
    ranks = np.full((hi, len(meta['symbols'])), 32767, dtype=np.int16)
    orders = np.full((hi, 120), -1, dtype=np.int16)
    for year in YEARS:
        with np.load(prediction_path('R77_A3_full', year)) as prediction:
            first = int(prediction['boundary'])
            stop = first + len(prediction['ranks'])
            ranks[first:stop], orders[first:stop] = prediction['ranks'], prediction['orders']
    arrays = execution(meta, source, dates, ranks, orders, pd.read_csv(GOLD))
    args = (*arrays, ranks, orders, np.tile([.475, .475], (hi-lo, 1)),
            np.full(hi-lo, 12, dtype=np.int64), lo, hi, 2.)
    expected = run_r80_engine(*args)
    returns, ledger, daily, cash = run(*args)
    for actual, reference in zip((returns, ledger, daily[:, :15], cash), expected):
        np.testing.assert_array_equal(np.asarray(actual).view(np.uint64), np.asarray(reference).view(np.uint64))
    assert len(ledger) and daily.shape == (hi-lo, 16)
    print(f'C0 k=0 fee=2.0: {hi-lo} sessions, {len(ledger)} fills, sell-limit blocks={int(daily[:, 15].sum())}.', flush=True)
    print('returns, ledger, daily[:, :15], cash: max absolute error 0.0 (bitwise equal).', flush=True)


def main(run, freeze):
    parser = argparse.ArgumentParser(description='R85 input freeze and acceptance checks')
    parser.add_argument('--test', action='store_true', required=True)
    parser.parse_args()
    _test_states()
    print('D1/D2/D3 state and causality checks passed.', flush=True)
    spec = freeze()
    print(f'R85 frozen.json: {len(spec["sha256"])} verified or registered inputs.', flush=True)
    _test_limit(run)
    print('Sell-limit half-open window and counters passed.', flush=True)
    _test_c0(run)
