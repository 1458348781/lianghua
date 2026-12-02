"""Freeze R91; prepare MinExt6 and strictly lagged VOLSCALE targets."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from numba import config, njit
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'reports/iter-v2/opt-20261202-r91'
CACHE = OUT / 'cache'
PREFIX_CACHE = CACHE / 'prefix-inputs'
CHECKPOINT = PREFIX_CACHE / 'minext6_raw_prefix.partial.npz'
FACTORS = ('open30_ret', 'close30_ret', 'close30_vol_share', 'intraday_kurt',
           'signed_amt_imb', 'vwap_close_gap')
WINDOW, INVESTED, BAND_PP = 20, .95, 2.

_bytecode, _cache_dir = sys.dont_write_bytecode, config.CACHE_DIR
sys.dont_write_bytecode, config.CACHE_DIR = True, str(CACHE / 'numba')
try:
    if __package__:
        from . import opt_20261202_r83_minute as r83, opt_20261202_r89_features as r89
        from . import opt_20261202_r90_prep as r90
    else:
        import opt_20261202_r83_minute as r83
        import opt_20261202_r89_features as r89
        import opt_20261202_r90_prep as r90
finally:
    sys.dont_write_bytecode = _bytecode


@njit(nogil=True, cache=True)
def _compute_minext6_day(bars, offsets, selected):
    out = np.full((len(offsets) - 1, 6), np.nan, dtype=np.float32)
    for stock in selected:
        block = bars[offsets[stock]:offsets[stock + 1]].astype(np.float64)
        if len(block) < 200:
            continue
        opened, closed, volume, amount = block[:, 0], block[:, 3], block[:, 4], block[:, 5]
        returns = np.log(closed / opened)
        centered = returns - returns.mean()
        variance = (centered ** 2).mean()
        total_vol, total_amt = volume.sum(), amount.sum()
        out[stock, 0] = np.log(closed[29] / opened[0])
        out[stock, 1] = np.log(closed[-1] / opened[-30])
        if variance > 1e-24:
            out[stock, 3] = (centered ** 4).mean() / (variance * variance) - 3.
        if np.isfinite(total_amt) and total_amt > 0.:
            out[stock, 4] = (amount * np.sign(returns)).sum() / total_amt
        if np.isfinite(total_vol) and total_vol > 0.:
            out[stock, 2] = volume[-30:].sum() / total_vol
            vwap = total_amt / total_vol
            if np.isfinite(vwap) and vwap > 0.:
                out[stock, 5] = closed[-1] / vwap - 1.
    return out


config.CACHE_DIR = _cache_dir
_write_json, _equal = r89._write_json, r89._max_equal_error
_read_json, _signature = r90._read_json, r90._file_signature
_save_npy, _save_npz = r90._save_npy, r90._save_npz
CUTOFF, CUTOFF_IDX = r89.CUTOFF, r90.CUTOFF_IDX
IDENTITY, DAILY, VALID = REPO / r89.IDENTITY, REPO / r89.CENSUS / 'cache', REPO / r89.LINEAR / 'valid.npy'
MIN6 = [REPO / r89.R81 / f'minute-{index}.npy' for index in range(6)]
ADV = r90.CACHE / 'advmin6_ranked.npy'


def write_frozen():
    paths = [IDENTITY, VALID, *(DAILY / f'{name}.npy' for name in ('close', 'open', 'vol')),
             REPO / r89.R81 / 'targets.npz', REPO / r89.CACHE / 'resid6.npy', *MIN6, ADV,
             REPO / r89.OUT / 'frozen.json', r90.OUT / 'frozen.json', r90.OUT / 'paired.csv',
             r90.OUT / 'summary.json', r90.PREFIX_CACHE / 'advmin6_prefix_audit.json',
             *(Path(module.__file__) for module in (r83, r89, r90))]
    before = [_signature(path) for path in paths]
    hashes = {path.relative_to(REPO).as_posix(): r83._sha256(path) for path in paths}
    if before != [_signature(path) for path in paths]:
        raise RuntimeError('An upstream file changed during R91 hashing')
    upstream = _read_json(r90.OUT / 'frozen.json')
    decisions = _read_json(r90.OUT / 'summary.json')['promotion']
    if any(decision['promoted'] for decision in decisions.values()):
        raise ValueError('R90 promotion status differs from the R91 premise')
    pairs = {arm: dict(pure_stock=[ref, 'BASE'], three_asset=[ref, 'E_EQ3']) for arm, ref in
             (('BAG5_ADVMIN', 'BAG5'), ('BAG5_L1', 'BAG5_ADVMIN'), ('MIN12_BAG5', 'BAG5_ADVMIN'))}
    pairs['VOLSCALE'] = dict(pure_stock=['BASE'], three_asset=['BAG5_ADVMIN_static_E_EQ3', 'E_EQ3'])
    spec = dict(round='R91', python=r'D:\anconda3\python.exe', sha256=hashes,
                r90_promotion={arm: False for arm in decisions},
                disclosure='2024 volatility informed VOLSCALE design; 2024 is a known stress test, not an unseen holdout.',
                evaluation=upstream['evaluation'], attainment=upstream['attainment'],
                promotion={**upstream['promotion'], 'comparisons': pairs},
                arms=dict(
                    BAG5_ADVMIN=dict(dimensions=46, features=['Orig27', 'Min6', 'Peer1', 'Resid6', 'AdvMin6'],
                                     loss='squared_error', diagnostic='paired bagging increment vs single-seed ADVMIN'),
                    BAG5_L1=dict(dimensions=46, features_from='BAG5_ADVMIN', loss='absolute_error',
                                 diagnostic_only={'blend': {'BAG5_L1': .5, 'BAG5_ADVMIN': .5}}),
                    MIN12_BAG5=dict(dimensions=52, features_from='BAG5_ADVMIN', append='MinExt6', loss='squared_error'),
                    VOLSCALE=dict(stock_leg='BAG5_ADVMIN', targets='dynamic',
                                  pure_stock_parity=dict(reference='BAG5_ADVMIN', max_abs_error=0.,
                                                         basis='pointwise; parity, not an efficacy uplift gate'))),
                models=dict(HGB=r89.MODEL, bagging={**upstream['arms']['BAG5'], 'combine': 'arithmetic mean'},
                            labels='R81 H20 TailVol; R90 equal-day tail sample weights and 21-session purge'),
                minext6=dict(factors=dict(zip(FACTORS, (
                    'log(c[29]/o[0])', 'log(c[-1]/o[-30])', 'sum(v[-30:])/sum(v)',
                    'mean((r-mean(r))**4)/var**2 - 3; var=mean((r-mean(r))**2), r=log(c/o)',
                    'sum(a*sign(log(c/o)))/sum(a); sign(0)=0', 'c[-1]/(sum(a)/sum(v)) - 1'))),
                    order=list(FACTORS), units='o,c and VWAP: CNY/share; v: shares; a: CNY; factors: dimensionless',
                    source=r83.SOURCE.as_posix(), session='09:30:00 through 15:00:00 inclusive',
                    filter='Keep last (code,trade_time); finite positive OHLCVA; sort by symbol,time; >=200 bars; positive finite daily close and abs(last_close-daily_close)<=max(0.011,0.001*daily_close)',
                    missing='Ineligible rows and invalid denominators are NaN; kurtosis requires var>1e-24; sums used as denominators and VWAP must be positive and finite.',
                    smoothing='Trailing 20 sessions, min_periods=10; rank finite means on valid[t], average ties, (rank-.5)/n-.5; missing ranks 0; float64 computation and float32 storage.'),
                volscale=dict(prices='close as float64 if close>0 and vol>0, else NaN',
                              returns='r[k]=prices[k]/prices[k-1]-1; mkt[u]=mean of finite r[start+u] in valid[u]',
                              rv20='std(mkt[t-20:t], ddof=1)*sqrt(252); require t>=20 and 20 finite values',
                              targets='s=clip(0.32*(0.20/rv20[t]),0.20,0.50); g=n=(0.95-s)/2; [s,g,n,0]',
                              fallback=[INVESTED / 3] * 3 + [0.], cash=.05,
                              rebalance_band_pp=BAND_PP, rebalance='actual vs target: ±2pp',
                              use_fallback_if='rv20 is nonfinite or nonpositive'),
                prefix_audit=dict(date=CUTOFF, cutoff_idx=CUTOFF_IDX, includes_cutoff_day=True,
                                  minext6='Independently re-read raw minute/daily parquet through cutoff; match source SHA-256, NaN masks and raw/smooth/rank exactly.',
                                  volscale='Independently truncate close/vol at start+cutoff and valid at cutoff; match rv20 NaN masks and rv20/targets exactly.',
                                  required_max_abs_error=0., smoke_sample_dates=list(r90.SAMPLE_DATES)))
    path = OUT / 'frozen.json'
    if path.exists():
        previous = _read_json(path)
        previous.pop('timestamp_utc')
        if previous != spec:
            raise RuntimeError(f'Frozen R91 registration or upstream inputs changed: {path}')
    else:
        _write_json(path, dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), **spec))
    return spec


def extract_minext6_day(day, sym_index):
    day = str(day)[:10]
    name = day.replace('-', '') + '.parquet'
    minute, daily = r83.SOURCE / day[:4] / name, r83.SOURCE / '1d_price' / name
    before = [_signature(path) for path in (minute, daily)]
    bars = pd.read_parquet(minute, columns=['code', 'trade_time', *r83.BARS])
    session = bars['trade_time'].between(f'{day} 09:30:00', f'{day} 15:00:00')
    bars = bars.loc[session].drop_duplicates(['code', 'trade_time'], keep='last')
    bars['symbol'] = bars['code'].map(sym_index)
    values = bars[r83.BARS].to_numpy(dtype=np.float64, na_value=np.nan)
    usable = bars['symbol'].notna() & (np.isfinite(values) & (values > 0)).all(axis=1)
    bars = bars.loc[usable].sort_values(['symbol', 'trade_time'])
    values = np.ascontiguousarray(bars[r83.BARS].to_numpy(dtype=np.float64))
    counts = np.bincount(bars['symbol'].to_numpy(dtype=np.intp), minlength=len(sym_index))
    offsets = np.r_[0, counts.cumsum()]
    eligible = np.flatnonzero(counts >= 200)
    ends = offsets[eligible + 1] - 1
    daily_close = pd.read_parquet(daily, columns=['code', 'close']).drop_duplicates('code', keep='last')
    raw = daily_close.set_index('code')['close'].reindex(bars['code'].to_numpy()[ends])
    raw = raw.to_numpy(dtype=np.float64, na_value=np.nan)
    matched = np.isfinite(raw) & (raw > 0) & (np.abs(values[ends, 3] - raw) <= np.maximum(.011, .001 * raw))
    out = _compute_minext6_day(values, offsets, eligible[matched])
    record = dict(day=day, minute_sha256=r83._sha256(minute), daily_sha256=r83._sha256(daily),
                  valid_stocks=int(matched.sum()), max_usable_minutes=int(counts.max(initial=0)),
                  source_signatures=[list(item) for item in before])
    if before != [_signature(path) for path in (minute, daily)]:
        raise RuntimeError(f'{day}: parquet changed during extraction')
    return out, record


def compute_volscale_targets(close, vol, valid, start, cutoff_idx=None):
    """Return (targets, rv20), reading no prices or pool rows beyond the requested prefix."""
    length = len(valid) if cutoff_idx is None else cutoff_idx
    stop, first = start + length, max(0, start - 1)
    if not 0 <= length <= len(valid) or not 0 <= start <= stop <= len(close) or close.shape != vol.shape or valid.shape[1] != close.shape[1]:
        raise ValueError('Invalid VOLSCALE inputs or cutoff')
    close, vol = close[first:stop], vol[first:stop]
    prices = np.where((close > 0) & (vol > 0), close.astype(np.float64), np.nan)
    market, rv20 = np.full(length, np.nan), np.full(length, np.nan)
    targets = np.tile([INVESTED / 3] * 3 + [0.], (length, 1))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for day in range(int(start == 0), length):
            row = start + day - first
            returns = prices[row] / prices[row - 1] - 1.
            eligible = valid[day] & np.isfinite(returns)
            if eligible.any():
                market[day] = returns[eligible].mean()
    for day in range(WINDOW, length):
        past = market[day - WINDOW:day]
        if np.isfinite(past).all():
            rv20[day] = past.std(ddof=1) * np.sqrt(252.)
        if np.isfinite(rv20[day]) and rv20[day] > 0.:
            stock = np.clip(.32 * (.20 / rv20[day]), .20, .50)
            targets[day, :3] = stock, (INVESTED - stock) / 2, (INVESTED - stock) / 2
    return targets, rv20


def _build_volscale(meta, valid):
    close, vol = (np.load(DAILY / f'{name}.npy', mmap_mode='r') for name in ('close', 'vol'))
    start = meta['start']
    targets, rv20 = compute_volscale_targets(close, vol, valid, start)
    stop = start + CUTOFF_IDX
    truncated, truncated_rv = compute_volscale_targets(close[:stop], vol[:stop], valid[:CUTOFF_IDX], start, CUTOFF_IDX)
    errors = dict(targets=_equal(targets[:CUTOFF_IDX], truncated, 'VOLSCALE targets'),
                  rv20=_equal(rv20[:CUTOFF_IDX], truncated_rv, 'VOLSCALE rv20'))
    _save_npy(CACHE / 'volscale_targets.npy', targets)
    _save_npy(CACHE / 'volscale_rv20.npy', rv20)
    _save_npz(PREFIX_CACHE / 'volscale_prefix.npz', targets=truncated, rv20=truncated_rv,
              cutoff=CUTOFF, cutoff_idx=CUTOFF_IDX)
    print(f'VOLSCALE {targets.shape}: prefix errors={errors}', flush=True)


def _current_signatures(day):
    name = day.replace('-', '') + '.parquet'
    return [list(_signature(path)) for path in (r83.SOURCE / day[:4] / name, r83.SOURCE / '1d_price' / name)]


def _build_raw(pool, extract, dates, shape, version):
    raw, records, offset = np.empty(shape, dtype=np.float32), [], 0
    for year in r83.YEARS:
        days = [day for day in dates if day.startswith(str(year))]
        rows = raw[offset:offset + len(days)]
        path, meta_path = CACHE / f'minext-{year}.npy', CACHE / f'minext-{year}.meta.json'
        saved = _read_json(meta_path) if path.is_file() and meta_path.is_file() else {}
        daily = saved.get('days', [])
        if saved.get('version') == version and [item['day'] for item in daily] == days and all(
                item['source_signatures'] == _current_signatures(item['day']) for item in daily):
            archived = np.load(path, mmap_mode='r')
            if archived.shape != rows.shape or archived.dtype != rows.dtype:
                raise ValueError(f'Invalid yearly MinExt6 cache: {path}')
            rows[:] = archived
            del archived
        else:
            daily = []
            for index, (row, record) in enumerate(pool.map(extract, days)):
                rows[index] = row
                daily.append(record)
            _save_npy(path, rows)
            _write_json(meta_path, dict(version=version, days=daily))
        records.extend(daily)
        offset += len(days)
        print(f'MinExt6 {year}: {len(days)} sessions ready', flush=True)
    if offset != len(dates):
        raise ValueError('Calendar contains sessions outside the ten extraction years')
    return raw, records


def _correlations(ranked, valid):
    min6 = [np.load(path, mmap_mode='r') for path in MIN6]
    adv = np.load(ADV, mmap_mode='r')
    if adv.shape != ranked.shape or any(channel.shape != valid.shape for channel in min6):
        raise ValueError('Archived minute rank shape mismatch')
    daily = np.full((len(valid), 6, 12), np.nan)
    for index, mask in enumerate(valid):
        if mask.sum() < 2:
            continue
        values = np.column_stack((ranked[index, mask], *(channel[index, mask] for channel in min6), adv[index, mask]))
        ranks = rankdata(values, axis=0, method='average') - (len(values) + 1) / 2
        norms = np.linalg.norm(ranks, axis=0)
        normalized = np.divide(ranks, norms, out=np.full_like(ranks, np.nan), where=norms > 0)
        daily[index] = normalized[:, :6].T @ normalized[:, 6:]
    output = dict(rows=list(FACTORS), method='Daily Spearman on valid pool of stored ranks; exclude undefined constant pairs')
    for name, columns, block in (('Min6', list(range(6)), daily[:, :, :6]), ('AdvMin6', list(r83.FACTORS), daily[:, :, 6:])):
        series = [[pair[np.isfinite(pair)] for pair in row] for row in block.transpose(1, 2, 0)]
        output[name] = dict(columns=columns, days=[[len(pair) for pair in row] for row in series],
                            **{stat: [[float(fn(pair)) if len(pair) else None for pair in row] for row in series]
                               for stat, fn in (('mean', np.mean), ('median', np.median))})
    _write_json(CACHE / 'minext6_correlations.json', output)


def _audit_prefix(pool, extract, records, raw, smooth, ranked, valid, version):
    records = records[:CUTOFF_IDX]
    dates = [item['day'] for item in records]
    rebuilt, done = np.empty_like(raw[:CUTOFF_IDX]), 0
    token = json.dumps([version, records], sort_keys=True, separators=(',', ':'))
    if CHECKPOINT.is_file():
        with np.load(CHECKPOINT) as checkpoint:
            if checkpoint['token'].item() == token:
                saved = checkpoint['raw']
                if saved.dtype != rebuilt.dtype or saved.shape[1:] != rebuilt.shape[1:] or len(saved) > len(rebuilt):
                    raise ValueError('Invalid MinExt6 prefix checkpoint')
                done = len(saved)
                rebuilt[:done] = saved
    while done < len(dates):
        stop = min(done + 32, len(dates))
        for row, record in pool.map(extract, dates[done:stop]):
            if record != records[done]:
                raise AssertionError(f'{record["day"]}: independent parquet metadata differs')
            rebuilt[done] = row
            done += 1
        _save_npz(CHECKPOINT, raw=rebuilt[:done], token=token)
        print(f'MinExt6 independent prefix: {done}/{len(dates)}', flush=True)
    prefix_smooth, prefix_rank = r90._smooth_and_rank(rebuilt, valid[:len(dates)])
    errors = {name: _equal(expected[:len(dates)], actual, f'MinExt6 prefix {name}') for name, expected, actual in
              (('raw', raw, rebuilt), ('smooth', smooth, prefix_smooth), ('rank', ranked, prefix_rank))}
    _save_npy(PREFIX_CACHE / 'minext6_prefix_ranked.npy', prefix_rank)
    _write_json(PREFIX_CACHE / 'minext6_prefix_audit.json', dict(status='passed', mode='full_prefix', cutoff=CUTOFF,
                cutoff_idx=len(dates), shape=list(rebuilt.shape), dtype='float32', first_date=dates[0], last_date=dates[-1],
                verified_parquet_sha256=2 * len(dates), missing_masks_equal=True, max_abs_errors=errors))
    CHECKPOINT.unlink(missing_ok=True)
    print(f'MinExt6 prefix: {errors}', flush=True)


def _test_synthetic():
    bars = np.full((200, 6), 10., dtype=np.float64)
    bars[:, 4] = np.arange(1., 201.)
    bars[:, 5] = 9. * bars[:, 4]
    bars[::3, 3], bars[1::3, 3] = 11., 9.
    bars[[0, 170], 0] = [8., 12.]
    returns = np.log(bars[:, 3] / bars[:, 0])
    centered = returns - returns.mean()
    offsets, selected = np.array([0, 200]), np.array([0])
    actual = _compute_minext6_day(bars, offsets, selected)[0]
    np.testing.assert_allclose(actual, [np.log(bars[29, 3] / 8.), np.log(bars[-1, 3] / 12.), sum(bars[-30:, 4]) / sum(bars[:, 4]),
                                       np.mean(centered ** 4) / np.var(returns) ** 2 - 3.,
                                       np.average(np.sign(returns), weights=bars[:, 5]), bars[-1, 3] / 9. - 1.], rtol=1e-6)
    bars[:, 0], bars[:, 3:6] = 10., [10., 0., 0.]
    np.testing.assert_equal(_compute_minext6_day(bars, offsets, selected)[0], [0., 0., *([np.nan] * 4)])
    assert np.isnan(_compute_minext6_day(bars, np.array([0, 199]), selected)).all()
    raw = np.tile(np.array([1., 1., 3., 4., np.nan], dtype=np.float32)[None, :, None], (21, 1, 6))
    raw[20, 0] = 21.
    valid = np.tile([True, True, True, False, True], (21, 1))
    smooth, ranks = r90._smooth_and_rank(raw, valid)
    assert smooth.dtype == ranks.dtype == np.float32 and np.isnan(smooth[:9]).all() and not ranks[:9].any()
    np.testing.assert_allclose(ranks[9, :, 0], [-1/6, -1/6, 1/3, 0., 0.])
    np.testing.assert_equal(smooth[20, :, 0], [2., 1., 3., 4., np.nan])
    returns = np.resize([-.01, .02], 32)
    close = np.r_[100., 100. * np.cumprod(1. + returns)][:, None]
    vol, valid = np.ones_like(close), np.ones((32, 1), dtype=bool)
    targets, rv20 = compute_volscale_targets(close, vol, valid, 1)
    expected = returns[:20].std(ddof=1) * np.sqrt(252.)
    np.testing.assert_allclose(rv20[20], expected)
    stock = np.clip(.32 * (.20 / expected), .20, .50)
    np.testing.assert_allclose(targets[20], [stock, (.95-stock)/2, (.95-stock)/2, 0.])
    fallback = np.array([.95/3, .95/3, .95/3, 0.])
    assert np.isnan(rv20[:20]).all() and np.all(targets[:20] == fallback)
    for full, truncated in zip((targets, rv20), compute_volscale_targets(close[:24], vol[:24], valid[:23], 1, 23)):
        _equal(full[:23], truncated, 'synthetic VOLSCALE prefix')
    altered = close.copy()
    altered[21] *= 2.
    _, changed_rv = compute_volscale_targets(altered, vol, valid, 1)
    _equal(rv20[:21], changed_rv[:21], 'same-day shock has no effect')
    assert changed_rv[21] != rv20[21]
    vol[21] = 0.
    missing, missing_rv = compute_volscale_targets(close, vol, valid, 1)
    assert np.isnan(missing_rv[21:]).all() and np.all(missing[21:] == fallback)
    flat, flat_rv = compute_volscale_targets(np.ones_like(close), np.ones_like(vol), valid, 1)
    assert np.all(flat_rv[20:] == 0.) and np.all(flat == fallback)


def main():
    started = time.perf_counter()
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--build-all', action='store_true')
    args = cli.parse_args()
    spec = write_frozen()
    print(f'R91 frozen: {len(spec["sha256"])} upstream SHA-256 inputs', flush=True)
    meta, dates = r90._identity()
    valid = np.load(VALID, mmap_mode='r')
    if valid.shape != r90.SHAPE[:2] or valid.dtype != np.bool_:
        raise ValueError('Unexpected valid pool shape or dtype')
    extract = partial(extract_minext6_day, sym_index={symbol: index for index, symbol in enumerate(meta['symbols'])})
    with ThreadPoolExecutor(max_workers=8) as pool:
        if args.smoke:
            _test_synthetic()
            print('Synthetic MinExt6, smoothing/ranking and VOLSCALE tests passed', flush=True)
            samples = pool.map(extract, r90.SAMPLE_DATES)
            _build_volscale(meta, valid)
            for values, record in samples:
                present = np.isfinite(values)
                count = record['valid_stocks']
                mandatory = present[:, [0, 1, 2, 4, 5]]
                assert np.all(mandatory.sum(axis=0) == count) and np.array_equal(mandatory.any(axis=1), mandatory.all(axis=1)), (record, present.sum(axis=0))
                assert not np.any(present[:, 3] & ~present[:, 0])
                if count == 0:
                    assert record['max_usable_minutes'] < 200, record
                    print(f'{record["day"]}: 0 valid stocks; max usable minutes={record["max_usable_minutes"]} < 200', flush=True)
                    continue
                assert np.all((values[present[:, 2], 2] > 0.) & (values[present[:, 2], 2] < 1.))
                assert np.all(values[present[:, 3], 3] >= -2.000001) and np.all(np.abs(values[present[:, 4], 4]) <= 1.)
                assert np.all(values[present[:, 5], 5] > -1.)
                quantiles = [np.quantile(values[mask, index], [.01, .5, .99]).round(6).tolist() if mask.any() else None
                             for index, mask in enumerate(present.T)]
                print(f'{record["day"]}: {count} valid stocks; finite={present.sum(axis=0).tolist()}; '
                      f'p01/p50/p99 in factor order={quantiles}', flush=True)
        else:
            version = [spec['sha256'][IDENTITY.relative_to(REPO).as_posix()], r83._sha256(Path(__file__))]
            raw, records = _build_raw(pool, extract, dates, r90.SHAPE, version)
            smooth, ranked = r90._smooth_and_rank(raw, valid)
            _save_npy(CACHE / 'minext6_smooth.npy', smooth)
            _save_npy(CACHE / 'minext6_ranked.npy', ranked)
            _correlations(ranked, valid)
            _audit_prefix(pool, extract, records, raw, smooth, ranked, valid, version)
    print(f'R91 passed in {time.perf_counter() - started:.2f}s', flush=True)


if __name__ == '__main__':
    main()
