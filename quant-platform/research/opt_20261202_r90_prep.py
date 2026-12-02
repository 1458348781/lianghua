"""Freeze R90 and prepare multi-horizon TailVol and AdvMin6 inputs."""

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from numba import config as numba_config


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'reports/iter-v2/opt-20261202-r90'
CACHE = OUT / 'cache'
PREFIX_CACHE = CACHE / 'prefix-inputs'
CHECKPOINT = PREFIX_CACHE / 'advmin6_raw_prefix.partial.npz'
YEARS = range(2016, 2026)
PREDICTION_YEARS = range(2018, 2026)
HORIZONS = (10, 20, 40)
SAMPLE_DATES = ('2016-01-04', '2018-01-02', '2020-01-02', '2021-06-29', '2021-06-30')
CUTOFF_IDX = 1336
SHAPE = (2430, 5432, 6)
SHA256 = re.compile(r'[0-9a-f]{64}')

# Keep imported bytecode and the R83 Numba dispatcher from writing to upstream directories.
_old_bytecode, _old_numba_cache = sys.dont_write_bytecode, numba_config.CACHE_DIR
try:
    sys.dont_write_bytecode = True
    numba_config.CACHE_DIR = str(CACHE / 'numba')
    if __package__:
        from . import opt_20261202_r83_minute as r83
        from . import opt_20261202_r89_features as r89
    else:
        import opt_20261202_r83_minute as r83
        import opt_20261202_r89_features as r89
finally:
    sys.dont_write_bytecode, numba_config.CACHE_DIR = _old_bytecode, _old_numba_cache

_atomic, _write_json = r89._atomic, r89._write_json
_centered_rank, _max_equal_error = r89._centered_rank, r89._max_equal_error
CUTOFF = r89.CUTOFF


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _save_npy(path, values):
    _atomic(path, lambda stream: np.save(stream, values, allow_pickle=False))


def _save_npz(path, **values):
    _atomic(path, lambda stream: np.savez(stream, **values))


def _identity():
    meta = _read_json(REPO / r89.IDENTITY)
    dates = meta['calendar'][meta['start']:]
    if (len(dates), len(meta['symbols'])) != SHAPE[:2] or dates[CUTOFF_IDX - 1] != CUTOFF:
        raise ValueError('The frozen calendar or symbol universe has changed')
    return meta, dates


def _year_paths(year):
    stem = r83.CACHE / f'advmin-{year}'
    return stem.with_suffix('.npy'), stem.with_suffix('.meta.json')


def _file_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_frozen():
    """Write the immutable R90 experiment registration and hash its upstream inputs."""
    meta, _ = _identity()
    r89_out = REPO / r89.OUT
    add6 = r89_out / 'cache/A_ADD6'
    reference_path = r89_out / 'paired.csv'
    upstream_registration = r89_out / 'frozen.json'
    paths = [REPO / r89.IDENTITY, REPO / r89.LINEAR / 'valid.npy',
             *(REPO / r89.CENSUS / 'cache' / f'{key}.npy' for key in ('open', 'close')),
             REPO / r89.R81 / 'targets.npz', Path(r83.__file__), Path(r89.__file__),
             upstream_registration, reference_path, add6.parent / 'resid6.npy',
             *(add6 / f'{kind}-{year}.{suffix}' for year in PREDICTION_YEARS
               for kind, suffix in (('prediction', 'npz'), ('model', 'joblib'))),
             r83.CACHE / 'advmin-manifest.json',
             *(path for year in YEARS for path in _year_paths(year))]
    signatures = {path: _file_signature(path) for path in paths}
    hashes = {path.relative_to(REPO).as_posix(): _file_sha256(path) for path in paths}
    if any(_file_signature(path) != signature for path, signature in signatures.items()):
        raise RuntimeError('An upstream input changed while hashing the R90 registration')

    upstream = _read_json(upstream_registration)
    promotion = dict(upstream['promotion'], require_both_references=True,
                     comparisons={
                         'pure_stock': ['BASE', 'A_ADD6'],
                         'three_asset': ['E_EQ3', 'A_ADD6'],
                     }, require_all_paired_gates_for_each_comparison=True)
    promotion['three_asset'] = dict(promotion['three_asset'],
                                     drawdown_is_positive_magnitude=True)
    spec = dict(
        round='R90', python=r'D:\anconda3\python.exe', sha256=hashes,
        upstream_data_version=meta['data_version'], upstream_code_version=meta['code_version'],
        references=dict(
            source=reference_path.relative_to(REPO).as_posix(),
            BASE=dict(pure_stock='R89 BASE / R77_A3_full', three_asset='E_EQ3'),
            E_EQ3=dict(archive_arm='BASE', axis='three_asset',
                       **upstream['evaluation']['axes']['three_asset']),
            A_ADD6=dict(archive_arm='A_ADD6', axes=['pure_stock', 'three_asset'],
                        model_prediction_dir=add6.relative_to(REPO).as_posix())),
        models=dict(HGB=dict(class_name='HistGradientBoostingRegressor', **r89.MODEL)),
        arms=dict(
            MULTIH=dict(reference='A_ADD6', label='TailVol', expanding_training=True,
                        horizons={f'H{h}': dict(horizon=h, entry_offset=1, exit_offset=h + 1,
                                               purge_sessions=h + 1) for h in HORIZONS},
                        exclusive_training_stop='first prediction session index minus purge_sessions',
                        last_training_exit='strictly before first prediction session'),
            ADVMIN=dict(reference='A_ADD6', feature_block='AdvMin6', factors=list(r83.FACTORS),
                        smooth_window=20, min_periods=10, missing_rank=0.),
            BAG5=dict(reference='A_ADD6', model='HGB', n_models=5, seeds=list(range(5)),
                      seed_parameter='random_state', max_features=.7),
            TILT_ADD6=dict(reference='A_ADD6', stock_signals='A_ADD6',
                           weights=dict(stock=.45, nasdaq=.25, gold=.25, cash=.05),
                           nasdaq_symbol='513100', gold_symbol='518880', rebalance_band_pp=2.)),
        evaluation=upstream['evaluation'], promotion=promotion,
        attainment=dict(axis='three_asset', period='2018-2025', cost_multiplier=2.,
                        min_median_net_cagr_pct=30., max_drawdown_pct_each_phase=15.,
                        required_phases=20, total_phases=20, require_both=True),
        labels=dict(
            entry='open[T+1]', exit='close[T+horizon+1]', purge='horizon+1',
            sample_std='float32, ddof=1, 20 consecutive simple returns on positive closes',
            floor='10th percentile of finite std among valid names; floor and own std must be positive',
            rank='float32 centered average rank on eligible names; all other entries NaN',
            required_r81_h20_max_abs_error=0.),
        prefix_audit=dict(
            date=CUTOFF, cutoff_idx=CUTOFF_IDX, includes_cutoff_day=True,
            label_training_rows={f'H{h}': CUTOFF_IDX - h - 1 for h in (10, 40)},
            advmin6=dict(required=True, source=r83.SOURCE.as_posix(), independent=True,
                         extractor='r83_minute.extract_day',
                         raw_source_sha256='minute_sha256 and daily_sha256 in the hashed R83 yearly metadata',
                         max_source_date=CUTOFF, stages=['raw', 'smooth', 'rank'],
                         exact_missing_masks=True, required_max_abs_error=0.,
                         smoke_sample_dates=list(SAMPLE_DATES))))
    path = OUT / 'frozen.json'
    if path.exists():
        previous = _read_json(path)
        previous.pop('timestamp_utc')
        if previous != spec:
            raise RuntimeError(f'Frozen R90 registration or inputs changed: {path}')
    else:
        _write_json(path, dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), **spec))
    return spec


def _tailvol_horizons(meta, data, valid, horizons, end_len=None):
    valid = np.asarray(valid)
    days = len(valid) if end_len is None else end_len
    if (valid.ndim != 2 or valid.dtype != np.bool_
            or not isinstance(days, (int, np.integer)) or not 0 <= days <= len(valid)
            or any(not isinstance(h, (int, np.integer)) or h <= 0 for h in horizons)):
        raise ValueError('TailVol requires a 2-D boolean mask, positive horizons and a valid cut length')
    start, symbols = meta['start'], valid.shape[1]
    stop = start + days
    prices, opens = data['close'][:stop], data['open'][:stop]
    if start < 0 or prices.shape != (stop, symbols) or opens.shape != prices.shape:
        raise ValueError('TailVol open/close arrays do not align with start, dates and valid')

    ranked = {h: np.full((days, symbols), np.nan, dtype=np.float32) for h in horizons}
    if days <= min(horizons) + 1:
        return ranked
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

    for day in range(days - min(horizons) - 1):
        deviation = std[day]
        eligible = valid[day] & np.isfinite(deviation)
        if not eligible.any():
            continue
        floor = np.percentile(deviation[eligible], 10)
        if not np.isfinite(floor) or floor <= 0:
            continue
        entry = opens[start + day + 1]
        eligible &= (deviation > 0) & (entry > 0)
        for horizon, target in ranked.items():
            exit_row = day + horizon + 1
            if exit_row < days:
                exit_price = prices[start + exit_row]
                ids = eligible & (exit_price > 0)
                if ids.any():
                    score = (exit_price[ids] / entry[ids] - 1) / np.maximum(deviation[ids], floor)
                    target[day, ids] = _centered_rank(score)
    return ranked


def compute_tailvol_horizon(meta, data, valid, horizon, end_len=None):
    """Rank T+1 open to T+(horizon+1) close returns, with a strict horizon+1 purge."""
    return _tailvol_horizons(meta, data, valid, (horizon,), end_len)[horizon]


def _build_targets(meta, valid):
    data = {key: np.load(REPO / r89.CENSUS / 'cache' / f'{key}.npy', mmap_mode='r')
            for key in ('open', 'close')}
    full = _tailvol_horizons(meta, data, valid, HORIZONS)
    with np.load(REPO / r89.R81 / 'targets.npz', allow_pickle=False) as archive:
        tail = archive['tail']
    if tail.dtype != np.float32 or not np.isfinite(tail).any():
        raise ValueError('Unexpected R81 TailVol archive')
    h20_error = _max_equal_error(tail, full.pop(20), 'R81 H20 TailVol')
    data_prefix = {key: array[:meta['start'] + CUTOFF_IDX] for key, array in data.items()}
    prefix = _tailvol_horizons(meta, data_prefix, valid[:CUTOFF_IDX], (10, 40))
    errors = {}
    for horizon in (10, 40):
        purge = horizon + 1
        if not (np.isnan(full[horizon][-purge:]).all() and np.isnan(prefix[horizon][-purge:]).all()):
            raise AssertionError(f'H{horizon} purge rows must all be NaN')
        errors[horizon] = _max_equal_error(full[horizon][:CUTOFF_IDX - purge],
                                          prefix[horizon][:-purge], f'prefix H{horizon} TailVol')
    _save_npz(CACHE / 'targets_h10_h40.npz', tail_h10=full[10], tail_h40=full[40])
    _save_npz(PREFIX_CACHE / 'targets_h10_h40_prefix.npz', tail_h10=prefix[10], tail_h40=prefix[40])
    print(f'TailVol: H20 vs R81={h20_error:.1f}; H10/H40 prefix={errors}; purge=11/21/41', flush=True)


def _advmin_archive(dates, valid):
    meta, identity_dates = _identity()
    dates = np.asarray(dates, dtype='U10').tolist()
    valid = np.asarray(valid)
    symbols = meta['symbols']
    manifest = _read_json(r83.CACHE / 'advmin-manifest.json')
    if (dates != identity_dates or manifest['dates'] != identity_dates or manifest['symbols'] != symbols
            or manifest['factors'] != list(r83.FACTORS) or manifest['years'] != list(YEARS)
            or valid.shape != SHAPE[:2] or valid.dtype != np.bool_):
        raise ValueError('R83 manifest, R90 dates/valid, or identity axis order differs')

    raw = np.empty(SHAPE, dtype=np.float32)
    records = []
    for year in YEARS:
        data_path, meta_path = _year_paths(year)
        year_dates = [day for day in dates if day[:4] == str(year)]
        year_records = _read_json(meta_path)['days']
        block = np.load(data_path, mmap_mode='r', allow_pickle=False)
        if ([record['day'] for record in year_records] != year_dates
                or block.shape != (len(year_dates), *SHAPE[1:]) or block.dtype != np.float32):
            raise ValueError(f'R83 raw cache dates, shape or dtype differ: {year}')
        support = np.isfinite(block[:, :, 3])  # Drawdown and Amihud exist for every extracted name.
        if (not np.array_equal(support.sum(axis=1), [r['valid_stocks'] for r in year_records])
                or not np.array_equal(support, np.isfinite(block[:, :, 5]))
                or np.any(np.isfinite(block) & ~support[:, :, None]) or np.isinf(block).any()
                or np.any(np.abs(block[:, :, (1, 3)]) > 1)
                or np.any(block[:, :, 5] < 0)
                or any(not SHA256.fullmatch(record[key]) for record in year_records
                       for key in ('minute_sha256', 'daily_sha256'))):
            raise ValueError(f'R83 cache does not match the raw extraction metadata: {year}')
        first = len(records)
        raw[first:first + len(block)] = block
        records.extend(year_records)
    return raw, records, symbols


def _smooth_and_rank(raw, valid):
    smooth = np.empty_like(raw)
    ranked = np.zeros_like(raw)
    for factor in range(raw.shape[2]):
        means = pd.DataFrame(raw[:, :, factor]).rolling(20, min_periods=10).mean()
        smooth[:, :, factor] = means.to_numpy(dtype=np.float32)
        # R83 ranks the float64 rolling means before storing float32 ranks.
        for day, row in enumerate(means.to_numpy()):
            selected = valid[day] & np.isfinite(row)
            if selected.any():
                ranked[day, selected, factor] = _centered_rank(row[selected])
    return smooth, ranked


def _save_advmin_full(raw, valid):
    smooth, ranked = _smooth_and_rank(raw, valid)
    _save_npy(CACHE / 'advmin6_smooth.npy', smooth)
    _save_npy(CACHE / 'advmin6_ranked.npy', ranked)
    return ranked


def build_advmin6_full(dates, valid):
    """Validate the full R83 raw archive, smooth it once, and cache R83-compatible ranks."""
    raw, _, _ = _advmin_archive(dates, valid)
    return _save_advmin_full(raw, valid)


def _source_signature(day):
    name = day.replace('-', '') + '.parquet'
    return [_file_signature(path) for path in
            (r83.SOURCE / day[:4] / name, r83.SOURCE / '1d_price' / name)]


def _extract_checked(index, records, sym_index, reference):
    record = records[index]
    day = record['day']
    before = _source_signature(day)
    raw, actual = r83.extract_day(day, sym_index)
    if actual != record or _source_signature(day) != before or raw.dtype != np.float32:
        raise AssertionError(f'{day}: parquet SHA-256, extraction metadata or dtype differs from R83')
    _max_equal_error(reference[index:index + 1], raw[None], f'{day} raw AdvMin6')
    return raw, actual, [list(signature) for signature in before]


def _rebuild_raw_prefix(extract, dates, records, reference, workers):
    raw = np.empty_like(reference)
    source_signatures = []
    if CHECKPOINT.is_file():
        with np.load(CHECKPOINT, allow_pickle=False) as saved:
            prior = saved['raw']
            source_signatures = json.loads(saved['source_signatures'].item())
            completed = len(source_signatures)
            if (not 0 < completed <= len(dates) or prior.dtype != np.float32
                    or prior.shape != raw[:completed].shape or saved['dates'].tolist() != dates[:completed]
                    or json.loads(saved['records'].item()) != records[:completed]):
                raise ValueError(f'Checkpoint is not aligned with the R83 archive: {CHECKPOINT}')
            _max_equal_error(reference[:completed], prior, 'resumed raw AdvMin6')
            for day, expected in zip(dates[:completed], source_signatures):
                if [list(signature) for signature in _source_signature(day)] != expected:
                    raise RuntimeError(f'{day}: a parquet source changed since the checkpoint')
            raw[:completed] = prior
            del prior
        print(f'AdvMin6 prefix resumed: {completed}/{len(dates)}', flush=True)

    saved_count = len(source_signatures)

    def checkpoint():
        count = len(source_signatures)
        _save_npz(CHECKPOINT, raw=raw[:count], dates=np.asarray(dates[:count]),
                  records=json.dumps(records[:count]), source_signatures=json.dumps(source_signatures))
        print(f'AdvMin6 prefix checkpoint: {count}/{len(dates)}', flush=True)
        return count

    # Bound submitted work so failure or Ctrl+C cannot leave a full queue of parquet reads.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for first in range(saved_count, len(dates), workers):
                indices = range(first, min(first + workers, len(dates)))
                for index, (row, _, signatures) in zip(indices, pool.map(extract, indices)):
                    raw[index] = row
                    source_signatures.append(signatures)
                if len(source_signatures) - saved_count >= 32:
                    saved_count = checkpoint()
        finally:
            if len(source_signatures) > saved_count:
                checkpoint()
    return raw


def rebuild_advmin6_prefix(dates, valid, cutoff_idx, max_days=None, workers=8):
    """Independently extract the cutoff prefix. A limited run checks representative raw rows."""
    if cutoff_idx != CUTOFF_IDX or not isinstance(workers, int) or workers < 1:
        raise ValueError(f'Expected cutoff_idx={CUTOFF_IDX} and workers >= 1')
    if max_days is not None and (not isinstance(max_days, int) or not 1 <= max_days <= cutoff_idx):
        raise ValueError(f'max_days must be between 1 and {cutoff_idx}')
    dates = np.asarray(dates, dtype='U10').tolist()
    raw, records, symbols = _advmin_archive(dates, valid)
    prefix_dates = dates[:cutoff_idx]
    reference = raw[:cutoff_idx]
    extract = partial(_extract_checked, records=records[:cutoff_idx],
                      sym_index={code: i for i, code in enumerate(symbols)}, reference=reference)

    if max_days is not None:
        representative = [prefix_dates.index(day) for day in SAMPLE_DATES]
        if max_days > len(representative):
            other_days = (index for index in range(cutoff_idx) if index not in representative)
            representative += [next(other_days) for _ in range(max_days - len(representative))]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            sampled = [record for _, record, _ in pool.map(extract, sorted(representative[:max_days]))]
        return dict(status='passed', mode='raw_sample', days=len(sampled), sampled=sampled,
                    raw_max_abs_error=0.)

    smooth_path, rank_path = CACHE / 'advmin6_smooth.npy', CACHE / 'advmin6_ranked.npy'
    if not (smooth_path.is_file() and rank_path.is_file()):
        _save_advmin_full(raw, valid)
    full_smooth, full_rank = (np.load(path, mmap_mode='r', allow_pickle=False)
                              for path in (smooth_path, rank_path))
    if any(array.shape != SHAPE or array.dtype != np.float32 for array in (full_smooth, full_rank)):
        raise ValueError('Full AdvMin6 smooth/ranked cache has the wrong shape or dtype')

    rebuilt = _rebuild_raw_prefix(extract, prefix_dates, records, reference, workers)
    smooth, ranked = _smooth_and_rank(rebuilt, valid[:cutoff_idx])
    errors = dict(raw=_max_equal_error(reference, rebuilt, 'AdvMin6 prefix raw'),
                  smooth=_max_equal_error(full_smooth[:cutoff_idx], smooth, 'AdvMin6 prefix smooth'),
                  rank=_max_equal_error(full_rank[:cutoff_idx], ranked, 'AdvMin6 prefix rank'))
    audit = dict(status='passed', mode='full_prefix', cutoff=CUTOFF, cutoff_idx=cutoff_idx,
                 first_date=prefix_dates[0], last_date=prefix_dates[-1], shape=list(rebuilt.shape),
                 dtype='float32', source=r83.SOURCE.as_posix(), verified_parquet_sha256=2 * cutoff_idx,
                 missing_masks_equal=True, max_abs_errors=errors)
    _save_npy(PREFIX_CACHE / 'advmin6_prefix_ranked.npy', ranked)
    _write_json(PREFIX_CACHE / 'advmin6_prefix_audit.json', audit)
    CHECKPOINT.unlink(missing_ok=True)
    return audit


def _test_tailvol():
    start, days, cut, signal = 25, 83, 65, 3
    index = np.arange(start + days)
    close = np.repeat((100 + .1 * index + 2 * np.sin(index))[:, None], 5, axis=1).astype(np.float32)
    opens = np.full_like(close, 100.)
    valid = np.ones((days, 5), dtype=bool)
    row = start + signal
    opens[row + 1] = [100, 50, 200, 100, 0]
    opens[row + 2] = [50, 200, 100, 100, 100]
    valid[signal, 3] = False
    for horizon in (10, 40):
        close[row + horizon] = [90, 44, 250, 100, 100]
        close[row + horizon + 1] = [110, 75, 190, 100, 100]
    data, meta = dict(close=close, open=opens), dict(start=start)
    for horizon in (10, 40):
        purge = horizon + 1
        full = compute_tailvol_horizon(meta, data, valid, horizon)
        prefix_data = {key: value[:start + cut].copy() for key, value in data.items()}
        prefix = compute_tailvol_horizon(meta, prefix_data, valid[:cut], horizon)
        np.testing.assert_array_equal(full[signal], np.array([0, 1/3, -1/3, np.nan, np.nan], np.float32))
        _max_equal_error(full[:cut - purge], prefix[:-purge], f'synthetic H{horizon} prefix')
        np.testing.assert_array_equal(compute_tailvol_horizon(meta, data, valid, horizon, end_len=cut), prefix)
        assert np.isnan(full[-purge:]).all() and np.isnan(prefix[-purge:]).all()
        assert np.isfinite(full[-purge - 1]).any() and np.isfinite(prefix[-purge - 1]).any()


def _test_advmin():
    raw = np.ones((23, 5, 6), dtype=np.float32)
    raw[0, 0] = np.nextafter(np.float32(1), np.float32(2))
    raw[0, 2] = np.nan
    raw[:, 3] = 3.
    raw[:, 4] = np.nan
    valid = np.ones(raw.shape[:2], dtype=bool)
    valid[9, 3] = False
    smooth, ranked = _smooth_and_rank(raw, valid)
    assert np.isnan(smooth[:9]).all() and not ranked[:9].any()
    np.testing.assert_array_equal(smooth[9, :, 0], [1., 1., np.nan, 3., np.nan])
    np.testing.assert_array_equal(ranked[9, :, 0], [.25, -.25, 0., 0., 0.])
    np.testing.assert_array_equal(ranked[20, :, 0], [-.125, -.125, -.125, .375, 0.])
    prefix_smooth, prefix_rank = _smooth_and_rank(raw[:16], valid[:16])
    _max_equal_error(smooth[:16], prefix_smooth, 'synthetic AdvMin6 smooth')
    _max_equal_error(ranked[:16], prefix_rank, 'synthetic AdvMin6 rank')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--smoke', action='store_true', help='Prepare all full caches and check five source days')
    modes.add_argument('--full-prefix', action='store_true', help='Resume or run the full independent prefix audit')
    args = parser.parse_args()
    started = time.perf_counter()
    frozen = write_frozen()
    print(f"R90 frozen: {len(frozen['sha256'])} upstream SHA-256 inputs", flush=True)
    meta, dates = _identity()
    valid = np.load(REPO / r89.LINEAR / 'valid.npy', mmap_mode='r', allow_pickle=False)
    if args.smoke:
        _test_tailvol()
        _test_advmin()
        print('Synthetic tests passed: TailVol endpoints/purge/prefix and AdvMin6 smoothing/ranks', flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            sample = pool.submit(rebuild_advmin6_prefix, dates, valid, CUTOFF_IDX, max_days=5)
            targets = pool.submit(_build_targets, meta, valid)
            ranked = build_advmin6_full(dates, valid)
            print(f'AdvMin6 ranked: {ranked.shape} {ranked.dtype}', flush=True)
            targets.result()
            audit = sample.result()
        for record in audit['sampled']:
            print(f"AdvMin6 {record['day']}: raw=0.0, source SHA-256 match, "
                  f"{record['valid_stocks']} extracted stocks", flush=True)
    else:
        audit = rebuild_advmin6_prefix(dates, valid, CUTOFF_IDX)
        print(f"AdvMin6 {audit['cutoff_idx']}-day prefix: {audit['max_abs_errors']}", flush=True)
    print(f'R90 passed in {time.perf_counter() - started:.2f}s', flush=True)


if __name__ == '__main__':
    main()
