"""R84 input registration, downside labels and deterministic ListNet."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from torch import nn

OUT = Path('reports/iter-v2/opt-20261202-r84')
CACHE = OUT / 'cache'
ROOT = OUT.parent
R81_CACHE = ROOT / 'opt-20261202-r81/cache'
R82 = ROOT / 'opt-20261202-r82'
R83 = ROOT / 'opt-20261202-r83'
OMT = R82 / 'cache/A_OMT'
CENSUS = ROOT / 'factor-census'
LINEAR = ROOT / 'regularized-factor/cache'
EXECUTION = ROOT / 'target-return/cache'
PREFIX = ROOT / 'opt-20261202/prefix-audit-20210630'
YEARS = tuple(range(2018, 2026))
SEED, HORIZON, TOP, EPOCHS = 84, 20, 12, 4
PURGE = HORIZON + 1
FEATURES, ORDER_WIDTH, MISSING_RANK = 33, 120, 32767
CUTOFF = '2021-06-30'
OPTIMIZER = dict(lr=1e-3, weight_decay=1e-2)
M1_HGB = dict(max_iter=150, max_leaf_nodes=15, max_depth=4, learning_rate=.04,
              min_samples_leaf=500, l2_regularization=5., max_bins=63,
              early_stopping=False, random_state=SEED)
M3_HGB = dict(max_iter=100, max_leaf_nodes=7, max_depth=3, learning_rate=.05,
              min_samples_leaf=200, l2_regularization=1., max_bins=63,
              early_stopping=False, random_state=SEED)


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _verify(paths, approved, identity):
    for path in paths:
        name = path.as_posix()
        if name not in approved:
            raise RuntimeError(f'Input missing from upstream freeze: {name}')
        info = path.stat()
        actual = [info.st_size, info.st_mtime_ns]
        if actual != approved[name]:
            raise RuntimeError(f'Frozen input changed: {name}: {actual} != {approved[name]}')
        identity[name] = actual


def freeze():
    path = OUT / 'frozen.json'
    r82 = _read_json(R82 / 'frozen.json')
    r83 = _read_json(R83 / 'frozen.json')
    shared = [CENSUS / 'input_identity.json', CENSUS / 'cache/open.npy', CENSUS / 'cache/close.npy',
              LINEAR / 'rank-features.npy', LINEAR / 'valid.npy',
              *(EXECUTION / f'{key}.npy' for key in ('raw_open', 'pre_close', 'amount20', 'volume20', 'risk_on')),
              *(R81_CACHE / f'minute-{index}.npy' for index in range(6)), R81_CACHE / 'targets.npz',
              *(PREFIX / f'minute-{index}.npy' for index in range(6))]
    artifacts = [*(OMT / f'model-{year}.joblib' for year in YEARS),
                 *(OMT / f'prediction-{year}.npz' for year in YEARS), OMT / 'replay-a.json']
    identity = {}
    _verify(shared, r82['identity'], identity)
    _verify(artifacts, r83['cache_identity'], identity)
    hashes = {}
    for artifact in artifacts:
        name = artifact.as_posix()
        digest = _sha256(artifact)
        if digest != r83['cache_sha256'][name]:
            raise RuntimeError(f'Frozen SHA-256 mismatch: {name}')
        hashes[name] = digest

    weights = dict(threshold_abs_rank=.35, tail_multiplier=3, equal_daily_weight=True, mean_weight=1)
    spec = dict(
        round='R84', identity=identity, sha256=hashes,
        identity_sources={'shared': (R82 / 'frozen.json').as_posix(),
                          'A_OMT': (R83 / 'frozen.json').as_posix()},
        seed=SEED, rngs=['random', 'numpy', 'torch', 'HGB'],
        torch=dict(device='cpu', num_threads=1, deterministic_algorithms=True),
        baseline=dict(name='O', checkpoint_arm='A_OMT', label='TailVol'),
        features=dict(name='Orig27 + Min6', count=FEATURES, original=r82['original_features'],
                      minute=[f'minute-{index}' for index in range(6)]),
        horizon=HORIZON, stock_execution=r82['stock_execution'], training_first_year=2016,
        training='annual expanding window', purge=PURGE, years=list(YEARS), start_days=list(range(20)),
        fees=[1., 2.], periods=r82['periods'], prefix_cutoff=CUTOFF,
        M1=dict(model='HistGradientBoostingRegressor', params=M1_HGB, threads=2,
                label='TailVol', weights=weights),
        M2=dict(model='ListNetMLP', layers=['Linear(33,64)', 'LayerNorm(64)', 'SiLU', 'Dropout(0.1)',
                                          'Linear(64,32)', 'LayerNorm(32)', 'SiLU', 'Dropout(0.1)',
                                          'Linear(32,1)'],
                label='O (TailVol)', optimizer='AdamW', optimizer_params=OPTIMIZER, epochs=EPOCHS,
                annual_reinitialization_seed=SEED, order='ascending dates in each epoch',
                batch='one full valid daily pool with finite O labels', min_batch_size=TOP,
                top=TOP, top_order='descending label, ascending symbol index on ties',
                loss='mean(-log_softmax(all valid daily scores)[top12])'),
        M3=dict(model='HistGradientBoostingRegressor', params=M3_HGB, threads=2, weights=weights,
                label='Downside-TailVol', drawdown_penalty=.5, entry='T+1 open', exit='T+21 close',
                path='entry followed by 21 closes; carry previous price on missing or nonpositive close',
                volatility='R82 std_20, ddof=1, min_periods=20, same-day valid p10 floor',
                scaled='(exit/entry - 1 - 0.5 * positive_max_drawdown) / max(sigma, floor)',
                rank='(rankdata(scaled) - 0.5) / N - 0.5'),
        M4=dict(trainable_parameters=0, weights={'O': .5, 'M2': .5},
                rank='(rankdata(score, method=average) - 0.5) / N in each valid daily pool',
                O_score='continuous predictions from frozen A_OMT models',
                O_rank_max_error=0),
        promotion=dict(period='full', years=list(YEARS), cost_mult=2,
                       aggregation='candidate minus O per start, then median of 20 paired deltas',
                       drawdown_depth='positive', cagr_wins='count(cagr_delta > 0)',
                       drawdown_wins='count(drawdown_depth_delta < 0)',
                       revenue=dict(cagr_delta=['>=', .02], drawdown_depth_delta=['<=', 0.],
                                    cagr_wins=['>=', 13], crisis_depth_delta=['<=', 0.]),
                       risk=dict(drawdown_depth_delta=['<=', -.05], cagr_delta=['>=', -.01],
                                 drawdown_wins=['>=', 13], crisis_depth_delta=['<=', 0.])),
    )
    if path.exists():
        if _read_json(path) != spec:
            raise RuntimeError(f'Existing R84 freeze differs: {path}')
        return spec

    dates, valid, get_features = _load_features()
    for year in YEARS:
        first, end = map(int, dates.searchsorted([f'{year}-01-01', f'{year + 1}-01-01']))
        frozen_o_scores(get_features, valid, year, first, end)
    CACHE.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(spec, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    return spec


def _trailing_volatility(start, close_arr, days):
    base = max(0, start - 20)
    close = np.asarray(close_arr[base:start + days], dtype=np.float32)
    daily = np.full(close.shape, np.nan, dtype=np.float32)
    prior = close_arr[base - 1] if base else np.full(close.shape[1], np.nan)
    np.divide(close[0], prior, out=daily[0], where=(close[0] > 0) & (prior > 0))
    np.divide(close[1:], close[:-1], out=daily[1:], where=(close[1:] > 0) & (close[:-1] > 0))
    daily -= 1
    return (pd.DataFrame(daily).rolling(20, min_periods=20).std(ddof=1)
            .to_numpy(dtype='float32')[start - base:])


def _path_drawdown(entry, closes):
    price = peak = np.asarray(entry, dtype=np.float64)
    drawdown = np.zeros_like(price)
    for observed in closes:
        price = np.where(np.isfinite(observed) & (observed > 0), observed, price)
        peak = np.maximum(peak, price)
        np.maximum(drawdown, 1. - price / peak, out=drawdown)
    return drawdown


def downside_tail_labels(meta, open_arr, close_arr, valid):
    """Build centered ranks; the final 21 signal rows have no mature label."""
    start = meta['start']
    labels = np.full(valid.shape, np.nan, dtype=np.float32)
    if len(valid) <= PURGE:
        return labels
    deviations = _trailing_volatility(start, close_arr, len(valid))
    for day in range(len(valid) - PURGE):
        sigma = deviations[day]
        eligible = valid[day] & np.isfinite(sigma)
        if not eligible.any():
            continue
        floor = np.percentile(sigma[eligible], 10)
        if floor <= 0:
            continue
        row = start + day
        entry, exit_price = open_arr[row + 1], close_arr[row + PURGE]
        ids = np.flatnonzero(eligible & (sigma > 0) & (entry > 0) & (exit_price > 0))
        if ids.size:
            drawdown = _path_drawdown(entry[ids], close_arr[row + 1:row + PURGE + 1, ids])
            scaled = ((exit_price[ids] / entry[ids] - 1.) - .5 * drawdown) / np.maximum(sigma[ids], floor)
            labels[day, ids] = (rankdata(scaled) - .5) / ids.size - .5
    return labels


class ListNetMLP(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(FEATURES, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(64, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(32, 1))


def _fit_m2(X_getter, target, valid, first, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = ListNetMLP().to(device='cpu', dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), **OPTIMIZER)
    batches = []
    for day in range(first - PURGE):
        ids = np.flatnonzero(valid[day] & np.isfinite(target[day]))
        if ids.size >= TOP:
            elite = np.argsort(-target[day, ids], kind='stable')[:TOP]
            batches.append((day, ids, torch.from_numpy(elite)))
    if not batches:
        raise ValueError('M2 has no mature training days with a full top-12 set')
    for _ in range(EPOCHS):
        for day, ids, elite in batches:
            features = torch.as_tensor(X_getter(day, ids), dtype=torch.float32, device='cpu')
            optimizer.zero_grad(set_to_none=True)
            scores = model(features).squeeze(-1)
            loss = -torch.log_softmax(scores, dim=0)[elite].mean()
            loss.backward()
            optimizer.step()
    return model


def _predict_scores(predict, X_getter, valid, first, end, score_dtype=np.float32):
    shape = (end - first, valid.shape[1])
    scores = np.full(shape, np.nan, dtype=score_dtype)
    ranks = np.full(shape, MISSING_RANK, dtype=np.int16)
    orders = np.full((end - first, ORDER_WIDTH), -1, dtype=np.int16)
    for row, day in enumerate(range(first, end)):
        ids = np.flatnonzero(valid[day])
        if not ids.size:
            continue
        values = predict(X_getter(day, ids))
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite model scores on day index {day}')
        scores[row, ids] = values
        seq = ids[np.argsort(-values, kind='stable')]
        ranks[row, seq] = np.arange(1, len(seq) + 1)
        top = seq[:ORDER_WIDTH]
        orders[row, :len(top)] = top
    return scores, ranks, orders


def fit_predict_m2(X_getter, target, valid, first, end, seed=SEED):
    """Fit on mature rows before first, predict [first, end); getter takes (day, ids)."""
    model = _fit_m2(X_getter, target, valid, first, seed)
    model.eval()

    def predict(features):
        tensor = torch.as_tensor(features, dtype=torch.float32, device='cpu')
        return model(tensor).squeeze(-1).numpy()

    with torch.inference_mode():
        return model.state_dict(), *_predict_scores(predict, X_getter, valid, first, end)


def frozen_o_scores(X_getter, valid, year, first, end):
    """Return unrounded O predictions after exact comparison to R82 ranks and orders."""
    model_path = OMT / f'model-{year}.joblib'
    with np.load(OMT / f'prediction-{year}.npz') as saved:
        if int(saved['boundary']) != first or saved['model_sha256'].item() != _sha256(model_path):
            raise RuntimeError(f'O checkpoint mismatch: {year}')
        model = joblib.load(model_path)
        with threadpool_limits(limits=2):
            scores, ranks, orders = _predict_scores(model.predict, X_getter, valid, first, end, np.float64)
        np.testing.assert_array_equal(ranks, saved['ranks'], err_msg=f'O rank mismatch: {year}')
        np.testing.assert_array_equal(orders, saved['orders'], err_msg=f'O order mismatch: {year}')
    return scores


def blend_m4(o_scores, m2_scores, valid):
    """Blend O and M2 percentile ranks in the same daily valid pool."""
    blended = np.full(valid.shape, np.nan, dtype=np.float64)
    for day, pool in enumerate(valid):
        count = np.count_nonzero(pool)
        if count:
            blended[day, pool] = (rankdata(o_scores[day, pool]) + rankdata(m2_scores[day, pool]) - 1.) / (2 * count)
    return blended


def _load_features():
    meta = _read_json(CENSUS / 'input_identity.json')
    dates = np.asarray(meta['calendar'][meta['start']:])
    dates = dates[:dates.searchsorted('2026-01-01')]
    valid = np.load(LINEAR / 'valid.npy', mmap_mode='r')[:len(dates)]
    original = np.load(LINEAR / 'rank-features.npy', mmap_mode='r')
    minute = [np.load(R81_CACHE / f'minute-{index}.npy', mmap_mode='r') for index in range(6)]

    def get_features(day, ids):
        return np.concatenate([original[day, ids], *(channel[day, ids, None] for channel in minute)], axis=1)

    return dates, valid, get_features


def _test_downside_synthetic():
    start = 24
    valid = np.ones((22, 3), dtype=bool)
    close = np.broadcast_to((100. + 2. * (np.arange(start + 22) % 2))[:, None], (start + 22, 3)).copy()
    entry = np.full_like(close, 100.)
    path = close[start + 1:]
    path[:] = [120., 108., 104.]
    path[1, 0] = 75.
    path[1:4, 1] = [0., np.nan, -1.]
    np.testing.assert_array_equal(_path_drawdown(entry[start + 1], path), [.375, 0., 0.])
    labels = downside_tail_labels(dict(start=start), entry, close, valid)
    expected = ((np.array([1., 3., 2.]) - .5) / 3 - .5).astype(np.float32)
    np.testing.assert_array_equal(labels[0], expected)
    assert labels.dtype == np.float32 and np.isnan(labels[1:]).all()


def _test_downside_prefix(dates, valid):
    meta = _read_json(CENSUS / 'input_identity.json')
    start = meta['start']
    entry = np.load(CENSUS / 'cache/open.npy', mmap_mode='r')
    close = np.load(CENSUS / 'cache/close.npy', mmap_mode='r')
    cut = int(dates.searchsorted(CUTOFF, side='right'))
    assert dates[cut - 1] == CUTOFF
    full = downside_tail_labels(meta, entry, close, valid)
    prefix = downside_tail_labels(meta, entry[:start + cut], close[:start + cut], valid[:cut])
    mature = prefix[:-PURGE]
    expected = full[:cut - PURGE]
    np.testing.assert_array_equal(mature, expected)
    assert np.isnan(prefix[-PURGE:]).all()
    for year in (2016, 2017, 2018):
        first, end = dates.searchsorted([f'{year}-01-01', f'{year + 1}-01-01'])
        assert np.isfinite(mature[first:end]).any()
    mask = np.isfinite(mature)
    return float(np.max(np.abs(mature[mask] - expected[mask])))


def _test_m2_determinism():
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(32, 18, FEATURES)).astype(np.float32)
    target = rng.integers(0, 4, size=(32, 18)).astype(np.float32)
    valid = np.ones_like(target, dtype=bool)
    target[0, :8] = np.nan
    valid[:, 2] = False

    def get_features(day, ids):
        return features[day, ids]

    state, scores, ranks, orders = fit_predict_m2(get_features, target, valid, 27, 32)
    again, scores_again, ranks_again, orders_again = fit_predict_m2(get_features, target, valid, 27, 32)
    for name in state:
        torch.testing.assert_close(state[name], again[name], rtol=0, atol=0)
    for actual, expected in zip((scores, ranks, orders), (scores_again, ranks_again, orders_again)):
        np.testing.assert_array_equal(actual, expected)
    assert scores.dtype == np.float32 and ranks.dtype == orders.dtype == np.int16
    assert np.isnan(scores[:, 2]).all() and (ranks[:, 2] == MISSING_RANK).all()
    return float(np.nanmax(np.abs(scores - scores_again)))


def unit_test():
    tick = time.perf_counter()
    _test_downside_synthetic()
    print(f'(a) M3 synthetic paths: PASS ({time.perf_counter() - tick:.2f}s)', flush=True)

    tick = time.perf_counter()
    dates, valid, get_features = _load_features()
    error = _test_downside_prefix(dates, valid)
    print(f'(b) M3 real prefix through {CUTOFF}: PASS, max diff={error:.1f} '
          f'({time.perf_counter() - tick:.2f}s)', flush=True)

    tick = time.perf_counter()
    error = _test_m2_determinism()
    print(f'(c) M2 repeated fits and predictions: PASS, max diff={error:.1f} '
          f'({time.perf_counter() - tick:.2f}s)', flush=True)

    with np.load(R81_CACHE / 'targets.npz') as saved:
        target = saved['tail'][:len(dates)]
    first = int(dates.searchsorted('2018-01-01'))
    tick = time.perf_counter()
    _fit_m2(get_features, target, valid, first, SEED)
    seconds = time.perf_counter() - tick
    samples = np.count_nonzero(valid & np.isfinite(target), axis=1)
    samples[samples < TOP] = 0
    annual = [samples[:dates.searchsorted(f'{year}-01-01') - PURGE].sum() for year in YEARS]
    estimate = seconds * sum(annual) / annual[0]
    print(f'M2 2018 CPU training ({EPOCHS} epochs, 1 thread): {seconds:.2f}s; '
          f'8 expanding fits estimated {estimate:.1f}s by eligible sample count', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-test', action='store_true')
    args = parser.parse_args()
    tick = time.perf_counter()
    try:
        spec = freeze()
    except (OSError, KeyError, RuntimeError, AssertionError) as error:
        if args.unit_test:
            print(f'R84 freeze failed: {error}', flush=True)
            unit_test()
        raise
    print(f'R84 frozen: {len(spec["identity"])} inputs, O rank error 0 '
          f'({time.perf_counter() - tick:.2f}s)', flush=True)
    if args.unit_test:
        unit_test()


if __name__ == '__main__':
    main()
