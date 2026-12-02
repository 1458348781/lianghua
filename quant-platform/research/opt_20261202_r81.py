"""R81: preregistered annual-purge alpha ablation with atomic checkpoints."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('reports/iter-v2')
OUT = ROOT / 'opt-20261202-r81'
CACHE = OUT / 'cache'
OLD = ROOT / 'opt-20261202'
R77 = OLD / 'r77-cache'
PREFIX = OLD / 'prefix-audit-20210630'
LINEAR = ROOT / 'regularized-factor/cache'
EXECUTION = ROOT / 'target-return/cache'
CENSUS = ROOT / 'factor-census'
H20 = ROOT / 'long-horizon/h20/cache'
RAW = ROOT / 'minute-features/cache/intraday-raw.npy'
ARMS = {'Orig27': (False, False, False), 'Orig27_Min6': (True, False, False),
        'Orig27_Peer1': (False, True, False), 'Orig27_TailVol': (False, False, True),
        'R77_A3_full': (True, True, True)}
ARCHIVE = 'A1_h20_archive'
YEARS = range(2018, 2026)
PERIODS = {'development': ('2018-01-01', '2023-01-01'),
           'continuation': ('2023-01-01', '2026-01-01'),
           'full': ('2018-01-01', '2026-01-01')}
CUTOFF = '2021-06-30'
FEES = (1., 2.)
PHASES = range(20)
MODEL = {'max_iter': 100, 'max_leaf_nodes': 7, 'max_depth': 3, 'learning_rate': .05,
         'min_samples_leaf': 200, 'l2_regularization': 1., 'max_bins': 63,
         'early_stopping': False, 'random_state': 20261030}
EXEC_KEYS = ('raw_open', 'pre_close', 'amount20', 'volume20', 'risk_on')
TRADE = dict(slots=12, period=20, market=0, buffer=4, cash_start=100000.,
             stop_rule=False, minimum_commission=0., staggered_slot_groups=4,
             enforce_daily_capacity=True)


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def commit(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        writer(stream)
    temporary.replace(path)


def write_json(path, value):
    commit(path, lambda stream: stream.write(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')))


def months_of(first, end):
    return tuple(str(value) for value in np.arange(first, end, dtype='datetime64[M]'))


def registration():
    from research.factor_census import FACTORS
    from research.nonlinear_factor_research import MODEL as OLD_MODEL
    assert MODEL == OLD_MODEL
    path = OUT / 'frozen.json'
    if path.exists():
        spec = json.loads(path.read_text(encoding='utf-8'))
        for name, expected in spec['identity'].items():
            info = Path(name).stat()
            if [info.st_size, info.st_mtime_ns] != expected:
                raise RuntimeError(f'Frozen input changed: {name}')
        return
    historical = months_of('2016-01', '2023-01')
    files = [CENSUS/'input_identity.json', RAW, LINEAR/'rank-features.npy',
             LINEAR/'valid.npy', OLD/'baseline-phases.csv', OLD/'prefix-audit.json', OLD/'frozen.json',
             R77/'target.npy',
             ROOT/'long-horizon/h20/fit-calendar.csv', H20/'prediction-ranks.npy',
             H20/'orders.npy', *(CENSUS/'cache'/f'{key}.npy' for key in ('open', 'close', 'vol')),
             *(EXECUTION/f'{key}.npy' for key in EXEC_KEYS),
             *(R77/f'month-{month}.npz' for month in historical),
             *(PREFIX/f'month-{month}.npz' for month in historical if month <= '2021-06'),
             *(base/f'minute-{index}.npy' for base in (R77, PREFIX) for index in range(6)),
             *(R77/f'prediction-{year}.npz' for year in range(2018, 2023)),
             *(R77/f'model-{year}.joblib' for year in range(2018, 2023)),
             *(Path('research')/f'{name}.py' for name in
               ('opt_20261202_r81', 'opt_20261202_r77', 'opt_20261202_baselines',
                'opt_20261202_prefix_audit', 'long_horizon_research', 'target_return_research',
                'regularized_factor_research', 'nonlinear_factor_research', 'factor_census'))]
    calendar = json.loads((CENSUS/'input_identity.json').read_text(encoding='utf-8'))
    identity = {}
    for file in files:
        info = file.stat()
        identity[file.as_posix()] = [info.st_size, info.st_mtime_ns]
    hashes = {file.as_posix(): hash_file(file) for file in files}
    for name, expected in identity.items():
        info = Path(name).stat()
        assert [info.st_size, info.st_mtime_ns] == expected, name
    write_json(path, dict(
        round='R81', timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python=r'D:\anconda3\python.exe', sha256=hashes, identity=identity,
        upstream_data_version=calendar['data_version'], model_class='HistGradientBoostingRegressor',
        model=MODEL, model_threads=2, original_factors=FACTORS,
        arms={name: {'orig27': True, 'min6': minute, 'peer1': peer, 'tailvol': tail,
                    'candidate': name in tuple(ARMS)[1:4]}
              for name, (minute, peer, tail) in ARMS.items()},
        features=dict(original='regularized-factor immutable ranks and full valid pool',
                      min6='six raw channels; trailing 20 rows, min_periods=10; R77 centered rank among finite valid names, missing 0; use archived 2016–2022 ranks verbatim',
                      peer1='R77 unchanged: latest calendar month-end no later than first signal minus 20 sessions; 252 close-return observations; at least 200 jointly finite, stable ten positive peers; mean of peer 20-day return minus own, pool centered rank, missing 0; reuse 84 monthly files; no clustering in trading'),
        labels=dict(original='T+1 adjusted open to T+21 adjusted close, positive endpoint price and volume, valid signal pool, daily centered rank',
                    tailvol='exact R77: same horizon with positive endpoint prices (no extra endpoint volume mask), scale by max(trailing 20-session close return sample std, same-day valid-pool p10); std and floor positive, daily centered rank',
                    weights='original equal within day; TailVol |centered rank| >= .35 gets 3 else 1; both normalized to equal total weight per nonempty day and mean 1'),
        training=dict(first_year=2016, prediction_years=list(YEARS), expanding=True, purge_sessions=21,
                      exclusive_signal_stop='first prediction session index minus 21',
                      latest_label='strictly before prediction year begins', h60_mask=False,
                      stable_ties='ascending symbol index', orders_width=120,
                      archival_A3='reuse 2018–2022 models and check archived predictions and orders exactly'),
        trading=dict(engine='research.target_return_research.simulate', **TRADE,
                     gross_stock_cap=.95, phase_offsets=list(PHASES), costs=list(FEES),
                     commission=.0003, sell_tax=.001, slippage_per_side=.001,
                     t_plus_1=True, round_lot=100, capacity_fraction=.005,
                     opening_gap_abs_max=.04, review_group_size=3, review_interval=5,
                     no_topup=True, no_gold=True, no_leverage=True, final_open_buys=False,
                     metrics_pad_start_with_cash=True),
        periods=PERIODS, independent_cash_reset_per_period=True,
        archive=dict(name=ARCHIVE, reference='R77_A1_stagger4 in baseline-phases.csv',
                     expected_1x_medians=[.1550244034166512, -.2000478666741946],
                     tolerance_strictly_below=1e-12, effective_purge_sessions=61,
                     common_purge_horizon=60, training_mask='finite(h20) & finite(h60)',
                     policy='replay archive first; stop if mismatch; reconcile Orig27 by phase and fee; archive is never the paired selection baseline'),
        selection=dict(reference='Orig27', arms=list(ARMS)[1:4], periods=['development', 'continuation'],
                       cost=2., median_paired_cagr_diff_strictly_greater_than=0.,
                       max_median_paired_drawdown_deterioration=.015,
                       max_worst_paired_start_drawdown_deterioration=.025),
        diagnostics=dict(rank_ic='Spearman of stable predicted order and gross 20-day returns on valid realized names',
                         top12='require all 12 realized; equal weight; benchmark same-day realized valid pool gross; net deduct frozen buy/sell fee and slippage on Top-12 only; signal diagnostic, not simulated trades',
                         interaction='per phase full - baseline - sum(single - baseline), for CAGR and drawdown',
                         prefix=dict(date=CUTOFF, policy='reuse independently recomputed R77 truncated minute and peer caches, truncate raw labels; verify training labels and ranks for each arm, then all dev phases and both costs through the cutoff; retain original feature/pool ranks')),
        limitations='Phases share history; continuation is not clean out-of-sample; diagnostics are not executable book returns.'))
    print('Frozen R81:', len(hashes), 'SHA-256 inputs', flush=True)


def load_array(path):
    return np.load(path, mmap_mode='r')


def save_npz(path, **values):
    commit(path, lambda stream: np.savez(stream, **values))


def date_index(dates, date):
    return int(np.searchsorted(dates, date))


def month_blocks(dates):
    months = dates.astype('datetime64[M]')
    firsts = np.r_[0, np.flatnonzero(months[1:] != months[:-1])+1]
    return [(str(months[first]), int(first), int(stop))
            for first, stop in zip(firsts, np.r_[firsts[1:], len(dates)])]


def peer_path(month):
    return (R77 if month < '2023-01' else CACHE) / f'month-{month}.npz'


def budget(deadline, reserve):
    if time.monotonic() + reserve >= deadline:
        raise BudgetStop


class BudgetStop(Exception):
    pass


def features(meta, data, dates, valid, deadline):
    from research.opt_20261202_r77 import pairwise_correlations, peer_and_groups, rank_feature
    blocks = month_blocks(dates)
    assert tuple(month for month, _, _ in blocks) == months_of('2016-01', '2026-01')
    seam = date_index(dates, '2023-01-01')
    if any(not peer_path(month).is_file() for month, _, _ in blocks if month < '2023-01'):
        raise RuntimeError('Missing immutable R77 monthly cache; never regenerate it')
    pending = [(month, first, stop) for month, first, stop in blocks
               if month >= '2023-01' and not peer_path(month).exists()]
    if pending:
        start = meta['start']
        full_dates = np.asarray(meta['calendar'])[:start+len(dates)]
        all_months = full_dates.astype('datetime64[M]')
        ends = np.r_[np.flatnonzero(all_months[1:] != all_months[:-1]), len(all_months)-1]
        close = data['close'][:len(full_dates)]
        prices = np.where((close > 0) & (data['vol'][:len(close)] > 0), close, np.nan)
        returns = np.full(prices.shape, np.nan, dtype=np.float32)
        np.divide(prices[1:], prices[:-1], out=returns[1:]); returns[1:] -= 1
        for month, first, stop in pending:
            budget(deadline, 4)
            cutoff = int(ends[ends <= start+first-20][-1])
            assert cutoff >= 252
            ids, rho = pairwise_correlations(returns[cutoff-251:cutoff+1])
            peers, groups = peer_and_groups(ids, rho, valid.shape[1])
            del rho
            available = (peers >= 0).all(axis=1)
            feature = np.empty((stop-first, valid.shape[1]), dtype=np.float32)
            coverage = 0
            for day in range(first, stop):
                horizon = prices[start+day] / prices[start+day-20] - 1
                spread = np.full(valid.shape[1], np.nan, dtype=np.float32)
                spread[available] = np.mean(horizon[peers[available]], axis=1) - horizon[available]
                feature[day-first], count = rank_feature(spread, valid[day])
                coverage += count
            save_npz(peer_path(month), peers=peers, groups=groups, feature=feature, first=first,
                     stop=stop, cutoff=full_dates[cutoff], coverage=coverage, eligible=int(valid[first:stop].sum()))
            print('peer month', month, 'complete', flush=True)
        del prices, returns
    raw = load_array(RAW)
    assert raw.shape == (*valid.shape, 6)
    for index in range(6):
        path = CACHE / f'minute-{index}.npy'
        if path.exists():
            continue
        budget(deadline, 6)
        old = load_array(R77/f'minute-{index}.npy')
        prefix = load_array(PREFIX/f'minute-{index}.npy')
        assert old.shape == (seam, valid.shape[1])
        np.testing.assert_array_equal(old[:len(prefix)], prefix)
        smooth = pd.DataFrame(raw[:, :, index]).rolling(20, min_periods=10).mean().to_numpy(dtype='float32')
        result = np.empty(valid.shape, dtype=np.float32)
        for day in range(len(dates)):
            result[day], _ = rank_feature(smooth[day], valid[day])
        np.testing.assert_array_equal(result[:seam].view(np.uint32), old.view(np.uint32))
        commit(path, lambda stream: np.save(stream, result))
        print('minute channel', index, 'complete; R77 bitwise equal', flush=True)


def targets(meta, data, valid):
    from research.factor_census import labels
    from research.opt_20261202_r77 import rank_feature
    gross = labels(meta, data, 20)
    original = np.full(valid.shape, np.nan, dtype=np.float32)
    tail = np.full_like(original, np.nan)
    start = meta['start']
    base = max(0, start-20)
    close = np.asarray(data['close'][base:start+len(valid)], dtype=np.float32)
    daily = np.full(close.shape, np.nan, dtype=np.float32)
    prior = data['close'][base-1] if base else np.full(close.shape[1], np.nan)
    np.divide(close[0], prior, out=daily[0], where=(close[0] > 0) & (prior > 0))
    np.divide(close[1:], close[:-1], out=daily[1:], where=(close[1:] > 0) & (close[:-1] > 0))
    daily -= 1
    std = pd.DataFrame(daily).rolling(20, min_periods=20).std(ddof=1).to_numpy(dtype='float32')[start-base:]
    for day in range(len(valid)-21):
        eligible = valid[day] & np.isfinite(gross[day])
        original[day, eligible] = rank_feature(gross[day], eligible)[0][eligible]
        deviation = std[day]
        eligible = valid[day] & np.isfinite(deviation)
        if not eligible.any():
            continue
        floor = np.percentile(deviation[eligible], 10)
        if not np.isfinite(floor) or floor <= 0:
            continue
        entry = data['open'][start+day+1]
        exit_price = data['close'][start+day+21]
        ids = np.flatnonzero(eligible & (deviation > 0) & (entry > 0) & (exit_price > 0))
        if len(ids):
            values = (exit_price[ids]/entry[ids]-1)/np.maximum(deviation[ids], floor)
            tail[day, ids] = (rankdata(values)-.5)/len(ids)-.5
    return gross, original, tail


def feature_inputs(dates, valid):
    original = load_array(LINEAR/'rank-features.npy')[:len(dates)]
    minute = [load_array(CACHE/f'minute-{index}.npy')[:len(dates)] for index in range(6)]
    peer = np.empty(valid.shape, dtype=np.float32)
    for month, first, stop in month_blocks(dates):
        with np.load(peer_path(month)) as saved:
            assert saved['first'] == first and saved['stop'] >= stop
            peer[first:stop] = saved['feature'][:stop-first]
    return original, minute, peer


def matrix(inputs, arm, row, ids):
    original, minute, peer = inputs
    use_minute, use_peer, _ = ARMS[arm]
    parts = [original[row, ids]]
    if use_minute:
        parts.extend(channel[row, ids, None] for channel in minute)
    if use_peer:
        parts.append(peer[row, ids, None])
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)


def prediction_path(arm, year):
    return CACHE / arm / f'prediction-{year}.npz'


def predict(model, inputs, arm, valid, first, stop):
    ranks = np.full((stop-first, valid.shape[1]), 32767, dtype=np.int16)
    orders = np.full((stop-first, 120), -1, dtype=np.int16)
    for day in range(first, stop):
        ids = np.flatnonzero(valid[day])
        if not len(ids):
            continue
        prediction = model.predict(matrix(inputs, arm, day, ids))
        seq = ids[np.argsort(-prediction, kind='stable')]
        ranks[day-first, seq] = np.arange(1, len(seq)+1)
        orders[day-first, :min(120, len(seq))] = seq[:120]
    return ranks, orders


def fit_year(arm, year, dates, valid, inputs, labels_by_kind, deadline):
    import joblib
    from research.nonlinear_factor_research import daily_sample_weights
    from sklearn.ensemble import HistGradientBoostingRegressor
    path = prediction_path(arm, year)
    if path.exists():
        return
    reuse = arm == 'R77_A3_full' and year <= 2022
    budget(deadline, 10 if reuse else 28)
    first = date_index(dates, f'{year}-01-01')
    stop = date_index(dates, f'{year+1}-01-01')
    train_stop = first-21
    tail = ARMS[arm][2]
    target = labels_by_kind[int(tail)][:train_stop]
    rows, ids = np.nonzero(np.isfinite(target))
    assert len(rows) and rows[-1]+21 < first and dates[rows[-1]+21] < dates[first]
    model_path = path.with_name(f'model-{year}.joblib')
    if reuse:
        model = joblib.load(R77/f'model-{year}.joblib')
        assert all(model.get_params()[key] == value for key, value in MODEL.items())
    elif model_path.exists():
        model = joblib.load(model_path)
    else:
        response = target[rows, ids]
        counts = np.bincount(rows, minlength=train_stop)
        weights = daily_sample_weights(counts)
        if tail:
            weights = np.where(np.abs(response) >= .35, 3., 1.)
            sums = np.bincount(rows, weights=weights, minlength=train_stop)
            weights /= sums[rows]
            weights *= len(weights)/np.count_nonzero(sums)
        design = matrix(inputs, arm, rows, ids)
        model = HistGradientBoostingRegressor(**MODEL)
        model.fit(design, response, sample_weight=weights)
        del design
        commit(model_path, lambda stream: joblib.dump(model, stream))
    ranks, orders = predict(model, inputs, arm, valid, first, stop)
    if reuse:
        with np.load(R77/f'prediction-{year}.npz') as historical:
            assert int(historical['boundary']) == first
            np.testing.assert_array_equal(ranks, historical['ranks'])
            np.testing.assert_array_equal(orders, historical['orders'])
    save_npz(path, ranks=ranks, orders=orders, boundary=first, train_stop=train_stop,
             training_rows=len(rows), last_training_signal=dates[rows[-1]],
             last_training_exit=dates[rows[-1]+21], first_prediction_date=dates[first],
             source='R77 verified' if reuse else 'R81 fit')
    print('prediction', arm, year, len(rows), 'rows; last exit', dates[rows[-1]+21], flush=True)


def arm_predictions(arm, dates, symbols):
    if arm == ARCHIVE:
        return load_array(H20/'prediction-ranks.npy'), load_array(H20/'orders.npy')
    ranks = np.full((len(dates), symbols), 32767, dtype=np.int16)
    orders = np.full((len(dates), 120), -1, dtype=np.int16)
    for year in YEARS:
        with np.load(prediction_path(arm, year)) as saved:
            first = int(saved['boundary'])
            stop = first+len(saved['ranks'])
            ranks[first:stop] = saved['ranks']
            orders[first:stop] = saved['orders']
    return ranks, orders


def account(execution, ranks, orders, first, stop, fee, record=False, prefix=False):
    from research.target_return_research import simulate
    return simulate(*execution[:6], ranks, orders, execution[6], first, stop,
                    cost_mult=fee, record=record, allow_final_open=prefix, **TRADE)


def replay(arm, period, dates, execution, ranks, orders, deadline, fees=FEES):
    from research.target_return_research import stats
    first, stop = (date_index(dates, day) for day in PERIODS[period])
    path = CACHE / arm / f'replay-{period}.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    done = {(row['cost_mult'], row['phase']) for row in rows}
    for fee in fees:
        for phase in PHASES:
            if (fee, phase) in done:
                continue
            budget(deadline, 5)
            result = account(execution, ranks, orders, first+phase, stop, fee, record=arm == ARCHIVE)
            rows.append(dict(arm=arm, period=period, phase=phase, cost_mult=fee,
                             first_trade_session=str(dates[first+phase]),
                             **stats(np.r_[np.zeros(phase), result[0]]),
                             mean_exposure=float(np.mean(result[2])),
                             annual_turnover=float(np.mean(result[3])*252)))
            write_json(path, rows)
    return pd.DataFrame(rows)


def archive_check(dates, execution, valid, deadline):
    path = OUT/'baseline-reconciliation.json'
    if path.exists():
        evidence = json.loads(path.read_text(encoding='utf-8'))
        if evidence['archive_status'] != 'passed':
            raise RuntimeError('Archive failed; R81 comparison paused')
        return evidence
    ranks, orders = arm_predictions(ARCHIVE, dates, valid.shape[1])
    actual = replay(ARCHIVE, 'development', dates, execution, ranks, orders, deadline)
    old = pd.read_csv(OLD/'baseline-phases.csv', float_precision='round_trip')
    old = old[old.scheme.eq('R77_A1_stagger4')]
    keys = ['cost_mult', 'phase']
    merged = actual.merge(old, on=keys, suffixes=('_archive', '_reference'), validate='1:1')
    assert len(merged) == 40
    metrics = ['cagr', 'drawdown', 'sharpe', 'total_return', 'mean_exposure', 'annual_turnover']
    for metric in metrics:
        merged[metric+'_absolute_error'] = (merged[metric+'_archive']-merged[metric+'_reference']).abs()
    errors = {metric: float(merged[metric+'_absolute_error'].max()) for metric in metrics}
    median = actual[actual.cost_mult.eq(1.)][['cagr', 'drawdown']].median()
    passed = (max(errors.values()) < 1e-12 and abs(median.cagr-.1550244034166512) < 1e-12
              and abs(median.drawdown+.2000478666741946) < 1e-12)
    evidence = dict(archive_status='passed' if passed else 'failed', max_absolute_errors=errors,
                    archive_1x_median_cagr=float(median.cagr), archive_1x_median_drawdown=float(median.drawdown),
                    source_protocol='same 27 factors and original labels; common purge horizon 60 (61 sessions) and finite h20/h60 mask',
                    r81_protocol='21 sessions; finite h20 only; same simulation; Orig27 is the sole paired baseline',
                    archive_phases=merged.to_dict('records'), orig27_comparison='pending')
    write_json(path, evidence)
    if not passed:
        raise RuntimeError('Archive failed; R81 comparison paused')
    print('archive check passed', max(errors.values()), flush=True)
    return evidence


def diagnostics(arm, dates, ranks, orders, valid, gross, deadline):
    path = CACHE/arm/'signal-diagnostics.csv'
    if path.exists():
        return pd.read_csv(path, float_precision='round_trip')
    budget(deadline, 5)
    rows = []
    for day in range(date_index(dates, '2018-01-01'), len(dates)-21):
        if day % 40 == 0:
            budget(deadline, 1)
        eligible = valid[day] & np.isfinite(gross[day])
        realized = gross[day, eligible].astype(float)
        if len(realized) < 2:
            continue
        first = -ranks[day, eligible].astype(float)
        second = rankdata(realized)
        ic = float(np.corrcoef(first, second)[0, 1]) if np.ptp(second) else np.nan
        row = dict(arm=arm, date=dates[day], rank_ic=ic, realized_pool=len(realized),
                   benchmark_gross=float(realized.mean()))
        ids = orders[day, :12]
        if np.all(ids >= 0) and eligible[ids].all():
            top = gross[day, ids].astype(float)
            row['top12_gross_excess'] = top.mean()-row['benchmark_gross']
            for fee in FEES:
                net = (1+top)*(1-.001*fee)*(1-.0013*fee)/((1+.001*fee)*(1+.0003*fee))-1
                row[f'top12_net_excess_{int(fee)}x'] = net.mean()-row['benchmark_gross']
        rows.append(row)
    result = pd.DataFrame(rows)
    csv(path, result)
    return result


def csv(path, frame):
    commit(path, lambda stream: stream.write(frame.to_csv(index=False).encode('utf-8-sig')))


def prefix_audit(meta, data, dates, valid, inputs, arm, execution, ranks, orders, labels_by_kind, deadline):
    import joblib
    path = CACHE/arm/'prefix-audit.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    budget(deadline, 12)
    cut = int(np.searchsorted(dates, CUTOFF, side='right'))
    absolute = meta['start']+cut
    short = {**meta, 'calendar': meta['calendar'][:absolute], 'shape': [absolute, valid.shape[1]]}
    _, original, tail = targets(short, {key: value[:absolute] for key, value in data.items()}, valid[:cut])
    minute = [load_array(PREFIX/f'minute-{index}.npy') for index in range(6)]
    for index, channel in enumerate(minute):
        assert len(channel) == cut
        np.testing.assert_array_equal(channel, inputs[1][index][:cut])
    peer = np.empty_like(inputs[2][:cut])
    for month, first, stop in month_blocks(dates[:cut]):
        with np.load(PREFIX/f'month-{month}.npz') as truncated, np.load(peer_path(month)) as whole:
            np.testing.assert_array_equal(truncated['peers'], whole['peers'])
            peer[first:stop] = truncated['feature']
    np.testing.assert_array_equal(peer, inputs[2][:cut])
    prefix_inputs = (inputs[0][:cut], minute, peer)
    observations = 0
    for year in range(2018, 2022):
        budget(deadline, 4)
        first = date_index(dates, f'{year}-01-01')
        stop = min(cut, date_index(dates, f'{year+1}-01-01'))
        is_tail = ARMS[arm][2]
        np.testing.assert_array_equal((tail if is_tail else original)[:first-21],
                                      labels_by_kind[int(is_tail)][:first-21])
        model_path = R77/f'model-{year}.joblib' if arm == 'R77_A3_full' else prediction_path(arm, year).with_name(f'model-{year}.joblib')
        partial_ranks, partial_orders = predict(joblib.load(model_path), prefix_inputs, arm, valid[:cut], first, stop)
        np.testing.assert_array_equal(partial_ranks, ranks[first:stop])
        np.testing.assert_array_equal(partial_orders, orders[first:stop])
        observations += stop-first
    first, end = (date_index(dates, day) for day in PERIODS['development'])
    short_execution = tuple(array[:cut] for array in execution)
    for fee in FEES:
        for phase in PHASES:
            budget(deadline, 2)
            start = first+phase
            whole = account(execution, ranks, orders, start, end, fee, record=True)
            part = account(short_execution, ranks[:cut], orders[:cut], start, cut, fee, record=True, prefix=True)
            np.testing.assert_array_equal(part[5], whole[5][whole[5][:, 0] < cut])
            np.testing.assert_array_equal(part[0], whole[0][:cut-start])
    evidence = dict(arm=arm, cutoff=CUTOFF, status='passed', prediction_days=observations,
                    accounts=len(FEES)*len(PHASES), original_27_and_pool='immutable pre-ranked slices',
                    minute_and_peer='independent truncated R77 inputs, exact match',
                    training='truncated labels recomputed; training inputs unchanged; fitted models reused, not refit')
    write_json(path, evidence)
    return evidence


def reconcile(archive, phases, path):
    keys = ['cost_mult', 'phase']
    historical = pd.DataFrame(archive['archive_phases'])
    current = phases[(phases.arm == 'Orig27') & (phases.period == 'development')]
    compared = current.merge(historical, on=keys, validate='1:1')
    for metric in ('cagr', 'drawdown'):
        compared[metric+'_orig27_minus_archive'] = compared[metric]-compared[metric+'_archive']
    columns = keys+['first_trade_session_x', 'cagr', 'cagr_archive', 'cagr_orig27_minus_archive',
                    'drawdown', 'drawdown_archive', 'drawdown_orig27_minus_archive']
    archive['orig27_comparison'] = compared[columns].rename(columns={'first_trade_session_x': 'first_trade_session'}).to_dict('records')
    write_json(path, archive)


def report(phases, signals, audits):
    keys = ['period', 'cost_mult', 'phase']
    metrics = ['cagr', 'drawdown']
    indexed = phases.pivot(index=keys, columns='arm', values=metrics)
    reference = indexed.xs('Orig27', axis=1, level=1)
    singles = list(ARMS)[1:4]
    paired = {arm: indexed.xs(arm, axis=1, level=1)-reference for arm in list(ARMS)[1:]}
    interaction = paired['R77_A3_full'] - sum(paired[arm] for arm in singles)
    csv(OUT/'interaction-by-phase.csv', interaction.add_suffix('_interaction_residual').reset_index())
    csv(OUT/'paired-by-phase.csv', pd.concat(
        [result.reset_index().assign(arm=arm) for arm, result in paired.items()], ignore_index=True))
    candidates = []
    for arm in singles:
        segments = {}
        for period in ('development', 'continuation'):
            result = paired[arm].loc[(period, 2.)]
            gain = float(result.cagr.median())
            median_dd = -float(result.drawdown.median())
            worst_dd = -float(result.drawdown.min())
            segments[period] = dict(median_cagr_gain=gain, median_drawdown_deterioration=median_dd,
                                    worst_drawdown_deterioration=worst_dd,
                                    passed=gain > 0. and median_dd <= .015 and worst_dd <= .025)
        candidates.append(dict(arm=arm, candidate=all(seg['passed'] for seg in segments.values()), segments=segments))
    csv(OUT/'phases.csv', phases)
    csv(OUT/'phase-summary.csv', phases.groupby(['arm', 'period', 'cost_mult'])[
        ['cagr', 'drawdown', 'sharpe', 'mean_exposure', 'annual_turnover']].median().reset_index())
    csv(OUT/'signal-diagnostics.csv', signals)
    signals = signals.assign(year=signals.date.astype(str).str[:4].astype(int))
    diagnostics_by_period = []
    for period, (first, stop) in PERIODS.items():
        subset = signals[signals.year.between(int(first[:4]), int(stop[:4])-1)]
        grouped = subset.groupby('arm')
        fields = ['rank_ic', 'top12_gross_excess', 'top12_net_excess_1x', 'top12_net_excess_2x']
        means = grouped[fields].mean().join(grouped[fields].count().add_suffix('_days'))
        diagnostics_by_period.append(means.reset_index().assign(period=period))
    csv(OUT/'signal-summary.csv', pd.concat(diagnostics_by_period, ignore_index=True))
    write_json(OUT/'prefix-audit.json', audits)
    write_json(OUT/'candidates.json', candidates)
    write_json(OUT/'complete.json', {'accounts': len(phases), 'signal_days': len(signals), 'candidates': [
        row['arm'] for row in candidates if row['candidate']]})


def run(deadline):
    from research.factor_census import cache_data
    registration()
    if (OUT/'complete.json').exists():
        return
    meta, data = cache_data()
    dates = np.asarray(meta['calendar'][meta['start']:])
    dates = dates[:date_index(dates, '2026-01-01')]
    valid = load_array(LINEAR/'valid.npy')[:len(dates)]
    features(meta, data, dates, valid, deadline)
    budget(deadline, 6)
    execution = tuple(np.ascontiguousarray(data[key][meta['start']:meta['start']+len(dates)])
                      for key in ('open', 'close')) + tuple(load_array(EXECUTION/f'{key}.npy')[:len(dates)] for key in EXEC_KEYS)
    archive = archive_check(dates, execution, valid, deadline)
    budget(deadline, 8)
    inputs = feature_inputs(dates, valid)
    target_path = CACHE/'targets.npz'
    if not target_path.exists():
        gross, original, tail = targets(meta, data, valid)
        save_npz(target_path, gross=gross, original=original, tail=tail)
    else:
        with np.load(target_path) as saved:
            gross, original, tail = (saved[key] for key in ('gross', 'original', 'tail'))
    labels_by_kind = (original, tail)
    old_tail = load_array(R77/'target.npy')
    np.testing.assert_array_equal(tail[:len(old_tail)-21], old_tail[:-21])
    for arm in ARMS:
        for year in YEARS:
            fit_year(arm, year, dates, valid, inputs, labels_by_kind, deadline)
        if arm == 'Orig27' and archive['orig27_comparison'] == 'pending':
            ranks, orders = arm_predictions(arm, dates, valid.shape[1])
            development = replay(arm, 'development', dates, execution, ranks, orders, deadline)
            reconcile(archive, development, OUT/'baseline-reconciliation.json')
    phases, signals, audits = [], [], []
    for arm in ARMS:
        ranks, orders = arm_predictions(arm, dates, valid.shape[1])
        for period in PERIODS:
            phases.append(replay(arm, period, dates, execution, ranks, orders, deadline))
        signals.append(diagnostics(arm, dates, ranks, orders, valid, gross, deadline))
        audits.append(prefix_audit(meta, data, dates, valid, inputs, arm, execution, ranks, orders, labels_by_kind, deadline))
    budget(deadline, 3)
    report(pd.concat(phases, ignore_index=True), pd.concat(signals, ignore_index=True), audits)
    print('R81 complete', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=95)
    parser.add_argument('--worker-deadline', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seconds < 10:
        parser.error('--seconds must be at least 10')
    if args.worker_deadline is not None:
        global np, pd, rankdata
        import numpy as np
        import pandas as pd
        from scipy.stats import rankdata
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            try:
                run(args.worker_deadline)
            except BudgetStop:
                print('STOP: time budget; committed checkpoints retained', flush=True)
        return 0
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT/'run.lock'
    try:
        with lock.open('x', encoding='ascii') as stream:
            stream.write(str(os.getpid()))
    except FileExistsError:
        parser.error(f'Existing R81 lock: {lock}; remove only after verifying no R81 process is active')
    env = {**os.environ, 'NUMBA_CACHE_DIR': str((OUT/'numba-cache').absolute()),
           'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}
    try:
        with subprocess.Popen([sys.executable, '-B', '-m', 'research.opt_20261202_r81',
                               '--worker-deadline', str(started+args.seconds-3)], env=env) as worker:
            try:
                code = worker.wait(timeout=max(.1, started+args.seconds-time.monotonic()))
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
                code = 0
                print('STOP: watchdog interrupted an unfinished work unit; committed checkpoints retained', flush=True)
    finally:
        for temporary in OUT.rglob('*.tmp'):
            temporary.unlink()
        lock.unlink()
    print(f'R81 exit={code} elapsed={time.monotonic()-started:.1f}s', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
