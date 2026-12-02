"""Frozen R82 inputs, exact H20 reproduction, and fast C and decay stages."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from research import opt_20261202_r81 as r81
from research.opt_20261202_r80_freeze import GOLD, OUT as R80
from research.opt_20261202_r82 import OUT

CACHE = OUT/'cache'
H20_ARM = 'R77_A3_full'
OLD_ARMS = dict(zip(('O', 'OM', 'OP', 'OT', 'OMPT'), r81.ARMS))
NEW_ARMS = {'A_OMT': 20, 'B_H10': 10, 'B_H5': 5}
HORIZONS = (5, 10, 20)
METRICS = ['cagr', 'drawdown', 'sharpe']
REPLAY_FIELDS = METRICS+['total_return', 'mean_exposure', 'annual_turnover']
PROMOTION = dict(cost_mult=2, cagr_delta=.02, sharpe_delta=.10,
                 drawdown_depth_delta_max=0., cagr_wins_min=15,
                 development_cagr_delta=0., continuation_cagr_delta=0.)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def registration(dates, first):
    from research.factor_census import FACTORS
    path = OUT/'frozen.json'
    if path.exists():
        spec = read_json(path)
        for name, expected in spec['identity'].items():
            info = Path(name).stat()
            if [info.st_size, info.st_mtime_ns] != expected:
                raise RuntimeError(f'Frozen input changed: {name}')
        return spec
    months = r81.months_of('2016-01', '2026-01')
    prefix_months = [m for m in months if m <= '2021-06']
    source = Path('research')
    paths = [
        r81.CENSUS/'input_identity.json',
        *(r81.CENSUS/'cache'/f'{key}.npy' for key in ('open', 'close', 'vol')),
        *(r81.LINEAR/f'{key}.npy' for key in ('rank-features', 'valid')),
        *(r81.EXECUTION/f'{key}.npy' for key in r81.EXEC_KEYS),
        *(r81.CACHE/f'minute-{i}.npy' for i in range(6)),
        *(r81.peer_path(m) for m in months),
        r81.CACHE/'targets.npz', r81.OUT/'frozen.json', r81.OUT/'prefix-audit.json',
        r81.OUT/'phases.csv',
        *(r81.prediction_path(arm, y) for arm in OLD_ARMS.values() for y in r81.YEARS),
        r81.CACHE/H20_ARM/'replay-full.json',
        *(r81.PREFIX/f'minute-{i}.npy' for i in range(6)),
        *(r81.PREFIX/f'month-{m}.npz' for m in prefix_months),
        GOLD, R80/'frozen.json', R80/'phase-performance.csv',
        r81.H20/'prediction-ranks.npy', r81.H20/'orders.npy',
        *(source/f'{name}.py' for name in (
            'opt_20261202_r82', 'opt_20261202_r82_experiment', 'opt_20261202_r82_models',
            'opt_20261202_r81', 'opt_20261202_r80', 'opt_20261202_r80_freeze', 'opt_20261202_r80_engine',
            'opt_20261202_r79_engine', 'opt_20261202_r78', 'factor_census',
            'opt_20261202_r77', 'gold_mix_20261106', 'target_return_research',
            'common', 'p0_constants')),
    ]
    identity, hashes = {}, {}
    for file in paths:
        name = file.as_posix()
        before = file.stat()
        hashes[name] = r81.hash_file(file)
        after = file.stat()
        identity[name] = [before.st_size, before.st_mtime_ns]
        if identity[name] != [after.st_size, after.st_mtime_ns]:
            raise RuntimeError(f'Input changed during hashing: {name}')
    approved_r80 = read_json(R80/'frozen.json')
    spec = dict(
        round='R82', created_utc=datetime.now(timezone.utc).isoformat(),
        python=r'D:\anconda3\python.exe', sha256=hashes, identity=identity,
        upstream_data_version=read_json(r81.CENSUS/'input_identity.json')['data_version'],
        source_end=str(dates[-1]), anchor=str(dates[first]),
        start_days=[dict(k=k, date=str(dates[first+k]), phase={h:k % h for h in HORIZONS})
                    for k in range(20)],
        periods=r81.PERIODS, fees=r81.FEES, original_features=FACTORS,
        additional_features='Read-only R81 Min6 and upstream/R81 monthly Peer1; all cached ranks and valid pool reused',
        model_class='HistGradientBoostingRegressor', model=r81.MODEL, model_threads=2,
        new_annual_models=NEW_ARMS, years=list(r81.YEARS), training_first_year=2016,
        labels=dict(entry='adjusted T+1 open', exit='adjusted T+H+1 close',
                    tailvol='positive endpoint prices; trailing close return std_20 (ddof=1), floored at eligible same-day p10; daily centered rank',
                    weights='3 if abs(rank)>=.35 else 1; equal daily mass, mean 1',
                    purge={h:h+1 for h in HORIZONS}, train_stop='exclusive first prediction index minus purge',
                    order='stable descending score, ties by ascending symbol index, first 120'),
        stock_execution=dict(**r81.TRADE, commission=.0003, sell_tax=.001, slippage=.001,
                             stock_cap=.95, opening_gap_abs_max=.04, capacity_per_day=.005,
                             lot=100, t_plus_1=True, final_open_buys=False),
        reproduction=dict(source=H20_ARM, comparison='R81 full replay, 40 accounts, exact float equality',
                          metrics=REPLAY_FIELDS, on_mismatch='stop'),
        module_a=dict(archived_arms=OLD_ARMS, new_arm='A_OMT: Orig27 + Min6, TailVol label',
                      formulas=['OMT-OM-OT+O', 'OMPT-OMT-OP+O', 'OMPT-OMT'],
                      period_accounts='R81 independent resets', aggregate='paired difference first, median second',
                      total_interaction='I_MT + J_P per start; aggregate medians need not add'),
        module_b=dict(horizons=HORIZONS, groups={h:h//5 for h in HORIZONS},
                      review='group g at t ≡ k mod H + 5g (mod H); first entry at actual start',
                      start_pairing='20 actual start dates; dates share history; independent phase summaries weight each distinct p equally',
                      continuation='carried full account evaluated from 2023; development uses the R81 end-of-segment rule',
                      decay='H20 frozen ordering, common finite realized universe and valid dates; Spearman with reranked realized subset, gross benchmark equal weighted; Top12 requires all names realized at all three horizons',
                      net='top-leg round trip deducts same frozen 1x/2x proportional execution costs; gross benchmark',
                      diagnostics='Re-trained H5/H10 prediction diagnostics exported separately',
                      promotion= PROMOTION, only_main_test='H10', h5='diagnostic'),
        module_c=dict(arm='F475_K12 plus H20 R77_A3_full ranks/orders', reference='R80 F475_K12',
                      gold=GOLD.as_posix(), stock_gold_cash=[.475, .475, .05], slots=12,
                      execution=approved_r80['execution'], intervals=approved_r80['intervals'],
                      pairing='same interval, cost and start; continuation carried from full',
                      cash_atol=.0001, interpretation='single fixed configuration point'),
        audit=dict(cutoff=r81.CUTOFF, truncated_inputs='R77 independently truncated minute and peer caches; original ranks and valid pool frozen',
                   checks='exact pre-cutoff fitted-model predictions and strict training maturity; exact fills and returns; account cash, lots, capacity, T+1 and valid pool',
                   failure='invalid result; stop'),
        interpretation='H20 has no promotion rights; prior R81 gates unchanged; all years seen, no independent holdout; H10 pass authorizes forward validation only.',
    )
    r81.write_json(path, spec)
    print(f'Frozen R82: {len(hashes)} SHA-256 identities', flush=True)
    return spec


def stock_account(execution, ranks, orders, start, stop, fee, horizon=20, *, record=False, prefix=False):
    from research.target_return_research import simulate
    rules = {**r81.TRADE, 'period': horizon, 'staggered_slot_groups': horizon//5}
    return simulate(*execution[:6], ranks, orders, execution[6], start, stop,
                    cost_mult=fee, record=record, allow_final_open=prefix, **rules)


def stock_metrics(result, padding):
    from research.target_return_research import stats
    return dict(**stats(np.r_[np.zeros(padding), result[0]]),
                mean_exposure=float(result[2].mean()), annual_turnover=float(result[3].mean()*252))


def reproduce(dates, first, execution, ranks, orders, deadline):
    path = OUT/'h20-reproduction.json'
    if path.exists():
        if read_json(path)['status'] != 'passed':
            raise RuntimeError('H20 precision gate failed')
        return
    source = read_json(r81.CACHE/H20_ARM/'replay-full.json')
    assert len(source) == 40 and {(r['cost_mult'], r['phase']) for r in source} == {
        (fee, k) for fee in r81.FEES for k in range(20)}
    rows = []
    for row in source:
        r81.budget(deadline, 2)
        k, fee = row['phase'], row['cost_mult']
        assert row['first_trade_session'] == dates[first+k]
        result = stock_account(execution, ranks, orders, first+k, len(dates), fee)
        actual = stock_metrics(result, k)
        rows.append(dict(k=k, cost_mult=fee, date=str(dates[first+k]), actual=actual,
                         errors={m: abs(actual[m]-row[m]) for m in REPLAY_FIELDS}))
    errors = {m:max(r['errors'][m] for r in rows) for m in REPLAY_FIELDS}
    passed = not any(errors.values())
    r81.write_json(path, dict(status='passed' if passed else 'failed',
                             accounts=len(rows), max_absolute_error=errors, rows=rows))
    if not passed:
        raise RuntimeError(f'H20 precision gate failed: {errors}')
    print('H20 PASSED: 40/40 accounts, zero absolute error', flush=True)


def module_c(meta, dates, first, dev, execution, valid, ranks, orders, deadline):
    summary_path = OUT/'module-c-summary.csv'
    if summary_path.exists():
        return
    from research.opt_20261202_r80 import check_account, exact_prefix, execution as gold_execution
    from research.opt_20261202_r80_engine import run_r80_engine, targets
    from research.opt_20261202_r80_freeze import KEYS
    from research.target_return_research import stats

    r81.budget(deadline, 3)
    baseline = read_csv(R80/'phase-performance.csv')
    baseline = baseline[baseline.arm.eq('F475_K12')]
    assert len(baseline) == 120
    quotes = read_csv(GOLD)
    source = dict(zip(KEYS, execution[:6]))
    arrays = gold_execution(meta, source, dates, ranks, orders, quotes)
    cut = int(dates.searchsorted(r81.CUTOFF, side='right'))
    short_arrays = gold_execution(meta, source, dates[:cut], ranks[:cut], orders[:cut], quotes)
    weights, slots = targets('F475_K12', np.empty((len(dates), 2)))
    rows, audits = [], []
    for fee in r81.FEES:
        for k in range(20):
            r81.budget(deadline, 1)
            start = first+k
            key = dict(phase=k, cost_mult=fee)
            for interval, stop in (('2018-2022', dev), ('2018-2025', len(dates))):
                n = stop-start
                full = run_r80_engine(*arrays, ranks, orders, weights[:n], slots[:n], start, stop, fee)
                audit = check_account(full, arrays, valid, ranks, start)
                aligned = np.r_[np.zeros(k), full[0]]
                rows.append(dict(**key, interval=interval, **stats(aligned)))
                if stop == len(dates):
                    rows.append(dict(**key, interval='2023-2025', **stats(aligned[dev-first:])))
                    n_prefix = cut-start
                    short = run_r80_engine(*short_arrays, ranks[:cut], orders[:cut],
                                           weights[:n_prefix], slots[:n_prefix], start, cut, fee)
                    audit['prefix_exact_trades'] = exact_prefix(full, short, start, cut)
                audits.append(dict(**key, interval=interval, **audit))
    keys = ['interval', 'cost_mult', 'phase']
    paired = pd.DataFrame(rows).merge(baseline[keys+METRICS], on=keys, suffixes=('', '_r80'), validate='1:1')
    assert len(paired) == 120
    paired['first_trade_session'] = dates[first+paired.phase.to_numpy()]
    for metric in METRICS:
        paired[f'{metric}_delta'] = paired[metric]-paired[f'{metric}_r80']
    paired['drawdown_depth_delta'] = -paired.drawdown_delta
    summary = paired.groupby(keys[:2])[METRICS + [f'{m}_r80' for m in METRICS]
                                      + [f'{m}_delta' for m in METRICS] + ['drawdown_depth_delta']].median()
    summary['starts'] = paired.groupby(keys[:2]).size()
    violations = {v:sum(row[v] for row in audits) for v in (
        'negative_cash_count', 't_plus_1_violations', 'buy_lot_violations',
        'capacity_violations', 'stock_buy_pool_violations')}
    assert not any(violations.values())
    r81.write_json(OUT/'module-c-audit.json', dict(
        accounts=len(audits), prefix_cutoff=r81.CUTOFF, prefix_accounts=40,
        violations=violations, trades=sum(a['trade_count'] for a in audits),
        max_cash_conservation_error=max(a['cash_conservation_error'] for a in audits), checks=audits))
    r81.csv(OUT/'module-c-paired.csv', paired)
    r81.csv(summary_path, summary.reset_index())
    print('Module C complete: 80 audited accounts, 120 paired rows', flush=True)


def signal_rows(dates, first, valid, gross, predictions, deadline):
    rows = []
    for t in range(first, len(dates)-max(gross)-1):
        if t % 64 == 0:
            r81.budget(deadline, 1)
        pool = valid[t].copy()
        for h in gross:
            pool &= np.isfinite(gross[h][t])
        if pool.sum() < 2:
            continue
        for h, (ranks, orders) in predictions.items():
            realized = gross[h][t, pool].astype(float)
            rr = rankdata(realized)
            score = rankdata(-ranks[t, pool])
            benchmark = float(realized.mean())
            ic = float(np.corrcoef(score, rr)[0, 1]) if np.ptp(rr) else np.nan
            row = dict(date=dates[t], horizon=h, rank_ic=ic, realized_pool=len(rr),
                       benchmark_gross=benchmark, top12_gross_excess=np.nan,
                       top12_net_excess_1x=np.nan, top12_net_excess_2x=np.nan)
            ids = orders[t, :12]
            if np.all(ids >= 0) and pool[ids].all():
                top = gross[h][t, ids].astype(float)
                row['top12_gross_excess'] = top.mean()-benchmark
                for fee in r81.FEES:
                    net = (1+top)*(1-.001*fee)*(1-.0013*fee)/((1+.001*fee)*(1+.0003*fee))-1
                    row[f'top12_net_excess_{int(fee)}x'] = net.mean()-benchmark
            rows.append(row)
        if not all(np.isfinite(r['rank_ic']) for r in rows[-len(predictions):]):
            del rows[-len(predictions):]
    return pd.DataFrame(rows)


def module_b_decay(meta, data, dates, first, valid, ranks, orders, deadline):
    path = OUT/'module-b-decay.csv'
    if path.exists():
        return
    from research.factor_census import labels
    r81.budget(deadline, 3)
    with np.load(r81.CACHE/'targets.npz') as cached:
        h20 = cached['gross'][:len(dates)]
    gross = {h:labels(meta, data, h)[:len(dates)] for h in (5, 10)}
    gross[20] = h20
    rows = signal_rows(dates, first, valid, gross, dict.fromkeys(HORIZONS, (ranks, orders)), deadline)
    fields = ['rank_ic', 'top12_gross_excess', 'top12_net_excess_1x', 'top12_net_excess_2x']
    grouped = rows.groupby('horizon')[fields]
    r81.csv(OUT/'module-b-decay-summary.csv',
            grouped.mean().join(grouped.count().add_suffix('_days')).reset_index())
    r81.csv(path, rows)
    print(f'Module B decay complete: {len(rows)//3} common signal dates', flush=True)


def run(deadline):
    from threadpoolctl import threadpool_limits
    from research.factor_census import cache_data
    from research.opt_20261202_r82_models import finish

    r81.np = np
    r81.pd = pd
    r81.rankdata = rankdata
    try:
        with threadpool_limits(limits=2):
            meta, data = cache_data()
            dates = np.asarray(meta['calendar'][meta['start']:])
            dates = dates[:dates.searchsorted('2026-01-01')]
            first, dev = map(int, dates.searchsorted(['2018-01-01', '2023-01-01']))
            assert dates[first] == '2018-01-02' and dates[-1] == '2025-12-31'
            registration(dates, first)
            if (OUT/'complete.json').exists():
                print('R82 already complete', flush=True)
                return
            r81.budget(deadline, 4)
            valid = r81.load_array(r81.LINEAR/'valid.npy')[:len(dates)]
            start = meta['start']
            execution = tuple(np.ascontiguousarray(data[k][start:start+len(dates)]) for k in ('open', 'close'))
            execution += tuple(r81.load_array(r81.EXECUTION/f'{k}.npy')[:len(dates)] for k in r81.EXEC_KEYS)
            ranks, orders = r81.arm_predictions(H20_ARM, dates, valid.shape[1])
            reproduce(dates, first, execution, ranks, orders, deadline)
            module_c(meta, dates, first, dev, execution, valid, ranks, orders, deadline)
            module_b_decay(meta, data, dates, first, valid, ranks, orders, deadline)
            finish(meta, data, dates, valid, execution, (ranks, orders), deadline)
    except r81.BudgetStop:
        print('R82 time budget checkpoint reached.', flush=True)
