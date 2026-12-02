"""Frozen R79 replay, historical comparisons and audit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.factor_census import cache_data
from research.gold_mix_20261106 import install_gold
from research.opt_20261202_r78 import audit_trades, simulate_stock_gold_staggered
from research.opt_20261202_r79_engine import run_candidate
from research.target_return_research import load_execution, simulate, stats

OUT = Path('reports/iter-v2/opt-20261202-r79')
OLD = Path('reports/iter-v2/opt-20261202')
H20 = Path('reports/iter-v2/long-horizon/h20/cache')
VALID = Path('reports/iter-v2/regularized-factor/cache/valid.npy')
QUOTES = Path('reports/iter-v2/gold-diversification-20261106/data/quotes.csv')
ARMS = ('R77_A1_stagger4', 'R70_5050_control_orig', 'R79A_2state')
KEYS = ('open','close','raw_open','pre_close','amount20','volume20')
DIAG = ('stock_target','gold_target','cash_target','stock_actual','gold_actual',
        'cash_actual','rounding_cash','missing_quote','price_limit_or_gap','t_plus_1',
        'capacity','cash_limited','below_one_lot','active_slot_target','stock_holdings')


def signal(close, valid, start, lo):
    good = np.isfinite(close) & (close > 0)
    rolling = pd.DataFrame(np.where(good, close, np.nan)).rolling(60, min_periods=60).mean().to_numpy()
    close = close[start:]
    rolling = rolling[start:]
    eligible = valid & np.isfinite(rolling)
    denominator = eligible.sum(axis=1)
    numerator = (eligible & (close < rolling)).sum(axis=1)
    ratio = np.divide(numerator, denominator, out=np.full(len(close),np.nan), where=denominator>0)
    # Latest 2017 close is eligible to determine the first 2018 open.
    state = np.zeros(len(close), bool)
    recovery = 0
    for t in range(lo,len(close)):
        x = ratio[t-1]
        state[t] = state[t-1]
        if not np.isfinite(x):
            recovery = 0
        elif x > .50:
            state[t] = True
            recovery = 0
        elif state[t-1]:
            recovery += 1
            if recovery == 5:
                state[t] = False
                recovery = 0
    return pd.DataFrame(dict(below_ma60_ratio=ratio, denominator=denominator,
                             numerator=numerator, defensive_at_open=state))


def original(a, ranks, orders, lo, hi, mult):
    return simulate(*(a[k] for k in KEYS),ranks,orders,a['risk_on'],lo,hi,12,20,0,4,
                    mult,100000.,True,False,staggered_slot_groups=4,enforce_daily_capacity=True)


def dispatch(name, a, ranks, orders, state, groups, fixed, lo, hi, mult, pure=False):
    if name == ARMS[0]:

        z = original(a,ranks,orders,lo,hi,mult)
        return z[0], z[5], None, z[2]
    if name == ARMS[1]:
        z = simulate_stock_gold_staggered(*(a[k] for k in KEYS),ranks,orders,groups,
                                          fixed,fixed,lo,hi,mult,False)
        return z[0], z[3], None, z[4]
    returns, trades, diag = run_candidate(*(a[k] for k in KEYS),ranks,orders,state,lo,hi,mult,
                                         *(pure if pure else ()))
    return returns, trades, diag, diag[:,3]


def write(name, frame):
    frame.to_csv(OUT/name,index=False,encoding='utf-8-sig')


def pack(ret, exposure):
    return {**stats(ret), 'mean_stock_exposure': float(exposure.mean())}


def summarize(frame, frozen):
    gate = frozen['promotion']
    frame = frame.assign(joint=(frame.cagr >= gate['min_net_cagr']) &
                               (frame.drawdown >= -gate['max_absolute_drawdown']))
    rows = []
    for keys, g in frame.groupby(['interval','scheme','cost_mult'], sort=False):
        interval,name,mult = keys
        phase0 = g.loc[g.phase.eq(0)].iloc[0]
        rows.append(dict(interval=interval,scheme=name,cost_mult=mult,phases=len(g),
                         phase0_cagr=phase0.cagr,phase0_drawdown=phase0.drawdown,
                         median_cagr=g.cagr.median(),min_cagr=g.cagr.min(),max_cagr=g.cagr.max(),
                         median_drawdown=g.drawdown.median(),worst_drawdown=g.drawdown.min(),
                         mean_stock_exposure=g.mean_stock_exposure.mean(),joint_phases=int(g.joint.sum()),
                         promotion_test=bool(g.joint.sum()>=gate['min_phases']) if mult==2 and name==ARMS[2] else None))
    return pd.DataFrame(rows)


def validate_pure(a, mix, ranks, orders, state, lo, hi):
    baseline = original(a,ranks,orders,lo,hi,1.)
    returns, trades, _ = run_candidate(*(mix[k] for k in KEYS),ranks,orders,
                                        np.zeros_like(state),lo,hi,1.,.95,0.)
    reference = pd.read_csv(OLD/'baseline-phases.csv').query(
        "scheme == @ARMS[0] and phase == 0 and cost_mult == 1").iloc[0]
    for key,value in stats(baseline[0]).items():
        np.testing.assert_allclose(value,reference[key],rtol=0,atol=2e-15)
    n = min(len(trades),len(baseline[5]))
    different = np.flatnonzero(np.any(trades[:n,:7] != baseline[5][:n,:7],axis=1))
    return dict(exact_returns=bool(np.array_equal(returns,baseline[0])),
                exact_ledger=bool(np.array_equal(trades,baseline[5])),
                exact_fills=bool(np.array_equal(trades[:,:7],baseline[5][:,:7])),
                first_different_fill_index=int(different[0]) if len(different) else None,
                stock=.95,gold=0.,candidate_trades=len(trades),baseline_trades=len(baseline[5]),
                candidate=stats(returns),baseline=stats(baseline[0]),
                max_abs_nav_difference=float(np.max(np.abs(100000*np.cumprod(1+returns)-baseline[1]))),
                logic_differences=['previous-close slot budget versus opening account equity',
                                   'scheduled top-ups outside 2pp band versus no top-ups',
                                   'first assigned candidate has no fallback versus A1 continuing down the queue',
                                   'candidate permits final-day buys and records zero closed-return field'])

def main():
    frozen = json.loads((OUT/'frozen.json').read_text())
    meta, a = load_execution()
    _, data = cache_data()
    offset = meta['start']
    dates = np.asarray(meta['calendar'][offset:])
    lo, dev, cut, end = np.searchsorted(dates,['2018-01-01','2023-01-01','2021-07-01','2026-01-01'])
    assert dates[lo]=='2018-01-02' and dates[cut-1]=='2021-06-30' and end>dev
    dates = dates[:end]
    a = {k:a[k][:end] for k in (*KEYS,'risk_on')}
    ranks = np.load(H20/'prediction-ranks.npy',mmap_mode='r')[:end]
    orders = np.load(H20/'orders.npy',mmap_mode='r')[:end]
    valid = np.load(VALID,mmap_mode='r')[:end]
    assert ranks.shape==valid.shape==a['open'].shape and len(orders)==end
    full = signal(data['close'][:offset+end],valid,offset,lo)
    prefix = signal(data['close'][:offset+cut],valid[:cut],offset,lo)
    pd.testing.assert_frame_equal(full.iloc[:cut],prefix,check_exact=True)
    state = full.defensive_at_open.to_numpy()
    full.insert(0,'date',dates)
    full['entered_defense'] = state & ~np.r_[False,state[:-1]]
    full['exited_defense'] = ~state & np.r_[False,state[:-1]]
    write('signal-stats.csv',full.iloc[lo:])
    by_year = full.iloc[lo:].groupby(full.date.str[:4]).agg(
        days=('date','size'), defense_days=('defensive_at_open','sum'),
        entries=('entered_defense','sum'), exits=('exited_defense','sum'),
        valid_ratio_days=('below_ma60_ratio','count')).reset_index(names='year')
    by_year['normal_days'] = by_year.days-by_year.defense_days
    write('signal-years.csv',by_year)

    fixed = np.full(end,.475)
    groups = np.zeros((end,1),np.int32)
    _, mix = install_gold(meta,{**a,'ranks':ranks,'prediction_orders':orders},dates,pd.read_csv(QUOTES))
    pure = validate_pure(a,mix,ranks,orders,state,lo,dev)
    print('candidate pure stock comparison',pure,flush=True)
    prefix_mix = {k:mix[k][:cut] for k in KEYS}
    prefix_returns, prefix_trades, _ = run_candidate(
        *(prefix_mix[k] for k in KEYS),ranks[:cut],orders[:cut],
        prefix.defensive_at_open.to_numpy(),lo,cut,1.)
    old_control = pd.read_csv(OLD/'r78-phases.csv').query("scheme == @ARMS[1]").set_index(['cost_mult','phase'])
    rows, annual, checks, daily = [], [], [], []
    prefix_fills = None
    for interval, hi in [('2018-2022',dev),('2018-2025',end)]:
        for name in ARMS:
            account = a if name == ARMS[0] else mix
            for mult in frozen['fees']:
                for phase in frozen['phases']:
                    start = lo+phase
                    ret,trades,diag,exposure = dispatch(name,account,ranks,orders,state,groups,fixed,start,hi,float(mult))
                    check = audit_trades(trades,account['amount20'][:hi],account['volume20'][:hi])
                    assert all(check[key]==0 for key in ('negative_cash_count','t_plus_1_violations',
                                                         'buy_lot_violations','capacity_violations')), (name,mult,phase,check)
                    ident = dict(interval=interval,scheme=name,cost_mult=mult,phase=phase)
                    checks.append({**ident,**check})
                    aligned = np.r_[np.zeros(phase),ret]
                    row = {**ident,**pack(aligned,exposure)}
                    rows.append(row)
                    if name == ARMS[1] and hi == dev:
                        ref = old_control.loc[(mult,phase)]
                        np.testing.assert_allclose([row[k] for k in ('cagr','drawdown','mean_stock_exposure')],
                                                   [ref[k] for k in ('cagr','drawdown','mean_exposure')],atol=2e-15,rtol=0)
                    if diag is not None:
                        d = pd.DataFrame(diag,columns=DIAG)
                        d = d.assign(**ident,date=dates[start:hi])
                        d['restricted_orders'] = d[['missing_quote','price_limit_or_gap','t_plus_1',
                                                    'capacity','cash_limited']].sum(axis=1)
                        daily.append(d)
                    if hi != end:
                        continue
                    rows.append({**ident,'interval':'2023-2025',**pack(aligned[dev-lo:],exposure[dev-start:])})
                    for period in [*map(str,range(2018,2026)),'2024-02']:
                        mask = np.char.startswith(dates[lo:hi],period)
                        annual.append({**ident,'period':period,**stats(aligned[mask])})
                    if name==ARMS[2] and phase==0 and mult==1:
                        np.testing.assert_array_equal(trades[trades[:,0]<cut],prefix_trades)
                        np.testing.assert_array_equal(ret[:cut-lo],prefix_returns)
                        prefix_fills = len(prefix_trades)
                print(interval,name,mult,'complete',flush=True)
    assert prefix_fills is not None
    frame = pd.DataFrame(rows)
    summary = summarize(frame,frozen)
    write('dev-2018-2022-summary.csv',summary[summary.interval.eq('2018-2022')])
    write('ext-2018-2025-summary.csv',summary[summary.interval.ne('2018-2022')])
    write('phase-performance.csv',frame)
    write('yearly-and-feb2024.csv',pd.DataFrame(annual))
    write('execution-diagnostics.csv',pd.concat(daily,ignore_index=True))
    pairs = []
    idx = ['interval','cost_mult','phase']
    candidate = frame[frame.scheme.eq(ARMS[2])].set_index(idx)
    for control in ARMS[:2]:
        ref = frame[frame.scheme.eq(control)].set_index(idx)
        pairs.append((candidate[['cagr','drawdown']]-ref[['cagr','drawdown']])
                     .rename(columns={'cagr':'cagr_delta','drawdown':'drawdown_improvement'})
                     .reset_index().assign(reference=control))
    write('paired-diff.csv',pd.concat(pairs,ignore_index=True))
    audit = dict(accounts=len(checks),trade_count=sum(x['trade_count'] for x in checks),
                 pure_stock=pure,
                 fixed_control_archive_matching_accounts=40,
                 prefix=dict(end=dates[cut-1],exact_ratio=True,exact_state=True,exact_returns=True,
                             exact_fills=True,trades=prefix_fills),
                 checks=checks)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)
    print(by_year.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()

