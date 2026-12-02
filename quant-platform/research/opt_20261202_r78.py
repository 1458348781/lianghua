"""Frozen R78 crisis signal and one-wallet stock/gold backtest."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

from research.factor_census import cache_data

OUT = Path('reports/iter-v2/opt-20261202')


@njit(cache=True)
def simulate_stock_gold_staggered(op, cl, rawop, pre, amount20, volume20,
                                  ranks, orders, groups, stock_target, gold_target,
                                  lo, hi, cost_mult, decluster, allow_final_open=False):
    """One wallet, 12 stock slots and one independent gold position."""
    gold = op.shape[1] - 1
    held = np.full(13, -1, np.int32)
    units = np.zeros(13)
    marks = np.zeros(13)
    bought = np.full(13, -1, np.int32)
    missing = np.zeros(13, np.int32)
    trades = np.zeros(((hi-lo)*30, 10))
    ntrade = 0
    returns = np.zeros(hi-lo)
    exposure = np.zeros(hi-lo)
    stock_exposure = np.zeros(hi-lo)
    turnover = np.zeros(hi-lo)
    diagnostic = np.zeros(4)
    cash = 100000.
    previous = cash
    commission, tax, slip = .0003*cost_mult, .001*cost_mult, .001*cost_mult
    for t in range(lo, hi):
        s = t-1
        used_qty = np.zeros(op.shape[1])
        used_value = np.zeros(op.shape[1])
        stock_value = 0.
        for j in range(12):
            if held[j] >= 0:
                stock_value += units[j]*marks[j]
        stock_limit = max(0., stock_target[s]*previous)
        pure_stock = stock_target[s] == .95 and gold_target[s] == 0.
        lower_stock = s > 0 and stock_target[s] < stock_target[s-1]
        trim = not pure_stock and (stock_value > stock_limit*1.02 or lower_stock)
        trim_fraction = max(0., 1.-stock_limit/stock_value) if trim and stock_value > 0 else 0.
        gold_value = units[12]*marks[12]
        gold_limit = gold_target[s]*previous
        gold_changed = s > 0 and gold_target[s] != gold_target[s-1]
        gold_sell = gold_value > gold_limit*1.02 or (gold_changed and gold_target[s] < gold_target[s-1])
        gold_buy = gold_value < gold_limit*.98 or (gold_changed and gold_target[s] > gold_target[s-1])
        rejected = np.zeros(12, dtype=np.bool_)
        # All sells precede all buys; stock sells precede gold sells.
        for j in range(13):
            sid = held[j]
            if sid < 0 or bought[j] >= t:
                continue
            price, rp, pc = op[t,sid], rawop[t,sid], pre[t,sid]
            if not (np.isfinite(price) and price > 0 and np.isfinite(rp) and rp > 0 and np.isfinite(pc) and pc > 0) or rp <= pc*.952:
                continue
            desired = 0.
            if j < 12:
                review = ((t-lo)%20) == (j%4)*5
                exit_position = review and ranks[s,sid] > 48
                if decluster and review:
                    gid = groups[s,sid]
                    better = 0
                    for k in range(12):
                        other = held[k]
                        if other >= 0 and groups[s,other] == gid and (ranks[s,other] < ranks[s,sid] or (ranks[s,other] == ranks[s,sid] and other < sid)):
                            better += 1
                    if better >= 2:
                        exit_position = True
                rejected[j] = exit_position
                desired = units[j] if exit_position else units[j]*trim_fraction
            else:
                desired = max(0., units[j]-gold_target[s]*previous/price) if gold_sell else 0.
            if desired <= 0:
                continue
            av, vv = amount20[s,sid]*.005, volume20[s,sid]*.005
            if not (np.isfinite(av) and np.isfinite(vv) and av > 0 and vv > 0):
                continue
            held_raw = units[j]*price/rp
            cap = min(vv, av/(rp*(1-slip)))
            full_exit = j < 12 and exit_position
            if full_exit and cap >= held_raw:
                raw_qty = held_raw
            else:
                raw_qty = np.floor(min(desired*price/rp,cap)/100)*100
                if j < 12 and 0 < held_raw-raw_qty < 100:
                    raw_qty = max(0.,raw_qty-100)
            if raw_qty <= 0:
                continue
            qty = raw_qty*rp/price
            value = raw_qty*rp*(1-slip)
            fee = value*(commission+tax)
            cash += value-fee
            units[j] -= qty
            used_qty[sid] += raw_qty
            used_value[sid] += value
            turnover[t-lo] += raw_qty*rp/max(previous,1.)/2
            trades[ntrade] = np.array([t,sid,-1.,raw_qty,rp*(1-slip),value-fee,fee,0.,t-bought[j],0.])
            ntrade += 1
            if units[j] <= 1e-8:
                held[j] = -1
                units[j] = 0.
                trades[ntrade-1,9] = 1.
        # Gold has an independent slot and is considered every trading day.
        sid = gold
        price, rp, pc = op[t,sid], rawop[t,sid], pre[t,sid]
        if gold_buy and np.isfinite(price) and price > 0 and np.isfinite(rp) and rp > 0 and np.isfinite(pc) and pc > 0 and -.04 <= rp/pc-1 <= .04:
            av, vv = amount20[s,sid]*.005-used_value[sid], volume20[s,sid]*.005-used_qty[sid]
            allocation = max(0., gold_target[s]*previous-units[12]*price)
            budget = min(allocation, max(0., cash-.05*previous)/(1+commission), av)
            if np.isfinite(budget) and np.isfinite(vv) and budget > 0 and vv > 0:
                raw_qty = min(np.floor(budget/(rp*(1+slip))/100)*100, np.floor(vv/100)*100)
                if raw_qty >= 100:
                    value = raw_qty*rp*(1+slip); fee=value*commission
                    if cash-value-fee >= -.00001:
                        cash -= value+fee; held[12]=sid; units[12]+=raw_qty*rp/price
                        used_qty[sid]+=raw_qty; used_value[sid]+=value
                        marks[12]=price; bought[12]=t; missing[12]=0
                        turnover[t-lo]+=value/max(previous,1.)/2
                        trades[ntrade]=np.array([t,sid,1.,raw_qty,rp*(1+slip),-value-fee,fee,0.,0.,0.]); ntrade+=1
        # Entries are restricted to the three stock slots whose group is due.
        stock_remaining = stock_target[s]*previous
        equity_open = cash
        for k in range(12):
            if held[k] >= 0:
                stock_remaining -= units[k]*marks[k]
                opening=op[t,held[k]]
                equity_open += units[k]*(opening if np.isfinite(opening) and opening>0 else marks[k])
        for j in range(12):
            if ((t-lo)%20) != (j%4)*5:
                continue
            existing = held[j]
            if (t == hi-1 and not allow_final_open) or (existing >= 0 and (pure_stock or rejected[j] or ranks[s,existing]>48)):
                continue
            if existing >= 0 and decluster:
                better=0
                for k in range(12):
                    other=held[k]
                    if other >= 0 and groups[s,other] == groups[s,existing] and (ranks[s,other] < ranks[s,existing] or (ranks[s,other] == ranks[s,existing] and other < existing)):
                        better += 1
                if better >= 2: continue
            limit = 1 if existing >= 0 else min(12, orders.shape[1])
            for oi in range(limit):
                sid = existing if existing >= 0 else int(orders[s,oi])
                if sid < 0 or sid >= gold:
                    continue
                owned = False; same_group = 0
                for k in range(12):
                    other = held[k]
                    if other == sid: owned = True
                    if other >= 0 and groups[s,other] == groups[s,sid]: same_group += 1
                if (owned and existing < 0) or (decluster and existing < 0 and same_group >= 2):
                    continue
                price, rp, pc = op[t,sid], rawop[t,sid], pre[t,sid]
                if not (np.isfinite(price) and price > 0 and np.isfinite(rp) and rp > 0 and np.isfinite(pc) and pc > 0) or not (-.04 <= rp/pc-1 <= .04):
                    continue
                av, vv = amount20[s,sid]*.005-used_value[sid], volume20[s,sid]*.005-used_qty[sid]
                slot_budget = stock_target[s]*previous/12
                if existing >= 0: slot_budget = max(0., slot_budget-units[j]*price)
                if pure_stock:
                    budget = min(equity_open*.95/12, cash/(1+commission), av)
                else:
                    budget = min(slot_budget, max(0.,stock_remaining), max(0.,cash-.05*previous)/(1+commission), av)
                if not (np.isfinite(budget) and np.isfinite(vv) and budget > 0 and vv > 0):
                    continue
                raw_qty = min(np.floor(budget/(rp*(1+slip))/100)*100, np.floor(vv/100)*100)
                if raw_qty < 100:
                    if budget < 100*rp*(1+slip): diagnostic[0] += 1
                    continue
                diagnostic[1] += max(0., budget-np.floor(budget/(rp*(1+slip))/100)*100*rp*(1+slip))
                diagnostic[2] += 1
                diagnostic[3] += slot_budget
                value=raw_qty*rp*(1+slip); fee=value*commission
                if cash-value-fee < -1e-5:
                    continue
                cash -= value+fee; held[j]=sid; units[j]+=raw_qty*rp/price
                used_qty[sid]+=raw_qty; used_value[sid]+=value; stock_remaining-=raw_qty*rp
                marks[j]=price; bought[j]=t; missing[j]=0
                turnover[t-lo]+=value/max(previous,1.)/2
                trades[ntrade]=np.array([t,sid,1.,raw_qty,rp*(1+slip),-value-fee,fee,0.,0.,0.]); ntrade+=1
                break
        equity = cash; invested = 0.; stock_invested = 0.
        for j in range(13):
            sid=held[j]
            if sid < 0: continue
            p=cl[t,sid]
            if np.isfinite(p) and p > 0:
                marks[j]=p; missing[j]=0
            else:
                missing[j]+=1
                if missing[j]>60: marks[j]=0.
            invested+=units[j]*marks[j]
            if j < 12: stock_invested+=units[j]*marks[j]
        equity+=invested
        returns[t-lo]=equity/previous-1 if previous>0 else 0.
        exposure[t-lo]=invested/max(equity,1.)
        stock_exposure[t-lo]=stock_invested/max(equity,1.)
        previous=equity
    return returns, exposure, turnover, trades[:ntrade], stock_exposure, held, units, marks, diagnostic


def audit_trades(trades, amount20, volume20, initial_cash=100000.):
    """Audit recorded fills independently; raw shares and execution price are required.

    Columns follow the existing engine: day, symbol, side, raw shares, execution
    price, cashflow, fee, closed return, position age, complete-close flag.
    This checks recorded fills, not whether every required order was attempted.
    """
    trades = np.asarray(trades)
    if trades.ndim != 2 or trades.shape[1] < 10:
        raise ValueError('Expected a two-dimensional trade ledger with ten columns')
    if not len(trades):
        return {'minimum_cash': float(initial_cash), 'negative_cash_count': 0,
                't_plus_1_violations': 0, 'buy_lot_violations': 0,
                'capacity_violations': 0, 'trade_count': 0}
    if not np.isfinite(trades[:, :9]).all() or np.any(np.diff(trades[:, 0]) < 0):
        raise ValueError('Invalid or nonchronological trade ledger')
    days = trades[:, 0].astype(int)
    ids = trades[:, 1].astype(int)
    if np.any(days <= 0) or np.any(days >= len(amount20)) or np.any(ids < 0) or np.any(ids >= amount20.shape[1]):
        raise ValueError('Trade ledger day or asset index outside capacity arrays')
    if not np.all(np.isin(trades[:, 2], [-1, 1])) or np.any(trades[:, 3] <= 0):
        raise ValueError('Invalid trade side or quantity')
    cash = initial_cash + np.cumsum(trades[:, 5])
    buy = trades[:, 2] > 0
    sell = ~buy
    lot_error = np.abs(trades[buy, 3] / 100 - np.round(trades[buy, 3] / 100)) > 1e-5
    frame = pd.DataFrame({'day': days, 'id': ids, 'qty': trades[:, 3],
                          'value': np.abs(trades[:, 3] * trades[:, 4])})
    totals = frame.groupby(['day', 'id'])[['qty', 'value']].sum()
    index = totals.index
    prev = index.get_level_values('day').to_numpy() - 1
    symbol = index.get_level_values('id').to_numpy()
    qty_limit = volume20[prev, symbol] * .005
    value_limit = amount20[prev, symbol] * .005
    bad = (~np.isfinite(qty_limit) | ~np.isfinite(value_limit) |
           (totals.qty.to_numpy() > qty_limit + .01) |
           (totals.value.to_numpy() > value_limit + .01))
    return {'minimum_cash': float(min(initial_cash, cash.min())),
            'negative_cash_count': int((cash < -1e-5).sum()),
            't_plus_1_violations': int((trades[sell, 8] < 1).sum()),
            'buy_lot_violations': int(lot_error.sum()),
            'capacity_violations': int(bad.sum()), 'trade_count': len(trades)}


def build_signal(meta, data, valid):
    start = meta['start']
    dates = np.asarray(meta['calendar'][start:])
    end = int(np.searchsorted(dates, '2023-01-01'))
    dates = dates[:end]
    close = np.asarray(data['close'][start-1:start+end], dtype=np.float32)
    full = np.full(end, np.nan)
    large = np.full(end, np.nan)
    breadth = np.full(end, np.nan)
    for t in range(end):
        prior, current = close[t], close[t+1]
        pool = valid[t] & np.isfinite(prior) & np.isfinite(current) & (prior > 0) & (current > 0)
        ids = np.flatnonzero(pool)
        if not len(ids):
            continue
        r = current[ids] / prior[ids] - 1
        full[t] = np.mean(r, dtype=np.float64)
        breadth[t] = np.mean(r < -.05)
        # The top 20% is defined on the current valid pool, independent of return availability.
        all_ids = np.flatnonzero(valid[t] & np.isfinite(data['amount'][start+t]))
        if not len(all_ids):
            continue
        order = np.argsort(-data['amount'][start+t, all_ids], kind='stable')
        top = all_ids[order[:int(np.ceil(len(all_ids)*.2))]]
        top = top[pool[top]]
        if len(top):
            large[t] = np.mean(current[top]/prior[top]-1, dtype=np.float64)
    full_series = pd.Series(full)
    large_series = pd.Series(large)
    compound10 = (1+full_series).rolling(10, min_periods=10).apply(np.prod, raw=True)-1
    large10 = (1+large_series).rolling(10, min_periods=10).apply(np.prod, raw=True)-1
    spread = compound10-large10
    threshold = spread.shift(1).rolling(252, min_periods=252).quantile(.1)
    stress = (spread < threshold).to_numpy()
    ret5 = (1+full_series).rolling(5, min_periods=5).apply(np.prod, raw=True)-1
    breadth3 = pd.Series(breadth).rolling(3, min_periods=3).mean()
    crash = ((ret5 < -.05) | (breadth3 > .25)).to_numpy()
    crisis = np.zeros(end, dtype=bool)
    active = False
    quiet = 0
    for t in range(end):
        if not active and stress[t] and crash[t]:
            active = True
            quiet = 0
        elif active:
            quiet = quiet+1 if not stress[t] and not crash[t] else 0
            if quiet >= 5:
                active = False
                quiet = 0
        crisis[t] = active
    quotes = pd.read_csv('reports/iter-v2/gold-diversification-20261106/data/quotes.csv')
    gold = quotes.set_index('date')['close'].reindex(dates).astype(float)
    gold20 = gold/gold.shift(20)-1
    frame = pd.DataFrame({'date':dates, 'full_return':full, 'large_return':large,
                          'breadth_below_minus5':breadth, 'spread_10':spread,
                          'spread_prior_252_p10':threshold, 'stress_spread':stress,
                          'full_return_5':ret5, 'breadth_mean_3':breadth3,
                          'breadth_crash':crash, 'crisis_on':crisis, 'gold_return_20':gold20.to_numpy()})
    return frame


def run_accounts(meta, signal):
    import json
    from research.target_return_research import load_execution, stats
    from research.gold_mix_20261106 import install_gold
    meta, a = load_execution()
    dates = np.asarray(meta['calendar'][meta['start']:])
    end = int(np.searchsorted(dates, '2023-01-01'))
    dates = dates[:end]
    lo = int(np.searchsorted(dates, '2018-01-01'))
    keys = ['open','close','raw_open','pre_close','amount20','volume20','risk_on']
    a = {k: a[k][:end] for k in keys}
    orig = Path('reports/iter-v2/long-horizon/h20/cache')
    oldrank = np.load(orig/'prediction-ranks.npy', mmap_mode='r')[:end]
    oldorders = np.load(orig/'orders.npy', mmap_mode='r')[:end]
    newrank = np.load(OUT/'r77-cache/prediction-ranks.npy', mmap_mode='r')[:end]
    neworders = np.load(OUT/'r77-cache/orders.npy', mmap_mode='r')[:end]
    a['ranks']=oldrank; a['prediction_orders']=oldorders
    quotes = pd.read_csv('reports/iter-v2/gold-diversification-20261106/data/quotes.csv')
    _,a=install_gold(meta,a,dates,quotes)
    gold = a['gold_index']
    groups = np.load(OUT/'r77-cache/group-ids.npy',mmap_mode='r')[:end]
    signal = signal.iloc[:end]
    crisis = signal.crisis_on.to_numpy(bool)
    gold20 = signal.gold_return_20.to_numpy(float)
    if np.any(crisis & ~np.isfinite(gold20)):
        raise ValueError('Gold momentum unavailable during crisis; frozen fallback is undefined')
    stock_dynamic=np.where(crisis,.2,.85)
    gold_dynamic=np.where(crisis,np.where(gold20<=0,.35,.75),.1)
    fixed=np.full(end,.475)
    configs=[('R78_orig_stagger',oldrank,oldorders,False,stock_dynamic,gold_dynamic),
             ('R78_new_stagger',newrank,neworders,False,stock_dynamic,gold_dynamic),
             ('R78_new_decluster',newrank,neworders,True,stock_dynamic,gold_dynamic),
             ('R70_5050_control_orig',oldrank,oldorders,False,fixed,fixed),
             ('R70_5050_control_new',newrank,neworders,False,fixed,fixed)]
    pure=simulate_stock_gold_staggered(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],oldrank,oldorders,groups,np.full(end,.95),np.zeros(end),lo,end,1.,False)
    pure_stats=stats(pure[0]); pure_exposure=float(np.mean(pure[4]))
    ref=pd.read_csv(OUT/'baseline-phases.csv').query("scheme == 'R77_A1_stagger4' and cost_mult == 1.0 and phase == 0").iloc[0]
    print('pure-stock gate',pure_stats['cagr'],pure_stats['drawdown'],pure_exposure,'reference',ref.cagr,ref.drawdown,flush=True)
    if abs(pure_stats['cagr']-ref.cagr)>.015 or abs(pure_stats['drawdown']-ref.drawdown)>.015 or not .87<=pure_exposure<=.90:
        raise ValueError('Pure-stock equivalence gate failed: R78 replay is blocked')
    def run(config,phase,mult):
        name,rank,orders,cluster,stock,goldweight=config
        z=simulate_stock_gold_staggered(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,groups,stock,goldweight,lo+phase,end,mult,cluster)
        check=audit_trades(z[3],a['amount20'],a['volume20'])
        remaining_ids=z[5][:12]; positions=np.flatnonzero(remaining_ids>=0)
        residual=0
        for j in positions:
            sid=remaining_ids[j]; op=a['open'][end-1,sid]; raw=a['raw_open'][end-1,sid]
            if np.isfinite(op) and np.isfinite(raw) and raw>0:
                raw_qty=z[6][j]*op/raw
                if 1 <= raw_qty < 100: residual+=1
        check['ending_stock_slots']=int(len(positions)); check['ending_odd_lot_slots']=int(residual)
        for key in ('negative_cash_count','t_plus_1_violations','buy_lot_violations','capacity_violations'):
            if check[key]: raise ValueError(f'{name} cost {mult} phase {phase}: {key}={check[key]}')
        row={'scheme':name,'cost_mult':mult,'phase':phase,**stats(np.r_[np.zeros(phase),z[0]]),
             'mean_exposure':float(np.mean(z[4])),'annual_turnover':float(np.mean(z[2])*252),
             'mean_exposure_after_15':float(np.mean(z[4][15:])),
             'unaffordable_attempts':int(z[8][0]),'buy_rounding_unused':float(z[8][1]),
             'stock_buy_count':int(z[8][2]),'buy_slot_budget':float(z[8][3]),
             'crisis_fraction':float(np.mean(crisis[lo+phase:end]))}
        return row,check
    control=[run(configs[3],phase,1.)[0] for phase in range(20)]
    stock_exposure=float(np.mean([r['mean_exposure'] for r in control]))
    median_cagr=float(np.median([r['cagr'] for r in control]))
    print('50/50 control gate',stock_exposure,median_cagr,flush=True)
    diag=pd.DataFrame(control)
    print('50/50 diagnostics', 'post_15',diag.mean_exposure_after_15.mean(), 'unaffordable_attempts',diag.unaffordable_attempts.sum(), 'buy_rounding_unused_mean',diag.buy_rounding_unused.sum()/max(1,diag.stock_buy_count.sum()),flush=True)
    if not .40<=stock_exposure<=.48 or not .07<=median_cagr<=.15:
        raise ValueError('50/50 control gate failed: R78 replay is blocked')
    row,check=run(configs[0],0,1.)
    print('first real-account audit',check,flush=True)
    rows=[]; audits=[]
    for config in configs:
        for mult in [1.,2.]:
            for phase in range(20):
                row,check=run(config,phase,mult)
                rows.append(row); audits.append({'scheme':config[0],'cost_mult':mult,'phase':phase,**check})
            print(config[0],mult,'done',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'r78-phases.csv',index=False,encoding='utf-8-sig')
    (OUT/'r78-ledger-audit.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    return rows,audits


def main():
    meta, data = cache_data()
    valid = np.load('reports/iter-v2/regularized-factor/cache/valid.npy', mmap_mode='r')
    signal = build_signal(meta, data, valid)
    development = signal[signal.date.ge('2018-01-01')].copy()
    development.to_csv(OUT/'r78-crisis-signal.csv', index=False, encoding='utf-8-sig')
    years = development.groupby(development.date.str[:4]).agg(days=('crisis_on','size'),crisis_days=('crisis_on','sum'))
    years['crisis_fraction'] = years.crisis_days/years.days
    years.to_csv(OUT/'r78-crisis-years.csv', encoding='utf-8-sig')
    print(years.to_string(), flush=True)
    rows,audits=run_accounts(meta,signal)
    from research.opt_20261202_r77 import report
    report()
    import json
    diag=pd.DataFrame(rows).query("scheme == 'R70_5050_control_orig' and cost_mult == 1.0")
    stock_exposure=float(diag.mean_exposure.mean()); median_cagr=float(diag.cagr.median())
    path=OUT/'audit.json'
    audit=json.loads(path.read_text(encoding='utf-8'))
    audit['r78_status']='200 accounts replayed; recorded-fill checks passed; full causal audit pending'
    audit['r78_account_audit']={'accounts':len(audits),'trade_count':sum(x['trade_count'] for x in audits),
        'minimum_cash':min(x['minimum_cash'] for x in audits),
        'negative_cash_count':sum(x['negative_cash_count'] for x in audits),
        't_plus_1_violations':sum(x['t_plus_1_violations'] for x in audits),
        'buy_lot_violations':sum(x['buy_lot_violations'] for x in audits),
        'capacity_violations':sum(x['capacity_violations'] for x in audits),
        'scope':'recorded cashflow, recorded sell age, buy raw shares and grouped daily fill amounts and volumes; not an independent reconstruction of T+1 lots',
        'fixed_control_exposure_gate':'user authorized 0.40-0.48 after diagnosing rounding; inspect diagnostics in r78-phases.csv'}
    audit['r78_acceptance']={'pure_stock_gate':'passed against R77 A1 phase 0', 'control_stock_exposure':stock_exposure,
        'control_cagr_median':median_cagr,'control_exposure_after_15':float(diag.mean_exposure_after_15.mean()),
        'control_unaffordable_attempts':int(diag.unaffordable_attempts.sum()),
        'control_mean_buy_rounding_unused':float(diag.buy_rounding_unused.sum()/max(1,diag.stock_buy_count.sum())),
        'control_exposure_gate':'0.40-0.48 per user 2026-12-02; prior 0.44-0.48 gate replaced',
        'two_percent_tolerance':'user requested, not explicit in frozen registration'}
    audit['uncompleted']=['R77 complete transaction audit','full causal audit','full regression tests']
    path.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    conclusion=OUT/'结论.md'
    text=conclusion.read_text(encoding='utf-8')
    text=text.replace('# 阶段一：R77 已回放，R78 未完成','# 阶段一：R77 与 R78 已回放，审计未完成')
    text=text.replace('R78 信号已按冻结阈值计算，但股金单资金池引擎及五组回放均未完成，不得推断其收益或宣称账本合规。',
        'R78 信号及五组 200 个账户回放已完成，成交记录检查现金、买入整手、记录年龄与日容量通过；全链路审计未完成。固定对照期末多数股票槽位被不足 100 股的零股占据，在整百股卖出规则下无法释放，股票实际仓位远低于 47.5% 目标，配对结果存在重大执行口径限制。')
    conclusion.write_text(text,encoding='utf-8')


if __name__ == '__main__':
    main()
