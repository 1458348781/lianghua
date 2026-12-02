"""Frozen R77 development experiment, resumable at feature, month and year boundaries."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

OUT = Path('reports/iter-v2/opt-20261202')
CACHE = OUT / 'r77-cache'
LINEAR = Path('reports/iter-v2/regularized-factor/cache')


def pairwise_correlations(window):
    """Return pairwise-complete correlations for stocks with 200 observations."""
    valid = np.isfinite(window)
    ids = np.flatnonzero(valid.sum(axis=0) >= 200)
    m = valid[:, ids].astype(np.float32)
    x = np.where(valid[:, ids], window[:, ids], 0).astype(np.float32)
    count = m.T @ m
    sums = x.T @ m
    sums_sq = (x * x).T @ m
    cross = x.T @ x
    safe = np.maximum(count, 1)
    variance = np.maximum(sums_sq - sums * sums / safe, 0)
    covariance = cross - sums * sums.T / safe
    denom = np.sqrt(variance * variance.T)
    rho = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(covariance, denom, out=rho, where=(count >= 200) & (denom > 0))
    np.fill_diagonal(rho, np.nan)
    return ids, rho


def peer_and_groups(ids, rho, symbol_count):
    """Stable positive top-10 peers and greedy representative clusters."""
    peers = np.full((symbol_count, 10), -1, dtype=np.int32)
    groups = np.arange(symbol_count, dtype=np.int32)
    representatives = []
    for i, sid in enumerate(ids):
        candidates = np.flatnonzero(rho[i] > 0)
        if len(candidates) >= 10:
            order = np.argsort(-rho[i, candidates], kind='stable')[:10]
            peers[sid] = ids[candidates[order]]
        matches = np.flatnonzero(rho[i, representatives] >= 0.6)
        if len(matches):
            groups[sid] = ids[representatives[matches[0]]]
        else:
            representatives.append(i)
    return peers, groups


def rank_feature(values, valid):
    result = np.zeros(values.shape, dtype=np.float32)
    good = valid & np.isfinite(values)
    ids = np.flatnonzero(good)
    if len(ids):
        result[ids] = (rankdata(values[ids]) - .5) / len(ids) - .5
    return result, len(ids)


def remaining(deadline, reserve=0):
    return time.monotonic() + reserve < deadline


def prepare_features(meta, data, dates, valid, end, deadline):
    n = valid.shape[1]
    raw = np.load('reports/iter-v2/minute-features/cache/intraday-raw.npy', mmap_mode='r')
    for j in range(6):
        path = CACHE / f'minute-{j}.npy'
        done = CACHE / f'minute-{j}.json'
        if done.exists():
            continue
        if not remaining(deadline, 15):
            return False
        begun = time.monotonic()
        smooth = pd.DataFrame(raw[:end, :, j]).rolling(20, min_periods=10).mean().to_numpy(dtype='float32')
        out = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(end, n))
        count = 0
        for t in range(end):
            out[t], c = rank_feature(smooth[t], valid[t]); count += c
        out.flush(); del out, smooth
        done.write_text(json.dumps({'valid_observations': count, 'eligible_observations': int(valid[:end].sum()),
                                    'seconds': time.monotonic()-begun}), encoding='utf-8')
        print('minute', j, 'done', flush=True)
    full_dates = np.array(meta['calendar'])
    start = meta['start']
    close = np.asarray(data['close'][:start+end], dtype=np.float32)
    vol = data['vol'][:start+end]
    prices = np.where((close > 0) & (vol > 0), close, np.nan)
    returns = np.full(prices.shape, np.nan, dtype=np.float32)
    np.divide(prices[1:], prices[:-1], out=returns[1:]); returns[1:] -= 1
    months = np.array(dates[:end], dtype='datetime64[M]')
    full_months = np.array(full_dates[:start+end], dtype='datetime64[M]')
    ends = np.r_[np.flatnonzero(full_months[1:] != full_months[:-1]), len(full_months)-1]
    firsts = np.r_[0, np.flatnonzero(months[1:] != months[:-1])+1]
    last = np.r_[firsts[1:], end]
    for first, stop in zip(firsts, last):
        name = str(months[first]); path = CACHE / f'month-{name}.npz'
        if path.exists():
            continue
        if not remaining(deadline, 12):
            return False
        cutoff = ends[ends <= start+first-20][-1]
        if cutoff < 252:
            raise ValueError(f'insufficient prehistory for {name}')
        ids, rho = pairwise_correlations(returns[cutoff-251:cutoff+1])
        peers, groups = peer_and_groups(ids, rho, n)
        feature = np.zeros((stop-first, n), dtype=np.float32)
        coverage = 0
        for t in range(first, stop):
            absolute = start+t
            horizon = prices[absolute] / prices[absolute-20] - 1
            spread = np.full(n, np.nan, dtype=np.float32)
            have = (peers >= 0).all(axis=1)
            p = peers[have]
            spread[have] = np.mean(horizon[p], axis=1) - horizon[have]
            feature[t-first], c = rank_feature(spread, valid[t]); coverage += c
        np.savez_compressed(path, peers=peers, groups=groups, feature=feature,
                            first=first, stop=stop, cutoff=str(full_dates[cutoff]), coverage=coverage,
                            eligible=int(valid[first:stop].sum()))
        print('month', name, 'done', flush=True)
    return True


def assemble_features(dates, valid, end):
    done = CACHE/'features.complete.json'; path = CACHE/'features.npy'
    if done.exists():
        return
    n = valid.shape[1]
    original = np.load(LINEAR/'rank-features.npy', mmap_mode='r')
    x = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(end,n,34))
    x[:,:,:27] = original[:end]
    coverage = {}
    for j in range(6):
        x[:,:,27+j] = np.load(CACHE/f'minute-{j}.npy', mmap_mode='r')
        info = json.loads((CACHE/f'minute-{j}.json').read_text())
        coverage[f'minute_{j}'] = info['valid_observations']/info['eligible_observations']
    groups = np.lib.format.open_memmap(CACHE/'group-ids.npy', mode='w+', dtype='int32', shape=(end,n))
    covered = eligible = 0
    for p in sorted(CACHE.glob('month-*.npz')):
        z = np.load(p); first, stop = int(z['first']), int(z['stop'])
        x[first:stop,:,33] = z['feature']; groups[first:stop] = z['groups']
        covered += int(z['coverage']); eligible += int(z['eligible'])
    x.flush(); groups.flush()
    coverage['peer_leadlag_20'] = covered/eligible
    done.write_text(json.dumps(coverage, indent=2), encoding='utf-8')


def build_target(meta, data, valid, end):
    p = CACHE/'target.npy'
    if (CACHE/'target.complete').exists():
        return
    start = meta['start']; n = valid.shape[1]
    close = np.asarray(data['close'][:start+end], dtype=np.float32)
    daily = np.full(close.shape, np.nan, dtype=np.float32)
    np.divide(close[1:],close[:-1],out=daily[1:],where=(close[1:]>0)&(close[:-1]>0)); daily[1:] -= 1
    std = pd.DataFrame(daily[max(0,start-20):]).rolling(20,min_periods=20).std(ddof=1).to_numpy(dtype='float32')
    std = std[start-max(0,start-20):]
    target = np.lib.format.open_memmap(p, mode='w+', dtype='float32', shape=(end,n)); target[:] = np.nan
    for t in range(end-21):
        s = std[t]; eligible = valid[t] & np.isfinite(s)
        if not eligible.any(): continue
        floor = np.percentile(s[eligible], 10)
        if not np.isfinite(floor) or floor <= 0: continue
        op = data['open'][start+t+1]; cl = data['close'][start+t+21]
        good = eligible & (s>0) & (op>0) & (cl>0)
        ids = np.flatnonzero(good)
        if len(ids):
            value = (cl[ids]/op[ids]-1)/np.maximum(s[ids],floor)
            target[t,ids] = (rankdata(value)-.5)/len(ids)-.5
    target.flush(); (CACHE/'target.complete').write_text('complete', encoding='utf-8')


def fit_models(dates, valid, end, frozen, deadline):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    x = np.load(CACHE/'features.npy', mmap_mode='r'); target = np.load(CACHE/'target.npy', mmap_mode='r')
    n = valid.shape[1]
    for year in range(2018,2023):
        done = CACHE/f'prediction-{year}.npz'
        if done.exists(): continue
        if not remaining(deadline, 35): return False
        boundary = int(np.searchsorted(dates, f'{year}-01-01')); stop = boundary-21
        mask = np.isfinite(target[:stop]); y = np.asarray(target[:stop][mask]); xx = np.asarray(x[:stop][mask])
        weights = np.where(np.abs(y)>=.35, 3., 1.)
        sums = np.zeros(stop, dtype=np.float64)
        np.add.at(sums, np.nonzero(mask)[0], weights)
        weights /= sums[np.nonzero(mask)[0]]
        weights *= len(weights)/np.count_nonzero(sums)
        model = HistGradientBoostingRegressor(**frozen['r77']['model'])
        model.fit(xx,y,sample_weight=weights); del xx,y,mask,weights
        joblib.dump(model,CACHE/f'model-{year}.joblib')
        hi = min(end,int(np.searchsorted(dates,f'{year+1}-01-01')))
        ranks = np.full((hi-boundary,n),32767,dtype=np.int16)
        orders = np.full((hi-boundary,120),-1,dtype=np.int16)
        for t in range(boundary,hi):
            ids = np.flatnonzero(valid[t])
            if not len(ids): continue
            pred = model.predict(np.asarray(x[t,ids])); seq = ids[np.argsort(-pred,kind='stable')]
            ranks[t-boundary,seq] = np.arange(1,len(seq)+1)
            orders[t-boundary,:min(120,len(seq))] = seq[:120]
        np.savez_compressed(done, ranks=ranks, orders=orders, boundary=boundary, stop=stop,
                            last_label_exit=str(dates[stop-1+21]))
        print('fit',year,'done',flush=True)
    return True


def replay(meta, a, dates, end, frozen, deadline):
    from research.target_return_research import simulate, stats
    rank = np.full((end,a['open'].shape[1]),32767,dtype=np.int16)
    orders = np.full((end,120),-1,dtype=np.int16)
    for year in range(2018,2023):
        z=np.load(CACHE/f'prediction-{year}.npz'); lo=int(z['boundary']); hi=lo+len(z['ranks'])
        rank[lo:hi]=z['ranks']; orders[lo:hi]=z['orders']
    np.save(CACHE/'prediction-ranks.npy',rank); np.save(CACHE/'orders.npy',orders)
    groups=np.load(CACHE/'group-ids.npy',mmap_mode='r'); start=int(np.searchsorted(dates,'2018-01-01'))
    path=OUT/'r77-phases.csv'; rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    finished={(r['scheme'],float(r['cost_mult']),int(r['phase'])) for r in rows}
    for name,stagger,cluster in [('R77_A2_alpha_single',0,False),('R77_A3_alpha_stagger4',4,False),('R77_A4_alpha_stagger4_decluster',4,True)]:
        for mult in frozen['cost_multipliers']:
            for phase in frozen['offsets']:
                if (name,float(mult),phase) in finished: continue
                if not remaining(deadline,5): return False
                lo=start+phase
                z=simulate(a['open'][:end],a['close'][:end],a['raw_open'][:end],a['pre_close'][:end],a['amount20'][:end],a['volume20'][:end],rank,orders,a['risk_on'][:end],lo,end,12,20,0,4,mult,100000.,False,False,staggered_slot_groups=stagger,enforce_daily_capacity=True,group_ids=groups if cluster else None,max_group_positions=2 if cluster else 0)
                rows.append({'scheme':name,'cost_mult':mult,'phase':phase,**stats(np.r_[np.zeros(phase),z[0]]),'mean_exposure':float(np.mean(z[2])),'annual_turnover':float(np.mean(z[3])*252)})
                pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig')
            print(name,mult,'done',flush=True)
    return True


def report():
    paths=[OUT/'baseline-phases.csv',OUT/'r77-phases.csv']
    if (OUT/'r78-phases.csv').exists(): paths.append(OUT/'r78-phases.csv')
    df=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    rows=[]; pairs=[]
    for (name,cost),g in df.groupby(['scheme','cost_mult'],sort=False):
        g=g.sort_values('phase'); q=g.loc[g.drawdown>=-.15,'cagr'].sort_values(ascending=False)
        rows.append(dict(scheme=name,cost_mult=cost,fixed_cagr=g.iloc[0].cagr,fixed_drawdown=g.iloc[0].drawdown,cagr_median=g.cagr.median(),cagr_min=g.cagr.min(),cagr_max=g.cagr.max(),drawdown_median=g.drawdown.median(),drawdown_worst=g.drawdown.min(),dd_le_15=int((g.drawdown>=-.15).sum()),joint_27_15=int(((g.cagr>=.27)&(g.drawdown>=-.15)).sum()),joint_30_15=int(((g.cagr>=.30)&(g.drawdown>=-.15)).sum()),qualified_cagr_16th=q.iloc[15] if len(q)>=16 else None,mean_stock_exposure=g.mean_exposure.mean(),annual_turnover=g.annual_turnover.mean(),crisis_fraction=g.crisis_fraction.mean() if 'crisis_fraction' in g else None))
    for cost,frame in df.groupby('cost_mult'):
        for base in ['B0_orig_10','B0_orig_12','R77_A1_stagger4','R77_A3_alpha_stagger4','R77_A4_alpha_stagger4_decluster','R70_5050_control_orig','R70_5050_control_new']:
            ref=frame[frame.scheme==base].set_index('phase')
            if ref.empty: continue
            for name,g in frame.groupby('scheme'):
                g=g.set_index('phase').join(ref[['cagr','drawdown']],rsuffix='_ref'); dc=g.cagr-g.cagr_ref; dd=g.drawdown-g.drawdown_ref
                pairs.append(dict(scheme=name,reference=base,cost_mult=cost,phases=len(g),median_cagr_diff=dc.median(),cagr_win_rate=(dc>0).mean(),median_drawdown_improvement=dd.median(),drawdown_win_rate=(dd>0).mean()))
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(pairs).to_csv(OUT/'paired_diff.csv',index=False,encoding='utf-8-sig')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--seconds',type=int,default=110); args=parser.parse_args()
    deadline=time.monotonic()+args.seconds
    from research.factor_census import cache_data
    from research.target_return_research import load_execution
    frozen=json.loads((OUT/'frozen.json').read_text(encoding='utf-8'))
    CACHE.mkdir(parents=True,exist_ok=True)
    meta,data=cache_data(); dates=np.array(meta['calendar'][meta['start']:]); end=int(np.searchsorted(dates,'2023-01-01'))
    valid=np.load(LINEAR/'valid.npy',mmap_mode='r')
    with threadpool_limits(limits=2):
        if not prepare_features(meta,data,dates,valid,end,deadline): print('STOP: feature checkpoint',flush=True); return
        if not remaining(deadline,20): print('STOP: features cached',flush=True); return
        assemble_features(dates,valid,end); build_target(meta,data,valid,end)
        if not fit_models(dates,valid,end,frozen,deadline): print('STOP: model checkpoint',flush=True); return
        if not remaining(deadline,10): print('STOP: models cached',flush=True); return
        _,a=load_execution()
        if not replay(meta,a,dates,end,frozen,deadline): print('STOP: replay checkpoint',flush=True); return
        report(); print('R77 COMPLETE',flush=True)


if __name__ == '__main__':
    main()
