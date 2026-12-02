"""R62. Read-only data, one sign per factor from the preceding year's spreads."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import read_json, write_json, digest
from research.factor_census import FACTORS
from research.long_horizon_research import OUT as ORIGINAL
from research.regularized_factor_research import OUT as LINEAR
from research.target_return_research import load_execution, simulate, stats
from research.staggered_research import aggregate_capacity

OUT = Path('reports/iter-v2/factor-momentum-20261124')


def spreads(features, valid, closes):
    """Membership from d-2, returns observed from d-1 close through d close."""
    marks = pd.DataFrame(closes).ffill().to_numpy(dtype=np.float64)
    result = np.full((len(marks), features.shape[-1]), np.nan)
    for d in range(2, len(marks)):
        members = np.flatnonzero(valid[d-2])
        count = len(members) // 5
        if not count:
            continue
        prev = marks[d-1, members]
        now = marks[d, members]
        if not np.all((prev > 0) & (now > 0)):
            raise ValueError('An eligible stock is missing its already observed mark')
        change = now / prev - 1
        sorted_ids = np.argsort(features[d-2, members], axis=0, kind='stable')
        result[d] = change[sorted_ids[-count:]].mean(axis=0) - change[sorted_ids[:count]].mean(axis=0)
    return result


def build_ranks(features, valid, returns):
    direction = np.sign(pd.DataFrame(returns).rolling(252, min_periods=252).sum().to_numpy())
    ranks = np.full(valid.shape, 32767, dtype=np.int16)
    orders = np.full((len(valid), 10), -1, dtype=np.int16)
    for d, sign in enumerate(direction):
        if np.isfinite(sign).all():
            ids = np.flatnonzero(valid[d])
            score = (features[d, ids].astype('float64') - .5) @ sign
            seq = ids[np.argsort(-score, kind='stable')]
            ranks[d, seq] = np.arange(1, len(seq) + 1)
            orders[d, :min(len(seq), 10)] = seq[:10]
    return direction, ranks, orders


def main():
    spec = OUT/'protocol.md'
    assert spec.exists()
    meta, market = load_execution()
    dates = np.array(meta['calendar'][meta['start']:]); end = dates.searchsorted('2023-01-01')
    dates = dates[:end]; start = dates.searchsorted('2018-01-01')
    features = np.load(LINEAR/'cache/rank-features.npy', mmap_mode='r')[:end]
    valid = np.load(LINEAR/'cache/valid.npy', mmap_mode='r')[:end]
    # Do not pass any post-development close to the factor or portfolio calculation.
    raw = spreads(features, valid, market['close'][:end]); direction, ranks, orders = build_ranks(features, valid, raw)
    assert np.array_equal(ranks[start:] < 32767, valid[start:])
    for name, data in [('spread', raw), ('sign', direction)]:
        pd.DataFrame(data, index=dates, columns=FACTORS).to_csv(OUT/f'{name}.csv', index_label='date')
    sources = [('原股票模型', np.load(ORIGINAL/'h20/cache/prediction-ranks.npy', mmap_mode='r')[:end], np.load(ORIGINAL/'h20/cache/orders.npy', mmap_mode='r')[:end]), ('因子动量', ranks, orders)]
    rows = []; annual = []; distribution = []; curves = []
    arrays = [market[k][:end] for k in ['open','close','raw_open','pre_close','amount20','volume20']]
    for name, rk, order in sources:
        for phase in range(20):
            lo = start + phase
            z = simulate(*arrays, rk, order, np.ones(end,dtype=bool), lo, end, 10, 20, 0, 4., 1., 100000., True, False)
            trade = z[5]; padded = np.r_[np.zeros(phase), z[0]]
            capacity = aggregate_capacity(trade, market, lo, end)
            assert (trade[trade[:,2] < 0, 8] >= 1).all() and (trade[trade[:,2] > 0, 3] % 100 == 0).all()
            if len(trade): assert np.min(100000 + np.cumsum(trade[:,5])) >= -1e-5
            rows.append(dict(name=name, phase=phase, **stats(padded), capacity_excesses=capacity, closed=int(z[4][0]), hash=digest(np.round(trade[:,:7],8).tolist())))
            curves.append(padded)
            if phase==0:
                for year in range(2018,2023):
                    mask = np.char.startswith(dates[start:],str(year)); annual.append(dict(name=name, year=year, **stats(padded[mask])))
                x = trade[(trade[:,2]<0) & (trade[:,9]==1),7]; win=x[x>0];loss=x[x<0]
                distribution.append(dict(name=name,n=len(x),mean=x.mean(),median=np.median(x),p05=np.quantile(x,.05),p95=np.quantile(x,.95),winrate=(x>0).mean(),payoff=win.mean()/-loss.mean(),annual_closed=len(x)*252/len(padded),occupied=z[4][11],skipped=z[4][10]))
                pd.DataFrame(trade,columns=['day','sid','side','quantity','price','cashflow','fees','closed_return','age','complete']).to_csv(OUT/('control-trades.csv' if name=='原股票模型' else 'candidate-trades.csv'),index=False)
    phases = pd.DataFrame(rows); phases.to_csv(OUT/'development-phases.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig');pd.DataFrame(distribution).to_csv(OUT/'frequency-distribution.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(OUT/'development-returns.npz',dates=dates[start:],returns=np.array(curves))
    reference = pd.read_csv(Path('reports/iter-v2/risk-scaled-label-20261106/development-phases.csv')).query('trial_id==0').sort_values('phase')
    np.testing.assert_allclose(phases.iloc[:20][['cagr','drawdown']],reference[['cagr','drawdown']],atol=1e-12,rtol=0)
    candidate = phases[phases.name=='因子动量'];fixed=candidate.iloc[0]
    result = dict(round='R62',validation_period=[str(dates[start]),str(dates[-1])],fixed_CAGR=fixed.cagr,fixed_MDD=fixed.drawdown,median_CAGR=candidate.cagr.median(),median_MDD=candidate.drawdown.median(),count_DD20=int((candidate.drawdown>=-.2).sum()),capacity_excesses=int(candidate.capacity_excesses.sum()),strategy_trials=1,calls=40)
    result['dev_pass']=bool(result['median_CAGR']>=.225 and result['count_DD20']>=16 and fixed.cagr>=.225 and fixed.drawdown>=-.2 and result['capacity_excesses']==0)
    result.update(protocol_sha256=hashlib.sha256(spec.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data_version=read_json('reports/iter-v2/target-return/frozen.json')['data_version'],post2022_evaluated=False)
    write_json(OUT/'result.json',result);print(result,flush=True)


if __name__ == '__main__':
    main()
