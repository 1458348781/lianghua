"""Independently rebuild seven R77 features on an input truncated at 2021-06-30."""
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research.factor_census import cache_data
from research.target_return_research import load_execution
from research.gold_mix_20261106 import install_gold
from research.opt_20261202_r78 import build_signal, simulate_stock_gold_staggered
import research.opt_20261202_r77 as r77

OUT=Path('reports/iter-v2/opt-20261202')
PREFIX=OUT/'prefix-audit-20210630'


def main():
    PREFIX.mkdir(exist_ok=True)
    meta,data=cache_data()
    all_dates=np.asarray(meta['calendar'])
    absolute=int(np.searchsorted(all_dates,'2021-07-01'))
    start=meta['start']; cut=absolute-start
    short=dict(meta,calendar=meta['calendar'][:absolute])
    truncated={k:v[:absolute] for k,v in data.items()}
    dates=all_dates[start:absolute]
    valid=np.load(r77.LINEAR/'valid.npy',mmap_mode='r')
    r77.CACHE=PREFIX
    with threadpool_limits(limits=2):
        assert r77.prepare_features(short,truncated,dates,valid,cut,time.monotonic()+3600)
        r77.assemble_features(dates,valid,cut)
    x=np.load(PREFIX/'features.npy',mmap_mode='r')
    full_x=np.load(OUT/'r77-cache/features.npy',mmap_mode='r')
    np.testing.assert_array_equal(x[:,:,27:],full_x[:cut,:,27:])
    np.testing.assert_array_equal(np.load(PREFIX/'group-ids.npy',mmap_mode='r'),np.load(OUT/'r77-cache/group-ids.npy',mmap_mode='r')[:cut])
    signal=build_signal(short,truncated,valid)
    existing=pd.read_csv(OUT/'r78-crisis-signal.csv')
    dev=signal[signal.date.ge('2018-01-01')]
    old=existing[existing.date.le('2021-06-30')]
    np.testing.assert_array_equal(dev.crisis_on.to_numpy(),old.crisis_on.to_numpy())
    np.testing.assert_allclose(dev.spread_10.to_numpy(),old.spread_10.to_numpy(),atol=1e-12,rtol=0,equal_nan=True)
    expected=np.load(OUT/'r77-cache/prediction-ranks.npy',mmap_mode='r')
    expected_orders=np.load(OUT/'r77-cache/orders.npy',mmap_mode='r')
    checks=0
    with threadpool_limits(limits=2):
        for year in range(2018,2022):
            model=joblib.load(OUT/f'r77-cache/model-{year}.joblib')
            first=int(np.searchsorted(dates,f'{year}-01-01')); last=min(cut,int(np.searchsorted(dates,f'{year+1}-01-01')))
            for t in range(first,last):
                ids=np.flatnonzero(valid[t])
                if not len(ids): continue
                seq=ids[np.argsort(-model.predict(np.asarray(x[t,ids])),kind='stable')]
                expected_rank=np.full(valid.shape[1],32767,dtype=np.int16); expected_rank[seq]=np.arange(1,len(seq)+1)
                np.testing.assert_array_equal(expected_rank,expected[t])
                np.testing.assert_array_equal(seq[:120],expected_orders[t,:min(120,len(seq))])
                checks+=1
    meta_full,a=load_execution(); dates_full=all_dates[start:]
    end=int(np.searchsorted(dates_full,'2023-01-01')); lo=int(np.searchsorted(dates_full,'2018-01-01'))
    dates_full=dates_full[:end]
    a={k:a[k][:end] for k in ('open','close','raw_open','pre_close','amount20','volume20','risk_on')}
    root=Path('reports/iter-v2/long-horizon/h20/cache')
    oldr=np.load(root/'prediction-ranks.npy',mmap_mode='r')[:end]; oldo=np.load(root/'orders.npy',mmap_mode='r')[:end]
    newr=expected[:end]; newo=expected_orders[:end]
    a['ranks']=oldr; a['prediction_orders']=oldo
    _,a=install_gold(meta_full,a,dates_full,pd.read_csv('reports/iter-v2/gold-diversification-20261106/data/quotes.csv'))
    all_signal=build_signal(meta_full,data,valid)
    crisis=all_signal.crisis_on.to_numpy(); g20=all_signal.gold_return_20.to_numpy()
    dynamic=np.where(crisis,.2,.85); gold=np.where(crisis,np.where(g20<=0,.35,.75),.1); fixed=np.full(end,.475)
    full_groups=np.load(OUT/'r77-cache/group-ids.npy',mmap_mode='r')[:end]
    partial_groups=np.load(PREFIX/'group-ids.npy',mmap_mode='r')
    for rank,orders,cluster,stock,g in [(oldr,oldo,False,dynamic,gold),(newr,newo,False,dynamic,gold),(newr,newo,True,dynamic,gold),(oldr,oldo,False,fixed,fixed),(newr,newo,False,fixed,fixed)]:
        inputs=[a[k] for k in ('open','close','raw_open','pre_close','amount20','volume20')]
        whole=simulate_stock_gold_staggered(*inputs,rank,orders,full_groups,stock,g,lo,end,1.,cluster)
        prefix=simulate_stock_gold_staggered(*(v[:cut] for v in inputs),rank[:cut],orders[:cut],partial_groups,stock[:cut],g[:cut],lo,cut,1.,cluster,True)
        np.testing.assert_array_equal(prefix[3],whole[3][whole[3][:,0]<cut])
        np.testing.assert_array_equal(prefix[0],whole[0][:cut-lo])
    result={'status':'passed within stated scope','date':'2021-06-30','recomputed':'six minute ranks, monthly peer ranks and groups from physically truncated raw price arrays; crisis signal',
            'reused':'27 original feature ranks and valid pool; five already fitted annual models; original model ranking',
            'predictions':'2018-2021 rankings recalculated with cached models; 2021 through June 30', 'prediction_days':checks,
            'transactions':'five arms, phase 0, 1x; through cutoff, final-open convention aligned; not all 200 accounts',
            'not_audited':'independent reconstruction of 27 original factors or annual model refitting; all phases and costs'}
    (OUT/'prefix-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
