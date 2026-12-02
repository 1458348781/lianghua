"""Continue the already fixed R59 phase zero account, checking every historical NAV."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from research.asset_momentum_20261106 import configurations,execute,install_context,ensure_context
from research.gold_data_20261106 import parse_eastmoney,parse_tencent,validate_quotes
from research.staggered_research import aggregate_capacity
from research.trial16_risk_review import load_data

OUT=Path('reports/iter-v2/forward-data-20261124')
OLD=Path('reports/iter-v2/asset-momentum-20261106')
GOLD=Path('reports/iter-v2/gold-diversification-20261106/data/quotes.csv')
RECENT=Path('reports/iter-v2/long-horizon-2026-trial16')
END='2026-11-23'


def gold():
    OUT.mkdir(exist_ok=True,parents=True)
    headers={'User-Agent':'Mozilla/5.0','Referer':'https://finance.sina.com.cn'}
    ep='https://push2his.eastmoney.com/api/qt/stock/kline/get'
    params={'secid':'1.518880','klt':101,'fqt':0,'fields1':'f1,f2,f3,f4,f5,f6','fields2':','.join('f'+str(i) for i in range(51,62)),'beg':'20261029','end':'20261123'}
    main=requests.get(ep,params=params,headers=headers,timeout=15);main.raise_for_status()
    tx=requests.get('https://web.ifzq.gtimg.cn/appstock/app/fqkline/get',params={'param':f'sh518880,day,2026-10-29,{END},50,'},headers=headers,timeout=15);tx.raise_for_status()
    a=parse_eastmoney(main.json());b=parse_tencent(tx.json());validate_quotes(a);a=a[a.date.le(END)];b=b[b.date.le(END)];np.testing.assert_array_equal(a.date,b.date)
    np.testing.assert_allclose(a[['open','high','low','close']],b[['open','high','low','close']],atol=.001001,rtol=0)
    old=pd.read_csv(GOLD);np.testing.assert_allclose(old.iloc[-1,1:].to_numpy(float),a.iloc[0,1:].to_numpy(float),rtol=0,atol=.01)
    pd.concat([old,a[a.date.gt(old.date.max())]],ignore_index=True).to_csv(OUT/'gold-extended.csv',index=False)
    (OUT/'gold-new-two-sources.json').write_text(json.dumps({'eastmoney':main.url,'tencent':tx.url,'rows_including_overlap':len(a),'last':a.date.max(),'quotes_sha256_old_unchanged':True}),encoding='utf-8')


def extended_inputs():
    meta,a,dates,_=load_data();old_len=len(dates);folders=sorted(OUT.glob('2026*.parquet'));days=np.array([pd.Timestamp(p.stem).strftime('%Y-%m-%d') for p in folders]);assert days[0]=='2026-10-30' and days[-1]==END
    quotes=pd.read_csv(OUT/'gold-extended.csv');np.testing.assert_array_equal(days,quotes.loc[quotes.date.gt(dates[-1]),'date'])
    lookup={s:i for i,s in enumerate(meta['symbols'])};shape=(len(days),len(lookup));raw={k:np.full(shape,np.nan,dtype=np.float32) for k in ['open','close','raw_open','pre_close','amount','vol']}
    for t,p in enumerate(folders):
        f=pd.read_parquet(p);ii=f.code.map(lookup).to_numpy(int);af=f.adj_factor.to_numpy(float)
        for k in ['open','close']:raw[k][t,ii]=f[k].to_numpy()*af
        for k,col in [('raw_open','open'),('pre_close','pre_close'),('amount','amount'),('vol','vol')]:raw[k][t,ii]=f[col].to_numpy(float)
    for k in ['open','close','raw_open','pre_close']:a[k]=np.vstack([a[k],raw[k]])
    for k,col in [('amount20','amount'),('volume20','vol')]:
        prior=np.load(RECENT/'cache'/(col+'.npy'),mmap_mode='r')[-19:]
        ave=pd.DataFrame(np.vstack([prior,raw[col]])).rolling(20,min_periods=20).mean().to_numpy('float32')[19:]
        a[k]=np.vstack([a[k],ave])
    dates=np.r_[dates,days];lo=int(np.searchsorted(dates,'2018-01-01'));calendar=meta['calendar']+list(days);meta={**meta,'calendar':calendar}
    ranks=np.full(shape,32767,'int16');orders=np.full((len(days),a['prediction_orders'].shape[1]),-1,'int16');signal_days=[]
    for t,day in enumerate(days):
        if (old_len+t-lo)%20==0:signal_days.append(dates[old_len+t-1])
    assert signal_days==['2026-10-30'],signal_days
    ranks[0]=np.load(OUT/'predictions/ranks-20261030.npy').reshape(-1);orders[0]=np.load(OUT/'predictions/orders-20261030.npy').reshape(-1)[:orders.shape[1]]
    a['ranks']=np.vstack([a['ranks'],ranks]);a['prediction_orders']=np.vstack([a['prediction_orders'],orders]);a['risk_on']=np.ones(len(dates),bool)
    return meta,a,dates,old_len,lo,days,quotes


def build_inputs():
    meta,a,dates,old_len,lo,days,quotes=extended_inputs()
    meta,a=install_context(meta,a,dates,quotes=quotes)
    return meta,a,dates,old_len,lo,days


def main():
    meta,a,dates,old_len,lo,days=build_inputs();signal_days=['2026-10-30']
    context=ensure_context(a,lo);saved=np.load(OLD/'returns.npy');summary=[]
    for p in configurations():
        z=execute(a,p,lo,record=True);r,nav=z[:2];prior=old_len-lo;np.testing.assert_array_equal(r[:prior],saved[p['trial_id']])
        tr=pd.DataFrame(z[5],columns=['day_index','symbol_index','side','quantity','price','cashflow','fee','closed_return','age_days','complete']);tr['date']=tr.day_index.map(lambda i:dates[int(i)]);tr['code']=tr.symbol_index.map(lambda i:meta['symbols'][int(i)]);new=tr[tr.date.isin(days)].copy()
        assert new.date.eq('2026-11-02').all() and (new.loc[new.side.lt(0),'age_days']>=1).all() and (new.loc[new.side.gt(0),'quantity']%100==0).all()
        assert 100000+tr.cashflow.cumsum().min()>=-1e-6 and aggregate_capacity(z[5],a,lo,len(dates))==0
        window=pd.DataFrame({'date':days,'return':r[prior:],'nav':nav[prior:],'exposure':z[2][prior:]});window.to_csv(OUT/f'account-{p["trial_id"]}-equity.csv',index=False);new.to_csv(OUT/f'account-{p["trial_id"]}-trades.csv',index=False)
        for name,sub in [('bridge_to_1106',window[window.date.le('2026-11-06')]),('after_freeze',window[window.date.gt('2026-11-06')]),('all_extension',window)]:
            wealth=np.r_[1.,(1+sub['return']).cumprod()];dd=(wealth/np.maximum.accumulate(wealth)-1).min();summary.append({'mode':p['mode'],'name':p['name'],'interval':name,'days':len(sub),'start':sub.date.min(),'end':sub.date.max(),'return':wealth[-1]-1,'max_drawdown':-dd,'trades':int(new.date.isin(sub.date).sum()),'no_annualization':True,'old_daily_returns_exact':True})
    check={'cutoff':END,'price_account_only':True,'needed_signal_dates':signal_days,'next_entry':'2026-11-02','stock_shadow_1030':float(context['stock_momentum'][old_len]),'gold_momentum_1030':float(context['gold_momentum'][old_len]),'choice_1030':int(context['choice'][old_len]),'short_horizon_and_zero_new_trades_possible':True}
    pd.DataFrame(summary).to_csv(OUT/'account-comparison.csv',index=False);(OUT/'forward-status.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8');print(check);print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['gold','account']);args=parser.parse_args();{'gold':gold,'account':main}[args.stage]()
