"""Check dated provider adjustments for every security that can affect the new account."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
import requests
import akshare as ak
from research.forward_account_20261124 import OUT,OLD,GOLD,RECENT,END,build_inputs
from research.asset_momentum_20261106 import execute,configurations
from research.gold_mix_20261106 import execute as gold_run,configurations as gold_configs


def relevant_symbols():
    equity_names=set()
    for folder,trial in [(OLD,0),(OLD,1),(GOLD.parent.parent,3)]:
        tr=pd.read_csv(folder/f'trial{trial}-continuous-trades.csv')
        last=tr.groupby('symbol').tail(1);equity_names.update(last.loc[last.complete.eq(0),'symbol'])
    r=np.load(OUT/'predictions/orders-20261030.npy').ravel();symbols=json.loads(Path('reports/iter-v2/factor-census/input_identity.json').read_text(encoding='utf-8'))['symbols'];equity_names.update(symbols[x] for x in r[:10] if x>=0)
    return sorted(equity_names-{'518880.SH'})


def factors(code):
    prefix=code[-2:].lower()+code[:6];f=ak.stock_zh_a_daily(symbol=prefix,adjust='hfq-factor').sort_values('date')
    f['hfq_factor']=pd.to_numeric(f.hfq_factor);prior=f.loc[f.date.le('2026-10-29')].tail(1);new=f[f.date.gt('2026-10-29')&f.date.le(END)]
    if len(prior)!=1:raise ValueError(code+' missing historical factor')
    relative=pd.concat([prior,new]).copy();relative['code']=code;relative['ratio_to_anchor']=relative.hfq_factor/prior.hfq_factor.iloc[0]
    return relative


def cash_dividend_sensitivity():
    # The issuer's contemporaneous implementation notice is preserved beside the result.
    if not (OUT/'003008-20261029-official.pdf').exists():return
    rows=[]
    for label,stem in [('original','account-0'),('R59','account-1'),('R57','fixed-mix')]:
        path=OUT/f'{stem}-trades.csv'
        if not path.exists():continue
        trades=pd.read_csv(path);equity=pd.read_csv(OUT/f'{stem}-equity.csv')
        affected=trades[trades.code.eq('003008.SZ')]
        assert len(affected)==1 and affected.iloc[0].side==1 and affected.iloc[0].date=='2026-11-02'
        shares=affected.quantity.iloc[0];gross=shares*.18
        nav=equity.nav.to_numpy()+np.where(equity.date.ge('2026-11-06'),gross,0.)
        start=int(np.flatnonzero(equity.date.gt('2026-11-06'))[0]);window=nav[start-1:]
        rows.append({'mode':label,'shares_1105':shares,'gross_cash_dividend':gross,'reinvested':False,'enddate':END,'fwd_cumulative':window[-1]/window[0]-1,'fwd_maxdd':1-np.min(window/np.maximum.accumulate(window))})
    if rows:pd.DataFrame(rows).to_csv(OUT/'verified-cash-dividend-sensitivity.csv',index=False)


def main():
    codes=relevant_symbols()
    with ThreadPoolExecutor(4) as pool:fs=list(pool.map(factors,codes))
    f=pd.concat(fs,ignore_index=True);f.to_csv(OUT/'candidate-and-holdings-factors.csv',index=False)
    new=f[f.date.gt('2026-10-29')&f.date.le(END)];print('codes',len(codes),'events',len(new),new[['code','date','ratio_to_anchor']].to_dict('records'),flush=True)
    if len(new):
        meta,a,dates,n,lo,days=build_inputs();lookup={s:i for i,s in enumerate(meta['symbols'])};values={k:a[k][n:].copy() for k in ['open','close','pre_close']};notes=[]
        for code,g in f.groupby('code'):
            ratio=g.set_index('date').ratio_to_anchor.reindex(pd.to_datetime(days),method='ffill').to_numpy(float);i=lookup[code]
            for k in ['open','close']:a[k][n:,i]=values[k][:,i]*ratio
            a['pre_close'][n:,i]=values['pre_close'][:,i]*np.r_[1,ratio[:-1]]/ratio
        for label,p,run in [('original',configurations()[0],execute),('R59',configurations()[1],execute),('R57',gold_configs()[3],gold_run)]:
            z=run(a,p,lo,record=True);k=n-lo;r=z[0][k:];wealth=np.r_[1,np.cumprod(1+r)];mask=days>'2026-11-06';w=np.r_[1,np.cumprod(1+r[mask])];notes.append({'strategy':label,'all_extension_return_adjusted':wealth[-1]-1,'frozen_forward_return_adjusted':w[-1]-1,'frozen_forward_maxdd_adjusted':1-np.min(w/np.maximum.accumulate(w))})
        pd.DataFrame(notes).to_csv(OUT/'corporate-action-sensitivity.csv',index=False)
    info={'securities_checked':codes,'provider':'Sina dated hfq factors, changes after frozen raw anchor, not exchange-level documentary verification or individual tax treatment','post_anchor_provider_factor_events':len(new),'coverage_end':END,'gold': 'Existing official record covers2016-2025, R57 report checked current distribution table through2026-11-06; beyond that only the two raw gold price sources were verified here, not a complete action audit.'}
    (OUT/'corporate-action-check.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    cash_dividend_sensitivity()


if __name__=='__main__':main()
