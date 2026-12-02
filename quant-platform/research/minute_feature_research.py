"""R20: causal intraday information, matched daily-only control."""
from __future__ import annotations
import argparse,gc,itertools,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import joblib
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from research.common import write_json
from research.factor_census import cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.target_return_research import load_execution,simulate
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/minute-features')
DATA=Path('D:/BaiduNetdiskDownload/lianghua')
FEATURES=['tail_return30','morning_return30','tail_volume_share','close_over_volumeweighted_barclose','upbar_volume_share','intrabar_realized_vol']


def extract_day(frame,symbols,rawclose):
    """Day-local observations only; no future day can affect this output."""
    N=len(symbols);out=np.full((N,6),np.nan,dtype='float32')
    duplicate=int(frame.duplicated(['code','trade_time']).sum())
    if duplicate:frame=frame.drop_duplicates(['code','trade_time'],keep='last')
    ids=pd.Index(symbols).get_indexer(frame.code);o=frame.open.to_numpy(float);c=frame.close.to_numpy(float);v=frame.vol.to_numpy(float);clock=frame.trade_time.str[-8:].to_numpy()
    ok=(ids>=0)&np.isfinite(o)&np.isfinite(c)&np.isfinite(v)&(o>0)&(c>0)&(v>=0)&(clock>='09:30:00')&(clock<='15:00:00')
    ids=ids[ok];o=o[ok];c=c[ok];v=v[ok];clock=clock[ok]
    count=np.bincount(ids,minlength=N);total=np.bincount(ids,weights=v,minlength=N)
    tail=np.bincount(ids,weights=v*(clock>='14:30:00'),minlength=N);weighted=np.bincount(ids,weights=v*c,minlength=N)
    up=np.bincount(ids,weights=v*(c>o),minlength=N);rv=np.bincount(ids,weights=np.log(c/o)**2,minlength=N)
    first=np.full(N,np.nan);last=first.copy();morning=first.copy();tailopen=first.copy()
    for wanted,values,target in [('09:30:00',o,first),('15:00:00',c,last),('10:00:00',c,morning),('14:30:00',o,tailopen)]:
        take=clock==wanted;target[ids[take]]=values[take]
    with np.errstate(divide='ignore',invalid='ignore'):
        out[:]=np.column_stack([last/tailopen-1,morning/first-1,tail/total,last/(weighted/total)-1,up/total,np.sqrt(rv)])
    comparable=np.isfinite(last)&np.isfinite(rawclose)&(rawclose>0)
    mismatch=comparable&(np.abs(last-rawclose)>np.maximum(.011,.001*rawclose))
    valid=(count>=200)&(total>0)&np.isfinite(out).all(axis=1)&comparable&~mismatch
    out[~valid]=np.nan
    return out,{'rows':len(frame),'duplicate_rows':duplicate,'valid_stocks':int(valid.sum()),'close_mismatches':int(mismatch.sum()),'less200bars':int(((count>0)&(count<200)).sum())}


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='分钟尾盘与成交重心可能补充日线无法识别的信息，但也可能已充分定价；新增特征须对同股票池日线对照有改进，不能靠换样本取胜。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R20','hypothesis':'intraday path/volume placement can distinguish closing demand and distribution hidden in daily bars',
      'prediction':prediction,'features':FEATURES,'definitions':['close15/open14:30-1','close10/open09:30-1','vol14:30..15/allvol','close15/(sum(barclose*barvol)/sumvol)-1,not true tickVWAP','vol(close>open)/allvol','sqrt(sum(log(barclose/baropen)^2))'],
      'data':'only2016..2025same-day minute files,allobserved5432SH/SZcodes;duplicateslast;>=200validbars,exact09:30/10/14:30/15endpoints,positive dayvolume;closematch max(.011,.1%rawdailyclose)',
      'data_quality':'knownTonly;missing features excluded in BOTHcontrols;never require futureminute availability;close-weightedbarprice named precisely',
      'features_transform':'6 currentdaymatched-universe percentileranks-.5;original27cachedranksunchanged;matched daily-only control vs augmented33features',
      'training':'originalfixed7leafHGB,20daycloseforwardrank;2018..2025annualexpanding2016..prior,labelpurge21;matched labels,counts,dailyequalweights forboth',
      'space':'2featuresets×N5/10/30×period5/20×cash100k/1m×ATRoff/3=48;original95%target/costs/legacyfills/capacity/T+1,no leverage',
      'configs':48,'cumulative_conservative_scenarios':3988,'range':['2018-01-01','2025-12-31'],
      'stop':'no newintradaywindows orthresholds afteroutcome;all48saved','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R20 · {now}\n假设：日内成交与尾盘路径能区分日线相同的股票。\n预测（运行前）：{prediction}\n改动：仅新增6个已冻结分钟特征，日线模型和增强模型使用完全相同已知时点股票池。\n48行，结果待运行。\n')


def extract():
    meta,a=load_execution();D,N=a['open'].shape;dates=meta['calendar'][meta['start']:];symbols=meta['symbols'];cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    rawclose=np.divide(a['close']*a['raw_open'],a['open'],out=np.full_like(a['close'],np.nan),where=a['open']>0)
    features=np.lib.format.open_memmap(cache/'intraday-raw.npy',mode='w+',dtype='float32',shape=(D,N,6));features[:]=np.nan
    def work(t):
        date=dates[t];path=DATA/date[:4]/(date.replace('-','')+'.parquet')
        if not path.exists():return t,None,{'date':date,'missing':True,'valid_stocks':0}
        frame=pq.read_table(path,columns=['code','trade_time','open','close','vol'],use_threads=False).to_pandas(use_threads=False)
        x,info=extract_day(frame,symbols,rawclose[t]);st=path.stat();return t,x,{'date':date,'missing':False,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,**info}
    rows=[];begun=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for t,x,info in pool.map(work,range(D)):
            if x is not None:features[t]=x
            rows.append(info)
            if (t+1)%100==0:
                features.flush();pd.DataFrame(rows).to_csv(OUT/'minute-source-coverage.csv',index=False,encoding='utf-8-sig');print('R20extract',t+1,'/',D,'sec',round(time.perf_counter()-begun,1),flush=True)
    features.flush();pd.DataFrame(rows).to_csv(OUT/'minute-source-coverage.csv',index=False,encoding='utf-8-sig');write_json(OUT/'extracted.json',{'complete':True,'days':D,'seconds':time.perf_counter()-begun})


def prepare():
    if not (OUT/'extracted.json').exists():extract()
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache'
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');intraday=np.load(cache/'intraday-raw.npy',mmap_mode='r')
    matched=valid&np.isfinite(intraday).all(axis=2);future=labels(meta,m,20);target=np.full((D,N),np.nan,dtype='float32');micro=np.full((D,N,6),np.nan,dtype='float32');counts=np.zeros(D,int)
    for t in range(D):
        ids=np.flatnonzero(matched[t]);n=len(ids)
        if n:
            for j in range(6):micro[t,ids,j]=(rankdata(intraday[t,ids,j])-.5)/n-.5
        ids=np.flatnonzero(matched[t]&np.isfinite(future[t]));counts[t]=len(ids)
        if len(ids):target[t,ids]=(rankdata(future[t,ids])-.5)/len(ids)-.5
    fits=[]
    for variant in [0,1]:
        rank=np.lib.format.open_memmap(cache/f'ranks-{variant}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16')
        for year in range(2018,2026):
            begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,20);mask=np.isfinite(target[:stop]);count=counts[:stop]
            X=np.asarray(cube[:stop][mask]);y=target[:stop][mask]
            if variant:X=np.column_stack([X,micro[:stop][mask]])
            model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(count));joblib.dump(model,cache/f'model-{variant}-{year}.joblib')
            last=int(np.flatnonzero(count)[-1]);assert dates[last+21]<dates[boundary]
            fits.append({'variant':variant,'year':year,'feature_count':X.shape[1],'training_rows':len(y),'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary]})
            del X,y;gc.collect()
            for t in np.flatnonzero(np.char.startswith(dates,str(year))):
                ids=np.flatnonzero(matched[t]);x=np.asarray(cube[t,ids]);
                if not len(ids):continue
                if variant:x=np.column_stack([x,micro[t,ids]])
                pred=model.predict(x);seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
            pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R20fit',variant,year,round(time.perf_counter()-begun,1),flush=True)
        rank.flush();np.save(cache/f'orders-{variant}.npy',orders)
    write_json(OUT/'prepared.json',{'complete':True,'models':16,'matched_universe':True})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'daily-plus-minute33' if m else 'matched-daily27-control','slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
       for i,(m,n,p,c,at) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/f'cache/orders-{p["model"]}.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
       p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R20',3988)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','extract','run']);args=parser.parse_args();{'freeze':freeze,'extract':extract,'run':run}[args.stage]()
