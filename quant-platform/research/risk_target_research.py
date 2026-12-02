"""R16: fixed downside-aware and probability targets, annual purged fits."""
from __future__ import annotations
import argparse,gc,itertools,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from research.common import write_json,digest
from research.target_return_research import load_execution,simulate,stats
from research.factor_census import cache_data
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.horizon_factor_research import open_to_open_labels
from research.absolute_regime_research import FEE_FACTOR
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/risk-target')
NAMES=['net-minus-adverse-excursion','positive-net-probability']


def downside_labels(op,cl,h=10):
    """Training labels only: T+1 open through T+1+h open, daily close MAE."""
    D,N=op.shape;net=np.full((D,N),np.nan,dtype='float32');mae=net.copy()
    for t in range(D-h-1):
        entry=op[t+1];end=op[t+1+h];path=cl[t+1:t+1+h]
        valid=(entry>0)&(end>0)&np.isfinite(path).all(axis=0)&(path>0).all(axis=0)
        net[t,valid]=end[valid]/entry[valid]*FEE_FACTOR-1
        adverse=np.minimum(path[:,valid].min(axis=0)/entry[valid]-1,end[valid]/entry[valid]-1)
        mae[t,valid]=np.maximum(0.,-adverse)
    return net,mae


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R16',
      'hypothesis':'expected rank/mean forecasts may prefer lottery tails; predict net gain probability or subtract adverse excursion to favor persistence and avoid left tail',
      'prediction':'probability/downside utility may reduce severe losers and DD at cost of upside; not presumed30/20',
      'features':'same frozen27 causal ranks, no new data or windows; same shallow HGB hyperparameters; annual2018..2025 expanding2016..prior,exit strictly before predictionyear',
      'targets':{'utility':'clip(exactfee net10,-.2,.2)-min(.2,maxadversecloseexcursion);excursion includes entrydayclose through daybeforeexit and finalopen;clipping trainingonly',
       'probability':'Pr(exactfee openT+1->openT+11 net>0),binaryHGB;not a return forecast;no threshold tuning'},
      'space':'2targets×N5/10/30×period5/10×cash100k/1m×ATRoff/3=48;buffer4,cash95,no leverage,T+1,originalcapacity/costs/legacyfills',
      'configs':48,'cumulative_conservative_scenarios':3664,'range':['2018-01-01','2025-12-31'],
      'validation':'all rows;cost2,minfee5,annual earlier-onlyparameter choice;future outcomes traininglabels only;history contaminated;no auction fill certification',
      'stop':'no change loss coefficients/probabilitythreshold after outcome;48then next mechanism','defects':DEFECTS})


def prepare():
    meta,a=load_execution();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r')
    net,mae=downside_labels(a['open'],a['close']);ok=valid&np.isfinite(net)&np.isfinite(mae);fits=[]
    for objective in [0,1]:
        rank=np.lib.format.open_memmap(cache/f'ranks-{objective}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        orders=np.full((D,60),-1,dtype='int16')
        target=np.clip(net,-.2,.2)-np.minimum(.2,mae) if objective==0 else net>0
        for year in range(2018,2026):
            begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,10);mask=ok[:stop];count=mask.sum(axis=1)
            X=np.asarray(cube[:stop][mask]);y=target[:stop][mask];sw=daily_sample_weights(count)
            model=(HistGradientBoostingRegressor if objective==0 else HistGradientBoostingClassifier)(**MODEL);model.fit(X,y,sample_weight=sw)
            joblib.dump(model,cache/f'model-{objective}-{year}.joblib');last=int(np.flatnonzero(count)[-1]);assert dates[last+11]<dates[boundary]
            fits.append({'objective':objective,'year':year,'training_rows':len(y),'last_training_signal':dates[last],'last_training_exit':dates[last+11],'first_prediction_date':dates[boundary]})
            del X,y,sw;gc.collect()
            for t in np.flatnonzero(np.char.startswith(dates,str(year))):
                ids=np.flatnonzero(valid[t]);x=np.asarray(cube[t,ids])
                pred=model.predict(x) if objective==0 else model.predict_proba(x)[:,1]
                seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
            pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R16fit',objective,year,round(time.perf_counter()-begun,1),flush=True)
        rank.flush();np.save(cache/f'orders-{objective}.npy',orders)
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'targets':2})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':NAMES[m],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,n,p,c,at) in enumerate(itertools.product([0,1],[5,10,30],[5,10],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/f'cache/orders-{p["model"]}.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
       p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        for year in range(2018,2026):
            take=years==year;s=stats(r[take]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[take].sum())})
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(v>0 for v in yr),'round':'R16','params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'configs':48,'cumulative_conservative_scenarios':3664})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
