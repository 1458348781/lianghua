"""R15: fixed rank consensus across already purged annual forecasts."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,digest
from research.target_return_research import load_execution,simulate,stats
from research.nonlinear_factor_research import OUT as BASE
from research.horizon_factor_research import OUT as HORIZON
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/multihorizon-ensemble')
MIXES=[(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
NAMES=['close20','open5','open10','close20+open5','close20+open10','open5+open10','all3']


def consensus(ranks,components):
    """Ranks are normalized within each signal-date valid universe, never by outcome."""
    valid=np.all(ranks[list(components)]<32767,axis=0)
    score=np.zeros(ranks.shape[1],float)
    for j in components:
        count=np.count_nonzero(ranks[j]<32767)
        score+=ranks[j]/max(count,1)
    ids=np.flatnonzero(valid)
    return ids[np.argsort(score[ids],kind='stable')]


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R15',
      'hypothesis':'fixed equal rank consensus of 5/10/20-day annual forecasts may reduce horizon-specific noise and turnover without selecting fitted ensemble weights',
      'prediction':'consensus may improve drawdown versus individual models, with possible return dilution; no promise30/20',
      'sources':'unchanged R6 close20 and R11 open5/open10 yearly expanding/purged models; no retraining, no outcome-weight fitting',
      'mixes':NAMES,'definition':'equal mean of percentile ranks on common valid universe; stable symbol tie break; all3 singles/pairs/triple reported',
      'space':'7mixes×N5/10/30×period5/10/20×cash100k/1m×ATRoff/3=252;buffer4,legacyfills,95% target,original costs,capacity,T+1;no leverage',
      'scenarios':252,'cumulative_conservative_scenarios':3616,'range':['2018-01-01','2025-12-31'],
      'validation':'cost2,minfee5,matched single-model baselines,annual past-onlyselection DD20,120closed12peryear;allhistorycontaminated;not freshOOS',
      'stop':'252 fixed rows then next mechanism, never adjust weights after results','defects':DEFECTS})


def prepare():
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    sources=[np.load(BASE/'cache/prediction-ranks.npy',mmap_mode='r'),np.load(HORIZON/'h5/cache/prediction-ranks.npy',mmap_mode='r'),np.load(HORIZON/'h10/cache/prediction-ranks.npy',mmap_mode='r')]
    D,N=sources[0].shape;orders=np.full((7,D,60),-1,dtype='int16')
    for j,components in enumerate(MIXES):
        rank=np.lib.format.open_memmap(cache/f'ranks-{j}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        for t in range(D):
            ids=consensus(np.stack([x[t] for x in sources]),components)
            rank[t,ids]=np.arange(1,len(ids)+1)
            orders[j,t,:min(60,len(ids))]=ids[:60]
        rank.flush()
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'sources':3,'mixes':7})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':NAMES[m],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
     for i,(m,n,p,c,at) in enumerate(itertools.product(range(7),[5,10,30],[5,10,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');order=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['model']]
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,order,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates])
    rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(r[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(v>0 for v in yr),'round':'R15','params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'configs':252,'cumulative_conservative_scenarios':3616})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
