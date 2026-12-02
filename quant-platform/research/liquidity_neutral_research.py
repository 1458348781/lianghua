"""R24: separate liquidity-bucket exposure from stock selection skill."""
from __future__ import annotations
import argparse,gc,itertools,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from research.common import write_json
from research.factor_census import cache_data,labels,OUT as CENSUS
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights,OUT as BASE
from research.target_return_research import load_execution,simulate
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/liquidity-neutral')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='在成交额档内训练并均衡选股，可能减少低成交额股票共同崩跌的风险，也可能删除原收益来源；必须用原目标和原选股作双对照。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R24','hypothesis':'forecasts may mostly identify lowliquidity exposure rather than stock alpha;withinliquidity ranking and balanced selection may preserve selection with less sharedrisk',
      'prediction':prediction,'groups':'signalT known prior20meanlogamount currentvaliduniverse split5equalcount,stableties;not marketcap/industry/turnover labels',
      'targets':'originalglobal20dayrank vs20dayreturnrankwithin signalT liquiditybucket;same27features,7leafHGB,annualpurgedexpanding2018..2025',
      'selection':'unrestrictedvsroundrobingroups0..4ofwithin-grouppredictionrank,eachN/5planned;rebalance actualgroupcapN/5,blockedexitmayviolate;all orderscash/capacitylimited',
      'space':'2targets×2selectionrules×N10/30×period5/20×cash100k/1m×ATRoff/3=64;buffer4,95target,originalfees/legacyfills',
      'configs':64,'cumulative_conservative_scenarios':4232,'range':['2018-01-01','2025-12-31'],
      'stop':'no alternativebucketcounts/thresholds afteroutcome','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R24 · {now}\n假设：低成交额共同风险与个股选择优势需要分开。\n预测（运行前）：{prediction}\n改动：先做目标全市场／组内、选股自由／均衡的2×2机制对照，不改变其他模型设置；64行。\n')


def bucket_ids(values,valid):
    out=np.full(len(values),-1,dtype='int16');ids=np.flatnonzero(valid&np.isfinite(values));seq=ids[np.argsort(values[ids],kind='stable')]
    if len(seq):out[seq]=np.minimum(4,np.arange(len(seq))*5//len(seq))
    return out


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');amount=np.load(CENSUS/'cache/log_amount_20.npy',mmap_mode='r');future=labels(meta,m,20)
    groups=np.lib.format.open_memmap(cache/'groups.npy',mode='w+',dtype='int16',shape=(D,N));target=np.full((D,N),np.nan,dtype='float32');count=np.zeros(D,int)
    for t in range(D):
        groups[t]=bucket_ids(amount[t],valid[t])
        for group in range(5):
            ids=np.flatnonzero((groups[t]==group)&np.isfinite(future[t]));n=len(ids)
            if n:target[t,ids]=(rankdata(future[t,ids])-.5)/n-.5;count[t]+=n
    groups.flush();rank=np.lib.format.open_memmap(cache/'prediction-ranks.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;fits=[]
    for year in range(2018,2026):
        begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,20);mask=np.isfinite(target[:stop]);X=np.asarray(cube[:stop][mask]);y=target[:stop][mask]
        model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(count[:stop]));joblib.dump(model,cache/f'model-{year}.joblib')
        last=int(np.flatnonzero(count[:stop])[-1]);assert dates[last+21]<dates[boundary]
        fits.append({'year':year,'training_rows':len(y),'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary]});del X,y;gc.collect()
        for t in np.flatnonzero(np.char.startswith(dates,str(year))):
            ids=np.flatnonzero(valid[t]);pred=model.predict(np.asarray(cube[t,ids]));seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1)
        pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R24fit',year,round(time.perf_counter()-begun,1),flush=True)
    rank.flush();sources=[np.load(BASE/'cache/prediction-ranks.npy',mmap_mode='r'),rank];orders=np.full((2,2,D,60),-1,dtype='int16')
    for model in [0,1]:
        for balanced in [0,1]:
            ranks=np.lib.format.open_memmap(cache/f'ranks-{model}-{balanced}.npy',mode='w+',dtype='int16',shape=(D,N));ranks[:]=32767
            for t in range(D):
                ids=np.flatnonzero(sources[model][t]<32767);seq=ids[np.argsort(sources[model][t,ids],kind='stable')]
                if balanced:
                    buckets=[seq[groups[t,seq]==g] for g in range(5)];maximum=max([len(b) for b in buckets],default=0)
                    seq=np.array([int(b[k]) for k in range(maximum) for b in buckets if k<len(b)],int)
                ranks[t,seq]=np.arange(1,len(seq)+1);orders[model,balanced,t,:min(60,len(seq))]=seq[:60]
            ranks.flush()
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'models':8,'pointintime_groups':True})


def configurations():
    return [{'trial_id':i,'model':m,'balanced':b,'model_name':('withingroup' if m else 'global')+('-balanced' if b else '-free'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,b,n,p,c,at) in enumerate(itertools.product([0,1],[0,1],[10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}-{p["balanced"]}.npy',mmap_mode='r');orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['model'],p['balanced']]
    groups=np.load(OUT/'cache/groups.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,0.,.2,False,None,None,groups,p['slots']//5 if p['balanced'] else 0)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R24',4232)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
