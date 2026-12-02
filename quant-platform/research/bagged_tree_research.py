"""R29: randomized tree averaging with a matched training-sample control."""
from __future__ import annotations
import argparse,gc,itertools,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from research.common import write_json,digest
from research.factor_census import cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import OUT as BASE,MODEL,daily_sample_weights
from research.target_return_research import load_execution,simulate
from research.turnover_tail_research import OUT as TAIL
from research.multihorizon_ensemble import consensus
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/bagged-tree')
TREE={'n_estimators':128,'max_depth':6,'min_samples_leaf':500,'max_features':.7,'bootstrap':False,'random_state':20261030,'n_jobs':2}
NAMES=['fullHGB-control','daily256-HGB-control','daily256-ExtraTrees','equal-rank-HGB-ExtraTrees']


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='随机切分并平均128棵受限深度树可能减少贪婪切分噪声；也可能欠拟合，必须与相同256只／日样本的HGB比较，不能把抽样变化算成模型优势。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R29','hypothesis':'randomized tree averaging may stabilize noisy cross-factorinteractions comparedwith deterministicgreedyboosting',
      'prediction':prediction,'features':'sameoriginal27ranks,validpool','target':'sameoriginal20dayclosecenteredcrosssectionrank,annualpurgedexpanding2018..2025',
      'training_sample':'uniform256stockswithoutreplacementperday,seed20261030+dayindex;targetrankscomputedonfullvaliddaynot sample;dailyweightsequal;HGBandETidenticalsample',
      'models':NAMES,'ExtraTrees_parameters':TREE,'HGB_parameters':MODEL,'ensemble':'fixed50/50rankaverageoriginalfullHGBandET,notoutcome-fitted',
      'space':'4models×N5/10/30×period5/20×cash100k/1m×ATRoff/3=96;buffer4,95%,originalcost/capacity/legacyfills/T+1',
      'configs':96,'cumulative_conservative_scenarios':4930,'range':['2018-01-01','2025-12-31'],
      'stop':'no samplingcount/treecount/depth/minleaf optimization afteroutcome','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R29 · {now}\n假设：随机切分多树平均可降低噪声交互切分的方差。\n预测（运行前）：{prediction}\n改动：固定随机树模型，与同样本HGB、完整样本HGB对照；50/50排序融合事前写死。96行，结果待运行。\n')


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');future=labels(meta,m,20);target=np.full((D,N),np.nan,dtype='float32');sample=np.zeros((D,N),bool)
    for t in range(D):
        ids=np.flatnonzero(valid[t]&np.isfinite(future[t]));n=len(ids)
        if n:
            target[t,ids]=(rankdata(future[t,ids])-.5)/n-.5
            rng=np.random.default_rng(20261030+t);chosen=ids if n<=256 else rng.choice(ids,256,replace=False);sample[t,chosen]=True
    np.save(cache/'training-sample-mask.npy',sample);fits=[];sources=[np.load(BASE/'cache/prediction-ranks.npy',mmap_mode='r')]
    for modelkind in [0,1]:
        rank=np.lib.format.open_memmap(cache/f'prediction-{modelkind}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        for year in range(2018,2026):
            begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,20);mask=sample[:stop];count=mask.sum(axis=1);X=np.asarray(cube[:stop][mask]);y=target[:stop][mask]
            model=HistGradientBoostingRegressor(**MODEL) if modelkind==0 else ExtraTreesRegressor(**TREE);model.fit(X,y,sample_weight=daily_sample_weights(count));joblib.dump(model,cache/f'model-{modelkind}-{year}.joblib')
            last=int(np.flatnonzero(count)[-1]);assert dates[last+21]<dates[boundary]
            fits.append({'model_kind':modelkind,'year':year,'training_rows':len(y),'training_sample_hash':digest(np.packbits(mask).tolist()),'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary]})
            del X,y;gc.collect()
            for t in np.flatnonzero(np.char.startswith(dates,str(year))):
                ids=np.flatnonzero(valid[t]);pred=model.predict(np.asarray(cube[t,ids]));seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1)
            pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R29fit',modelkind,year,round(time.perf_counter()-begun,1),flush=True)
        rank.flush();sources.append(rank)
    orders=np.full((4,D,60),-1,dtype='int16')
    for j,components in enumerate([(0,),(1,),(2,),(0,2)]):
        rank=np.lib.format.open_memmap(cache/f'ranks-{j}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        for t in range(D):
            ids=consensus(np.stack([x[t] for x in sources]),components);rank[t,ids]=np.arange(1,len(ids)+1);orders[j,t,:min(60,len(ids))]=ids[:60]
        rank.flush()
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'matched_sampling':True})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':NAMES[m],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,n,p,c,at) in enumerate(itertools.product(range(4),[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['model']]
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R29',4930)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
