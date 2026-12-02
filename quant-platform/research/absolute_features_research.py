"""R25: recover magnitude information discarded by pure cross-sectional ranks."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.common import write_json
from research.factor_census import cache_data,FACTORS,OUT as CENSUS
from research.regularized_factor_research import OUT as LINEAR
from research.nonlinear_factor_research import OUT as BASE,prepare as fit
from research.target_return_research import load_execution,simulate
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/absolute-features')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='相同横截面名次在高低波动环境下含义不同；加入原始幅度和已知股价／观测年龄可能提高判断，也可能只增加不稳定切分。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R25','hypothesis':'pure ranks erase absolute magnitude;recovering27rawfactorvalues and knownprice/age may distinguish economicallydifferent signals withsamepercentile',
      'prediction':prediction,'features':'same27ranks plus same27rawcausalfactors pluslog(rawsignalclose) pluslog(first-observed-calendarage),56total;no futurefinancialdata or marketcapclaims',
      'universe':'exact originalvalid27pool;age isfirstobservationproxy,not verifiedIPO;knownsignalrawclosefromdailyadjustmentratio;allinputsTonly',
      'training':'fixedoriginal7leafHGB20daycloseforwardrank,annualexpanding2016..prior,purge21;no treecapacity/featureselection/windowtuning',
      'space':'rank27control/augmented56×N5/10/30×period5/20×cash100k/1m×ATRoff/3=48;buffer4,95%,originalfees/capacity/legacyfills,T+1,no leverage',
      'configs':48,'baseline_controls':24,'cumulative_conservative_scenarios':4280,'range':['2018-01-01','2025-12-31'],
      'stop':'all56asfixedblock,no droppingbadfeatures afterresult','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R25 · {now}\n假设：横截面排序丢失了绝对幅度的信息。\n预测（运行前）：{prediction}\n改动：仅加入原27因子幅度、已知股价和首次观测年龄，不调模型。48行含24旧对照，结果待运行。\n')


def prepare():
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if not (OUT/'features-ready.json').exists():
        meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;old=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r')
        cube=np.lib.format.open_memmap(cache/'rank-features.npy',mode='w+',dtype='float32',shape=(D,N,56));cube[:,:,:27]=old
        for j,name in enumerate(FACTORS):cube[:,:,27+j]=np.load(CENSUS/'cache'/(name+'.npy'),mmap_mode='r')
        rawclose=np.divide(a['close']*a['raw_open'],a['open'],out=np.full_like(a['close'],np.nan),where=a['open']>0)
        cube[:,:,54]=np.log(rawclose);cube[:,:,55]=np.log(np.maximum(1,m['age'][meta['start']:]))
        valid=valid&np.isfinite(cube).all(axis=2);cube.flush();np.save(cache/'valid.npy',valid);write_json(OUT/'features-ready.json',{'complete':True,'features':56,'new_invalid_count':int((np.load(LINEAR/'cache/valid.npy')&~valid).sum())})
    if not (OUT/'augmented/prepared.json').exists():fit(out=OUT/'augmented',negative_control=False,feature_cache=cache)
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':8,'features':56})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'absolute56' if m else 'rank27-control','slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,n,p,c,at) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=BASE/'cache' if p['model']==0 else OUT/'augmented/cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R25',4280)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
