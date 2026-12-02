"""R46: fixed causal market-relative feature block, not residualized labels."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json
from research.factor_census import cache_data
from research.regularized_factor_research import OUT as LINEAR
from research.nonlinear_factor_research import prepare as fit
from research.beta_residual_research import trailing_beta
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/market-relative')
FEATURES=['historical_beta120','idiosyncratic_vol120','residual_momentum20','residual_momentum60']


def relative_features(close,volume):
    close=np.asarray(close);ret=np.full(close.shape,np.nan,dtype='float32')
    np.divide(close[1:],close[:-1],out=ret[1:],where=(close[1:]>0)&(close[:-1]>0)&(volume[1:]>0));ret[1:]-=1
    count=np.isfinite(ret).sum(axis=1);market=np.divide(np.nansum(ret,axis=1),count,out=np.zeros(len(ret),dtype='float32'),where=count>0)
    beta,idio=trailing_beta(ret,market,return_residual_vol=True)
    index=np.cumprod(1+market.astype(float));out=[beta,idio]
    for h in [20,60]:
        momentum=np.full(close.shape,np.nan,dtype='float32')
        np.divide(close[h:],close[:-h],out=momentum[h:],where=(close[h:]>0)&(close[:-h]>0));momentum[h:]-=1
        momentum[h:]-=beta[h:]*(index[h:]/index[:-h]-1)[:,None];out.append(momentum)
    return out


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='同池同参数配对，新增4个市场相对特征相对原27特征的净CAGR改善中位数至少2个百分点、回撤改善至少3个百分点、双倍成本CAGR改善中位数非负；失败保留整个特征块，不挑单个胜出特征或另搜窗口。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R46','hypothesis':'residualizing labels alone discards market exposure without allowing conditional use; explicit marketbeta/idiosyncraticrisk/residualmomentum features may explain when rawmomentum is stock-specific',
      'prediction':prediction,'features':FEATURES,'formulas':'beta120 pairwiseOLS intercept,min100 sameR40;idio120=sqrt((Syy-Sxy^2/Sxx)/n);residualmomentum_h=closeT/closeT-h-1-betaT*(equalweightmarketindexT/indexT-h-1),h20/60;allTHROUGHsignalT',
      'change':'only4features added asfixedblock,percentileranks oncommonfinite31pool;control27refit SAMEpool;original20dayforwardranklabel retained, notR40residuallabel',
      'training':'samefixedshallowHGB/annualexpanding2016..prior,strict21sessionpurge,no modelparameterselection',
      'space':'2featuresets×N5/10/30×period5/20×cash100k/1m×ATRoff/3×existingCPPIoff/m8budget20=96;topupFalse,buffer4,originalfees/capacity/T+1',
      'configs':96,'cost2_all_executions':96,'cumulative_conservative_scenarios':8484,'range':['2018-01-01','2025-12-31'],
      'stop':'no perfeatureablation,otherbetawindows,momentumwindows,clipping orafterresultweightfit','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R46 · {now}\n假设：市场暴露、特有波动与残差动量可解释原始动量在不同股票中的含义。\n预测（运行前）：{prediction}\n改动：只加固定4特征，保留原始收益排名标签；原27和新31在同池重训，不挑块内因子，96基准+96双倍成本。\n')


def prepare():
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if not (OUT/'features-ready.json').exists():
        meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;old=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r').copy()
        new=[x[meta['start']:] for x in relative_features(m['close'],m['vol'])]
        for x in new:valid&=np.isfinite(x)
        cube=np.lib.format.open_memmap(cache/'rank-features.npy',mode='w+',dtype='float32',shape=(D,N,31));cube[:,:,:27]=old;cube[:,:,27:]=np.nan
        for t in range(D):
            ids=np.flatnonzero(valid[t]);n=len(ids)
            if n:
                for j,x in enumerate(new):cube[t,ids,27+j]=(rankdata(x[t,ids])-.5)/n-.5
        cube.flush();np.save(cache/'valid.npy',valid);write_json(OUT/'features-ready.json',{'complete':True,'features':31,'invalidated_causal_rows':int((np.load(LINEAR/'cache/valid.npy')&~valid).sum())});del new,cube
    for model in [0,1]:
        folder=OUT/('augmented' if model else 'matched')
        if not (folder/'prepared.json').exists():fit(out=folder,negative_control=False,feature_cache=cache,feature_count=31 if model else 27)
    f=[]
    for model in [0,1]:
        frame=pd.read_csv(OUT/('augmented' if model else 'matched')/'fit-calendar.csv');frame['model']=model;f.append(frame)
    np.testing.assert_array_equal(f[0].training_rows,f[1].training_rows);pd.concat(f,ignore_index=True).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'same_pool':True,'features':31})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'marketrelative31' if m else 'matched27-control','slots':n,'period':p,'cash':c,'atr_on':at,'insurance':b,'buffer':4}
      for i,(m,n,p,c,at,b) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/('augmented' if p['model'] else 'matched')/'cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,bool(p['insurance']),risk_trim_retained=bool(p['insurance']))


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R46',8484);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'))
    cost=pd.DataFrame([{'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])} for p in configurations()]);cost.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig')
    f=pd.read_csv(OUT/'trials.csv');f['cost2_cagr']=cost.cagr.to_numpy();pairs=f[f.model==1].merge(f[f.model==0],on=['slots','period','cash','atr_on','insurance'],suffixes=('_new','_control'));pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    gain=float((pairs.cagr_new-pairs.cagr_control).median());dd=float((pairs.drawdown_new-pairs.drawdown_control).median());cg=float((pairs.cost2_cagr_new-pairs.cost2_cagr_control).median())
    write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_cagr_improvement':gain,'median_drawdown_improvement':dd,'median_cost2_cagr_improvement':cg,'prediction_supported':gain>=.02 and dd>=.03 and cg>=0})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
