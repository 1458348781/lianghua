"""R44: fixed lower-quartile return forecast versus a matched conditional mean."""
from __future__ import annotations
import argparse,gc,itertools,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from research.common import write_json
from research.factor_census import cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.absolute_regime_research import FEE_FACTOR
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/lower-quantile')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='同股票池／执行参数配对，25%条件分位数相对条件均值预测的回撤改善中位数至少3个百分点、CAGR下降中位数不超过2个百分点、至少1行净CAGR>0且DD≤20%；任一不满足则不支持，不追加分位数搜索。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R44','hypothesis':'conditional mean may favor uncertain right-tail outcomes; select stocks with stronger conditional lower-quartile returns instead',
      'prediction':prediction,'label':'exactoriginalfee net openT+1->closeT+21;clip[-20%,20%]trainingonly inBOTHarms, no backtest clipping;identical training observations/dayweights',
      'change':'HGB squared_error conditionalmean versus quantile loss quantile=.25 ONLY;same27features,shallowtreehyperparameters,annualexpanding2016..prior,strict21daylabelpurge;no predictedreturngate',
      'space':'2losses×N5/10/30×period5/20×cash100k/1m×ATRoff/3×existingCPPIoff/m8budget20=96;topupFalse,buffer4,originalfees/capacity/T+1',
      'configs':96,'cost2_all_executions':96,'cumulative_conservative_scenarios':8004,'range':['2018-01-01','2025-12-31'],
      'stop':'single.25quantile,no median/otherquantile/clip/modelwindow sweeps after outcome','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R44 · {now}\n假设：均值预测偏向不确定的右尾，条件收益下四分位可减少左尾。\n预测（运行前）：{prediction}\n改动：只改损失函数，原27因子、样本、训练边界和执行规则保持；96基准+96双倍成本。\n')


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');target=np.clip((1+labels(meta,m,20))*FEE_FACTOR-1,-.2,.2);ok=valid&np.isfinite(target);fits=[]
    for kind in [0,1]:
        rank=np.lib.format.open_memmap(cache/f'ranks-{kind}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16')
        for year in range(2018,2026):
            begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,20);mask=ok[:stop];count=mask.sum(axis=1);X=np.asarray(cube[:stop][mask]);y=target[:stop][mask]
            extra={'loss':'quantile','quantile':.25} if kind else {};model=HistGradientBoostingRegressor(**MODEL,**extra);model.fit(X,y,sample_weight=daily_sample_weights(count));joblib.dump(model,cache/f'model-{kind}-{year}.joblib')
            last=int(np.flatnonzero(count)[-1]);assert dates[last+21]<dates[boundary]
            fits.append({'model':kind,'year':year,'training_rows':len(y),'last_training_signal':dates[last],'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary]});del X,y;gc.collect()
            for t in np.flatnonzero(np.char.startswith(dates,str(year))):
                ids=np.flatnonzero(valid[t]);pred=model.predict(np.asarray(cube[t,ids]));seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
            pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R44fit',kind,year,round(time.perf_counter()-begun,1),flush=True)
        rank.flush();np.save(cache/f'orders-{kind}.npy',orders)
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'same_training_rows':True,'fixed_quantile':.25})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'lowerquartile25' if m else 'conditionalmean-control','slots':n,'period':p,'cash':c,'atr_on':at,'insurance':b,'buffer':4}
      for i,(m,n,p,c,at,b) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/f'cache/orders-{p["model"]}.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,bool(p['insurance']),risk_trim_retained=bool(p['insurance']))


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R44',8004);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'))
    cost=pd.DataFrame([{'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])} for p in configurations()]);cost.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig')
    f=pd.read_csv(OUT/'trials.csv');f['cost2_cagr']=cost.cagr.to_numpy();pairs=f[f.model==1].merge(f[f.model==0],on=['slots','period','cash','atr_on','insurance'],suffixes=('_new','_control'));pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    dd=float((pairs.drawdown_new-pairs.drawdown_control).median());decline=float((pairs.cagr_control-pairs.cagr_new).median());positive=int(((f.model==1)&(f.cagr>0)&(f.drawdown>=-.2)).sum())
    write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_drawdown_improvement':dd,'median_cagr_decline':decline,'positive_risk20_rows':positive,'prediction_supported':dd>=.03 and decline<=.02 and positive>0})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
