"""R27: market direction learned from days, not duplicated stock rows."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib
from research.common import write_json
from research.factor_census import cache_data,labels
from research.regularized_factor_research import purge_cutoff
from research.absolute_regime_research import MACROS,FEE_FACTOR
from research.nonlinear_factor_research import OUT as BASE
from research.adaptive_window_research import OUT as ROLL
from research.target_return_research import load_execution,simulate
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/market-gate')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='按交易日学习市场方向可能比按股票重复市场状态更有效，但约数百独立交易日难以估计稳定择时，可能损失反弹；不承诺改善。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R27','hypothesis':'market-regime learning should use dailyunits rather than thousands duplicatedstocks;dailyshrinkage forecasts may gate beta risk independentlyof crosssectionstockrank',
      'prediction':prediction,'features':MACROS,'training_unit':'one signalday,not eachstock;features current7macros from frozenR12,pastonly;standardizewithintrain',
      'target':'equalweight observedallA20dayT+1open->T+21close grossmatching availableendpoints timesexactfee multiplier minus1;coverage exported;delistedmissingbias acknowledged',
      'models':'fixedRidgealpha10 expectednet vsfixedLogisticC1 positive probability;all trainingdays equal;annualexpanding2016..prior,exitpurge21',
      'gate':'nonecontrol/Ridge predictednet>0/Logisticprob>.5;no thresholdsearch;Tclose signal->nextopen exit/entry,blockedfillsstilldelayed',
      'stocks':'unchangedR6expanding orR17rolling3yearHGB ranks','space':'3gates×2forecasts×N5/10/30×period5/20×cash100k/1m×ATRoff/3=144;buffer4,95%,originalcost/capacity/legacyfills,T+1',
      'configs':144,'cumulative_conservative_scenarios':4594,'count_note':'4280 priorportfolioandinnermodel +170A26phase executions+144R27;actualcompleted ledgerseparately counts controls andactions',
      'range':['2018-01-01','2025-12-31'],'stop':'no othermacros/windows/thresholds afteroutcome','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R27 · {now}\n假设：市场方向应按日估计，避免股票重复记录制造市场样本量。\n预测（运行前）：{prediction}\n改动：选股不变，仅用固定日级Ridge／Logistic方向预测控制持股；144行含对照。\n')


def prepare():
    meta,a=load_execution();_,m=cache_data();dates=np.array(meta['calendar'][meta['start']:]);D=len(dates);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    macro=pd.read_csv('reports/iter-v2/absolute-regime/market-states.csv');assert (macro.date.to_numpy()==dates).all();X=macro[MACROS].to_numpy(float)
    forward=labels(meta,m,20);count=np.isfinite(forward).sum(axis=1);y=np.divide(np.nansum(forward,axis=1),count,out=np.full(D,np.nan),where=count>0)*FEE_FACTOR+FEE_FACTOR-1
    pd.DataFrame({'date':dates,'net_market_label20':y,'available_endpoints':count}).to_csv(OUT/'market-target-coverage.csv',index=False,encoding='utf-8-sig')
    forecasts=np.full((2,D),np.nan);gates=np.ones((3,D),bool);fits=[];coef=[]
    for kind in [0,1]:
        for year in range(2018,2026):
            boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,20);ok=np.isfinite(X[:stop]).all(axis=1)&np.isfinite(y[:stop]);ids=np.flatnonzero(ok)
            model=make_pipeline(StandardScaler(),Ridge(alpha=10.) if kind==0 else LogisticRegression(C=1.,max_iter=1000,random_state=20261030))
            model.fit(X[:stop][ok],y[:stop][ok] if kind==0 else y[:stop][ok]>0);joblib.dump(model,cache/f'market-{kind}-{year}.joblib');last=ids[-1];assert dates[last+21]<dates[boundary]
            fits.append({'kind':kind,'year':year,'training_days':len(ids),'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary]})
            for name,value in zip(MACROS,model[-1].coef_.ravel()):coef.append({'kind':kind,'year':year,'feature':name,'standardized_coefficient':value})
            test=np.flatnonzero(np.char.startswith(dates,str(year))&np.isfinite(X).all(axis=1));pred=model.predict(X[test]) if kind==0 else model.predict_proba(X[test])[:,1]
            forecasts[kind,test]=pred;gates[kind+1,test]=pred>(0. if kind==0 else .5)
        gates[kind+1,~np.isfinite(forecasts[kind])]=False
    pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');pd.DataFrame(coef).to_csv(OUT/'coefficients.csv',index=False,encoding='utf-8-sig')
    np.save(cache/'riskon.npy',gates);pd.DataFrame({'date':dates,'ridge_forecast':forecasts[0],'positive_probability':forecasts[1],'ridge_on':gates[1],'logistic_on':gates[2]}).to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'annual_market_models':16,'training_unit':'day'})


def configurations():
    return [{'trial_id':i,'model':m,'gate':g,'model_name':('rolling3' if m else 'expanding')+'-'+['nogate','marketRidge','marketLogistic'][g],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(g,m,n,p,c,at) in enumerate(itertools.product(range(3),[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=BASE/'cache' if p['model']==0 else ROLL/'rolling/cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')
    on=np.load(OUT/'cache/riskon.npy',mmap_mode='r')[p['gate']];atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,on,lo,hi,
      p['slots'],p['period'],int(p['gate']>0),4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R27',4594)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
