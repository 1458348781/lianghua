"""R36: forecast the reward of the actual conditional order, including unfilled cash."""
from __future__ import annotations
import argparse,gc,itertools,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from research.common import write_json
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import OUT as BASE,MODEL,daily_sample_weights
from research.absolute_regime_research import FEE_FACTOR
from research.target_return_research import load_execution,simulate
from research.dip_execution_research import OUT as DIP,audit,execution_cache
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/conditional-order')


def conditional_labels(a,valid,adjusted,raw,caps,mode,h=20):
    D,N=valid.shape;y=np.full((D,N),np.nan,dtype='float32');fill=np.zeros((D,N),bool)
    for s in range(D-h-1):
        t=s+1;price=adjusted[mode,t];rp=raw[mode,t];pc=a['pre_close'][t]
        with np.errstate(divide='ignore',invalid='ignore'):gap=rp/pc-1
        can=valid[s]&np.isfinite(price)&(price>0)&(gap>=-.04)&(gap<=.04)&(caps[mode,t]>=100)&(a['volume20'][s]*.005>=100)&(a['amount20'][s]*.005>=rp*100*1.001)
        y[s,valid[s]]=0.;fill[s]=can;end=a['close'][s+1+h];observed=np.isfinite(end)&(end>0)
        good=can&observed;y[s,good]=end[good]/price[good]*FEE_FACTOR-1;y[s,can&~observed]=np.nan
    return y,fill


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='配对新目标相对原20日排名目标：净CAGR差中位数至少+3个百分点，双倍成本CAGR差中位数至少+2个百分点，最大回撤恶化中位数不大于0；三个条件同时满足才支持目标匹配，不挑单格。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R36','hypothesis':'oldforecastslearnopening-entry returns,not the cash reward of a conditionaldiporder;joint fillprobabilityandpostfillreturn target may improve prior-known candidate selection',
      'prediction':prediction,'features':'unchangedoriginal27ranksknownTclose,no nextdayfeatures usedinprediction','model':MODEL,
      'target':'fixed conditionalorder nextdaydip1/2 thennextbarentry,exitT+21close net exactbasefee;untriggered/unfillable=>cashreturn0;filledwithmissingfutureexit=>NaNtrainexclusion count;trainingclip±20only,noactualreturnclip',
      'target_limit':'unitcash notional conditionalreward,not fully pathwiseportfolio reward;actualportfolio has capacity,lot,retention,ATR andriskdifferences;sourcequoteagreementfiltercanaffectfillpropensity,calibrationexports it',
      'training':'annualexpanding2016..prior,purge21,allvaliddayequalweight,2dips×8annualmodels;no model/window/thresholdtuning',
      'ranking':'modelnetforecast>0only torecognize cashalternative;oldrankcontrolunchanged;60candidatepriorcommitted,actualtriggerchronological;no mechanical topup',
      'space':'2targets×2dips×N5/10/30×period5/20×cash100k/1m×ATRoff/3×riskoff/onm8=192;matched allothertradingconstraints',
      'configs':192,'cost2_paired_executions':192,'cumulative_conservative_scenarios':6084,'range':['2018-01-01','2025-12-31'],
      'count_note':'5700 prior+192base+192doublecostdiagnostic,not384independentalphas;maincostsunchanged',
      'stop':'no changingcash0,positiveforecastcutoff,clip orloss afterresults;all192rows andcost2 saved','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R36 · {now}\n假设：条件单应预测成交后净收益与未成交现金0的联合期望，而不是开盘买入收益排名。\n预测（运行前）：{prediction}\n改动：仅训练目标与其现金0决策含义，原27输入、模型参数与完整交易约束保持；192基准及192成本翻倍配对。\n')


def prepare():
    meta,a=load_execution();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');adj=np.load(execution_cache()/'adjusted_prices.npy',mmap_mode='r');raw=np.load(execution_cache()/'raw_prices.npy',mmap_mode='r');caps=np.load(execution_cache()/'share_caps.npy',mmap_mode='r');fits=[];calibration=[]
    for mode in [1,2]:
        label,filled=conditional_labels(a,valid,adj,raw,caps,mode);target=np.clip(label,-.2,.2);count=np.isfinite(target).sum(axis=1)
        rank=np.lib.format.open_memmap(cache/f'prediction-{mode}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16')
        for year in range(2018,2026):
            begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,20);mask=np.isfinite(target[:stop]);X=np.asarray(cube[:stop][mask]);y=target[:stop][mask]
            model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(count[:stop]));joblib.dump(model,cache/f'model-{mode}-{year}.joblib')
            last=int(np.flatnonzero(count[:stop])[-1]);assert dates[last+21]<dates[boundary]
            fits.append({'dip':mode,'year':year,'training_rows':len(y),'filled_training_rows':int(filled[:stop][mask].sum()),'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary]});del X,y;gc.collect()
            for s in np.flatnonzero(np.char.startswith(dates,str(year))):
                ids=np.flatnonzero(valid[s]);pred=model.predict(np.asarray(cube[s,ids]));positive=np.flatnonzero(pred>0);seq=ids[positive[np.argsort(-pred[positive],kind='stable')]];rank[s,seq]=np.arange(1,len(seq)+1);orders[s,:min(60,len(seq))]=seq[:60]
                for low,high in [(-np.inf,0.),(0.,.005),(.005,.01),(.01,.02),(.02,np.inf)]:
                    take=(pred>low)&(pred<=high)&np.isfinite(label[s,ids])
                    if take.any():calibration.append({'dip':mode,'date':dates[s],'low':low,'high':high,'n':int(take.sum()),'predicted_reward':float(pred[take].mean()),'realized_reward_including_cash0':float(label[s,ids[take]].mean()),'fill_fraction':float(filled[s,ids[take]].mean())})
            pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R36fit',mode,year,round(time.perf_counter()-begun,1),flush=True)
        rank.flush();np.save(cache/f'prior-orders-{mode}.npy',orders)
    times=np.load(execution_cache()/'times.npy',mmap_mode='r');queues=np.full((2,2,D,60),-1,dtype='int16')
    for targetkind in [0,1]:
        for mode in [1,2]:
            old=np.load(BASE/'cache/orders.npy' if targetkind==0 else cache/f'prior-orders-{mode}.npy',mmap_mode='r')
            for s in range(D-1):
                ids=old[s];ids=ids[ids>=0];clock=times[mode,s+1,ids];queues[targetkind,mode-1,s,:len(ids)]=ids[np.argsort(np.where(clock>=0,clock,32767),kind='stable')]
    np.save(cache/'queues.npy',queues);pd.DataFrame(calibration).to_parquet(OUT/'prediction-calibration.parquet',index=False);write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'unfilled_reward':0.})


def configurations():
    return [{'trial_id':i,'model':m,'mode':mode,'insurance':b,'model_name':('conditionalreward' if m else 'oldrank-control')+'-dip'+str(mode-1)+('-risk' if b else '-norisk'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,mode,n,p,c,at,b) in enumerate(itertools.product([0,1],[2,3],[5,10,30],[5,20],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;mode=p['mode']-1;cache=execution_cache();rank=np.load(BASE/'cache/prediction-ranks.npy' if p['model']==0 else OUT/f'cache/prediction-{mode}.npy',mmap_mode='r');orders=np.load(OUT/'cache/queues.npy',mmap_mode='r')[p['model'],mode-1]
    execution=(np.load(cache/'adjusted_prices.npy',mmap_mode='r')[mode],np.load(cache/'raw_prices.npy',mmap_mode='r')[mode],np.load(cache/'share_caps.npy',mmap_mode='r')[mode])
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,False,None,None,None,0,0,None,execution,60,bool(p['insurance']))


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R36',6084)
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'));stress=[]
    from research.target_return_research import stats
    for p in configurations():stress.append({'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])})
    f=pd.read_csv(OUT/'trials.csv');s=pd.DataFrame(stress);s.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig');f=f.merge(s[['trial_id','cagr']].rename(columns={'cagr':'cost2_cagr'}),on='trial_id');keys=['mode','slots','period','cash','atr_on','insurance'];pairs=f[f.model==1].merge(f[f.model==0],on=keys,suffixes=('_new','_control'))
    pairs['cagr_delta']=pairs.cagr_new-pairs.cagr_control;pairs['cost2_delta']=pairs.cost2_cagr_new-pairs.cost2_cagr_control;pairs['drawdown_deterioration']=pairs.drawdown_control-pairs.drawdown_new;pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    x=float(pairs.cagr_delta.median());y=float(pairs.cost2_delta.median());z=float(pairs.drawdown_deterioration.median());write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_cagr_delta':x,'median_cost2_cagr_delta':y,'median_drawdown_deterioration':z,'prediction_supported':bool(x>=.03 and y>=.02 and z<=0)})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
