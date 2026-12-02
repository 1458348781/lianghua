"""R37: decide at a completed trigger bar, execute at the next observed bar."""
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
from sklearn.ensemble import HistGradientBoostingRegressor
from research.common import write_json
from research.regularized_factor_research import OUT as LINEAR
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.adaptive_window_research import OUT as ROLL
from research.target_return_research import load_execution,simulate,stats
from research.absolute_regime_research import FEE_FACTOR
from research.dip_execution_research import OUT as DIP,DATA,CLOCK,audit,execution_cache,continuous_clock_mask
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/trigger-context')
MICRO=['trigger_clock','trigger_close_preclose','bar_log_return','bar_close_location','bar_lower_wick','bar_volume_prior20dayvolume','cum_volume_prior20dayvolume','contemporaneous_market_intraday_return']


def context_features(frame,symbols,pre,dayvolume,entrytimes,priorvalid):
    """The previous row of a cached next-bar fill is the completed trigger bar."""
    N=len(symbols);frame=frame.drop_duplicates(['code','trade_time'],keep='last');ids=pd.Index(symbols).get_indexer(frame.code);clock=pd.Index(CLOCK).get_indexer(frame.trade_time.str[-8:])
    op=frame.open.to_numpy(float);low=frame.low.to_numpy(float);hi=frame.high.to_numpy(float);cl=frame.close.to_numpy(float);vol=frame.vol.to_numpy(float)
    valid=(ids>=0)&(clock>=0)&np.isfinite(op)&(op>0)&np.isfinite(low)&(low>0)&np.isfinite(vol)&(vol>=0)
    ids=ids[valid];clock=clock[valid];op=op[valid];low=low[valid];hi=hi[valid];cl=cl[valid];vol=vol[valid]
    order=np.lexsort((clock,ids));ids=ids[order];clock=clock[order];op=op[order];low=low[order];hi=hi[order];cl=cl[order];vol=vol[order]
    rowmap=np.full((N,len(CLOCK)),-1,dtype='int32');rowmap[ids,clock]=np.arange(len(ids));opening=np.full(N,np.nan);first=clock==0;opening[ids[first]]=op[first]
    marketok=np.isfinite(cl)&(cl>0)&np.isfinite(opening[ids])&(opening[ids]>0)&(vol>0)
    marketcount=np.bincount(clock[marketok],minlength=len(CLOCK));marketsum=np.bincount(clock[marketok],weights=cl[marketok]/opening[ids[marketok]]-1,minlength=len(CLOCK));market=np.divide(marketsum,marketcount,out=np.full(len(CLOCK),np.nan),where=marketcount>0)
    cum=np.cumsum(vol);starts=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]]);offset=np.repeat(np.r_[0.,cum[starts[1:]-1]],np.diff(np.r_[starts,len(ids)]));cumulative=cum-offset
    rows=[]
    for mode in [1,2]:
        stocks=np.flatnonzero((entrytimes[mode]>=0)&priorvalid);entryrow=rowmap[stocks,entrytimes[mode,stocks]];trigger=entryrow-1
        ok=(entryrow>0)&(trigger>=0);stocks=stocks[ok];entryrow=entryrow[ok];trigger=trigger[ok]
        ok=(ids[trigger]==stocks)&(clock[trigger]<clock[entryrow]);stocks=stocks[ok];trigger=trigger[ok]
        for s,j in zip(stocks,trigger):
            if not (np.isfinite(cl[j]) and np.isfinite(hi[j]) and hi[j]>=max(op[j],cl[j]) and low[j]<=min(op[j],cl[j]) and pre[s]>0 and dayvolume[s]>0):continue
            span=hi[j]-low[j];location=(cl[j]-low[j])/span if span>0 else .5;wick=(min(op[j],cl[j])-low[j])/span if span>0 else 0.
            x=[clock[j]/(len(CLOCK)-1),cl[j]/pre[s]-1,np.log(cl[j]/op[j]),location,wick,vol[j]/dayvolume[s],cumulative[j]/dayvolume[s],market[clock[j]]]
            if np.isfinite(x).all():rows.append({'mode':mode,'symbol_index':int(s),'trigger_clock_index':int(clock[j]),'entry_clock_index':int(entrytimes[mode,s]),**dict(zip(MICRO,x))})
    return pd.DataFrame(rows,columns=['mode','symbol_index','trigger_clock_index','entry_clock_index']+MICRO)


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='在匹配配置中，加入8个触发时点特征相对只用此前27特征的事件模型：净CAGR差中位数至少+2个百分点，最大回撤恶化中位数≤0，且双倍成本CAGR差中位数至少+1个百分点；三项同时满足才支持增量信息。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R37','hypothesis':'triggerbarinformationmaydistinguish continuingliquidationfromabsorbedselling,which priorclosefeatures andpredictedfillprobability cannotobserve',
      'prediction':prediction,'features':MICRO,'formulas':'allonCOMPLETEDtriggerbar;time/241,close/officialpreclose-1,logclose/open,closeposition,lowerwickfraction,barvol/prior20dayvol,cumvolthroughtrigger/prior20dayvol,allobservedAequalweightbarclose/open09:30-1',
      'asof':'entry NEXT observed minute OPEN,nottriggerbarlow/close;nextbarprice/volume/currentdayhighlow/close NEVER features;quoteswithmissingcontext excludedforALL3arms;no entrydaycompletenessfilter',
      'training':'alloriginalpriorclosevalidstockswithR31triggercontexts2016..prior,actualentryday20dayclose netlabel;alltrainingexitstrictlybeforepredictionyearfirstday;dailyunitweights;originalHGB7params,trainingclip±20only',
      'arms':'nogatecontrol/event27priorfeatures/event35includingtrigger8;eventnetforecast>0 gatefixed;sameR17rolling3 prior60stockcandidatesbeforeday,gateevaluatedastriggerbarcompletes,acceptedevents chronological',
      'exit_safety':'openingrankexits use ORIGINAL priorcloseR17 ranks,NEVER same-daytriggergate;ATR/accountbudget use priorclose;no mechanicaltopup;newbuysT+1sell restriction remains',
      'space':'3gates×2dips×N5/10/30×period5/20×cash100k/1m×ATRoff/3×m8riskoff/on=288;allR31sameclock/dailycapacity/fees retained',
      'configs':288,'cost2_all_executions':288,'cumulative_conservative_scenarios':6660,'range':['2018-01-01','2025-12-31'],
      'stop':'no feature/window/forecastcutoff tuning afterresults;predictiveagreementdoesnotcertifyminute fills','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R37 · {now}\n假设：触发分钟已形成的价量状态，能区分抛压延续和卖盘被吸收。\n预测（运行前）：{prediction}\n改动：27事件模型与35触发状态模型同事件池、同标签；增加无门控对照。次分钟执行，开盘退出不读取当天触发信息。288基准及288双倍成本执行。\n')


def extract():
    meta,a=load_execution();dates=meta['calendar'][meta['start']:];D,N=a['open'].shape;cache=OUT/'context-days';cache.mkdir(parents=True,exist_ok=True);times=np.load(execution_cache()/'times.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');begun=time.perf_counter();coverage=[]
    def work(t):
        date=dates[t];out=cache/(date+'.parquet')
        if out.exists():return {'date':date,'cached':True}
        path=DATA/date[:4]/(date.replace('-','')+'.parquet');frame=pq.read_table(path,columns=['code','trade_time','open','high','low','close','vol'],use_threads=False).to_pandas(use_threads=False)
        context=context_features(frame,meta['symbols'],a['pre_close'][t],a['volume20'][t-1],times[:,t],valid[t-1]);context['day_index']=t;context.to_parquet(out,index=False)
        return {'date':date,'events':len(context),'cached':False}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k,row in enumerate(pool.map(work,range(1,D)),start=1):
            coverage.append(row)
            if k%100==0:pd.DataFrame(coverage).to_csv(OUT/'context-coverage.csv',index=False,encoding='utf-8-sig');print('R37context',k,'/',D-1,'sec',round(time.perf_counter()-begun,1),flush=True)
    pd.DataFrame(coverage).to_csv(OUT/'context-coverage.csv',index=False,encoding='utf-8-sig');write_json(OUT/'extracted.json',{'complete':True,'days':D-1,'seconds':time.perf_counter()-begun})


def prepare():
    if not (OUT/'extracted.json').exists():extract()
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');raw=np.load(execution_cache()/'adjusted_prices.npy',mmap_mode='r')
    events=pd.concat([pd.read_parquet(OUT/'context-days'/(dates[t]+'.parquet')) for t in range(1,D)],ignore_index=True);events=events.sort_values(['mode','day_index','symbol_index']).reset_index(drop=True)
    events=events[continuous_clock_mask(events.entry_clock_index.to_numpy())].reset_index(drop=True)
    day=events.day_index.to_numpy(int);stock=events.symbol_index.to_numpy(int);mode=events['mode'].to_numpy(int);context=events[MICRO].to_numpy(dtype='float32');label=np.full(len(events),np.nan,dtype='float32');inside=day+20<D
    ids=np.flatnonzero(inside);end=a['close'][day[ids]+20,stock[ids]];entry=raw[mode[ids],day[ids],stock[ids]];good=np.isfinite(end)&(end>0)&np.isfinite(entry)&(entry>0);label[ids[good]]=end[good]/entry[good]*FEE_FACTOR-1;target=np.clip(label,-.2,.2)
    accepted=np.lib.format.open_memmap(cache/'accepted.npy',mode='w+',dtype='bool',shape=(3,2,D,N));accepted[:]=False
    accepted[0,mode-1,day,stock]=True;fits=[];calibration=[]
    for gate in [1,2]:
        for dip in [1,2]:
            for year in range(2018,2026):
                begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));train=(mode==dip)&(day+20<boundary)&np.isfinite(target);idx=np.flatnonzero(train);days=day[idx];count=np.bincount(days,minlength=D);X=np.asarray(cube[days-1,stock[idx]]);y=target[idx]
                if gate==2:X=np.column_stack([X,context[idx]])
                model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(count));joblib.dump(model,cache/f'model-{gate}-{dip}-{year}.joblib');last=int(days.max());assert dates[last+20]<dates[boundary]
                fits.append({'gate':gate,'dip':dip,'year':year,'training_events':len(y),'training_days':int(np.count_nonzero(count)),'last_training_exit':dates[last+20],'first_prediction_day':dates[boundary],'features':X.shape[1]});del X,y;gc.collect()
                test=np.flatnonzero((mode==dip)&(np.char.startswith(dates[day],str(year))));X=np.asarray(cube[day[test]-1,stock[test]])
                if gate==2:X=np.column_stack([X,context[test]])
                pred=model.predict(X);yes=test[pred>0];accepted[gate,dip-1,day[yes],stock[yes]]=True
                for low,high in [(-np.inf,0.),(0.,.005),(.005,.01),(.01,.02),(.02,np.inf)]:
                    take=(pred>low)&(pred<=high)&np.isfinite(label[test])
                    if take.any():calibration.append({'gate':gate,'dip':dip,'year':year,'low':low,'high':high,'n':int(take.sum()),'pred_mean':float(pred[take].mean()),'actual_net_event_mean':float(label[test[take]].mean())})
                pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R37fit',gate,dip,year,round(time.perf_counter()-begun,1),flush=True)
    accepted.flush();old=np.load(ROLL/'rolling/cache/orders.npy',mmap_mode='r');times=np.load(execution_cache()/'times.npy',mmap_mode='r');orders=np.full((3,2,D,60),-1,dtype='int16')
    for gate in range(3):
        for dip in [1,2]:
            for s in range(D-1):
                ids=old[s];ids=ids[ids>=0];ids=ids[accepted[gate,dip-1,s+1,ids]];clock=times[dip,s+1,ids];seq=ids[np.argsort(clock,kind='stable')];orders[gate,dip-1,s,:len(seq)]=seq
    np.save(cache/'orders.npy',orders);pd.DataFrame(calibration).to_csv(OUT/'forecast-calibration.csv',index=False,encoding='utf-8-sig');write_json(OUT/'prepared.json',{'complete':True,'annual_models':32,'event_rows':len(events),'features_asof':'triggerbarcomplete,not nextbaropen'})


def configurations():
    return [{'trial_id':i,'gate':g,'mode':mode,'insurance':b,'model_name':['noGate','event27','trigger35'][g]+'-dip'+str(mode-1)+('-risk' if b else '-norisk'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(g,mode,n,p,c,at,b) in enumerate(itertools.product(range(3),[2,3],[5,10,30],[5,20],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;mode=p['mode']-1;cache=execution_cache();rank=np.load(ROLL/'rolling/cache/prediction-ranks.npy',mmap_mode='r');orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['gate'],mode-1]
    execution=(np.load(cache/'adjusted_prices.npy',mmap_mode='r')[mode],np.load(cache/'raw_prices.npy',mmap_mode='r')[mode],np.load(cache/'share_caps.npy',mmap_mode='r')[mode]);atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,False,None,None,None,0,0,None,execution,60,bool(p['insurance']))


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R37',6660);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'));stress=[]
    for p in configurations():stress.append({'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])})
    f=pd.read_csv(OUT/'trials.csv');s=pd.DataFrame(stress);s.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig');f=f.merge(s[['trial_id','cagr']].rename(columns={'cagr':'cost2_cagr'}),on='trial_id');keys=['mode','slots','period','cash','atr_on','insurance'];pairs=f[f.gate==2].merge(f[f.gate==1],on=keys,suffixes=('_new','_control'));pairs['cagr_delta']=pairs.cagr_new-pairs.cagr_control;pairs['cost2_delta']=pairs.cost2_cagr_new-pairs.cost2_cagr_control;pairs['drawdown_deterioration']=pairs.drawdown_control-pairs.drawdown_new;pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    x=float(pairs.cagr_delta.median());y=float(pairs.cost2_delta.median());z=float(pairs.drawdown_deterioration.median());write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_cagr_delta':x,'median_cost2_cagr_delta':y,'median_drawdown_deterioration':z,'prediction_supported':bool(x>=.02 and y>=.01 and z<=0)})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
