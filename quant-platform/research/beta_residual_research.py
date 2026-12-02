"""R40: matched annual models, changing only beta-adjustment of training labels."""
from __future__ import annotations
import argparse,gc,itertools,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from research.common import write_json
from research.factor_census import cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/beta-residual')
NAMES=['matched-raw-rank-control','historical-beta-residual-rank']


def trailing_beta(returns,market,window=120,min_periods=100,return_residual_vol=False):
    """At row T, use only pairwise-observed returns through T, with an intercept."""
    r=np.asarray(returns,dtype=float);b=np.asarray(market,dtype=float)[:,None]
    ok=np.isfinite(r)&np.isfinite(b)
    def rolling(x):
        cs=np.vstack([np.zeros((1,r.shape[1])),np.cumsum(x,axis=0)])
        ends=np.arange(1,len(r)+1);starts=np.maximum(0,ends-window)
        return cs[ends]-cs[starts]
    count=rolling(ok);x=np.where(ok,b,0.);y=np.where(ok,r,0.)
    sx=rolling(x);sy=rolling(y);sxx=rolling(x*x);sxy=rolling(x*y)
    covariance=sxy-sx*sy/np.maximum(count,1)
    variance=sxx-sx*sx/np.maximum(count,1)
    beta=np.divide(covariance,variance,out=np.full(r.shape,np.nan),where=(count>=min_periods)&(variance>1e-12)).astype('float32')
    if return_residual_vol:
        total=rolling(y*y)-sy*sy/np.maximum(count,1)
        explained=np.divide(covariance*covariance,variance,out=np.zeros(r.shape),where=variance>1e-12)
        residual=np.sqrt(np.maximum(0.,total-explained)/np.maximum(count,1));residual[~np.isfinite(beta)]=np.nan
        return beta,residual.astype('float32')
    return beta


def rank_target(future,beta,valid,residual):
    target=np.full(future.shape,np.nan,dtype='float32')
    # Market is all observed A shares with traded endpoints, not just selected stocks.
    count=np.isfinite(future).sum(axis=1)
    market=np.divide(np.nansum(future,axis=1),count,out=np.full(len(future),np.nan,dtype=future.dtype),where=count>0)
    for t in range(len(future)):
        ids=np.flatnonzero(valid[t]&np.isfinite(future[t])&np.isfinite(beta[t]))
        if len(ids):
            values=future[t,ids]-beta[t,ids]*market[t] if residual else future[t,ids]
            target[t,ids]=(rankdata(values)-.5)/len(ids)-.5
    return target


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记，不覆盖预测')
    now=datetime.now(timezone.utc).isoformat()
    prediction='相同股票池与执行参数配对：残差标签相对原始标签净CAGR改善中位数至少2个百分点、最大回撤改善中位数至少3个百分点、双倍成本CAGR改善中位数非负；任一不满足即不支持本次实现，不追加beta窗口或裁剪阈值。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R40','hypothesis':'raw-return rank targets may reward market exposure rather than persistent stock selection; remove historical stock beta times same-interval market return from training label only',
      'prediction':prediction,'beta':'120 trailing adjusted close returns through signal T, pairwise OLS intercept, minimum100 observations, no clipping; marketdaily equalweight positive-volume stocks; no future beta',
      'label':'20day openT+1 tocloseT+21 gross stockreturn minus beta_T times equalweight allA same endpoint gross return; crosssection centeredranks. Matched rawlabelcontrol retrained onidentical rows. Futuremarketreturn used ONLY traininglabel; all exits strictly before predictionyear.',
      'features':'same27 causal crosssection ranks, sameHGB hyperparameters, no new predictor, annual expanding2016..prior for2018..2025',
      'space':'2targets×N5/10/30×period5/20×cash100k/1m×ATRoff/3×existingCPPIoff/m8budget20=96;topupFalse,buffer4,cash95,originalcost/capacity/T+1/legacyopeningfills',
      'configs':96,'cost2_all_executions':96,'cumulative_conservative_scenarios':7236,'range':['2018-01-01','2025-12-31'],
      'stop':'no beta-window/minimum-observation/clip/model/threshold refinement after result; no removal of losing years; no target guarantee','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R40 · {now}\n假设：原标签奖励市场暴露，剔除历史beta可改善选股的持续性和回撤。\n预测（运行前）：{prediction}\n改动：只改训练标签；两组重训并匹配股票池，成本与执行规则不动。96基准+96双倍成本，结果待运行。历史已污染，达标也不能视为未来确认。\n')


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r')
    # Warm-up history is retained before 2016; volume is used only for observation eligibility.
    close=np.asarray(m['close']);ret=np.full(close.shape,np.nan,dtype='float32')
    np.divide(close[1:],close[:-1],out=ret[1:],where=(close[1:]>0)&(close[:-1]>0)&(m['vol'][1:]>0));ret[1:]-=1
    count=np.isfinite(ret).sum(axis=1)
    market=np.divide(np.nansum(ret,axis=1),count,out=np.full(len(ret),np.nan,dtype=ret.dtype),where=count>0)
    beta=trailing_beta(ret,market)[meta['start']:];future=labels(meta,m,20)
    prediction_valid=valid&np.isfinite(beta);np.save(cache/'valid.npy',prediction_valid);np.save(cache/'historical-beta.npy',beta)
    fits=[]
    for kind in [0,1]:
        target=rank_target(future,beta,prediction_valid,bool(kind));rank=np.lib.format.open_memmap(cache/f'ranks-{kind}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16')
        for year in range(2018,2026):
            begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,20);mask=np.isfinite(target[:stop]);count=mask.sum(axis=1)
            X=np.asarray(cube[:stop][mask]);y=target[:stop][mask];model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(count));joblib.dump(model,cache/f'model-{kind}-{year}.joblib')
            last=int(np.flatnonzero(count)[-1]);assert dates[last+21]<dates[boundary]
            fits.append({'model':kind,'year':year,'training_rows':len(y),'last_training_signal':dates[last],'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary]})
            del X,y;gc.collect()
            for t in np.flatnonzero(np.char.startswith(dates,str(year))):
                ids=np.flatnonzero(prediction_valid[t]);pred=model.predict(np.asarray(cube[t,ids]));seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
            pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R40fit',kind,year,round(time.perf_counter()-begun,1),flush=True)
        rank.flush();np.save(cache/f'orders-{kind}.npy',orders)
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'matched_training_pool':True,'future_market_only_training_label':True})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':NAMES[m],'slots':n,'period':p,'cash':c,'atr_on':at,'insurance':b,'buffer':4}
      for i,(m,n,p,c,at,b) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/f'cache/orders-{p["model"]}.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,bool(p['insurance']),risk_trim_retained=bool(p['insurance']))


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R40',7236);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'));stress=[]
    for p in configurations():stress.append({'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])})
    cost=pd.DataFrame(stress);cost.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig');f=pd.read_csv(OUT/'trials.csv');f['cost2_cagr']=cost.cagr.to_numpy();keys=['slots','period','cash','atr_on','insurance'];pairs=f[f.model==1].merge(f[f.model==0],on=keys,suffixes=('_new','_control'));pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    gain=float((pairs.cagr_new-pairs.cagr_control).median());dd=float((pairs.drawdown_new-pairs.drawdown_control).median());stressgain=float((pairs.cost2_cagr_new-pairs.cost2_cagr_control).median())
    write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_cagr_improvement':gain,'median_drawdown_improvement':dd,'median_cost2_cagr_improvement':stressgain,'prediction_supported':gain>=.02 and dd>=.03 and stressgain>=0})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
