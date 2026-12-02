"""R12: absolute net-return forecasting with/without causal market state."""
from __future__ import annotations
import argparse
import gc
import itertools
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from research.common import write_json,read_json,digest
from research.factor_census import cache_data
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.horizon_factor_research import open_to_open_labels
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/absolute-regime')
MACROS=['market_ret5','market_ret20','market_ret60','market_vol20','breadth20','dispersion20','market_amount_ratio20']
FEE_FACTOR=.999*.9987/(1.001*1.0003)


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R12','goal':{'netCAGR':.30,'maxDD':.20},
      'hypothesis':'relative rank forecasts cannot express all stocks have bad absolute expected return;absolute net forecast plus market regime may improve cash gating',
      'prediction':'macro variant may avoid some bad regimes;small effective market-date sample and label noise may still cause failure;no result guarantee',
      'model':MODEL,'feature_variants':['27 ranks only','same27 ranks +7 raw causal macro states'],'macros':MACROS,
      'label':'T+1 adjustedopen -> T+11 adjustedopen net return exactoriginalfees;training-onlyclip[-.2,.2]forrobustsquaredloss;backtestreturns/equityneverclipped',
      'training':'sameannualexpanding2016..prior,purgeh10labeldates,2016-17initialtrain,2018-25eval;meanpertrainingday equalweight;no randomholdout or tuningtree',
      'gate':'off/allfinite predictions vs on/predicted net>0;zero is economic breakeven,no threshold search;gateoff can buy even negative predictions,gateon onlypositive stocks;zero positive candidates=>dailyexit,otherwise rankscreen on scheduledrebalance',
      'space':'2featurevariants×N5/10/30×cash100k/1m×ATRoff/on3×gateoff/on=48;period10,buffer4fixed;95%maxcashonly,no CPPI',
      'new_configs':48,'prior_conservative_scenarios':3132,'cumulative_conservative_scenarios':3180,
      'execution':'samelegacyconservative4.8%sellblock,historycapacity*.005,wholelots,Tplus1,alltopups/trimfees;no favorableR10fills;equity50%floor',
      'macro_asof':'equalweight adjustedobservedA returns/index,rolling5/20/60;vol20 std;individualMA20 breadth;crossreturnstd mean20;aggregateamount/currentrolling20mean;allcomputedupthroughT,no fullsample quantiles',
      'validation':'A/Bfeatureeffect,forecastcalibration,cost2,minfee5,annualtrainpositive/DD20/120closed/12eachyearwithoutoldextraannual10restriction;conditionalPBO/DSR3180/10000,minuteaudit;allhistorycontaminated',
      'round_budget':'48only;keepfailedvariants,continuewithnewhypothesisonlyifneeded;noafterresultsignthreshold/clip/modeldepthtuning','defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R12 绝对净收益与市场环境

新目标净年化30%以上、最大回撤20%以内保持。此前模型预测相对排名，不能表达“所有股票预期收益都为负”。本轮改预测固定10日开盘到开盘的费用后收益，并做严格A/B：仅27个原横截面秩，对比加入7个当时可知的市场价量状态。树结构、学习率、轮数和年度训练隔离不变。
训练目标仅为稳健拟合夹到[-20%,20%]，不删样本、不裁剪账户或真实收益。每天训练总权重相同，市场样本的有效信息单位是日期，不把数百万股票当独立市场状态。2016—2017训练、2018—2025评估，所有训练退出早于预测年度首日。
7市场状态：全市场等权指数5/20/60日收益、20日波动、个股收盘高于MA20比例、横截面收益离散度20日均值、总成交额相对20日均值。均只用信号日收盘及以前，不用全样本分位。
净预测>0才买的规则与不设门槛A/B比较，0是盈亏平衡，不搜阈值。只要还有正预测个股，按原周期选股；全负时次日尝试退出。排名只在当时可知的完整因子股票中产生，不看未来标签有无。
2模型×3持仓数×2资金×2ATR×2门控=48。调仓10日、缓冲4固定，95%股票权重、不借款、不做空，保留历史量能0.5%参与率和原成本、整手、T+1及保守卖出。所有补仓和减仓付费。
按用户当前总回撤20%做训练验收，不再多加年度亏损10%的旧限制；120次/逐年12次样本量不变。全部模型与失败项保留，做预测校准、费用/最低佣金、年度前推与条件多重检验。本轮不改模型参数或事后微调0门槛，失败再登记新假设，绝不把历史拟合当已确认的未来收益。
''',encoding='utf-8')


def market_states(m,start):
    close=np.asarray(m['close']);D,N=close.shape
    prev=np.vstack([np.full((1,N),np.nan),close[:-1]])
    valid=(close>0)&(prev>0)&(m['vol']>0)
    ret=np.full(close.shape,np.nan,dtype='float32');np.divide(close,prev,out=ret,where=valid);ret-=1
    count=valid.sum(axis=1)
    mean=np.divide(np.nansum(ret,axis=1),count,out=np.zeros(D),where=count>0)
    index=pd.Series(np.cumprod(1+mean));s=pd.Series(mean)
    ma=pd.DataFrame(close).rolling(20,min_periods=20).mean().to_numpy()
    bv=np.isfinite(ma)&(close>0)&(m['vol']>0);den=bv.sum(axis=1)
    breadth=np.divide((bv&(close>=ma)).sum(axis=1),den,out=np.full(D,np.nan),where=den>0)
    variance=np.divide(np.nansum((ret-mean[:,None])**2,axis=1),np.maximum(count-1,1))
    amount=pd.Series(np.nansum(np.asarray(m['amount']),axis=1))
    f=pd.DataFrame({'market_ret5':index/index.shift(5)-1,'market_ret20':index/index.shift(20)-1,'market_ret60':index/index.shift(60)-1,
       'market_vol20':s.rolling(20).std(),'breadth20':breadth,'dispersion20':pd.Series(np.sqrt(variance)).rolling(20).mean(),
       'market_amount_ratio20':amount/amount.rolling(20).mean()})
    return f.iloc[start:].reset_index(drop=True)


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r')
    macro=market_states(m,meta['start']);macro.insert(0,'date',meta['calendar'][meta['start']:]);macro.to_csv(OUT/'market-states.csv',index=False,encoding='utf-8-sig')
    macroarray=macro[MACROS].to_numpy(dtype='float32');label=(1+open_to_open_labels(meta,m,10))*FEE_FACTOR-1
    target=np.clip(label,-.2,.2);counts=np.isfinite(target)&valid&np.isfinite(macroarray).all(axis=1)[:,None]
    dates=np.array(meta['calendar'][meta['start']:]);fits=[];calibration=[]
    for variant in [0,1]:
        folder=cache/f'm{variant}';folder.mkdir(exist_ok=True)
        predmap=np.lib.format.open_memmap(folder/'predicted-net.npy',mode='w+',dtype='float32',shape=(D,N));predmap[:]=np.nan
        ranks=[np.lib.format.open_memmap(folder/f'ranks-g{gate}.npy',mode='w+',dtype='int16',shape=(D,N)) for gate in [0,1]]
        orders=np.full((2,D,60),-1,dtype='int16');on=np.zeros((2,D),bool)
        for z in ranks:z[:]=32767
        for year in range(2018,2026):
            begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,10);mask=counts[:stop]
            X=np.asarray(cube[:stop][mask]);y=target[:stop][mask];daycount=mask.sum(axis=1)
            if variant:
                rows=np.repeat(np.arange(stop),daycount);X=np.column_stack([X,macroarray[rows]])
            sw=daily_sample_weights(daycount);model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=sw)
            joblib.dump(model,folder/f'model-{year}.joblib');last=int(np.flatnonzero(daycount)[-1]);assert dates[last+11]<dates[boundary]
            fits.append({'variant':variant,'year':year,'training_rows':len(y),'training_dates':int(np.count_nonzero(daycount)),
              'last_training_signal':dates[last],'last_training_exit':dates[last+11],'first_prediction_date':dates[boundary],'feature_count':X.shape[1]})
            del X,y,sw;gc.collect()
            for t in np.flatnonzero(np.char.startswith(dates,str(year))):
                ids=np.flatnonzero(valid[t]&np.isfinite(macroarray[t]).all());x=np.asarray(cube[t,ids])
                if variant:x=np.column_stack([x,np.repeat(macroarray[t][None,:],len(ids),axis=0)])
                pred=model.predict(x);predmap[t,ids]=pred
                sortedids=np.argsort(-pred,kind='stable')
                for gate in [0,1]:
                    eligible=sortedids if gate==0 else sortedids[pred[sortedids]>0]
                    order=ids[eligible];ranks[gate][t,order]=np.arange(1,len(order)+1);orders[gate,t,:min(60,len(order))]=order[:60];on[gate,t]=len(order)>0
                # Fixed calibration bins, not used to select thresholds.
                for low,high in [(-np.inf,0.),(0.,.005),(.005,.01),(.01,.02),(.02,np.inf)]:
                    take=(pred>low)&(pred<=high)&np.isfinite(label[t,ids])
                    if take.any():calibration.append({'variant':variant,'date':dates[t],'low':low,'high':high,'n':int(take.sum()),
                        'forecast_mean':float(pred[take].mean()),'realized_net_mean':float(label[t,ids[take]].mean())})
            pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R12fit',variant,year,'sec',round(time.perf_counter()-begun,1),flush=True)
        predmap.flush()
        for z in ranks:z.flush()
        np.save(folder/'orders.npy',orders);np.save(folder/'riskon.npy',on)
    pd.DataFrame(calibration).to_parquet(OUT/'forecast-calibration-daily.parquet',index=False)
    write_json(OUT/'prepared.json',{'complete':True,'models':16,'feature_variants':2,'labels_purged':True})


def configurations():
    return [{'trial_id':i,'model_name':'absolute-net-with-regime' if variant else 'absolute-net-no-regime','variant':variant,'slots':n,'cash':c,'atr_on':atr,'gate':gate,'period':10,'buffer':4}
       for i,(variant,n,c,atr,gate) in enumerate(itertools.product([0,1],[5,10,30],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;folder=OUT/'cache'/f'm{p["variant"]}';gate=p['gate']
    rank=np.load(folder/f'ranks-g{gate}.npy',mmap_mode='r');orders=np.load(folder/'orders.npy',mmap_mode='r')[gate];risk=np.load(folder/'riskon.npy',mmap_mode='r')[gate]
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,risk,
       lo,hi,p['slots'],10,int(gate),4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(r[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),
          'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R12','params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'configs':48,'cumulative_conservative_scenarios':3180})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
