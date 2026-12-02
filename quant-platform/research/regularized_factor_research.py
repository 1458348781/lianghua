"""R5: fixed daily cross-sectional ridge, annual purged refits, no ML grid."""
from __future__ import annotations
import sys
import argparse
import itertools
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json,read_json,digest
from research.factor_census import OUT as CENSUS,FACTORS,cache_data,labels
from research.target_return_research import OUT as R1,load_execution,simulate,stats
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/regularized-factor')
ALPHA=.1


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记，不覆盖')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R5','hypothesis':'equal-weight hand-picked factor pairs may miss stable multivariate relationships; shrunk linear ranks can combine correlated signals',
      'prediction':'training IC may improve, but nested historical returns may still fail20/16 after turnover and capacity; no hyperparameter rescue',
      'target_net_cagr':.2,'max_drawdown':.16,'data':['2016-01-01','2025-12-31'],'feature_count':27,'features':FACTORS,
      'feature_transform':'current-day eligible pool percentile ranks average ties minus.5 per feature; require all27 finite; no future availability filter at prediction',
      'model':'linear ridge fixedalpha.1, no intercept (daily centered ranks), daily equal-weight mean covariance and feature/label covariance; inverse(XTX+.1I)XTY; no alpha/window/feature subset tuning',
      'label':'rank of adjusted gross entryT+1open toexitT+21close, centered; daily all eligible finite features and labels in training only; no costs in label because fee fraction common crosssection',
      'training':'expanding2016..prior year, annual refit2018..2025; training signal t only if exit t+21 < first trading day prediction year; all features<=signal; need at least200 training dates',
      'evaluation':'2018-2025 for this trained model,2016-2017 train only; annual portfolio parameter selection2020..2025 uses2018..prior simulated predictions, not fullfuture fitted model; this excludes2018bear from training initial test neither skips it nor cherry-picks2020',
      'slots':[5,10,30],'period':[5,20],'market':[0,1],'cash':[100000,1000000],'vol_target':[0,.12],
      'new_configurations':48,'prior_configurations':2040,'cumulative_target_configurations':2088,
      'execution':'R4 cash95%max,wholelot buy,Tclose signal ->nextopen,oldhistorical volume capacity and unchanged fees;topup and trimming;buffer2fixed; no margin/no short;50%initial floor; no7%stop;prior-only trailing60basket volatility12% option',
      'validation':'netCAGR20 andDD16 required;cost2,minfee5,neighbors,trainingperiod selection,DSR/PBOoncommon2018-2025 with all prior configs;minute24sample and report uncertified auction liquidity;future not available',
      'hyperparam_selection':'only48portfolio configurations;fixedmodel prescription not manually refit for prettier results; every fit coefficient/effectiveDOF and purgecutoff logged',
      'sample_contamination':'prior allsample research informed model design; not pristine OOS despite purged annual refit; no clean confirmation claim',
      'selection_gate':'trainCAGR>0,DD<=16,worstyear>=-10,closed>=120,minannualclosed>=12; Sharpe then lowturnover thenid; no candidate=>cash',
      'stop':'48 full configs only; no additional regression variants after results','data_version':read_json(R1/'frozen.json')['data_version'],'defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R5 固定正则多因子模型

阶段目标保持扣费年化20%以上、最大回撤16%以内。上一轮快趋势集中度没有通过；本轮改变的是因子组合方法，而不是再扩动量阈值。

## 固定学习规则
27个既有因子转为当日横截面秩减0.5，用固定ridge强度0.1拟合未来20日相对收益秩，不调超参数、不筛特征。每个训练交易日等权，避免上市股票多的后期压倒前期。每年年初仅用此前已到期标签重训；signal日t必须满足退出日t+21在新年首个交易日之前，消除跨边界标签污染。所有27个系数、数据截止日和有效自由度逐年留档。
2016—2017是初始训练，2018—2025是历史逐年预测范围，包含2018熊市，不跳过坏年。这个评估区间与此前十年全期不同，报告不能直接混排为同区间最高。历史已经看过，仍不是清洁独立证据。

## 48个组合配置
5/10/30只×5/20日调仓×有无MA60市场过滤×10万/100万元×波动12%或不缩仓=48；排名保留缓冲固定2。其余沿用R4：95%最高股票权重、纯现金、100股整手、历史20日金额/股数0.5%参与率、原始佣金印花滑点、停牌/下跌拒卖、50%权益保护、补仓和减仓均收费。

## 检验
不能选全期最高直接称可用。2020—2025每年只用2018起之前的策略历史收益选择配置；年初从现金重启、相位重置，容量含义要披露。原训练门槛与16%风险预算不变，查成本翻倍、最低佣金、邻域、累计2088研究配置的多重检验，以及分钟价格和量能。模型训练后的同一年度不再改系数，不根据全年结果回填。
若48组仍未通过20/16，则完整报告失败，不追加新的模型/窗口。学到反向权重不等于事后翻方向，它只能由当时的训练标签确定。
''',encoding='utf-8')


def purge_cutoff(boundary,horizon=20):
    """Exclusive signal index cutoff: t+1+h strictly before boundary."""
    return max(0,int(boundary)-horizon-1)


def fit_covariances(xx,xy):
    xx=np.mean(xx,axis=0);xy=np.mean(xy,axis=0)
    beta=np.linalg.solve(xx+ALPHA*np.eye(len(xy)),xy)
    df=float(np.trace(np.linalg.solve(xx+ALPHA*np.eye(len(xy)),xx)))
    return beta,df


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;P=len(FACTORS);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    fs=[np.load(CENSUS/'cache'/(name+'.npy'),mmap_mode='r') for name in FACTORS]
    universe=np.load(R1/'cache/rank-00.npy',mmap_mode='r')<32767
    cube=np.lib.format.open_memmap(cache/'rank-features.npy',mode='w+',dtype='float32',shape=(D,N,P));cube[:]=np.nan
    valid=np.zeros((D,N),bool);label=labels(meta,m,20)
    xx=np.full((D,P,P),np.nan);xy=np.full((D,P),np.nan)
    for t in range(D):
        for j,x in enumerate(fs):
            ids=np.flatnonzero(universe[t]&np.isfinite(x[t]))
            if len(ids):cube[t,ids,j]=(rankdata(x[t,ids])-.5)/len(ids)
        valid[t]=universe[t]&np.isfinite(cube[t]).all(axis=1)
        ids=np.flatnonzero(valid[t]&np.isfinite(label[t]))
        if len(ids)>=30:
            X=np.asarray(cube[t,ids],dtype='float64');y=(rankdata(label[t,ids])-.5)/len(ids)-.5
            xx[t]=X.T@X/len(ids);xy[t]=X.T@y/len(ids)
        if (t+1)%500==0:print('R5 daily ranks',t+1,flush=True)
    cube.flush();np.save(cache/'valid.npy',valid);np.save(cache/'xx.npy',xx);np.save(cache/'xy.npy',xy)
    dates=np.array(meta['calendar'][meta['start']:]);orders=np.full((D,60),-1,dtype='int16')
    ranks=np.lib.format.open_memmap(cache/'prediction-ranks.npy',mode='w+',dtype='int16',shape=(D,N));ranks[:]=32767
    weights=np.full((3,D),.95,dtype='float32');fits=[];coefficients=[]
    history=np.full(m['close'].shape,np.nan,dtype='float32')
    np.divide(m['close'][1:],m['close'][:-1],out=history[1:],where=(m['close'][1:]>0)&(m['close'][:-1]>0));history[1:]-=1
    for year in range(2018,2026):
        boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary);ok=np.isfinite(xx[:stop]).all(axis=(1,2))&np.isfinite(xy[:stop]).all(axis=1)
        if ok.sum()<200:raise ValueError('insufficient past training dates')
        beta,df=fit_covariances(xx[:stop][ok],xy[:stop][ok])
        last=int(np.flatnonzero(ok)[-1]);fits.append({'year':year,'training_dates':int(ok.sum()),'last_training_signal':dates[last],
          'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary],'effective_df':df,'alpha':ALPHA})
        assert dates[last+21]<dates[boundary]
        for name,b in zip(FACTORS,beta):coefficients.append({'year':year,'factor':name,'coefficient':float(b)})
        for t in np.flatnonzero(np.char.startswith(dates,str(year))):
            ids=np.flatnonzero(valid[t]);pred=np.asarray(cube[t,ids],dtype='float64')@beta
            order=ids[np.argsort(-pred,kind='stable')];ranks[t,order]=np.arange(1,len(order)+1);orders[t,:min(60,len(order))]=order[:60]
            absolute=meta['start']+t
            for j,n in enumerate([5,10,30]):
                z=history[absolute-59:absolute+1,order[:n]];count=np.isfinite(z).sum(axis=1)
                basket=np.divide(np.nansum(z,axis=1),count,out=np.full(60,np.nan),where=count>0)
                sigma=np.nanstd(basket,ddof=1)*np.sqrt(252)
                weights[j,t]=min(.95,.12/sigma) if np.isfinite(sigma) and sigma>0 else 0.
        print('R5 annual fit',year,'df',round(df,2),flush=True)
    ranks.flush();np.save(cache/'orders.npy',orders);np.save(cache/'weights.npy',weights)
    pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');pd.DataFrame(coefficients).to_csv(OUT/'coefficients.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'first_prediction_year':2018,'years':8,'fixed_alpha':ALPHA,'max_effective_df':max(r['effective_df'] for r in fits)})


def configurations():
    return [{'trial_id':i,'model_name':'annual-purged-ridge27','slots':n,'period':h,'market':market,'cash':cash,'vol_target':v,'buffer':2}
        for i,(n,h,market,cash,v) in enumerate(itertools.product([5,10,30],[5,20],[0,1],[100000,1000000],[0.,.12]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.,cache_override=None):
    hi=len(a['open']) if hi is None else hi;cache=OUT/'cache' if cache_override is None else Path(cache_override)
    ranks=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')
    weights=np.load(cache/'weights.npy',mmap_mode='r')[[5,10,30].index(p['slots'])] if p['vol_target']>0 else np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,a['risk_on'],
      lo,hi,p['slots'],p['period'],p['market'],2,mult,float(p['cash']),record,False,minfee,weights,True)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(d[:4]) for d in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);ret,nav,ex,to,ms,_,_,_,_,closed=z;rr.append(ret);cc.append(closed);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),
          'capacity_events':int(ms[4]),'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(ex.mean()),
          'annual_turnover':float(to.mean()*252),'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R5','eval_start':'2018-01-01',
          'data_version':read_json(OUT/'frozen.json')['data_version'],'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'new_configs':48,'cumulative_target_configs':2088,'eval_start':'2018-01-01','initial_training_only':'2016-2017'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
