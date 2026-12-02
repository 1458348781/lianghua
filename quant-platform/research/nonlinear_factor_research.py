"""R6 fixed shallow HGB control; no tree hyperparameter search."""
from __future__ import annotations
import argparse
import gc
import sys
import time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from research.common import read_json,write_json,digest
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff,configurations as linear_configs,execute as execute_cached
from research.factor_census import cache_data,labels,FACTORS
from research.target_return_research import load_execution,stats
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/nonlinear-factor')
MODEL={'max_iter':100,'max_leaf_nodes':7,'max_depth':3,'learning_rate':.05,'min_samples_leaf':200,
       'l2_regularization':1.,'max_bins':63,'early_stopping':False,'random_state':20261030}


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已注册，不覆盖')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R6','hypothesis':'nonlinear factor interactions may retain rank information lost by linear ridge; fixed shallow tree tests this single model-class change',
      'prediction':'training rank fit stronger, but cost/risk may still defeat20/16; do not retune tree after outcome',
      'model_class':'HistGradientBoostingRegressor','model_parameters':MODEL,'no_hyperparameter_search':True,'feature_count':27,'features':FACTORS,
      'training':'same as R5, annual expanding fits2018..2025 on2016..prior,exitT+21 strictly before prediction-yearfirstday; per-day equalweight normalized to mean sampleweight1; full training rows,no random trainvalidation split',
      'evaluation':['2018-01-01','2025-12-31'],'initial_train_only':'2016-2017','portfolio_space':'exact48 R5 portfolio configurations; only model class changes','new_configurations':48,
      'cumulative_target_configurations':2136,'same_cost_cash_Tplus1':True,'target_net_CAGR':.2,'max_DD':.16,
      'future_or_clean_holdout':False,'controls':'single2018 labelshuffle fit; daily target values shuffled within trainingdate,fixedseed; positiveIC required for informationdiagnostic, not success guarantee',
      'validation':'cost2,minfee5,annual reselecttrain2018..prior,PBOandDSRafterselection; allrounds remain logged; no later parameterrescue',
      'stop':'48 configs full-run; no neuralnet/deepermodel/furtherweight tuning if fail','defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R6 固定浅层非线性对照

保持R5全部27个横截面秩、年度训练边界、20日标签、48个仓位交易配置不变，只将线性ridge替换为预先固定的浅层HistGradientBoosting回归。100轮、最多7叶/深度3、学习率0.05、叶子至少200样本、L2=1、63个分箱；不随机切验证集、不早停调轮次、不调任何模型参数。
每个训练日总权重相同，股票数增加不使后期压倒前期。训练2016—2017后，从2018起逐年只用此前已到期标签拟合；跨入预测年的收益标签不准入训练。包含2018熊市。模型设计已受历史普查启发，不能称清洁样本外。
同一48配置全报，费用/16%回撤预算/资金/T+1和历史量能限制不变。单独对2018做一次训练日内标签打乱对照，仅核对模型是否有超越噪声的信息，不用控制模型挑交易参数。若不达20/16，不加深树、不调学习率，不删失败模型。
''',encoding='utf-8')


def configurations():
    return [{**p,'model_name':'annual-purged-shallowHGB27'} for p in linear_configs()]


def daily_sample_weights(counts):
    counts=np.asarray(counts,dtype=int)
    meancount=counts.sum()/max(1,np.count_nonzero(counts))
    return np.repeat(np.divide(meancount,counts,out=np.zeros(len(counts)),where=counts>0),counts)


def prepare(out=None,horizon=20,open_exit=False,negative_control=True,training_years=None,feature_cache=None,feature_count=None,label_mask=None,purge_horizon=None):
    """Optional matching mask affects training labels only; prediction uses causal valid."""
    out=OUT if out is None else Path(out)
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;cache=out/'cache';cache.mkdir(parents=True,exist_ok=True)
    feature_source=LINEAR/'cache' if feature_cache is None else Path(feature_cache)
    cube=np.load(feature_source/'rank-features.npy',mmap_mode='r');valid=np.load(feature_source/'valid.npy',mmap_mode='r')
    if feature_count is not None:cube=cube[:,:,:feature_count]
    if open_exit:
        from research.horizon_factor_research import open_to_open_labels
        label=open_to_open_labels(meta,m,horizon)
    else:label=labels(meta,m,horizon)
    target=np.full((D,N),np.nan,dtype='float32');counts=np.zeros(D,dtype=int)
    for t in range(D):
        eligible=valid[t]&np.isfinite(label[t])
        if label_mask is not None:eligible &= label_mask[t]
        ids=np.flatnonzero(eligible);counts[t]=len(ids)
        if len(ids):target[t,ids]=(rankdata(label[t,ids])-.5)/len(ids)-.5
    dates=np.array(meta['calendar'][meta['start']:]);orders=np.full((D,60),-1,dtype='int16');weights=np.full((3,D),.95,dtype='float32')
    ranks=np.lib.format.open_memmap(cache/'prediction-ranks.npy',mode='w+',dtype='int16',shape=(D,N));ranks[:]=32767
    history=np.full(m['close'].shape,np.nan,dtype='float32');np.divide(m['close'][1:],m['close'][:-1],out=history[1:],where=(m['close'][1:]>0)&(m['close'][:-1]>0));history[1:]-=1
    fits=[];diagnostic=[]
    for year in range(2018,2026):
        begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));stop=purge_cutoff(boundary,max(horizon,purge_horizon or horizon))
        begin=0 if training_years is None else int(np.searchsorted(dates,f'{year-training_years}-01-01'))
        mask=np.isfinite(target[begin:stop]);X=np.asarray(cube[begin:stop][mask]);y=target[begin:stop][mask]
        daycount=counts[begin:stop];sw=daily_sample_weights(daycount)
        model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=sw)
        joblib.dump(model,cache/f'model-{year}.joblib')
        last=begin+int(np.flatnonzero(daycount)[-1]);assert dates[last+1+horizon]<dates[boundary]
        fit={'year':year,'training_rows':len(y),'training_dates':int(np.count_nonzero(daycount)),'last_training_signal':dates[last],
             'last_training_exit':dates[last+1+horizon],'first_prediction_date':dates[boundary],'elapsed_seconds':time.perf_counter()-begun,
             'label_horizon':horizon,'label_exit':'open' if open_exit else 'close','first_training_signal':dates[begin],
             'training_years':training_years,'feature_count':cube.shape[2],'purge_horizon':max(horizon,purge_horizon or horizon)}
        # A single negative control, fixed at initial prediction year.
        control=None
        if year==2018 and negative_control:
            yy=y.copy();rng=np.random.default_rng(20261030);offset=0
            for n in daycount:
                yy[offset:offset+n]=rng.permutation(yy[offset:offset+n]);offset+=n
            control=HistGradientBoostingRegressor(**MODEL);control.fit(X,yy,sample_weight=sw)
        del X,y,sw;gc.collect()
        realic=[];noiseic=[]
        for t in np.flatnonzero(np.char.startswith(dates,str(year))):
            ids=np.flatnonzero(valid[t]);xx=np.asarray(cube[t,ids]);pred=model.predict(xx)
            order=ids[np.argsort(-pred,kind='stable')];ranks[t,order]=np.arange(1,len(order)+1);orders[t,:min(60,len(order))]=order[:60]
            if control is not None:
                ok=np.isfinite(label[t,ids]);real=pred[ok];truth=label[t,ids][ok];noise=control.predict(xx)[ok]
                if len(truth)>10:
                    realic.append(np.corrcoef(rankdata(real),rankdata(truth))[0,1]);noiseic.append(np.corrcoef(rankdata(noise),rankdata(truth))[0,1])
            absolute=meta['start']+t
            for j,n in enumerate([5,10,30]):
                z=history[absolute-59:absolute+1,order[:n]];count=np.isfinite(z).sum(axis=1)
                basket=np.divide(np.nansum(z,axis=1),count,out=np.full(60,np.nan),where=count>0);sigma=np.nanstd(basket,ddof=1)*np.sqrt(252)
                weights[j,t]=min(.95,.12/sigma) if np.isfinite(sigma) and sigma>0 else 0.
        if control is not None:diagnostic.append({'year':year,'real_mean_IC':float(np.nanmean(realic)),'shuffled_train_mean_IC':float(np.nanmean(noiseic)),
            'single_control_not_significance_proof':True,'seed':20261030})
        fits.append(fit);pd.DataFrame(fits).to_csv(out/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('HGBfit',horizon,'openexit',open_exit,year,'seconds',round(time.perf_counter()-begun,1),flush=True)
    ranks.flush();np.save(cache/'orders.npy',orders);np.save(cache/'weights.npy',weights);write_json(out/'label-shuffle-control.json',diagnostic)
    write_json(out/'prepared.json',{'complete':True,'models':8,'control_models':int(negative_control),'hyperparameters':MODEL,'horizon':horizon,'open_exit':open_exit,'training_years':training_years})


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    return execute_cached(a,p,lo,hi,mult,record,minfee,cache_override=OUT/'cache')


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(d[:4]) for d in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);ret,nav,ex,to,ms,_,_,_,_,closed=z;rr.append(ret);cc.append(closed);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),
          'capacity_events':int(ms[4]),'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(ex.mean()),
          'annual_turnover':float(to.mean()*252),'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R6','eval_start':'2018-01-01',
          'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'new_configs':48,'cumulative_target_configs':2136,'eval_start':'2018-01-01','fixed_hyperparameters':True})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
