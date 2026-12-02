"""Specified R41/trial16 evaluation in 2026. No parameter search or 2026 fitting."""
from __future__ import annotations
import gc,hashlib,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from research.common import read_json,write_json,source_version,digest
from research.factor_census import ROOT,OUT as CENSUS,FACTORS,features,validated_adjustment,cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.long_horizon_research import OUT as ORIGINAL,configurations
from research.target_return_research import load_execution,simulate,stats
from research.stage20_validation import export
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/long-horizon-2026-trial16')
PARAMS=configurations()[16]


def source_paths():
    return [ROOT/(d.strftime('%Y%m%d')+'.parquet') for d in pd.bdate_range('2026-01-01','2026-11-02') if (ROOT/(d.strftime('%Y%m%d')+'.parquet')).exists()]


def freeze(paths):
    if (OUT/'frozen.json').exists():return
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'task':'user-requested first parameters in2026, not parameter optimization',
      'source_trial':'R41 trial16 / h20 matched control','parameters':PARAMS,'model_parameters':MODEL,'seed':20261030,
      'training':'original27,annualexpanding2016..2025,original20close crosssectionrank;matching finite20AND60labels from2016..2025ONLY;commonpurge61;no2026targetorfeatureintraining;single2026fit',
      'first_signal':'first2026open uses existing2025-12-31 forecast from original2025model;model2026 predictions start atfirst2026close, then execute nextopen',
      'prediction':'no sign or return guarantee;report specified parameters unchanged regardless outcome;do not retune on2026',
      'accounts':['fresh100k first2026day,rebalancephase0','original2018portfolio carried into2026 withoriginalcalendarphase andactualcash/positions'],
      'feature_warmup':'full original2010..2025 raw history plus2026toend;identical causal fallbackone validation and27formulas;do not truncate rollingcovariance history because RSRS normalization is numerically sensitive;exact2025-12-31 factor reproduction required',
      'new_symbols':'2026 firstobservations have<250localmarketdays and cannotenter originalage250universe;existingoriginalsymbolset retained, no future survivors filtering',
      'source_end':paths[-1].stem,'source_files':len(paths),'source_version_2026':source_version(paths),
      'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},
      'known_limit':'source2026 stale adj_factor/exright pre_close defect left visible;no unsupported dividend/split correction;returns are supplied-adjustment price-account estimates,not verified totalreturns',
      'report':'YTD/monthly/actualdrawdown/holdings/cost2/minfee5;no annualized projection;no claim clean OOS orconfirmed30/20','defects':DEFECTS})


def prepare_daily(paths):
    meta,m=cache_data();D,N=meta['shape'];calendar=meta['calendar'];lookup={s:i for i,s in enumerate(meta['symbols'])};cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    newdates=[pd.Timestamp(p.stem).strftime('%Y-%m-%d') for p in paths];all_dates=calendar+newdates;index={d:i for i,d in enumerate(all_dates)}
    # Full raw histories preserve the original rolling-covariance numerical path.
    first=np.zeros(N,int)
    for s in range(N):
        observed=np.flatnonzero(np.isfinite(m['age'][:,s]));first[s]=observed[0]
    cols=['code','open','high','low','close','pre_close','vol','amount','adj_factor'];frames=[]
    oldpaths=[ROOT/(d.replace('-','')+'.parquet') for d in calendar]
    for number,path in enumerate(oldpaths+paths):
        day=pd.Timestamp(path.stem).strftime('%Y-%m-%d');di=index[day];f=pd.read_parquet(path,columns=cols);f=f[f.code.isin(lookup)].copy();f['di']=di;frames.append(f)
        if (number+1)%600==0:print('2026warmup files',number+1,flush=True)
    frame=pd.concat(frames,ignore_index=True);del frames;gc.collect()
    if frame.duplicated(['code','di']).any():raise ValueError('duplicate daily keys')
    frame.code=frame.code.astype('category');frame=frame.sort_values(['code','di'])
    L=len(paths);maps={k:np.full((L,N),np.nan,dtype='float32') for k in ['open','close','raw_open','pre_close','amount','vol','age']}
    rawfeatures=np.full((L+1,N,len(FACTORS)),np.nan,dtype='float32');repairs=[];stale_factors=[]
    for number,(symbol,g) in enumerate(frame.groupby('code',sort=True,observed=True)):
        s=lookup[symbol];g=g.copy();reported=g.adj_factor.to_numpy(float).copy();af,fixed=validated_adjustment(g);g['adj_factor']=af;di=g.di.to_numpy(int);new=di>=D;indices=di[new]-D
        for key in ['open','close']:maps[key][indices,s]=g[key].to_numpy(float)[new]*af[new]
        for key,col in [('raw_open','open'),('pre_close','pre_close'),('amount','amount'),('vol','vol')]:maps[key][indices,s]=g[col].to_numpy(float)[new]
        maps['age'][indices,s]=di[new]-first[s]
        for k in np.flatnonzero(fixed&new):repairs.append({'symbol':symbol,'date':all_dates[di[k]],'effective_factor':af[k]})
        if new.any():stale_factors.append({'symbol':symbol,'new_rows':int(new.sum()),'reported_factor_changes':int(np.count_nonzero(np.diff(reported[new])))})
        fs=features(g);take=di>=D-1;dest=di[take]-(D-1)
        for j,name in enumerate(FACTORS):
            values=np.asarray(fs[name],dtype='float32');values[~np.isfinite(values)]=np.nan;rawfeatures[dest,s,j]=values[take]
        if (number+1)%750==0:print('2026feature stocks',number+1,flush=True)
    pd.DataFrame(repairs).to_csv(OUT/'new-fallback-factor-repairs.csv',index=False);pd.DataFrame(stale_factors).to_csv(OUT/'reported-factor-changes.csv',index=False)
    # Warm-up must reproduce known factors before any new-year prediction is used.
    comparisons=[]
    for j,name in enumerate(FACTORS):
        old=np.load(CENSUS/'cache'/(name+'.npy'),mmap_mode='r')[-1];new=rawfeatures[0,:,j];finite=np.isfinite(old)&np.isfinite(new)
        np.testing.assert_array_equal(np.isfinite(old),np.isfinite(new),err_msg=name)
        np.testing.assert_array_equal(new[finite],old[finite],err_msg=name)
        comparisons.append({'factor':name,'finite':int(finite.sum()),'max_abs_difference':float(np.max(np.abs(new[finite]-old[finite]))) if finite.any() else 0.})
    pd.DataFrame(comparisons).to_csv(OUT/'historical-feature-reproduction.csv',index=False)
    for key in maps:np.save(cache/(key+'.npy'),maps[key])
    for key in ['amount','vol']:
        value=np.vstack([m[key][-19:],maps[key]]).astype(float);avg=pd.DataFrame(value).rolling(20,min_periods=20).mean().to_numpy(dtype='float32')[19:];np.save(cache/('amount20.npy' if key=='amount' else 'volume20.npy'),avg)
    amount=np.load(cache/'amount20.npy');allowed=np.array([not s.startswith(('688','689')) and not s.endswith('.BJ') for s in meta['symbols']])
    universe=(maps['age']>=250)&(amount>=20e6)&(maps['raw_open']>=3)&(maps['raw_open']<=500)&(maps['vol']>0)&allowed[None,:]&np.isfinite(rawfeatures[1:,:,25])
    cube=np.full((L,N,len(FACTORS)),np.nan,dtype='float32')
    for t in range(L):
        for j in range(len(FACTORS)):
            ids=np.flatnonzero(universe[t]&np.isfinite(rawfeatures[t+1,:,j]))
            if len(ids):cube[t,ids,j]=(rankdata(rawfeatures[t+1,ids,j])-.5)/len(ids)
    valid=universe&np.isfinite(cube).all(axis=2);np.save(cache/'features.npy',cube);np.save(cache/'valid.npy',valid)
    write_json(OUT/'daily-ready.json',{'complete':True,'dates':newdates,'original_symbols':N,'new_days':L,'fallback_one_repairs':len(repairs),'source_version':source_version(paths),'feature_validation':'all27 last2025day values andfinitepatterns exactlymatch originalcache'})


def fit_predict():
    meta,m=cache_data();dates=np.array(meta['calendar'][meta['start']:]);boundary=len(dates);stop=purge_cutoff(boundary,60);cache=OUT/'cache'
    oldvalid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');future20=labels(meta,m,20);future60=labels(meta,m,60)
    target=np.full(oldvalid.shape,np.nan,dtype='float32');count=np.zeros(stop,int)
    for t in range(stop):
        ids=np.flatnonzero(oldvalid[t]&np.isfinite(future20[t])&np.isfinite(future60[t]));count[t]=len(ids)
        if len(ids):target[t,ids]=(rankdata(future20[t,ids])-.5)/len(ids)-.5
    mask=np.isfinite(target[:stop]);X=np.asarray(cube[:stop][mask]);y=target[:stop][mask];model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(count));joblib.dump(model,cache/'model-2026.joblib');del X,y;gc.collect()
    last=int(np.flatnonzero(count)[-1]);assert last+61<boundary
    write_json(OUT/'training.json',{'training_rows':int(mask.sum()),'training_dates':int(np.count_nonzero(count)),'last_signal':dates[last],'last_h20_exit':dates[last+21],'last_matching_h60_exit':dates[last+61],'first_2026':read_json(OUT/'daily-ready.json')['dates'][0],
      'new_year_targets_in_training':0,'hyperparameters':MODEL,'same_protocol_as_R41_h20':True})
    valid=np.load(cache/'valid.npy');newcube=np.load(cache/'features.npy',mmap_mode='r');ranks=np.full(valid.shape,32767,dtype='int16');orders=np.full((len(valid),60),-1,dtype='int16')
    for t in range(len(valid)):
        ids=np.flatnonzero(valid[t]);prediction=model.predict(newcube[t,ids]);seq=ids[np.argsort(-prediction,kind='stable')];ranks[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
    np.save(cache/'ranks-2026.npy',ranks);np.save(cache/'orders-2026.npy',orders);write_json(OUT/'model-ready.json',{'complete':True,'fit_years':1,'prediction_days':len(valid)})


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,np.full(len(a['open']),.95,dtype='float32'),False)


def main():
    begun=time.perf_counter();paths=source_paths()
    if not paths:raise FileNotFoundError('no local2026 daily data')
    freeze(paths)
    assert read_json(OUT/'frozen.json')['source_version_2026']==source_version(paths),'2026 source changed since registration; do not mix cached data'
    if not (OUT/'daily-ready.json').exists():prepare_daily(paths)
    if not (OUT/'model-ready.json').exists():fit_predict()
    ready=read_json(OUT/'daily-ready.json');meta,a=load_execution();oldD=len(a['open']);cache=OUT/'cache';meta={**meta,'calendar':meta['calendar']+ready['dates']};dates=np.array(meta['calendar'][meta['start']:]);lo=oldD
    for key in ['open','close','raw_open','pre_close','amount20','volume20']:a[key]=np.concatenate([a[key],np.load(cache/(key+'.npy'))])
    a['ranks']=np.concatenate([np.load(ORIGINAL/'h20/cache/prediction-ranks.npy'),np.load(cache/'ranks-2026.npy')]);a['prediction_orders']=np.concatenate([np.load(ORIGINAL/'h20/cache/orders.npy'),np.load(cache/'orders-2026.npy')]);a['risk_on']=np.ones(len(dates),bool)
    fresh,tr=export('fresh2026',PARAMS,execute,meta,a,lo,out=OUT)
    history_start=int(np.searchsorted(dates,'2018-01-01'));carry,ctr=export('carried2018',PARAMS,execute,meta,a,history_start,out=OUT)
    reference=np.load(ORIGINAL/'returns.npy',mmap_mode='r')[16];np.testing.assert_allclose(carry[0][:oldD-history_start],reference,rtol=0,atol=1e-12)
    summaries=[];monthly=[]
    for name,z,offset in [('fresh2026',fresh,0),('carried2018',carry,oldD-history_start)]:
        r=z[0][offset:];nav=z[1][offset:];opening=100000. if offset==0 else z[1][offset-1];s=stats(r)
        s={k:v for k,v in s.items() if k not in ['cagr','sharpe']}
        stress=execute(a,PARAMS,lo if name=='fresh2026' else history_start,mult=2.);minimum=execute(a,PARAMS,lo if name=='fresh2026' else history_start,minfee=5.)
        summaries.append({'account':name,'start':dates[lo],'end':dates[-1],'trading_days':len(r),'opening_equity':float(opening),'ending_equity':float(nav[-1]),**s,
          'cost2_ytd_return':float(np.prod(1+stress[0][offset:])-1),'minfee5_ytd_return':float(np.prod(1+minimum[0][offset:])-1),'complete_holdings_2026':int(z[9][offset:].sum()),'ending_positions':int((z[6]>=0).sum()),'mean_exposure':float(z[2][offset:].mean())})
        for month in sorted(set(d[:7] for d in dates[lo:])):
            mask=np.array([d.startswith(month) for d in dates[lo:]]);monthly.append({'account':name,'month':month,'return':float(np.prod(1+r[mask])-1),'closed_holdings':int(z[9][offset:][mask].sum())})
        held=np.flatnonzero(z[6]>=0);pd.DataFrame([{'symbol':meta['symbols'][int(z[6][j])],'adjusted_units':z[7][j],'adjusted_mark':z[8][j],'market_value':z[7][j]*z[8][j]} for j in held]).to_csv(OUT/(name+'-ending-holdings.csv'),index=False,encoding='utf-8-sig')
    sf=pd.DataFrame(summaries);mf=pd.DataFrame(monthly);sf.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig');mf.to_csv(OUT/'monthly.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'result.json',{'parameters':PARAMS,'accounts':summaries,'past2018_2025_returns_reproduced_exactly':True,'2026_used_for_parameter_selection':False,'no_annualization':True,
      '2026_source_adjustment_verified':False,'source_price_return_with_supplied_factors_only':True,'elapsed_seconds':time.perf_counter()-begun,'behavior_hashes':{'fresh':digest(np.round(fresh[5][:,:7],8).tolist()),'carry':digest(np.round(carry[5][:,:7],8).tolist())},
      'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'defects':DEFECTS})
    table=sf[['account','total_return','drawdown','opening_equity','ending_equity','complete_holdings_2026','ending_positions']].copy();table[['total_return','drawdown']]*=100
    report=f'''# 第一套参数：2026年指定检验

区间{dates[lo]}至{dates[-1]}，{len(dates)-lo}个本地交易日。10万元、最多10只、每20日调仓、保留缓冲4、95%目标、无ATR／账户保险、不补仓，原佣金／印花／滑点不变。年初按原年度规则训练一次；未使用2026标签、未改参数。

{table.to_markdown(index=False,floatfmt='.2f')}

收益和回撤列为百分数；fresh2026为2026年初10万元重启，carried2018为原2018账户的持仓、现金和调仓日连续延续。两种结果并列，不选更好的口径。原2018—2025逐日收益与旧回测完全一致。最后一日按持仓市值计价，不虚构清仓。月度与成交、持仓分别见monthly.csv及对应equity/trades/ending-holdings文件。

2026年初模型只用2025及以前已到期标签，维持共同61日隔离期；首日开盘沿用2025-12-31已知旧模型信号，2026新模型预测从首个2026收盘起供次日执行。training.json保存确切截止日。未把局部年收益外推年化。

**数据限制：这仍是源数据所给复权字段下的价差账户估计，不能当作已核准的总收益。** 2026-03-16之后adj_factor未可靠递推、pre_close取昨收，现金分红／除权修正可能缺失；没有凭猜测补公司行动。开盘竞价排队及容量也没有得到逐笔成交证明，分钟覆盖有断档。本次不宣称策略已确认有效。

{DEFECTS}
'''
    (OUT/'结论.md').write_text(report,encoding='utf-8');print(sf.to_string(index=False),flush=True)


if __name__=='__main__':main()
