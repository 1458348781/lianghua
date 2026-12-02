"""Preregistered, fixed-formula factor census. Not a portfolio backtest."""
from __future__ import annotations
import argparse
import gc
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json, read_json, source_version, code_version
from research.p0_constants import DEFECTS

ROOT = Path('D:/BaiduNetdiskDownload/lianghua/1d_price')
OUT = Path('reports/iter-v2/factor-census')
FACTORS = ['ret_5','ret_10','ret_20','ret_60','ret_120','ret_250','ret_20_ex1',
 'std_20','std_60','atr20_pct','max_ret_20','skew_20','log_amount_20','amount_ratio',
 'amihud_20','amount_pct60','dist_high250','dist_low250','close_pos_20','ma_gap_20',
 'vol_ratio','rsrs_beta','rsrs_z','rsrs_right','overnight_mean_20','intraday_mean_20','overnight_share']
HOLDS = (2,5,10,20)
COST = .0036
SEED = 20261030


def freeze():
    if (OUT/'frozen.json').exists():
        raise FileExistsError('已有预注册；使用 prepare/evaluate/report 继续，不能覆盖预注册。')
    write_json(OUT/'frozen.json', {
      'timestamp':datetime.now(timezone.utc).isoformat(), 'signal_and_exit_range':['2016-01-01','2025-12-31'],
      'authorization':'用户明确允许23、24、25使用；这些年度不再是本轮未用验证集',
      'warmup':'2010-2015; no outcomes before 2016', 'factors':FACTORS,'count':27,
      'missing_requested_factors':'任务称30个，但公式逐项仅27个；不擅自新增',
      'formula_source':'workspace 提示词_因子普查.md; amihud=mean(abs(adjusted daily return)/amount,20); overnight_share=overnight_mean/(abs(overnight_mean)+abs(intraday_mean))',
      'feature_windows':'observed individual bars; full windows; rolling averages include T; std ddof=1; skew unbiased pandas rolling skew; amount rank average ties /60; no clipping, winsorizing or neutralization',
      'adjustment':'OHLC*adj_factor; daily/overnight returns vs previous observed adjusted close; ATR range / previous adjusted close; not raw pct_chg at ex-rights',
      'universe':'observed SH/SZ/BJ A stock code prefixes, no current membership; signal day volume/amount and OHLC positive; age >=250 market sessions from first observation; remove bottom20% current amount (cross-sectional q20)',
      'groups':'ascending Q1..Q5; stable symbol order breaks quintile allocation ties, average ties for Spearman; no direction inversion',
      'labels':'entry=T+1 open, exit=T+1+h close; all endpoints <=2025-12-31; h=2/5 diagnostic,10/20 primary; no same-day exits',
      'missing_outcomes':'rank without future availability filter; group forward return available-case mean; missing counts and coverage exported. NOT executable fills or strategy profit.',
      'benchmark':'all observed signal-day tradable A stocks, before age/liquidity exclusions; matching available-case adjusted open-to-close forward gross return; eligible-universe benchmark also reported',
      'annualization':'arithmetic mean forward return*252/(h+1); overlapping labels are not independent portfolios or realized annual CAGR',
      'turnover':'h+1 staggered phases, target equalweights vs same-group weights h+1 signal dates earlier drifted to current signal close; half L1 per leg including initial allocation; annual mean*252/(h+1); LS turnover=sum Q5 and Q1 legs; long turnover=Q5; no actual suspension/limit execution simulation',
      'cost':'requested net=GROSS annual spread - annual one-way-equivalent turnover*.0036; no double debit of fee-inclusive labels; full roundtrip cost no-retention sensitivity also reported; exact per-label fees separate',
      'random':'10 seeded permutations per factor/day, same eligible finite-factor universe and outcomes, preserve date dependence; max across factors per repeat reported',
      'top5':'pooled h10/h20 fixed Q5-Q1 net spread rank, best row per distinct factor; decomposition diagnostic only',
      'rsrs_timing':'n18,m1100,thresholds+.7/-.7; T close signal->T+1 open execution; no sell on same market day as buy; full cost commission .0003 each side,tax .001 sell,slippage .001 each side; no optimization',
      'decision':'report maximum OBSERVED fixed-list net spread, not theoretical alpha bound; long-only decision uses net Q5 excess over gross all-A benchmark; no claim that adding fundamental data is futile',
      'defects':DEFECTS, 'other_defects':'historical delisted universe incomplete; first observation proxies listing; unavailable endpoints can bias available-case estimates; no index present in sampled daily file; proxy timing if full local load has none',
      'seed':SEED,'code_version':code_version()})


def rsrs(low, high, n=18, m=250):
    x,y=pd.Series(low,dtype=float),pd.Series(high,dtype=float)
    vx=x.rolling(n).var();vy=y.rolling(n).var();cov=x.rolling(n).cov(y)
    beta=cov/vx.where(vx>0)
    r2=(cov*cov/(vx*vy)).clip(0,1)
    z=(beta-beta.rolling(m).mean())/beta.rolling(m).std()
    return beta,z,z*beta*r2,r2


def features(g):
    af=g.adj_factor.to_numpy(float)
    c=pd.Series(g.close.to_numpy(float)*af);o=pd.Series(g.open.to_numpy(float)*af)
    hi=pd.Series(g.high.to_numpy(float)*af);lo=pd.Series(g.low.to_numpy(float)*af)
    amount=pd.Series(g.amount.to_numpy(float));vol=pd.Series(g.vol.to_numpy(float))
    ret=c/c.shift()-1
    f={f'ret_{w}':c/c.shift(w)-1 for w in (5,10,20,60,120,250)}
    f['ret_20_ex1']=c.shift(1)/c.shift(20)-1
    f.update(std_20=ret.rolling(20).std(),std_60=ret.rolling(60).std(),
        atr20_pct=((hi-lo)/c.shift()).rolling(20).mean(),max_ret_20=ret.rolling(20).max(),skew_20=ret.rolling(20).skew(),
        log_amount_20=np.log(amount.rolling(20).mean().where(lambda x:x>0)),
        amount_ratio=amount/amount.rolling(20).mean(),amihud_20=(ret.abs()/amount.where(amount>0)).rolling(20).mean(),
        amount_pct60=amount.rolling(60).rank(pct=True),dist_high250=c/c.rolling(250).max()-1,
        dist_low250=c/c.rolling(250).min()-1,close_pos_20=(c-lo.rolling(20).min())/(hi.rolling(20).max()-lo.rolling(20).min()),
        ma_gap_20=c/c.rolling(20).mean()-1,vol_ratio=vol/vol.rolling(20).mean())
    b,z,r,_=rsrs(lo,hi)
    night=(o/c.shift()-1).rolling(20).mean();intra=(c/o-1).rolling(20).mean()
    f.update(rsrs_beta=b,rsrs_z=z,rsrs_right=r,overnight_mean_20=night,intraday_mean_20=intra,
             overnight_share=night/(night.abs()+intra.abs()).where(lambda x:x!=0))
    return f


def allowed(code):
    s=code.str.split('.').str[0]
    return ((code.str.endswith('.SH') & s.str.startswith(('600','601','603','605','688','689')))
      |(code.str.endswith('.SZ') & s.str.startswith(('000','001','002','003','300','301','302')))
      |(code.str.endswith('.BJ') & s.str.startswith(('4','8','92'))))


def validated_adjustment(g):
    """Repair only exact fallback-one factors contradicted by pre_close.

    Uses contemporaneously known previous raw close and today's reference
    pre_close. Never uses future factor values or forward returns.
    """
    raw=g.adj_factor.to_numpy(float);result=raw.copy()
    close=g.close.to_numpy(float);pre=g.pre_close.to_numpy(float)
    fixed=np.zeros(len(g),bool)
    for i in range(1,len(g)):
        if raw[i]==1. and result[i-1]>1. and close[i-1]>0 and pre[i]>0:
            # A genuine reset-to-one action would require this reference
            # price; two-tick tolerance concerns price precision, not alpha.
            supported=np.isclose(pre[i],close[i-1]*result[i-1],rtol=1e-4,atol=.01)
            if not supported:
                result[i]=result[i-1]*close[i-1]/pre[i];fixed[i]=True
    return result,fixed


def prepare():
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    frames=[];paths=[];calendar=[];index_frames=[]
    cols=['code','open','high','low','close','pre_close','vol','amount','adj_factor']
    for day in pd.bdate_range('2010-01-01','2025-12-31'):
        path=ROOT/(day.strftime('%Y%m%d')+'.parquet')
        if not path.exists():continue
        f=pd.read_parquet(path,columns=cols)
        f['di']=len(calendar)
        ix=f[f.code.eq('000300.SH')]
        if len(ix):index_frames.append(ix)
        f=f.loc[allowed(f.code)].copy()
        for col in cols[1:]:f[col]=f[col].astype('float64')
        frames.append(f);paths.append(path);calendar.append(day.strftime('%Y-%m-%d'))
        if len(paths)%500==0:print('source files',len(paths),flush=True)
    frame=pd.concat(frames,ignore_index=True);del frames;gc.collect()
    symbols=sorted(frame.code.unique());symbolmap={s:i for i,s in enumerate(symbols)}
    frame.code=frame.code.astype('category');frame=frame.sort_values(['code','di']).reset_index(drop=True)
    if frame.duplicated(['code','di']).any():raise ValueError('Duplicate daily key')
    dates=np.array(calendar);start=int(np.searchsorted(dates,'2016-01-01'));D=len(dates);N=len(symbols)
    meta={'calendar':calendar,'symbols':symbols,'start':start,'shape':[D,N],'eval_shape':[D-start,N],
          'input_rows':len(frame),'files':[str(p) for p in paths],'data_version':source_version(paths),
          'adjustment_policy':'causal-fallback-one-v1; raw data version plus data_repair_preregistration.json', 'code_version':code_version()}
    write_json(OUT/'input_identity.json',meta)
    maps={}
    for col in ['open','close','high','low','amount','vol','age']:
        maps[col]=np.lib.format.open_memmap(cache/(col+'.npy'),mode='w+',dtype='float32',shape=(D,N));maps[col][:]=np.nan
    fm={}
    for name in FACTORS:
        fm[name]=np.lib.format.open_memmap(cache/(name+'.npy'),mode='w+',dtype='float32',shape=(D-start,N));fm[name][:]=np.nan
    repairs=[]
    for j,(symbol,g) in enumerate(frame.groupby('code',observed=True,sort=True)):
        g=g.copy()
        col=symbolmap[str(symbol)];di=g.di.to_numpy(int);af,fixed=validated_adjustment(g)
        for i in np.flatnonzero(fixed):
            repairs.append({'symbol':str(symbol),'date':calendar[di[i]],'raw_factor':float(g.adj_factor.iloc[i]),
                'validated_factor':float(af[i]),'previous_raw_close':float(g.close.iloc[i-1]),'pre_close':float(g.pre_close.iloc[i])})
        g['adj_factor']=af
        for key in ('open','close','high','low'):maps[key][di,col]=g[key].to_numpy(float)*af
        for key in ('amount','vol'):maps[key][di,col]=g[key].to_numpy(float)
        maps['age'][di,col]=di-di[0]
        fs=features(g);dev=di>=start
        for name,s in fs.items():
            values=np.asarray(s,dtype='float32');values[~np.isfinite(values)]=np.nan
            fm[name][di[dev]-start,col]=values[dev]
        if (j+1)%750==0:print('factor symbols',j+1,flush=True)
    for v in list(maps.values())+list(fm.values()):v.flush()
    pd.DataFrame(repairs).to_csv(OUT/'adjustment_repairs.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'adjustment_repair_summary.json',{'repaired_rows':len(repairs),
      'by_year':pd.Series([r['date'][:4] for r in repairs],dtype='str').value_counts().sort_index().to_dict(),
      'rule':'exact raw adj_factor=1 contradicts previous effective factor and contemporaneous pre_close; causal reference-price chaining only; no future or return threshold',
      'source_files_modified':False})
    del fm,frame;gc.collect()
    if index_frames:
        pd.concat(index_frames).to_parquet(cache/'csi300.parquet',index=False)
    write_json(OUT/'prepared.json',{'complete':True,'shape':[D,N],'factor_count':len(FACTORS),'index_found':bool(index_frames)})
    print('PREPARED',D,N,flush=True)


def correlation_ranks(x,y):
    if len(x)<3:return np.nan
    x=rankdata(x);y=rankdata(y);x-=x.mean();y-=y.mean()
    denom=np.sqrt(x@x*(y@y))
    return float(x@y/denom) if denom>0 else np.nan


def groups_for(x, mask, random_rng=None):
    ids=np.flatnonzero(mask&np.isfinite(x));groups=np.zeros(len(x),dtype=np.int8)
    if len(ids)<5:return groups
    values=x[ids] if random_rng is None else random_rng.permutation(x[ids])
    order=np.argsort(values,kind='stable')
    groups[ids[order]]=np.minimum(np.arange(len(ids))*5//len(ids)+1,5)
    return groups


def turnover(old_groups,new_groups,old_growth,group):
    a=old_groups==group;b=new_groups==group
    if not b.any():return np.nan
    new=b.astype(float)/b.sum()
    if not a.any():return 1.
    growth=np.where(np.isfinite(old_growth)&(old_growth>0),old_growth,1.)
    old=a.astype(float)*growth;old/=old.sum()
    return float(np.abs(new-old).sum()/2)


def cache_data():
    meta=read_json(OUT/'input_identity.json');m={}
    for key in ['open','close','high','low','amount','vol','age']:
        m[key]=np.load(OUT/'cache'/(key+'.npy'),mmap_mode='r')
    return meta,m


def labels(meta,m,h):
    start=meta['start'];D,N=meta['shape'];count=D-start-h-1
    op=m['open'][start+1:start+1+count];cl=m['close'][start+1+h:start+1+h+count]
    valid=(op>0)&(cl>0)&(m['vol'][start+1:start+1+count]>0)&(m['vol'][start+1+h:start+1+h+count]>0)
    result=np.full((D-start,N),np.nan,dtype='float32')
    np.divide(cl,op,out=result[:count],where=valid);result[:count]-=1
    result[:count][~valid]=np.nan
    return result


def annual_stats(daily,h):
    p=h+1;scale=252/p;rows=[]
    for year in ['ALL','2016-2022','2023-2025']+list(range(2016,2026)):
        if year=='ALL':a=daily
        elif isinstance(year,str):
            lo,hi=map(int,year.split('-'));a=daily[daily.year.between(lo,hi)]
        else:a=daily[daily.year==year]
        a=a[a.ic.notna()]
        if a.empty:continue
        ic=a.ic
        long=float((a.q5-a.benchmark).mean()*scale);ls=float((a.q5-a.q1).mean()*scale)
        t5=float(a.turnover5.mean()*scale);t1=float(a.turnover1.mean()*scale)
        ic_sd=ic.std(ddof=1)
        rows.append({'year':year,'days':len(a),'ic':ic.mean(),'icir':ic.mean()/ic_sd if ic_sd>0 else np.nan,'ic_positive':(ic>0).mean(),
          'long_excess':long,'long_short':ls,'turnover_long':t5,'turnover_short':t1,'annual_turnover':t5+t1,
          'net_long_short':ls-COST*(t5+t1),'net_long_excess':long-COST*t5,
          'full_roundtrip_net_long_short':ls-2*COST*scale,'full_roundtrip_net_long_excess':long-COST*scale,
          'eligible_long_excess':float((a.q5-a.eligible_benchmark).mean()*scale)-COST*t5,
          'q5_gross_annual':float(a.q5.mean()*scale),'benchmark_gross_annual':float(a.benchmark.mean()*scale),
          'q1_gross_annual':float(a.q1.mean()*scale),'q5_label_coverage':a.coverage5.mean(),'q1_label_coverage':a.coverage1.mean(),
          'q5_exact_fee_net_mean':float(((1+a.q5)*(1-.001)*(1-.0003-.001)/((1+.001)*(1+.0003))-1).mean())})
    return rows


def evaluate_one(x,eligible,tradable,rets,m,meta,random_repeat=None):
    D,N=x.shape;start=meta['start'];g=np.zeros((D,N),dtype=np.int8)
    rng=np.random.default_rng(SEED+random_repeat) if random_repeat is not None else None
    for t in range(D):g[t]=groups_for(x[t],eligible[t],rng)
    reports=[];dailies=[]
    for h,ret in rets.items():
        p=h+1;L=D-h-1;gg=g[:L];rr=ret[:L];finite=np.isfinite(rr)
        def rowmean(mask):
            valid=mask&finite;count=valid.sum(axis=1)
            return np.divide(np.where(valid,rr,0).sum(axis=1,dtype='float64'),count,out=np.full(L,np.nan),where=count>0)
        dates=meta['calendar'][start:start+L]
        info={'date':dates,'year':[int(d[:4]) for d in dates],'h':h,
              'benchmark':rowmean(tradable[:L]),'eligible_benchmark':rowmean(eligible[:L]),
              'n':((gg>0)&finite).sum(axis=1),'universe_n':(gg>0).sum(axis=1)}
        for k in range(1,6):info[f'q{k}']=rowmean(gg==k)
        if rng is None:
            ics=[]
            for t in range(L):
                ok=(gg[t]>0)&finite[t]
                ics.append(correlation_ranks(x[t,ok],rr[t,ok]))
            info['ic']=ics
        else:info['ic']=np.zeros(L)
        growth=m['close'][start+p:start+L]/m['open'][start+1:start+L-p+1]
        growth=np.where(np.isfinite(growth)&(growth>0),growth,1.)
        for k in (1,5):
            membership=gg==k;counts=membership.sum(axis=1)
            info[f'coverage{k}']=np.divide((membership&finite).sum(axis=1),counts,out=np.full(L,np.nan),where=counts>0)
            new=membership[p:].astype('float64');new/=np.maximum(new.sum(axis=1,keepdims=True),1)
            old=membership[:-p]*growth;old=old.astype('float64');old/=np.maximum(old.sum(axis=1,keepdims=True),1e-30)
            values=np.ones(L);values[p:]=np.abs(new-old).sum(axis=1)/2
            values[counts==0]=np.nan
            info[f'turnover{k}']=values
            del new,old
        daily=pd.DataFrame(info);reports.extend([{'h':h,**r} for r in annual_stats(daily,h)]);dailies.append(daily)
    return reports,pd.concat(dailies,ignore_index=True),g


def evaluate(random_only=False):
    meta,m=cache_data();start=meta['start'];D,N=meta['eval_shape']
    tradable=(m['vol'][start:]>0)&(m['amount'][start:]>0)&(m['open'][start:]>0)&(m['close'][start:]>0)
    eligible=tradable&(m['age'][start:]>=250)
    for t in range(D):
        if tradable[t].any():eligible[t]&=m['amount'][start+t]>=np.quantile(m['amount'][start+t][tradable[t]],.2)
    evaluated_holds=(10,20) if random_only else HOLDS
    rets={h:labels(meta,m,h) for h in evaluated_holds}
    np.save(OUT/'cache'/'eligible.npy',eligible)
    np.save(OUT/'cache'/'tradable.npy',tradable)
    random_rows=[];allrows=[]
    daily_dir=OUT/'daily';daily_dir.mkdir(exist_ok=True)
    for i,name in enumerate(FACTORS):
        x=np.load(OUT/'cache'/(name+'.npy'),mmap_mode='r')
        if not random_only:
            tick=time.perf_counter();r,d,g=evaluate_one(x,eligible,tradable,rets,m,meta)
            allrows.extend([{'factor':name,**a} for a in r]);d.to_parquet(daily_dir/(name+'.parquet'),index=False)
            np.save(OUT/'cache'/(name+'-groups.npy'),g)
            pd.DataFrame(allrows).to_csv(OUT/'all_metrics.csv',index=False,encoding='utf-8-sig')
            print('factor',i+1,name,round(time.perf_counter()-tick,2),'seconds',flush=True)
        if random_only:
            def control(repeat):
                r,_,_=evaluate_one(x,eligible,tradable,rets,m,meta,random_repeat=repeat+1000*i)
                return repeat,r
            with ThreadPoolExecutor(max_workers=2) as executor:
                controls=list(executor.map(control,range(10)))
            for repeat,r in controls:
                random_rows.extend([{'factor':name,'repeat':repeat,'seed':SEED+repeat+1000*i,**a,
                    'ic':np.nan,'icir':np.nan,'ic_positive':np.nan} for a in r if a['year']=='ALL'])
            pd.DataFrame(random_rows).to_csv(OUT/'random_bench.csv',index=False,encoding='utf-8-sig')
            print('random complete',name,flush=True)
    if not random_only:
        f=pd.DataFrame(allrows);main=f[(f.year=='ALL')&f.h.isin([10,20])].copy()
        annual=f[f.year.map(lambda x:isinstance(x,int))]
        positive=annual.assign(positive=annual.net_long_excess>0).groupby(['factor','h']).positive.sum()
        main['positive_years_net_long']=main.set_index(['factor','h']).index.map(positive)
        main.to_csv(OUT/'总表.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/('random_status.json' if random_only else 'evaluation_status.json'),{'complete':True,'factor_count':27,'random_factor_repeats':270 if random_only else 0,'holds':evaluated_holds})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare','evaluate','random'])
    args=parser.parse_args()
    if args.stage=='freeze':freeze()
    elif args.stage=='prepare':prepare()
    else:evaluate(random_only=args.stage=='random')


if __name__=='__main__':main()
