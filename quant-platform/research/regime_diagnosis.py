"""Frozen, event-level regime diagnosis. Never reads event/daily data after 2022."""
from __future__ import annotations
import sys
import json
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from research.common import write_json,read_json,digest,source_version,code_version
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/regime-diagnosis')
ROOT=Path('D:/BaiduNetdiskDownload/lianghua')
EVENTS=Path('reports/exploration-20261029/events')
REGIMES=['weak','neutral','strong']
COST={'commission_rate':.0003,'stamp_tax_rate':.001,'slippage_rate':.001}
VARIANTS=[('main',5,False,False,False),('hold1',1,False,False,False),
          ('hold10',10,False,False,False),('breakout',5,True,False,False),
          ('gap',5,False,True,False),('gap_breakout',5,True,True,False),
          ('legacy_breakout_hold1',1,True,True,True)]


def trailing_regime(values,window=252):
    low=values.rolling(window,min_periods=window).quantile(.33).shift(1)
    high=values.rolling(window,min_periods=window).quantile(.67).shift(1)
    labels=pd.Series(np.select([values<=low,values>high],['weak','strong'],default='neutral'),index=values.index)
    labels[low.isna()|high.isna()|values.isna()]=None
    return labels,low,high


def statistics(frame,column,calendar):
    f=frame[['t2_date',column]].dropna();r=f[column].to_numpy(float);n=len(r)
    g=f.groupby('t2_date')[column].agg(['sum','count','mean'])
    days=len(g)
    if not n:return {'n':0,'days':0,'mean':None,'t_cluster':None}
    mean=float(r.mean());sd=r.std(ddof=1) if n>1 else 0
    scores=g['sum']-g['count']*mean
    se=np.sqrt(days/(days-1)*np.dot(scores,scores))/n if days>1 else np.nan
    t_cluster=mean/se if se>0 else None
    # HAC preserves the event-weighted mean; date scores also account for overlapping holdings.
    z=scores.reindex(calendar,fill_value=0).to_numpy(float)
    variance=np.dot(z,z)
    for lag in range(1,11):variance+=2*(1-lag/11)*np.dot(z[lag:],z[:-lag])
    se_hac=np.sqrt(max(variance,0))/n
    win=r[r>0];loss=r[r<=0]
    return dict(n=n,days=days,mean=mean,median=float(np.median(r)),p05=float(np.quantile(r,.05)),
                p95=float(np.quantile(r,.95)),win_rate=float((r>0).mean()),
                payoff_ratio=float(win.mean()/abs(loss.mean())) if len(win) and len(loss) and loss.mean()!=0 else None,
                t_naive=float(mean/sd*np.sqrt(n)) if sd>0 else None,
                t_cluster=float(t_cluster) if t_cluster is not None else None,
                p_cluster=float(2*student_t.sf(abs(t_cluster),days-1)) if t_cluster is not None else None,
                cluster_se=float(se) if np.isfinite(se) else None,
                t_hac10=float(mean/se_hac) if se_hac>0 else None,
                daily_equal_weight_mean=float(g['mean'].mean()))


def market_data():
    frames=[];paths=[]
    # Deterministic requested dates: no enumeration/read of 2023+ input files.
    for day in pd.bdate_range('2014-06-30','2022-12-31'):
        path=ROOT/'1d_price'/(day.strftime('%Y%m%d')+'.parquet')
        if not path.exists():continue
        f=pd.read_parquet(path,columns=['code','open','high','close','pre_close','adj_factor','vol'])
        f=f.rename(columns={'code':'symbol','vol':'volume'})
        for col in ['open','high','close','pre_close','adj_factor']:
            f[col]=f[col].astype('float32').astype(float)
        f['day']=day.strftime('%Y-%m-%d');frames.append(f);paths.append(path)
        if len(paths)%300==0:print('daily warmup/benchmark',len(paths),path.stem,flush=True)
    frame=pd.concat(frames,ignore_index=True).sort_values(['symbol','day'])
    if frame.duplicated(['symbol','day']).any():raise ValueError('源日线主键重复')
    frame['ret20']=frame['close']/frame.groupby('symbol',sort=False)['close'].shift(20)-1
    code=frame['symbol'].str.split('.').str[0]
    ratio=np.where(code.str.startswith(('4','8','920')),.3,
           np.where(code.str.startswith(('688','689'))| (code.str.startswith(('300','301')) & frame.day.ge('2020-08-24')),.2,.1))
    upper=np.floor(np.round(frame.pre_close.to_numpy()*(1+ratio)*100,5)+.5)/100
    frame['limit_up']=(frame.close.to_numpy()>=upper-.005)&(frame.close.to_numpy()>=frame.high.to_numpy()-.005)&(frame.pre_close.to_numpy()>0)
    market=frame.groupby('day').agg(mkt_ret20=('ret20','median'),mkt_limitup_cnt=('limit_up','sum'))
    for dimension,column in [('emotion','mkt_limitup_cnt'),('trend','mkt_ret20')]:
        market[dimension],market[dimension+'_q33'],market[dimension+'_q67']=trailing_regime(market[column])
    # Buy-and-hold equal-weight benchmark: entry cohort uses only entry-day tradable SH/SZ A shares.
    sh=frame.symbol.str.endswith('.SH') & code.str.startswith(('600','601','603','605','688','689'))
    sz=frame.symbol.str.endswith('.SZ') & code.str.startswith(('000','001','002','003','300','301','302'))
    b=frame.loc[sh|sz,['day','symbol','open','close','adj_factor','volume']].copy()
    b['adjusted_close']=b.close*b.adj_factor;b['adjusted_open']=b.open*b.adj_factor
    closes=b.pivot(index='day',columns='symbol',values='adjusted_close').sort_index()
    actual_close=closes.notna();closes=closes.ffill()
    opens=b.pivot(index='day',columns='symbol',values='adjusted_open').reindex_like(closes)
    volumes=b.pivot(index='day',columns='symbol',values='volume').reindex_like(closes)
    cs=closes.to_numpy();os=opens.to_numpy();vs=volumes.to_numpy();observed=actual_close.to_numpy()
    benchmark={}
    for hold in [1,5,10]:
        returns=np.full(len(closes),np.nan);sizes=np.zeros(len(closes),int);stale=np.zeros(len(closes),int)
        for i in range(len(closes)-hold):
            eligible=np.isfinite(os[i])&(os[i]>0)&(vs[i]>0)&np.isfinite(cs[i+hold])
            sizes[i]=int(eligible.sum());stale[i]=int((eligible&~observed[i+hold]).sum())
            if sizes[i]:returns[i]=np.mean(cs[i+hold,eligible]/os[i,eligible]-1)
        benchmark[hold]=pd.DataFrame({'benchmark_return':returns,'benchmark_stocks':sizes,'benchmark_stale_exits':stale},index=closes.index)
    return market,benchmark,paths


def main():
    spec={'period':['2016-01-01','2022-12-31'],'warmup_only':['2014-06-30','2015-12-31'],
          'emotion':'existing mkt_limitup_cnt; unknown ST uses normal limits as original feature definition',
          'trend':'existing mkt_ret20: median observed-stock raw close/20-observation-lag close minus one',
          'thresholds':'prior 252 trading observations, shifted 1 day; fixed .33/.67; weak<=q33, strong>q67, ties otherwise neutral',
          'regime_asof':'T+1 values; threshold history ends strictly before T+1; never T+2',
          'benchmark':'gross SH/SZ A-share equal-weight buy-and-hold from same T+2 open to same exit close; entry-day traded cohort, adjusted prices; missing exit quotes valued at last known adjusted close',
          'statistics':'event-weighted mean, intercept CR1 SE clustered by T+2 entry date; naive t and lag10 HAC supplementary',
          'cost':COST,'variants':VARIANTS,'source_events':str(EVENTS),'defects':DEFECTS,
          'limitations':'daily labelled returns assume fills; ST unknown, adjusted prices are synthetic total-return units, unknown delisted-universe coverage; benchmark excess is not multifactor-adjusted causal alpha',
          'rules':'main only determines decisions; robustness cannot replace main; strong positive with cluster t>=2 and positive excess is potential alpha only; no boundary retuning'}
    if (OUT/'frozen.json').exists():raise ValueError('冻结记录已存在，禁止覆盖预测或重选边界')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),**spec})
    (OUT/'预测.md').write_text('预测（运行前）：三档可能均无正期望；若强档为正，先看年度分布与同期市场超额，不预认alpha。主结论仅用主口径，禁止替换边界或用稳健性结果改主结论。\n数据缺陷：'+DEFECTS,encoding='utf8')
    event_paths=[EVENTS/f'part-{year}.parquet' for year in range(2016,2023)]
    events=pd.concat([pd.read_parquet(path) for path in event_paths],ignore_index=True)
    events=events[events.t2_date.between('2016-01-01','2022-12-31') & events.label_end_date.notna() & events.label_end_date.le('2022-12-31')].copy()
    if events.duplicated(['symbol','t_date']).any():raise ValueError('事件主键重复')
    print('complete event cohort',len(events),flush=True)
    market,benchmarks,paths=market_data()
    market.to_csv(OUT/'market_regimes.csv',encoding='utf-8-sig')
    write_json(OUT/'input_identity.json',{'event_source_version':source_version(event_paths),
               'daily_source_version':source_version(paths),'read_event_partitions':[str(p) for p in event_paths],
               'daily_start':paths[0].stem,'daily_end':paths[-1].stem,'code_version':code_version(),'spec_hash':digest(spec),'defects':DEFECTS})
    daily_columns=[c for c in market if c.startswith(('emotion','trend'))]
    events=events.merge(market[daily_columns],left_on='t1_date',right_index=True,how='left',validate='many_to_one')
    if events[['emotion','trend']].isna().any().any():raise ValueError('存在无法分档的事件，禁止合并或补选阈值')
    if not (events.t1_date<events.t2_date).all():raise ValueError('状态时点晚于或等于入场')
    feature_audit={}
    for column in ['mkt_ret20','mkt_limitup_cnt']:
        reconstructed=events.t1_date.map(market[column])
        feature_audit[column]={'max_absolute_difference':float((events[column]-reconstructed).abs().max())}
    write_json(OUT/'feature_alignment.json',feature_audit)
    calendar=[d for d in market.index if '2016-01-01'<=d<='2022-12-31']
    summaries=[];years=[]
    missing=pd.read_csv('reports/iter-v2/candidate-minute-audit/missing-stock-days.csv')
    legacy_missing=set(zip(missing.symbol,missing.trade_date))
    for name,hold,breakout,gap,legacy in VARIANTS:
        f=events.copy()
        if gap:f=f[f.open_gap.between(1.55,4.1)]
        if legacy:f=f[[k not in legacy_missing for k in zip(f.symbol,f.t2_date)]]
        if breakout:
            raw=np.maximum(f.high_t1.to_numpy(float),f.open_t2.to_numpy(float)*1.024)
            valid=(f.observed_high_t2.to_numpy()>=raw)&(f.observed_high_t2.to_numpy()>f.high_t1.to_numpy())
            f=f.loc[valid].copy();raw=raw[valid]
        else:raw=f.open_t2.to_numpy(float)
        f['net_return']=f[f'path_close_d{hold}'].to_numpy(float)*(1-COST['slippage_rate'])*(1-COST['commission_rate']-COST['stamp_tax_rate'])/(raw*(1+COST['slippage_rate'])*(1+COST['commission_rate']))-1
        f['exit_date']=f[f'path_date_d{hold}']
        f=f.merge(benchmarks[hold],left_on='t2_date',right_index=True,how='left',validate='many_to_one')
        if not np.isfinite(f[['net_return','benchmark_return']].to_numpy()).all():raise ValueError('非有限收益或缺少市场基准，禁止静默丢弃')
        f['excess_return']=f.net_return-f.benchmark_return
        f['variant']=name
        f[['symbol','t_date','t1_date','t2_date','exit_date','emotion','trend','net_return','benchmark_return','excess_return','benchmark_stocks','benchmark_stale_exits','variant']].to_parquet(OUT/(name+'-events.parquet'),index=False)
        for dimension in ['emotion','trend']:
            for regime in REGIMES:
                group=f[f[dimension]==regime]
                for measure in ['net_return','excess_return']:
                    summaries.append(dict(variant=name,dimension=dimension,regime=regime,measure=measure,**statistics(group,measure,calendar)))
                for year in range(2016,2023):
                    subset=group[group.t2_date.str.startswith(str(year))]
                    for measure in ['net_return','excess_return']:
                        years.append(dict(variant=name,dimension=dimension,regime=regime,year=year,measure=measure,**statistics(subset,measure,[d for d in calendar if d.startswith(str(year))])))
        print(name,'n=',len(f),flush=True)
    pd.DataFrame(summaries).to_csv(OUT/'regime_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(years).to_csv(OUT/'yearly_summary.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'status.json',{'complete':True,'complete_events':len(events),'variants':len(VARIANTS),
               'year2023_accessed':False,'parameters_retuned':False,'defects':DEFECTS})


if __name__=='__main__':main()
