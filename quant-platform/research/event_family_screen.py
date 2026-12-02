"""Six preregistered price/volume families; legal overnight drift, sequential gates."""
from __future__ import annotations
import sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json,source_version,code_version
from research.p0_constants import DEFECTS

ROOT=Path('D:/BaiduNetdiskDownload/lianghua/1d_price')
OUT=Path('reports/iter-v2/event-family-screen')
HOLDS=[1,2,3,5,10]
NAMES={'E1':'除权缺口','E2':'停牌复牌（观测缺口）','E3':'次新股开板（首次出现代理）',
       'E4':'波动压缩后突破','E5':'放量创250日新高','E6':'超跌后放量上涨（按公式）'}
COST={'commission':.0003,'tax':.001,'slippage':.001}


def daily_stats(f,column='net_return'):
    a=f[['entry_date',column]].dropna();r=a[column].to_numpy(float)
    daily=a.groupby('entry_date')[column].mean().to_numpy(float)
    n,G=len(r),len(daily)
    if not n:return dict(n=0,G=0,mean=None,median=None,win_rate=None,t_cluster=None,daily_mean=None)
    sd=daily.std(ddof=1) if G>1 else 0
    win=r[r>0];loss=r[r<=0]
    return dict(n=n,G=G,mean=float(r.mean()),median=float(np.median(r)),
        win_rate=float((r>0).mean()),daily_mean=float(daily.mean()),
        t_cluster=float(daily.mean()/sd*np.sqrt(G)) if sd>0 else None,
        winning_mean=float(win.mean()) if len(win) else None,losing_mean=float(loss.mean()) if len(loss) else None,
        payoff_ratio=float(win.mean()/abs(loss.mean())) if len(win) and len(loss) and loss.mean()!=0 else None,
        p05=float(np.quantile(r,.05)),p95=float(np.quantile(r,.95)))


def net_return(entry_open,entry_factor,exit_close,exit_factor):
    adjusted_exit=exit_close*exit_factor/entry_factor
    return adjusted_exit*(1-COST['slippage'])*(1-COST['commission']-COST['tax'])/(entry_open*(1+COST['slippage'])*(1+COST['commission']))-1


def limit_ratios(symbol,days):
    code=symbol.split('.')[0]
    if code.startswith(('688','689')):return np.full(len(days),.2)
    if code.startswith(('300','301')):return np.where(np.asarray(days)>='2020-08-24',.2,.1)
    return np.full(len(days),.1)


def missing_trading_days(indices):
    return np.r_[0,np.diff(np.asarray(indices,dtype=int))-1]


def ipo_opening_proxy(symbol,days,high,close,pre_close):
    result=np.zeros(len(days),bool)
    if not len(days) or days[0]<'2014-06-13':return result
    code=symbol.split('.')[0]
    if code.startswith(('688','689')) or (code.startswith(('300','301')) and days[0]>='2020-08-24'):
        return result  # No first-day limit, hence no continuous limited-up prefix from listing.
    ratio=limit_ratios(symbol,days);ratio[0]=.44
    upper=np.floor(np.round(pre_close*(1+ratio)*100,5)+.5)/100
    prefix=0
    for i in range(len(days)):
        if i and prefix and high[i]<upper[i]-.000001:
            result[i]=True;break
        if abs(close[i]-upper[i])<=.005 and close[i]>=high[i]-.005 and pre_close[i]>0:
            prefix+=1
        else:break
    return result


def load_prices():
    frames=[];paths=[];calendar=[]
    for d in pd.bdate_range('2010-01-01','2022-12-31'):
        path=ROOT/(d.strftime('%Y%m%d')+'.parquet')
        if not path.exists():continue
        f=pd.read_parquet(path,columns=['code','open','high','low','close','pre_close','vol','amount','adj_factor'])
        code=f.code.str.split('.').str[0]
        allowed=(f.code.str.endswith('.SH')&code.str.startswith(('600','601','603','605','688','689')))|(f.code.str.endswith('.SZ')&code.str.startswith(('000','001','002','003','300','301','302')))
        f=f.loc[allowed].rename(columns={'code':'symbol','vol':'volume'})
        for c in ['open','high','low','close','pre_close','adj_factor','volume']:
            f[c]=pd.to_numeric(f[c],errors='raise').astype('float64')
        f['day_index']=len(calendar);f['day']=d.strftime('%Y-%m-%d')
        frames.append(f);paths.append(path);calendar.append(d.strftime('%Y-%m-%d'))
        if len(paths)%500==0:print('daily input',len(paths),path.stem,flush=True)
    frame=pd.concat(frames,ignore_index=True)
    frame['symbol']=frame.symbol.astype('category')
    frame=frame.sort_values(['symbol','day_index']).reset_index(drop=True)
    if frame.duplicated(['symbol','day_index']).any():raise ValueError('源日线主键重复')
    return frame,calendar,paths


def construct(frame,calendar):
    records={family:[] for family in NAMES};audits={family:{'raw_signals':0,'unavailable_entry':0,'e2_open_limit_excluded':0} for family in NAMES}
    ipo_first=[];nonconsecutive_actions=0
    for number,(symbol,g) in enumerate(frame.groupby('symbol',observed=True,sort=False),1):
        symbol=str(symbol);g=g.reset_index(drop=True)
        di=g.day_index.to_numpy(int);days=g.day.to_numpy();o=g.open.to_numpy();h=g.high.to_numpy();l=g.low.to_numpy();c=g.close.to_numpy()
        pre=g.pre_close.to_numpy();af=g.adj_factor.to_numpy();v=g.volume.to_numpy();adjusted=c*af
        s=pd.Series(adjusted);previous=s.shift(1)
        tr=pd.concat([pd.Series((h-l)*af),(pd.Series(h*af)-previous).abs(),(pd.Series(l*af)-previous).abs()],axis=1).max(axis=1)
        atr=tr.rolling(20,min_periods=20).mean()/s
        compression=atr.le(atr.shift(1).rolling(250,min_periods=250).quantile(.2))
        ma5=pd.Series(v).shift(1).rolling(5,min_periods=5).mean()
        ret20=s/s.shift(20)-1
        pct=np.divide(c,pre,out=np.full(len(g),np.nan),where=pre>0)-1
        gap=missing_trading_days(di)
        changes=np.r_[False,(af[1:]!=af[:-1])&(af[1:]>0)&(af[:-1]>0)]
        consecutive=np.r_[False,np.diff(di)==1]
        nonconsecutive_actions+=int((changes&~consecutive).sum())
        flags={
          'E1':changes&consecutive,
          'E2':gap>=5,
          'E3':ipo_opening_proxy(symbol,days,h,c,pre),
          'E4':(compression&s.gt(s.shift(1).rolling(20,min_periods=20).max())).to_numpy(),
          'E5':(s.eq(s.rolling(250,min_periods=250).max())&(pct<.095)&(v>ma5*1.5)).to_numpy(),
          'E6':((ret20<-.2)&(pct>.03)&(v>ma5*2)).to_numpy()}
        by_index={d:i for i,d in enumerate(di)}
        if '2016-01-01'<=days[0]<='2022-12-31':ipo_first.append({'symbol':symbol,'first_observed':days[0]})
        for family,flag in flags.items():
            for i in np.flatnonzero(flag):
                if not '2016-01-01'<=days[i]<='2022-12-31':continue
                entry_index=di[i] if family=='E2' else di[i]+1
                if entry_index>=len(calendar):continue
                entry_date=calendar[entry_index]
                if not '2016-01-01'<=entry_date<='2022-12-31':continue
                audits[family]['raw_signals']+=1
                j=by_index.get(entry_index)
                if j is None or o[j]<=0 or af[j]<=0 or v[j]<=0:
                    audits[family]['unavailable_entry']+=1;continue
                # E2's explicit infeasible-opening rule, based on the normal-board price-limit proxy.
                ratio=limit_ratios(symbol,np.asarray([entry_date]))[0]
                upper=np.floor(np.round(pre[j]*(1+ratio)*100,5)+.5)/100
                if family=='E2' and pre[j]>0 and o[j]>=upper-.005:
                    audits[family]['e2_open_limit_excluded']+=1;continue
                record={'family':family,'symbol':symbol,'signal_date':days[i],'entry_date':entry_date,
                        'entry_index':int(entry_index),'entry_open':o[j],'entry_factor':af[j],
                        'entry_gap':(o[j]/pre[j]-1)*100 if pre[j]>0 else np.nan,
                        'opening_at_normal_upper_proxy':bool(pre[j]>0 and o[j]>=upper-.005)}
                for hold in HOLDS:
                    exit_index=entry_index+hold;k=by_index.get(exit_index)
                    valid=k is not None and c[k]>0 and af[k]>0 and v[k]>0
                    record[f'ret_{hold}']=net_return(o[j],af[j],c[k],af[k]) if valid else np.nan
                    record[f'exit_{hold}']=calendar[exit_index] if valid else None
                records[family].append(record)
        if number%750==0:print('families built',number,flush=True)
    return records,{'families':audits,'first_observations':ipo_first,'factor_changes_after_missing_calendar_days_not_E1':nonconsecutive_actions}


def market_one_day(frame,calendar):
    f=frame[['symbol','day_index','open','close','adj_factor','volume']].copy()
    f['ao']=f.open*f.adj_factor;f['ac']=f.close*f.adj_factor
    close=f.pivot(index='day_index',columns='symbol',values='ac').reindex(range(len(calendar)))
    actual=close.notna();close=close.ffill()
    opening=f.pivot(index='day_index',columns='symbol',values='ao').reindex_like(close)
    vol=f.pivot(index='day_index',columns='symbol',values='volume').reindex_like(close)
    cs,op,vs=close.to_numpy(),opening.to_numpy(),vol.to_numpy();out={}
    for i in range(len(calendar)-1):
        if not '2016-01-01'<=calendar[i]<='2022-12-31':continue
        mask=np.isfinite(op[i])&(op[i]>0)&(vs[i]>0)&np.isfinite(cs[i+1])
        out[calendar[i]]={'market_return':float(np.mean(cs[i+1,mask]/op[i,mask]-1)) if mask.any() else np.nan,
                         'market_n':int(mask.sum()),'market_stale_exit_n':int((mask&~actual.iloc[i+1].to_numpy()).sum())}
    return pd.DataFrame.from_dict(out,orient='index')


def evaluate(records,frame,calendar):
    summaries=[];curves=[];years=[];reports={};need_market=[]
    for family in NAMES:
        f=pd.DataFrame(records[family])
        if f.empty:f=pd.DataFrame(columns=['entry_date','entry_gap']+[f'ret_{h}' for h in HOLDS])
        f.to_parquet(OUT/f'{family}-events.parquet',index=False)
        core=f[f.ret_1.notna()].rename(columns={'ret_1':'net_return'})
        stats=daily_stats(core)
        annual=[]
        for year in range(2016,2023):
            sub=core[core.entry_date.str.startswith(str(year))]
            y={'family':family,'year':year,**daily_stats(sub)};years.append(y);annual.append(y)
        curve=[]
        for hold in HOLDS:
            sub=f[f[f'ret_{hold}'].notna()].rename(columns={f'ret_{hold}':'net_return'})
            r={'family':family,'hold':hold,**daily_stats(sub)};curves.append(r);curve.append(r)
        valid_gap=core.entry_gap.dropna().to_numpy(float)
        gap_readout={'p10':float(np.quantile(valid_gap,.1)) if len(valid_gap) else None,
                     'median':float(np.median(valid_gap)) if len(valid_gap) else None,
                     'p90':float(np.quantile(valid_gap,.9)) if len(valid_gap) else None}
        gate1=True  # Operational proxies and literal formulas frozen before measurement.
        gate2=stats['n']>=1500 and stats['G']>=400 and all(y['n']>=150 for y in annual)
        gate3=stats['mean'] is not None and stats['mean']>0 and stats['t_cluster'] is not None and stats['t_cluster']>=2
        positives=sum(y['mean'] is not None and y['mean']>0 for y in annual)
        death='G0.1' if not gate1 else 'G0.2' if not gate2 else 'G0.3' if not gate3 else 'G0.4' if positives<5 else None
        row={'family':family,'name':NAMES[family],**stats,'annual_average_n':stats['n']/7,
             'min_year_n':min(y['n'] for y in annual),'positive_years_descriptive':positives,
             'G0.1':gate1,'G0.2':gate2 if gate1 else None,'G0.3':gate3 if gate1 and gate2 else None,
             'G0.4':positives>=5 if gate1 and gate2 and gate3 else None,'G0.5':None,
             'death_gate':death,'excess_mean':None,'status':'待G0.5' if death is None else '淘汰'}
        if death is None:need_market.append((row,core))
        reports[family]={'summary':row,'curve':curve,'yearly_descriptive':annual,'gap':gap_readout,
                          'unavailable_ret1':int(f.ret_1.isna().sum()),'entry_count':len(f)}
        summaries.append(row)
    if need_market:
        benchmark=market_one_day(frame,calendar);benchmark.to_csv(OUT/'market_one_day.csv',encoding='utf-8-sig')
        for row,core in need_market:
            paired=core.merge(benchmark,left_on='entry_date',right_index=True,how='left')
            if paired.market_return.isna().any():raise ValueError('到达G0.5的事件缺市场收益')
            paired['excess_return']=paired.net_return-paired.market_return
            alpha=daily_stats(paired,'excess_return');write_json(OUT/(row['family']+'-excess.json'),alpha)
            row['excess_mean']=alpha['mean'];row['G0.5']=alpha['mean']>0
            row['status']='通过（事件族候选，非盈利策略）' if row['G0.5'] else '淘汰'
            row['death_gate']=None if row['G0.5'] else 'G0.5'
    pd.DataFrame(summaries).to_csv(OUT/'总表.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(curves).to_csv(OUT/'holding_curves.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(years).to_csv(OUT/'yearly_descriptive.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'results.json',{'families':reports,'defects':DEFECTS,'gate_order':'strict, later gates null after failure',
               'annual_readout_note':'every family yearly means are mandatory descriptive readouts, not G0.4 selection after a failed gate'})
    print(pd.DataFrame(summaries)[['family','n','G','mean','t_cluster','min_year_n','positive_years_descriptive','death_gate','excess_mean']].to_string(index=False),flush=True)


def main():
    if (OUT/'frozen.json').exists():raise ValueError('已有预注册，不允许覆盖或微调定义')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone(timedelta(hours=8))).isoformat(),
       'dev':['2016-01-01','2022-12-31'],'warmup_only':'2010-2015, no outcome evaluation',
       'universe':'same observed SH/SZ A shares as prior studies; no current ST/universe snapshot filters',
       'cost':COST,'holds':HOLDS,'entry_exit':'entry open, exit entry+H market trading sessions; H>=1; never same-day exit',
       'E1':'positive adj_factor unequal previous market trading day; gaps where exact action day unavailable recorded separately',
       'E2':'>=5 absent market trading dates before quote reappears; first quoted day opening; exclude opening>=normal-board upper-.005; not independently verified suspension',
       'E3':'observed first appearance proxies listing; apply historical first-day44% vs no-limit first5 policies; continuous close-at-upper prefix; trigger first high strictly below upper; no low<upper substitution',
       'E4':'adjusted ATR20/adjusted close <= trailing prior250 observations q20, adjusted close > previous20 highest adjusted close',
       'E5':'adjusted close equals inclusive250 highest, close/pre_close-1<.095, vol>1.5*prior5 average',
       'E6':'adjusted close/20-observation-lag adjusted close-1<-.20, close/pre_close-1>.03, vol>2*prior5 average; literal formula only, no extra first-hit or close>open filter',
       'rolling':'individual observed trading bars, full windows; no full-sample quantiles; corporate actions normalized by adj_factor',
       't':'mean-per-entry-date sequence t, NOT per-trade or CR1 t; event-weighted and daily-equalweighted means both shown',
       'sample':'G0.2 uses valid minimum-hold entry/exit labels; absent/zero-volume entry or exit not fabricated; longer-hold cohorts may differ and n is shown',
       'gate_order':'G0.1 then n>=1500/G>=400/everyyear>=150 then mean>0&t_day>=2 then >=5 positive years then positive market excess. No later gate evaluated after failure.',
       'mandatory_readouts':'all families curves/distributions/yearly descriptions fixed; yearly descriptions are not later-gate selection',
       'prediction':'E2/E3 likely fail sample density; E1/E4/E5 likely constructible, drift may not cover costs. No threshold retuning regardless result.',
       'defects':DEFECTS,'code_version':code_version(),
       'policy_sources':['https://www.szse.cn/aboutus/trends/news/t20140613_518480.html','https://www.szse.cn/www/investor/index/update/t20200729_580056.html','https://star.sse.com.cn/star/media/news/c/c_20190719_4866789.shtml'],
       'proxy_warning':'first observed date is not proven IPO; missing quotes are not proven suspensions; historical ST and delisted universe unknown. Gates refer to these explicitly operational observable families.'})
    frame,calendar,paths=load_prices()
    write_json(OUT/'input_identity.json',{'source_version':source_version(paths),'files':[str(p) for p in paths],
                'source_start':calendar[0],'source_end':calendar[-1],'rows':len(frame),'code_version':code_version(),'defects':DEFECTS})
    records,audit=construct(frame,calendar);write_json(OUT/'construction_audit.json',audit)
    evaluate(records,frame,calendar)


if __name__=='__main__':main()
