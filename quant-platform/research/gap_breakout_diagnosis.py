"""Frozen 22x2 event diagnosis; uniform opening entry, CR1 and one-sided BH44."""
from __future__ import annotations
import sys
import argparse
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import t as student_t,spearmanr
from research.common import write_json,read_json,source_version,code_version
from research.regime_diagnosis import statistics,COST
from research.p0_constants import DEFECTS
from quant_platform.price_limits import limit_ratio,limit_price

OUT=Path('reports/iter-v2/gap-breakout-diagnosis')
PRIOR=Path('reports/iter-v2/regime-diagnosis')
EVENTS=Path('reports/exploration-20261029/events')
LABELS=['<-10%']+[f'[{i},{i+1}{"]" if i==9 else ")"}%' for i in range(-10,10)]+['>10%']


def bin_gap(values):
    a=np.asarray(values,dtype=float)
    if not np.isfinite(a).all():raise ValueError('gap非有限值，不静默丢弃')
    b=np.minimum(19,np.floor(a+10)).astype(int)+1
    b[a < -10]=0;b[a > 10]=21
    return b


def bh_fdr(pvalues):
    p=np.asarray(pvalues,float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('非法p值')
    order=np.argsort(p,kind='stable');adjusted=p[order]*len(p)/np.arange(1,len(p)+1)
    result=np.empty(len(p));result[order]=np.minimum(1,np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def cell_stats(f,calendar):
    gross=statistics(f,'net_return',calendar);alpha=statistics(f,'excess_return',calendar)
    t=gross.get('t_cluster');G=gross['days']
    p=float(student_t.sf(t,G-1)) if t is not None and G>1 else 1.
    return {**gross,'G':G,'excess_mean':alpha.get('mean'),'excess_t_cluster':alpha.get('t_cluster'),
            'p_one_sided':p,'sufficient':gross['n']>=100 and G>=50,
            'status':'可检验' if gross['n']>=100 and G>=50 else '证据不足',
            'locked_up_n':int(f['locked_up'].sum()) if len(f) else 0}


def difference(f,calendar,column):
    a=f[f.breakout_tag];b=f[~f.breakout_tag]
    if len(a)==0 or len(b)==0:return {'difference':None,'t_cluster':None,'G':f.t2_date.nunique()}
    ma,mb=a[column].mean(),b[column].mean()
    x=(a[column]-ma).groupby(a.t2_date).sum()/len(a)
    y=(b[column]-mb).groupby(b.t2_date).sum()/len(b)
    influence=x.subtract(y,fill_value=0);G=len(influence)
    se=np.sqrt(G/(G-1)*np.dot(influence,influence)) if G>1 else np.nan
    return {'difference':float(ma-mb),'t_cluster':float((ma-mb)/se) if se>0 else None,'G':G}


def regression(f,column):
    z=f[f.gap.between(-10,10)]
    X=np.column_stack([np.ones(len(z)),z.gap]);y=z[column].to_numpy()
    inv=np.linalg.inv(X.T@X);coef=inv@(X.T@y);res=y-X@coef
    scores=pd.DataFrame(X*res[:,None],index=z.t2_date).groupby(level=0).sum().to_numpy()
    G=len(scores);N=len(z);cov=G/(G-1)*(N-1)/(N-2)*(inv@scores.T@scores@inv)
    se=float(np.sqrt(cov[1,1]))
    return {'n':N,'G':G,'slope_per_gap_percentage_point':float(coef[1]),'t_cluster':float(coef[1]/se),
            'p_two_sided':float(2*student_t.sf(abs(coef[1]/se),G-1)),
            'scope':'descriptive OLS inside fixed [-10,10], tails not assigned artificial midpoints; not a causal test'}


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default=str(OUT))
    OUT=Path(parser.parse_args().out)
    if (OUT/'frozen.json').exists():raise ValueError('已存在冻结记录，禁止覆盖或变更分档')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone(timedelta(hours=8))).isoformat(),
      'bins':LABELS,'boundary_rule':'<-10; [-10,-9)..[8,9); [9,10]; >10; no rounding of observed gap',
      'breakout':'high_T2 >= max(high_T1, open_T2 * 1.024); label only, not opening-entry filter',
      'entry':'all groups T+2 open * (1+.001)','exit':'T+7 close, hold5, no stop','cost':COST,
      'primary_family':'all44 cells; one-sided positive-mean Student t with CR1 clustered by entry day; BH .10',
      'untestable_cells':'undefined p replaced by1 only for BH inclusion; n<100 or G<50 never eligible even if q small',
      'candidate_rule':'n>=100,G>=50,q<=.10,t_cluster>=2,excess_mean>0',
      'robustness':'only candidates: >=5 positive years; positive mean in all emotion/trend regimes separately; both sufficient neighboring bins same label positive; changed breakout-price entry must retain candidate rule under BH44. Non-breakout groups cannot execute untriggered breakout entry.',
      'tail_neighbors':'tails have no outside neighbor, two-sided neighborhood cannot be established',
      'trend_diagnostic':'fixed-range OLS raw and excess return on gap with date CR1; strict monotonicity also reported, no threshold selection',
      'prediction':'low gap may outperform high gap without being profitable; all signs and failed FDR cells retained',
      'defects':DEFECTS,'lookahead_warning':'breakout_tag uses post-opening information; not tradable at opening',
      'code_version':code_version()})
    parent=read_json(PRIOR/'input_identity.json')
    paths=[EVENTS/f'part-{y}.parquet' for y in range(2016,2023)]
    if source_version(paths)!=parent['event_source_version']:raise ValueError('事件源相对已结案诊断发生改变')
    base=pd.read_parquet(PRIOR/'main-events.parquet')
    cols=['symbol','t_date','open_gap','open_t2','high_t1','observed_high_t2','observed_low_t2','observed_close_t2','pre_close_t2','path_close_d5']
    raw=pd.concat([pd.read_parquet(p,columns=cols) for p in paths],ignore_index=True)
    f=base.merge(raw,on=['symbol','t_date'],validate='one_to_one',how='left')
    if len(f)!=69003 or f.open_t2.isna().any():raise ValueError('完整主队列不一致')
    if not (f.t2_date.between('2016-01-01','2022-12-31')&f.exit_date.le('2022-12-31')).all():raise ValueError('超出开发期')
    f['gap']=f.open_gap;f['gap_bin']=bin_gap(f.gap)
    f['trigger']=np.maximum(f.high_t1.to_numpy(float),f.open_t2.to_numpy(float)*1.024)
    f['breakout_tag']=f.observed_high_t2>=f.trigger
    check=f.path_close_d5.to_numpy(float)*(1-COST['slippage_rate'])*(1-COST['commission_rate']-COST['stamp_tax_rate'])/(f.open_t2.to_numpy(float)*(1+COST['slippage_rate'])*(1+COST['commission_rate']))-1
    if not np.allclose(check,f.net_return,rtol=0,atol=1e-12):raise ValueError('开盘主收益未与上一轮一致')
    uppers=np.asarray([limit_price(p,limit_ratio(s,d)) for s,d,p in zip(f.symbol,f.t2_date,f.pre_close_t2)])
    f['locked_up']=((f.observed_high_t2-f.observed_low_t2).abs()<=.0001)&(f.observed_close_t2>=uppers-.005)
    calendar=pd.read_csv(PRIOR/'market_regimes.csv',index_col=0).index
    calendar=[d for d in calendar if '2016-01-01'<=d<='2022-12-31']
    rows=[];diffs=[];bins=[]
    for b,label in enumerate(LABELS):
        group=f[f.gap_bin==b]
        bins.append({'gap_bin':b,'gap_label':label,**cell_stats(group,calendar)})
        diffs.append({'gap_bin':b,'gap_label':label,'breakout_n':int(group.breakout_tag.sum()),
                      'nonbreakout_n':int((~group.breakout_tag).sum()),
                      **difference(group,calendar,'net_return'),
                      'excess_difference':difference(group,calendar,'excess_return')['difference']})
        for state in [False,True]:
            subgroup=group[group.breakout_tag==state]
            rows.append({'gap_bin':b,'gap_label':label,'breakout_tag':state,**cell_stats(subgroup,calendar)})
    for r,q in zip(rows,bh_fdr([r['p_one_sided'] for r in rows])):
        r['q_bh44']=float(q)
        r['candidate']=bool(r['sufficient'] and q<=.10 and r.get('t_cluster') is not None and r['t_cluster']>=2 and r['excess_mean']>0)
    cells=pd.DataFrame(rows);cells.to_csv(OUT/'cells44.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(diffs).to_csv(OUT/'within_gap_differences.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(bins).to_csv(OUT/'gap22_summary.csv',index=False,encoding='utf-8-sig')
    f.to_parquet(OUT/'event_labels_returns.parquet',index=False)
    candidate_rows=[r for r in rows if r['candidate']];robust=[]
    if candidate_rows:
        revised=f.copy()
        revised['net_return']=revised.path_close_d5*(1-COST['slippage_rate'])*(1-COST['commission_rate']-COST['stamp_tax_rate'])/(revised.trigger*(1+COST['slippage_rate'])*(1+COST['commission_rate']))-1
        revised['excess_return']=revised.net_return-revised.benchmark_return
        price_stats=[]
        for r in rows:
            sub=revised[(revised.gap_bin==r['gap_bin'])&revised.breakout_tag] if r['breakout_tag'] else revised.iloc[:0]
            price_stats.append(cell_stats(sub,calendar))
        price_q=bh_fdr([r['p_one_sided'] for r in price_stats])
        for row in candidate_rows:
            sub=f[(f.gap_bin==row['gap_bin'])&(f.breakout_tag==row['breakout_tag'])]
            yearly=[];states=[]
            for year in range(2016,2023):
                g=sub[sub.t2_date.str.startswith(str(year))]
                yearly.append({'year':year,**cell_stats(g,[d for d in calendar if d.startswith(str(year))])})
            for dimension in ['emotion','trend']:
                for regime in ['weak','neutral','strong']:
                    states.append({'dimension':dimension,'regime':regime,**cell_stats(sub[sub[dimension]==regime],calendar)})
            neighbors=[r for r in rows if r['gap_bin'] in [row['gap_bin']-1,row['gap_bin']+1] and r['breakout_tag']==row['breakout_tag']]
            i=next(i for i,r in enumerate(rows) if r['gap_bin']==row['gap_bin'] and r['breakout_tag']==row['breakout_tag'])
            switched=price_stats[i]
            price_pass=bool(row['breakout_tag'] and switched['sufficient'] and price_q[i]<=.10 and switched.get('t_cluster') is not None and switched['t_cluster']>=2 and switched['excess_mean']>0)
            no_lock=cell_stats(sub[~sub.locked_up],calendar)
            checks={'positive_years_5of7':sum(r.get('mean') is not None and r['mean']>0 for r in yearly)>=5,
                    'positive_all_regimes':all(r.get('mean') is not None and r['mean']>0 for r in states),
                    'both_neighbors_positive':len(neighbors)==2 and all(r['sufficient'] and r['mean']>0 for r in neighbors),
                    'breakout_price_still_candidate':price_pass}
            robust.append({'gap_bin':row['gap_bin'],'gap_label':row['gap_label'],'breakout_tag':row['breakout_tag'],
                           'yearly':yearly,'regimes':states,'neighbors':neighbors,'price_switch':switched,
                           'price_switch_q_bh44':float(price_q[i]),'price_switch_note':'nonbreakout: no triggered entry, not implementable' if not row['breakout_tag'] else 'same trigger definition; benchmark open-to-close approximation',
                           'excluding_suspected_locked_up':no_lock,'checks':checks,'all_passed':all(checks.values())})
        write_json(OUT/'candidate_robustness.json',{'candidates':robust,'defects':DEFECTS})
    else:
        write_json(OUT/'candidate_robustness.json',{'candidates':[],'reason':'no candidates; conditional tests not run','defects':DEFECTS})
    adequate_bins=[r for r in bins if r['sufficient']]
    means=[r['mean'] for r in adequate_bins]
    trend={'raw':regression(f,'net_return'),'excess':regression(f,'excess_return'),
           'strictly_nonincreasing_adequate_bins':bool(len(means)>1 and np.all(np.diff(means)<=0)),
           'bin_mean_rank_correlation':float(spearmanr([r['gap_bin'] for r in adequate_bins],means).statistic) if len(means)>2 else None}
    write_json(OUT/'trend_diagnostic.json',trend)
    write_json(OUT/'summary.json',{'events':len(f),'cells':44,'sufficient_cells':sum(r['sufficient'] for r in rows),
        'positive_mean_cells':sum(r.get('mean') is not None and r['mean']>0 for r in rows),
        'q_significant_all_cells':sum(r['q_bh44']<=.1 for r in rows),
        'q_significant_sufficient_cells':sum(r['sufficient'] and r['q_bh44']<=.1 for r in rows),
        'candidate_count':len(candidate_rows),'robust_all_pass_count':sum(r['all_passed'] for r in robust),
        'year2023_used':False,'parameters_produced':False,'defects':DEFECTS})
    write_json(OUT/'input_identity.json',{'event_sources':parent['read_event_partitions'],
        'event_source_version':parent['event_source_version'],
        'parent_market_version':parent['daily_source_version'],
        'parent_cohort_sha256':hashlib.sha256((PRIOR/'main-events.parquet').read_bytes()).hexdigest(),
        'regime_source':str(PRIOR/'frozen.json'),'code_version':code_version(),'defects':DEFECTS})
    print(read_json(OUT/'summary.json'),flush=True)
    print(cells[cells.candidate][['gap_label','breakout_tag','n','G','mean','t_cluster','q_bh44','excess_mean']].to_string(index=False),flush=True)


if __name__=='__main__':main()
