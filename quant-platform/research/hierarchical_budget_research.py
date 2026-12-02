"""R45: correlation-aware HRP versus matched inverse-vol and equal allocation."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,leaves_list
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf
from research.common import write_json
from research.factor_census import cache_data
from research.inverse_vol_research import sources,capped_inverse_vol
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/hierarchical-budget')
NAMES=['equal-control','inversevol120-control','HRP120']


def hrp_weights(cov):
    cov=np.asarray(cov,float);n=len(cov)
    if n==1:return np.ones(1)
    sigma=np.sqrt(np.diag(cov));cor=np.clip(cov/np.outer(sigma,sigma),-1,1)
    distance=np.sqrt(np.maximum(0.,(1-cor)/2));np.fill_diagonal(distance,0)
    order=leaves_list(linkage(squareform(distance,checks=False),method='single'))
    w=np.ones(n);clusters=[order]
    def variance(ids):
        sub=cov[np.ix_(ids,ids)];v=1/np.diag(sub);v/=v.sum();return float(v@sub@v)
    while clusters:
        following=[]
        for cluster in clusters:
            if len(cluster)<=1:continue
            split=len(cluster)//2;left,right=cluster[:split],cluster[split:];vl,vr=variance(left),variance(right);alpha=vr/(vl+vr)
            w[left]*=alpha;w[right]*=1-alpha;following.extend([left,right])
        clusters=following
    w/=w.sum()
    return capped_inverse_vol(1/w,min(1.,2/n))


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='相同模型／交易参数配对，HRP相对同120日逆波动分配的回撤改善中位数至少3个百分点、CAGR下降中位数不超过2个百分点，且至少1行CAGR>0且DD≤20%；失败不调整协方差窗口、聚类方式、上限或模型。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R45','hypothesis':'inversevol ignores correlated riskclusters; hierarchical riskbudget may reduce common losses without changing selectedstock ranks',
      'prediction':prediction,'sources':'unchanged originalexpanding androlling3 annualpurged27factorforecasts',
      'risk':'past120 adjusted dailyclose returns THROUGHsignalT,causal carriedmarks forhalts; missingprehistory return0,LedoitWolf analyticshrinkage no tunedcoefficient; zero diagonals replacedby medianpositivevariance or1e-4 whenallzero',
      'HRP':'correlationdistance sqrt((1-corr)/2),singlelinkage,standardleafordering,recursivebisectionbyinversevariancecluster risk;capstock2/N bywaterfill,not expectedreturnoptimization',
      'attribution':'equal vsinversevol vsHRP onSAMEtopN,buffer1 forallarms soallnonselectedretainedstocksexitatrebalance;no unequalbufferentitlements;wholelots/cash/capacity may preventexacttargetweights,actualwealthreported',
      'space':'3weightings×2models×N5/10/30×period5/20×cash100k/1m×ATRoff/3=144;topupTrue actualrebalancecosts,buffer1,cash95,originalcosts/capacity/T+1,noinsurance',
      'configs':144,'cost2_all_executions':144,'cumulative_conservative_scenarios':8292,'range':['2018-01-01','2025-12-31'],
      'stop':'one allocationprotocol,no cluster/window/cap/forecastsearch afterresult','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R45 · {now}\n假设：逆波动分配忽略股票之间的共同风险，层次风险分配可能改善回撤。\n预测（运行前）：{prediction}\n改动：只比较资金分配；同120日风险、同topN和buffer1规则，含等权／逆波动对照。144基准+144双倍成本。\n')


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    marks=pd.DataFrame(np.asarray(m['close'])).ffill().to_numpy(dtype='float32');ret=np.full(marks.shape,np.nan,dtype='float32');np.divide(marks[1:],marks[:-1],out=ret[1:],where=(marks[1:]>0)&(marks[:-1]>0));ret[1:]-=1
    diagnostics=[]
    for model in [0,1]:
        _,order_path=sources(model);orders=np.load(order_path,mmap_mode='r')
        for count in [5,10,30]:
            allocations=[np.lib.format.open_memmap(cache/f'alloc-{model}-{count}-{kind}.npy',mode='w+',dtype='float32',shape=(D,N)) for kind in [1,2]]
            for array in allocations:array[:]=0
            for t in range(D):
                ids=orders[t,:count];ids=ids[ids>=0]
                if not len(ids):continue
                absolute=meta['start']+t;x=np.nan_to_num(ret[max(0,absolute-119):absolute+1,ids],nan=0.).astype(float);cov=LedoitWolf().fit(x).covariance_;diagonal=np.diag(cov).copy();positive=diagonal[diagonal>1e-12];unknown=diagonal<=1e-12
                if unknown.any():cov[np.diag_indices(len(ids))]=np.where(unknown,np.median(positive) if len(positive) else 1e-4,diagonal)
                inverse=capped_inverse_vol(np.sqrt(np.diag(cov)),min(1.,2/count));hrp=hrp_weights(cov)
                allocations[0][t,ids]=inverse;allocations[1][t,ids]=hrp
                diagnostics.append({'model':model,'slots':count,'day_index':t,'unknown_variance':int(unknown.sum()),'analytic_shrinkage_sample_rows':len(x)})
            for array in allocations:array.flush()
            print('R45allocation',model,count,flush=True)
    pd.DataFrame(diagnostics).to_csv(OUT/'allocation-coverage.csv',index=False);write_json(OUT/'prepared.json',{'complete':True,'causal_covariance':True,'allocation_cap': '2/N','buffer':1})


def configurations():
    return [{'trial_id':i,'weighting':w,'model':m,'model_name':('rolling3-' if m else 'expanding-')+NAMES[w],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':1}
      for i,(w,m,n,p,c,at) in enumerate(itertools.product([0,1,2],[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank_path,order_path=sources(p['model']);rank=np.load(rank_path,mmap_mode='r');orders=np.load(order_path,mmap_mode='r');allocation=np.load(OUT/f'cache/alloc-{p["model"]}-{p["slots"]}-{p["weighting"]}.npy',mmap_mode='r') if p['weighting'] else None
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],0,1,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,stock_allocations=allocation)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R45',8292);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'))
    cost=pd.DataFrame([{'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])} for p in configurations()]);cost.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig')
    f=pd.read_csv(OUT/'trials.csv');f['cost2_cagr']=cost.cagr.to_numpy();pairs=f[f.weighting==2].merge(f[f.weighting==1],on=['model','slots','period','cash','atr_on'],suffixes=('_new','_control'));pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    dd=float((pairs.drawdown_new-pairs.drawdown_control).median());decline=float((pairs.cagr_control-pairs.cagr_new).median());positive=int(((f.weighting==2)&(f.cagr>0)&(f.drawdown>=-.2)).sum())
    write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_drawdown_improvement':dd,'median_cagr_decline':decline,'positive_risk20_rows':positive,'prediction_supported':dd>=.03 and decline<=.02 and positive>0})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
