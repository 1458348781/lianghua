"""D33: locate realizable drift after a causal dip fill; not portfolio parameter selection."""
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from research.common import write_json,read_json
from research.target_return_research import load_execution
from research.regularized_factor_research import OUT as LINEAR
from research.absolute_regime_research import FEE_FACTOR
from research.nested_capacity_research import hac_mean_se
from research.p0_constants import DEFECTS
from research.dip_execution_research import execution_cache

OUT=Path('reports/iter-v2/dip-holding-diagnosis')


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'D33','type':'eventlevel structural diagnosis,no portfolio parametersselected',
      'hypothesis':'some dip rebound may finish before nextmorning;holding5+days can dilute it,unlike the closed limitupeventfamily this isall prior-known eligible stocks with causal dip fills',
      'prediction':'dip1%->nextdayopen neteventmean>=.001 and HAC21dailymean t>=2;failuremeans do not pursue dailyexit basedonthishypothesis',
      'sample':'2018..2025 priorcloseoriginal27validpool,knownopeningmatch,fillgapwithin-4..4%,previous20sameclock5%sharecap>=100,originaldailyshare/amount cap enough100shares;no futurepoolfilter',
      'entry':'unchangedR31minute lowdip1/2% thennextobservedminuteopen plus.1%slip;nottriggerprice;neverdayroundtrip',
      'exit':'next1/3/5/10/20marketday OPEN,all10cellsreported;entryandexit endpoints availablecase;mark missing outcome counts',
      'statistics':'eventweightedmean plusentryday CR1t,unweighteddailymeant andHAC21t;BHq10across10netmeanpositive CR1tests;HACrequiredforhypothesis;cost2netallcells',
      'decision':'only predeclared dip1-h1 may justify shortexit experiment ifpredictionmet,cost2mean>0,q<=.1;do notpickh3/h10afterfailure',
      'benchmark':'not matched fullA at varyingminute fillclock;reportnetdrift,nevercallalpha;noannualizationorstrategyclaim',
      'history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### D33 · {now}\n假设：回落后的可实现漂移可能在次日开盘前完成。\n预测（运行前写死）：1%回落组买入至次日开盘，费用后事件均值至少+0.10%，日均序列HAC21 t≥2；双倍成本均值仍正，10格CR1单侧BH q≤0.10，才进入最短退出结构。\n改动：只诊断1／3／5／10／20日开盘退出曲线，不能在主假设失败后挑其他持有期。无同日往返；不称alpha。\n')


def main():
    freeze();meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);D,N=a['open'].shape;raw=np.load(execution_cache()/'adjusted_prices.npy',mmap_mode='r');quotes=np.load(execution_cache()/'raw_prices.npy',mmap_mode='r');caps=np.load(execution_cache()/'share_caps.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');lo=int(np.searchsorted(dates,'2018-01-01'));rows=[];dailyrows=[]
    fee2=(1-.002)*(1-.0006-.002)/((1+.002)*(1+.0006))
    for mode in [1,2]:
        for h in [1,3,5,10,20]:
            chunks=[];dates_=[];missing=0
            for t in range(lo,D-h):
                q=quotes[mode,t];pc=a['pre_close'][t]
                with np.errstate(invalid='ignore',divide='ignore'):gap=q/pc-1
                candidate=valid[t-1]&np.isfinite(raw[mode,t])&(raw[mode,t]>0)&(gap>=-.04)&(gap<=.04)&(caps[mode,t]>=100)&(a['volume20'][t-1]*.005>=100)&(a['amount20'][t-1]*.005>=q*100*1.001)
                end=a['open'][t+h];known=np.isfinite(end)&(end>0);missing+=int((candidate&~known).sum());ids=np.flatnonzero(candidate&known)
                if not len(ids):continue
                gross=end[ids]/raw[mode,t,ids];net=gross*FEE_FACTOR-1;net2=gross*fee2-1
                chunks.append((net,net2));dates_.extend([t]*len(ids));dailyrows.append({'dip':mode,'hold':h,'date':dates[t],'n':len(ids),'net_mean':float(net.mean()),'cost2_mean':float(net2.mean())})
            net=np.concatenate([x[0] for x in chunks]);net2=np.concatenate([x[1] for x in chunks]);dayids=np.asarray(dates_);n=len(net);groups=np.unique(dayids);G=len(groups);mean=net.mean();residual=net-mean;cluster=np.bincount(dayids,weights=residual,minlength=D);se=np.sqrt(G/(G-1)*np.sum(cluster**2)/(n*n));tc=mean/se
            day=pd.DataFrame([x for x in dailyrows if x['dip']==mode and x['hold']==h]);dm=day.net_mean.to_numpy();hac=hac_mean_se(dm);td=float(dm.mean()/hac) if hac>0 else np.nan
            rows.append({'dip':mode,'hold':h,'n':n,'G':G,'net_mean':mean,'median':float(np.median(net)),'P05':float(np.quantile(net,.05)),'P95':float(np.quantile(net,.95)),
              'winrate':float((net>0).mean()),'t_CR1':tc,'daily_mean':float(dm.mean()),'t_daily_naive':float(dm.mean()/(dm.std(ddof=1)/np.sqrt(G))),'t_daily_HAC21':td,
              'p_one_sided_CR1':float(student_t.sf(tc,G-1)),'cost2_mean':float(net2.mean()),'missing_exit_endpoints':missing,'beta_not_deducted':True})
    f=pd.DataFrame(rows);order=np.argsort(f.p_one_sided_CR1.to_numpy());sortedp=f.p_one_sided_CR1.to_numpy()[order];adjusted=np.minimum.accumulate((sortedp*len(f)/np.arange(1,len(f)+1))[::-1])[::-1];q=np.empty(len(f));q[order]=np.minimum(adjusted,1);f['q_BH10']=q
    f.to_csv(OUT/'holding-curves.csv',index=False,encoding='utf-8-sig');pd.DataFrame(dailyrows).to_csv(OUT/'entryday-means.csv',index=False,encoding='utf-8-sig');primary=f[(f.dip==1)&(f.hold==1)].iloc[0]
    passed=bool(primary.net_mean>=.001 and primary.t_daily_HAC21>=2 and primary.cost2_mean>0 and primary.q_BH10<=.1)
    write_json(OUT/'decision.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'primary_dip1_nextopen':primary.to_dict(),'predeclared_short_exit_hypothesis_supported':passed,'may_start_shortexit_experiment':passed,'strategy_validated':False,'alpha_claimed':False,'defects':DEFECTS})
    (OUT/'结论.md').write_text('# 回落成交后：最短合法持有诊断\n\n'+f.to_markdown(index=False,floatfmt='.5f')+f'\n\n预登记1%回落后次日开盘退出预测：{"达到诊断条件，可另登记组合实验" if passed else "未达到，不追加日频退出调参"}。这是事件净漂移；未扣同成交分钟全A收益，不能称alpha，也没有组合可成交或年化承诺。HAC21考虑日序列相关，CR1按入场日聚类；两种口径均完整报告。缺失未来退出端点可有幸存者偏差，计数已列出。\n\n'+DEFECTS+'\n',encoding='utf-8')
    print('D33 primary',primary.to_dict(),'passed',passed,flush=True)


if __name__=='__main__':main()
