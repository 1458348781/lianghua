"""R43: forecast quality gate from genuinely matured historical rank IC only."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json
from research.factor_census import cache_data,labels
from research.nonlinear_factor_research import OUT as BASE
from research.adaptive_window_research import OUT as ADAPT
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/matured-quality')


def quality_gate(ic,horizon=20,window=60,lag=20):
    """Signal k's target exits at k+1+h; row T may observe k<=T-1-h."""
    ic=np.asarray(ic,float);gate=np.zeros(len(ic),bool);means=np.full(len(ic),np.nan);ts=means.copy()
    for t in range(len(ic)):
        last=t-1-horizon;first=last-window+1
        if first<0:continue
        x=ic[first:last+1]
        if not np.isfinite(x).all():continue
        mean=float(x.mean());u=x-mean;n=len(x);longrun=float(u@u/n)
        for k in range(1,min(lag,n-1)+1):longrun+=2*(1-k/(lag+1))*float(u[k:]@u[:-k]/n)
        se=np.sqrt(max(0.,longrun)/n)
        stat=mean/se if se>0 else (np.inf if mean>0 else -np.inf)
        means[t]=mean;ts[t]=stat;gate[t]=mean>0 and stat>=1.
    return gate,means,ts


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='同模型／交易参数配对，成熟IC开关相对持续交易的回撤改善中位数至少3个百分点、基准CAGR下降中位数不超过2个百分点，且至少1行净CAGR>0与DD≤20%；失败不调IC窗口、t阈值或反转模型。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R43','hypothesis':'market trend gates didnot identify modelfailure; realized out-of-training rankIC may identify periods when existing forecasts should abstain',
      'prediction':prediction,'quality':'fixed60 fullyobserved signalday SpearmanIC, mean>0 and NeweyWest/Bartlett20 t>=1; individual ranklabel20day exits atsignal+21,so Tgate mayuseIC signals<=T-21 ONLY;20lag handles overlapping labels; no performance fitted threshold',
      'forecast_sources':'unchanged R6 expanding andR17 rolling3 annualpurged predictions; no retraining ornewfactor;2018 forecastqualitywarmup, matched2019..2025 portfolios restartcash',
      'execution':'qualityfalse prohibitsnewbuys ANDattempts exitsnextopen subjectT+1/capacity/limitblocks;no intradayfuture or markedNAVcapping;originalbuyqueue andfees',
      'space':'2gates×2models×N5/10/30×period5/20×cash100k/1m×ATRoff/3=96;topupFalse,buffer4,cash95,noCPPItoisolatequalitygate',
      'configs':96,'cost2_all_executions':96,'cumulative_conservative_scenarios':7812,'range':['2019-01-01','2025-12-31'],
      'stop':'one qualitydefinition,no additionalwindows/significancecutoffs/inverseforecasts afterresult','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R43 · {now}\n假设：市场状态不能替代模型质量，已到期预测的IC可作停止交易的依据。\n预测（运行前）：{prediction}\n改动：仅增加事前固定的成熟IC开关；双方2019—2025同区间，2018只用于IC预热，96基准+96双倍成本。\n')


def prepare():
    meta,m=cache_data();future=labels(meta,m,20);dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);diagnostics=[]
    for model,source in enumerate([BASE/'cache',ADAPT/'rolling/cache']):
        rank=np.load(source/'prediction-ranks.npy',mmap_mode='r');ic=np.full(len(dates),np.nan)
        for t in range(len(dates)):
            ids=np.flatnonzero((rank[t]<32767)&np.isfinite(future[t]))
            if len(ids)>=100:ic[t]=np.corrcoef(-rank[t,ids].astype(float),rankdata(future[t,ids]))[0,1]
        gate,mean,stat=quality_gate(ic);np.save(cache/f'gate-{model}.npy',gate)
        for t in range(len(dates)):
            diagnostics.append({'signal_date':dates[t],'model':model,'gate':bool(gate[t]),'matured_IC_mean':mean[t],'matured_IC_HAC20_t':stat[t],
              'latest_known_quality_signal':dates[t-21] if t>=21 else None,'IC_for_this_signal_diagnostic_only':ic[t],
              'this_signal_IC_available_on':dates[t+21] if t+21<len(dates) else None})
    pd.DataFrame(diagnostics).to_csv(OUT/'quality-history.csv',index=False,encoding='utf-8-sig');write_json(OUT/'prepared.json',{'complete':True,'warmup':'2018','quality_maturity_delay':21,'no_future_IC_in_gate':True})


def configurations():
    return [{'trial_id':i,'gate':g,'model':m,'model_name':('rolling3' if m else 'expanding')+('-qualitygate' if g else '-continuouscontrol'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(g,m,n,p,c,at) in enumerate(itertools.product([0,1],[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;source=BASE/'cache' if p['model']==0 else ADAPT/'rolling/cache';rank=np.load(source/'prediction-ranks.npy',mmap_mode='r');orders=np.load(source/'orders.npy',mmap_mode='r');gate=np.load(OUT/f'cache/gate-{p["model"]}.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,gate,lo,hi,p['slots'],p['period'],int(p['gate']),4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R43',7812,start='2019-01-01');meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2019-01-01'))
    cost=pd.DataFrame([{'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])} for p in configurations()]);cost.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig')
    f=pd.read_csv(OUT/'trials.csv');f['cost2_cagr']=cost.cagr.to_numpy();pairs=f[f.gate==1].merge(f[f.gate==0],on=['model','slots','period','cash','atr_on'],suffixes=('_new','_control'));pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    dd=float((pairs.drawdown_new-pairs.drawdown_control).median());decline=float((pairs.cagr_control-pairs.cagr_new).median());positive=int(((f.gate==1)&(f.cagr>0)&(f.drawdown>=-.2)).sum())
    write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_drawdown_improvement':dd,'median_cagr_decline':decline,'positive_risk20_rows':positive,'prediction_supported':dd>=.03 and decline<=.02 and positive>0})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
