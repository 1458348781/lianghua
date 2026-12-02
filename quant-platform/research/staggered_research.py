"""R38: invest equally in ALL rebalance phases, with separate cash and joint capacity audit."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json
from research.target_return_research import simulate,load_execution
from research.nonlinear_factor_research import OUT as BASE
from research.adaptive_window_research import OUT as ROLL
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/staggered-phases')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='全起点等初始资金组合相对同参数单一起点：实际最大回撤改善中位数至少3个百分点，净CAGR下降中位数不超过3个百分点；只按容量合规配对判定，若合规配对不足一半则视执行证据不足。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R38','hypothesis':'returnphase lottery shouldbe diversified mechanically ratherthan choosinghistoricalbestphase;cash-isolated allphase sleeves may smooth shared strategy timing risk',
      'prediction':prediction,'strategy':'same R6/R17 ranks,originalbuffer4,topup/trimTrue asoriginalmodels,ATRoff/3;singlephasevsALLintegerphases0..period-1',
      'cash':'total100k/1m divided byphasecount;eachsleevewholelots and ownactualcashaccount;no freecapitalrebalance/transfers,wealthdrifts;aggregateNAVsum,not averageCAGR/returns;unstartedwallet cash staysidle',
      'risk':'optionalexistingm8CPPI20budget perSLEEVE;not aggregatefloor guarantee;individual50%initialtradingfloors;aggregateactualDDjudged',
      'capacity':'all executed orders perday/symbol summedabsolutequantity andnotional acrosssleeves;mustrespect .5% prior20daily volumeANDamount;violatingconfigs explicitly invalid,rejectednot silentlynetted orclipped',
      'space':'2phasepolicies×2forecasts×N3/5/10perSLEEVE×period5/20×totalcash100k/1m×ATRoff/3×riskoff/on=192;96singlecontrols',
      'configs':192,'cost2_all_executions':192,'cumulative_conservative_scenarios':7044,'internal_engine_calls_per_cost':1296,
      'count_note':'phasecomponent simulationcalls not independentnewalphas;allphasesincluded,no phasechoice;96newcomposites+96controlwealthstrategiesplus192coststress',
      'range':['2018-01-01','2025-12-31'],'stop':'no favorablephase subset,freetransfers,capitalupsizing orphaseweightfitting afterresults','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R38 · {now}\n假设：同时持有全部调仓起点可减少起点彩票，而不挑最好起点。\n预测（运行前）：{prediction}\n改动：总资金真实拆给全部起点，不免费调拨、不平均年化；合并所有成交后检查日内总容量，超限配置淘汰。192基准及192双倍成本财富路径。\n')


def configurations():
    return [{'trial_id':i,'staggered':s,'model':m,'model_name':('rolling3' if m else 'expanding')+('-allphases' if s else '-singlecontrol'),'slots':n,'period':p,'cash':c,'atr_on':at,'insurance':b,'buffer':4}
      for i,(s,m,n,p,c,at,b) in enumerate(itertools.product([0,1],[0,1],[3,5,10],[5,20],[100000,1000000],[0,1],[0,1]))]


def aggregate_capacity(trades,a,lo=0,hi=None,daily=False):
    hi=len(a['volume20']) if hi is None else hi;counts=np.zeros(hi-lo,dtype='int16')
    if not len(trades):return counts if daily else 0
    frame=pd.DataFrame({'day':trades[:,0].astype(int),'stock':trades[:,1].astype(int),'quantity':trades[:,3],'value':np.abs(trades[:,3]*trades[:,4])})
    totals=frame.groupby(['day','stock'])[['quantity','value']].sum()
    for (t,s),row in totals.iterrows():
        if row.quantity>a['volume20'][t-1,s]*.005+.01 or row.value>a['amount20'][t-1,s]*.005+.01:counts[t-lo]+=1
    return counts if daily else int(counts.sum())


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=BASE/'cache' if p['model']==0 else ROLL/'rolling/cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    phases=p['period'] if p['staggered'] else 1;n=hi-lo;cash=float(p['cash'])/phases;nav=np.zeros(n);invested=np.zeros(n);notional=np.zeros(n);closed=np.zeros(n,dtype='int16');metrics=np.zeros(12);trades=[];held=[];units=[];marks=[];sleevefloors=0
    for phase in range(phases):
        z=simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo+phase,hi,p['slots'],p['period'],0,4,mult,cash,True,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,bool(p['insurance']))
        wallet=np.r_[np.full(phase,cash),z[1]];prior=np.r_[cash,wallet[:-1]];nav+=wallet;invested[phase:]+=z[2]*z[1];notional[phase:]+=z[3]*prior[phase:];closed[phase:]+=z[9]
        metrics[0]+=z[4][0];metrics[1]=min(metrics[1],z[4][1]);metrics[2:7]+=z[4][2:7];metrics[8]+=z[4][8]*z[4][0];metrics[9]+=z[4][9];metrics[10]+=z[4][10];metrics[11]+=z[4][11]*(n-phase)/(n*phases);sleevefloors+=int(z[4][7]);trades.append(z[5].copy());held.extend(z[6]);units.extend(z[7]);marks.extend(z[8])
    prior=np.r_[float(p['cash']),nav[:-1]];ret=nav/prior-1;exposure=invested/nav;turns=notional/prior;metrics[8]/=max(metrics[0],1);metrics[7]=float(np.any(nav<float(p['cash'])*.5))
    tr=np.concatenate(trades);sequence=np.lexsort((np.arange(len(tr)),np.where(tr[:,2]<0,0,1),tr[:,0]));tr=tr[sequence];daily_violations=aggregate_capacity(tr,a,lo,hi,daily=True);violations=int(daily_violations.sum())
    # Appended metadata: invalid aggregate-capacity rows cannot be ranked as tradable candidates.
    metrics=np.r_[metrics,float(violations),float(sleevefloors),daily_violations]
    return ret,nav,exposure,turns,metrics,tr if record else tr[:0],np.asarray(held),np.asarray(units),np.asarray(marks),closed


def run():
    run_grid(OUT,configurations(),execute,'R38',7044);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'));stress=[]
    from research.target_return_research import stats
    for p in configurations():
        z=execute(a,p,lo,mult=2.);stress.append({'trial_id':p['trial_id'],'aggregate_capacity_valid':z[4][12]==0,**stats(z[0])})
    pd.DataFrame(stress).to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig');f=pd.read_csv(OUT/'trials.csv');keys=['model','slots','period','cash','atr_on','insurance'];paired=f[f.staggered==1].merge(f[f.staggered==0],on=keys,suffixes=('_new','_control'));paired['drawdown_improvement']=paired.drawdown_new-paired.drawdown_control;paired['cagr_decline']=paired.cagr_control-paired.cagr_new;paired.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig');valid=paired[paired.aggregate_capacity_valid_new&paired.aggregate_capacity_valid_control]
    dd=float(valid.drawdown_improvement.median()) if len(valid) else None;c=float(valid.cagr_decline.median()) if len(valid) else None;write_json(OUT/'prediction-result.json',{'all_pairs':len(paired),'capacity_valid_pairs':len(valid),'median_drawdown_improvement':dd,'median_cagr_decline':c,'prediction_supported':bool(len(valid)>=len(paired)/2 and dd>=.03 and c<=.03)})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
