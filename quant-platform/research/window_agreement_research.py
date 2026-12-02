"""R42: precommitted top60 agreement of existing expanding/rolling forecasts."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json
from research.nonlinear_factor_research import OUT as BASE
from research.adaptive_window_research import OUT as ADAPT
from research.multihorizon_ensemble import consensus
from research.target_return_research import simulate,load_execution,stats
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/window-agreement')


def agreement_order(expanding,rolling,require_agreement):
    seq=consensus(np.stack([expanding,rolling]),(0,1))
    if require_agreement:seq=seq[(expanding[seq]<=60)&(rolling[seq]<=60)]
    return seq


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='相同执行参数配对，双方前60名一致过滤相对原50/50平均排序：回撤改善中位数至少3个百分点、双倍成本净CAGR下降中位数不超过1个百分点，并至少1行基准CAGR>0且DD≤20%。否则不支持，不调整一致性名次阈值。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R42','hypothesis':'forecast disagreement across fixed training histories may reveal unstable selections; require agreement ratherthan learn historical ensembleweights',
      'prediction':prediction,'sources':'unchanged R6 expanding and R17 rolling3, annuallypurged20day labels,27features; no retraining; original50/50meanrank alreadytested inR17,ONLYnewruleis agreement',
      'rule':'samepercentilerankmeanorder; newarm onlystocks ranked<=60 inBOTH priorclosesources;60 inheritedoriginalcandidatequeue not optimized;noagreementmeanscash;heldstocks noteligible rank32767,sellonlyoriginalpriorclose rebalance/ATR/riskrules',
      'space':'2rules×N5/10/30×period5/20×cash100k/1m×ATRoff/3×existingCPPIoff/m8budget20=96;topupFalse,buffer4,originalfees/capacity/T+1',
      'configs':96,'cost2_all_executions':96,'cumulative_conservative_scenarios':7620,'range':['2018-01-01','2025-12-31'],
      'stop':'no alternateagreementcutoffs,ensembleweights,trainingwindows afterresult','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R42 · {now}\n假设：长期／近三年训练意见不一致的股票包含较大排序噪声。\n预测（运行前）：{prediction}\n改动：仅对既有等权排序增加双方前60名一致性要求，控制参数匹配，96基准+96双倍成本；不学习权重。\n')


def prepare():
    sources=[np.load(BASE/'cache/prediction-ranks.npy',mmap_mode='r'),np.load(ADAPT/'rolling/cache/prediction-ranks.npy',mmap_mode='r')]
    D,N=sources[0].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);orders=np.full((2,D,60),-1,dtype='int16');counts=[]
    for gate in [0,1]:
        rank=np.lib.format.open_memmap(cache/f'ranks-{gate}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        for t in range(D):
            seq=agreement_order(sources[0][t],sources[1][t],bool(gate));rank[t,seq]=np.arange(1,len(seq)+1);orders[gate,t,:min(60,len(seq))]=seq[:60]
            counts.append({'day_index':t,'gate':gate,'eligible':len(seq)})
        rank.flush()
    np.save(cache/'orders.npy',orders);pd.DataFrame(counts).to_csv(OUT/'agreement-coverage.csv',index=False)
    # Control is exactly the existing R17 equal-rank ensemble, not a new success claim.
    original=np.load(ADAPT/'cache/ranks-2.npy',mmap_mode='r');actual=np.load(cache/'ranks-0.npy',mmap_mode='r');np.testing.assert_array_equal(original,actual)
    write_json(OUT/'prepared.json',{'complete':True,'control_exact_existing_R17_consensus':True})


def configurations():
    return [{'trial_id':i,'gate':g,'model_name':'top60-agreement' if g else 'existing-meanrank-control','slots':n,'period':p,'cash':c,'atr_on':at,'insurance':b,'buffer':4}
      for i,(g,n,p,c,at,b) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["gate"]}.npy',mmap_mode='r');orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['gate']];atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,bool(p['insurance']),risk_trim_retained=bool(p['insurance']))


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R42',7620);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'))
    cost=pd.DataFrame([{'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])} for p in configurations()]);cost.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig')
    f=pd.read_csv(OUT/'trials.csv');f['cost2_cagr']=cost.cagr.to_numpy();pairs=f[f.gate==1].merge(f[f.gate==0],on=['slots','period','cash','atr_on','insurance'],suffixes=('_new','_control'));pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    dd=float((pairs.drawdown_new-pairs.drawdown_control).median());decline=float((pairs.cost2_cagr_control-pairs.cost2_cagr_new).median());positive=int(((f.gate==1)&(f.cagr>0)&(f.drawdown>=-.2)).sum())
    write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_drawdown_improvement':dd,'median_cost2_cagr_decline':decline,'positive_risk20_rows':positive,'prediction_supported':dd>=.03 and decline<=.01 and positive>0})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
