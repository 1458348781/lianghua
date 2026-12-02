"""R41: sixty-day target persistence, with identical training observations and purge."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json
from research.factor_census import cache_data,labels
from research.nonlinear_factor_research import prepare as fit_annual
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/long-horizon')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat()
    prediction='相同交易参数配对，60日标签相对20日标签的双倍成本净CAGR改善中位数至少2个百分点、回撤不恶化，且至少有1行基准净CAGR>0且DD≤20%；否则不支持该实现，不继续搜标签窗口。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R41','hypothesis':'longer-lived stock ranking may survive costs better than20day targets; change training horizon once, not factor windows or costs',
      'prediction':prediction,'labels':'20 vs60 tradingday openT+1->closeT+1+h crosssection centeredranks; bothfit SAME rows with finite20AND60labels, common61daypurge; matching mask trainingonly, never predictioneligibility',
      'model':'same27rankfeatures and frozen shallowHGB parameters;annualexpanding2016..prior for2018..2025; originalvalidpredictionpool unchanged',
      'space':'2labelhorizons×N5/10/30×rebalanceperiod20/60×cash100k/1m×ATRoff/3×existingCPPIoff/m8budget20=96;topupFalse,buffer4,originalfees/capacity/T+1',
      'configs':96,'cost2_all_executions':96,'cumulative_conservative_scenarios':7428,'range':['2018-01-01','2025-12-31'],
      'attribution':'eachmatchedpair changeslabelONLY;20/60rebalance periods arefullycrossed inbotharms;not fixedholdpromise,rankingbuffer canextendhold',
      'stop':'no otherlabelhorizons,samplemasks,modelparameters orloosenedcosts after result','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R41 · {now}\n假设：延长训练目标至60日可减少短期噪声与成本损耗。\n预测（运行前）：{prediction}\n改动：只改训练目标期限，匹配样本与共同标签隔离期；两种调仓周期在双方完整交叉，96基准+96双倍成本。\n')


def prepare():
    meta,m=cache_data();mask=np.isfinite(labels(meta,m,20))&np.isfinite(labels(meta,m,60))
    for horizon in [20,60]:
        folder=OUT/f'h{horizon}'
        if not (folder/'prepared.json').exists():fit_annual(out=folder,horizon=horizon,negative_control=False,label_mask=mask,purge_horizon=60)
    first=pd.read_csv(OUT/'h20/fit-calendar.csv');second=pd.read_csv(OUT/'h60/fit-calendar.csv')
    np.testing.assert_array_equal(first.training_rows,second.training_rows)
    for horizon in [20,60]:
        frame=pd.read_csv(OUT/f'h{horizon}/fit-calendar.csv');frame['target_horizon']=horizon
        if horizon==20:combined=frame
        else:combined=pd.concat([combined,frame],ignore_index=True)
    combined.to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'identical_training_counts':True,'common_purge':60,'prediction_mask_unchanged':True})


def configurations():
    return [{'trial_id':i,'horizon':h,'model_name':f'purged-matched-h{h}','slots':n,'period':p,'cash':c,'atr_on':at,'insurance':b,'buffer':4}
      for i,(h,n,p,c,at,b) in enumerate(itertools.product([20,60],[5,10,30],[20,60],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/f'h{p["horizon"]}/cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,bool(p['insurance']),risk_trim_retained=bool(p['insurance']))


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R41',7428);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'))
    cost=pd.DataFrame([{'trial_id':p['trial_id'],**stats(execute(a,p,lo,mult=2.)[0])} for p in configurations()]);cost.to_csv(OUT/'all-cost2.csv',index=False,encoding='utf-8-sig')
    f=pd.read_csv(OUT/'trials.csv');f['cost2_cagr']=cost.cagr.to_numpy();pairs=f[f.horizon==60].merge(f[f.horizon==20],on=['slots','period','cash','atr_on','insurance'],suffixes=('_new','_control'));pairs.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    gain=float((pairs.cost2_cagr_new-pairs.cost2_cagr_control).median());dd=float((pairs.drawdown_new-pairs.drawdown_control).median());survivors=int(((f.horizon==60)&(f.cagr>0)&(f.drawdown>=-.2)).sum())
    write_json(OUT/'prediction-result.json',{'pairs':len(pairs),'median_cost2_cagr_improvement':gain,'median_drawdown_improvement':dd,'positive_risk20_rows':survivors,'prediction_supported':gain>=.02 and dd>=0 and survivors>0})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
