"""R34: fixed prior-known candidate universe, chronological conditional fills."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.common import write_json
from research.target_return_research import simulate,load_execution
from research.dip_execution_research import OUT as DIP,source,audit,execution_cache
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/dip-queue')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='在所有相同配置配对中，前60只相对前N只的持股资金比例差的中位数至少+10个百分点，净CAGR差中位数至少+2个百分点，最大回撤恶化中位数不超过3个百分点；三项同时满足才支持本机制，不挑最好格。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R34','hypothesis':'underinvestment may reflect waiting onlyfortopNstocks to dip;priorcommitted60candidatepool can increasecausal fills without futuredayselection',
      'prediction':prediction,'signal':'same priorcloseR6/R17forecasts;all60namesfixedbefore nextday;topNcontrol vs60queue;no completeddayreturn used',
      'execution':'sameR31dip1/2nextbaropens,originalslip/costs,previous20sameclock5%shares plusdailylimits;actualtriggerclockascending,tieoriginalrank;onlybuyuntil actualslotsfull/cashlimits',
      'position_management':'no mechanical topup inBOTHarms,as separatelytestedR32;retainedpositionskeepuntiloriginalrankbuffer/ATRexit;maxpositionssame;not60 simultaneouspositions unlessN60,which nottested',
      'space':'2dips×2forecasts×poolN/60×N5/10/30×period5/20×cash100k/1m×ATRoff/3=192;buffer4,95%,originalfees/capacity/legacyfills',
      'configs':192,'cumulative_conservative_scenarios':5508,'count_note':'includes prior5266 plusA33phasefollowup50 andthis192;controls remainvisible,not independentnewalphas',
      'range':['2018-01-01','2025-12-31'],'stop':'no othercandidatecounts/triggerwindows/hold1 followingD33failure;pairedmechanismpredictionlocked','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R34 · {now}\n假设：只等待前N只回落导致低仓位，事前固定60只候选可改善实际填仓。\n预测（运行前写死）：{prediction}\n改动：仅改变条件单候选池大小；两组均不机械补仓；成交按真实触发顺序，保留5／20日周期，拒绝D33已失败的日频退出。192行。\n')


def prepare():
    meta,a=load_execution();D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);times=np.load(execution_cache()/'times.npy',mmap_mode='r')
    orders=np.full((2,2,2,3,D,60),-1,dtype='int16')
    for model in [0,1]:
        old=np.load(source(model)/'orders.npy',mmap_mode='r')
        for mode in [1,2]:
            for expanded in [0,1]:
                for j,n in enumerate([5,10,30]):
                    for s in range(D-1):
                        ids=old[s,:60 if expanded else n];ids=ids[ids>=0];clock=times[mode,s+1,ids];key=np.where(clock>=0,clock,32767);seq=ids[np.argsort(key,kind='stable')];orders[model,mode-1,expanded,j,s,:len(seq)]=seq
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'stockcandidates_fixed_priorclose':True,'chronological_simulation_queue':True})


def configurations():
    return [{'trial_id':i,'model':m,'mode':mode,'expanded':e,'model_name':('rolling3' if m else 'expanding')+'-dip'+str(mode-1)+('-pool60' if e else '-poolN'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(mode,m,e,n,p,c,at) in enumerate(itertools.product([2,3],[0,1],[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;mode=p['mode']-1;cache=execution_cache();rank=np.load(source(p['model'])/'prediction-ranks.npy',mmap_mode='r')
    orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['model'],mode-1,p['expanded'],[5,10,30].index(p['slots'])]
    execution=(np.load(cache/'adjusted_prices.npy',mmap_mode='r')[mode],np.load(cache/'raw_prices.npy',mmap_mode='r')[mode],np.load(cache/'share_caps.npy',mmap_mode='r')[mode])
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,0.,.2,False,None,None,None,0,0,None,execution,60 if p['expanded'] else 0)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R34',5508)
    import pandas as pd
    f=pd.read_csv(OUT/'trials.csv');keys=['model','mode','slots','period','cash','atr_on'];paired=f[f.expanded==1].merge(f[f.expanded==0],on=keys,suffixes=('_expanded','_control'))
    paired['exposure_delta']=paired.exposure_expanded-paired.exposure_control;paired['cagr_delta']=paired.cagr_expanded-paired.cagr_control;paired['drawdown_deterioration']=paired.drawdown_control-paired.drawdown_expanded
    paired.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig');e=float(paired.exposure_delta.median());c=float(paired.cagr_delta.median());d=float(paired.drawdown_deterioration.median())
    write_json(OUT/'prediction-result.json',{'paired_configs':len(paired),'median_exposure_delta':e,'median_cagr_delta':c,'median_drawdown_deterioration':d,'prediction_supported':bool(e>=.10 and c>=.02 and d<=.03),'thresholds_unchanged':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
