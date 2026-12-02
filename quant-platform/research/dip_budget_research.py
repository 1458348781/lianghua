"""R35: risk-only capital protection for unchanged conditional queues."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json
from research.target_return_research import simulate
from research.dip_execution_research import OUT as DIP,source,audit,execution_cache
from research.dip_queue_research import OUT as QUEUE
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/dip-budget')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='保险组相对无保险配对：最大回撤绝对值改善中位数至少5个百分点，净CAGR下降中位数不超过8个百分点，并至少存在1条正收益／DD≤20%的行；三项同时满足才支持此风控机制，30/20目标仍单独验收。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R35','hypothesis':'mechanical fulltime rebalancing and capitalinsurance are different;onlytrim driftedholdings when equityinsurance budgetbinds may retainalpha withlesscrashrisk',
      'prediction':prediction,'signal':'unchangedR34priorfixed60candidatepool,chronologicaldip1/2fills,originalR6/R17rank,holding5/20',
      'risk':'nonevsm8CPPI highwater80%floor;stockweight<=95%,no leverage;onlywhentarget<95% dailyattemptsreduceheldstockabove priorNAV*budget/N;atfullbudgetnoextraequalweighttrim;newbuysrespectreducedbudget,retainedstocksnever toppedup',
      'execution':'all decisionsbeforeentryexceptcausalminute trigger,nextbarprice;T+1sell;historicalsameclock5%volumeanddailycapacity;gapscanbreach20,actualNAVneverclipped',
      'space':'2dips×2forecasts×insuranceoff/on×N5/10/30×period5/20×cash100k/1m×ATRoff/3=192;buffer4,originalfees/quotes',
      'configs':192,'cumulative_conservative_scenarios':5700,'range':['2018-01-01','2025-12-31'],
      'stop':'no insurancemultiplier/floor/trigger adjustmentsafterresults','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R35 · {now}\n假设：只在账户风险预算收紧时减仓，可保留正常时期持仓漂移而削减尾部。\n预测（运行前）：{prediction}\n改动：仅保险关／开，m8和20%风险预算沿用固定值；192行配对，不调保险参数。\n')


def configurations():
    return [{'trial_id':i,'model':m,'mode':mode,'insurance':b,'model_name':('rolling3' if m else 'expanding')+'-dip'+str(mode-1)+('-riskonly' if b else '-control'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(mode,m,b,n,p,c,at) in enumerate(itertools.product([2,3],[0,1],[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;mode=p['mode']-1;cache=execution_cache();rank=np.load(source(p['model'])/'prediction-ranks.npy',mmap_mode='r')
    orders=np.load(QUEUE/'cache/orders.npy',mmap_mode='r')[p['model'],mode-1,1,[5,10,30].index(p['slots'])]
    execution=(np.load(cache/'adjusted_prices.npy',mmap_mode='r')[mode],np.load(cache/'raw_prices.npy',mmap_mode='r')[mode],np.load(cache/'share_caps.npy',mmap_mode='r')[mode])
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,False,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,False,None,None,None,0,0,None,execution,60,bool(p['insurance']))


def run():
    run_grid(OUT,configurations(),execute,'R35',5700)
    f=pd.read_csv(OUT/'trials.csv');keys=['model','mode','slots','period','cash','atr_on'];p=f[f.insurance==1].merge(f[f.insurance==0],on=keys,suffixes=('_risk','_control'))
    p['drawdown_improvement']=p.drawdown_risk-p.drawdown_control;p['cagr_decline']=p.cagr_control-p.cagr_risk;p.to_csv(OUT/'paired-comparisons.csv',index=False,encoding='utf-8-sig')
    dd=float(p.drawdown_improvement.median());decline=float(p.cagr_decline.median());passrows=int(((f.insurance==1)&(f.cagr>0)&(f.drawdown>=-.2)).sum())
    write_json(OUT/'prediction-result.json',{'pairs':len(p),'median_drawdown_improvement':dd,'median_cagr_decline':decline,'positive_risk20_rows':passrows,'prediction_supported':bool(dd>=.05 and decline<=.08 and passrows>0)})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
