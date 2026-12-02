"""R21: don't repeatedly buy a stopped stock during an unresolved decline."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.common import write_json
from research.target_return_research import simulate
from research.nonlinear_factor_research import OUT as BASE
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/stock-cooldown')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='止损后10/20交易日不再买同股，可能减少连环接跌损失和费用，也可能错失V形修复；只作这项对照，不同时改信号与仓位。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R21','hypothesis':'after ATR exits,unchanged reversal ranks can repeatedly buy the same fallingstock;per-stock cooldown may avoid repeated local losses',
      'prediction':prediction,'signal':'unchanged originalR6HGB,ATR3knownpriorclose','rule':'ATRsignal onexecutionday t bans same stock buys/topups whileday<t+cooldown;blockedexit stillheld;persistentriskrefreshesban;not accountwide blackout',
      'space':'cooldown0/10/20×N5/10/30×period5/20×cash100k/1m=36;buffer4,ATR3all,originalcost/95target/capacity/legacyfills/T+1',
      'configs':36,'baseline_controls':12,'cumulative_conservative_scenarios':4024,
      'count_note':'count is registered-round order;minute R20 may still run when this short round finishes;completed counts reported separately',
      'range':['2018-01-01','2025-12-31'],'stop':'no addcooldownlengths afterresult','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R21 · {now}\n假设：同股止损后反复买回会放大下降趋势亏损。\n预测（运行前）：{prediction}\n改动：只比较同股ATR冷却0／10／20日，不是账户空仓。36行含12旧对照，结果待运行。\n')


def configurations():
    return [{'trial_id':i,'model_name':'frozenHGB-stockcooldown','cooldown':days,'slots':n,'period':p,'cash':c,'buffer':4,'atr_on':1}
       for i,(days,n,p,c) in enumerate(itertools.product([0,10,20],[5,10,30],[5,20],[100000,1000000]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(BASE/'cache/prediction-ranks.npy',mmap_mode='r');orders=np.load(BASE/'cache/orders.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3.,0.,.2,False,None,None,None,0,p['cooldown'])


def run():run_grid(OUT,configurations(),execute,'R21',4024)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
