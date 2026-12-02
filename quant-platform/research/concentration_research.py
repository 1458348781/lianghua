"""R28: complete the previously omitted 1--4 position range, with fixed risk control."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.common import write_json
from research.target_return_research import simulate
from research.nonlinear_factor_research import OUT as BASE
from research.adaptive_window_research import OUT as ROLL
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/concentration')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='1到4只可能强化排名头部的优势，也更易被单股跳空击穿回撤门槛；需同时展示固定20%风险预算下损失多少收益，不能只报最高年化。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R28','hypothesis':'priorlearnedmodelgridsstartat5positions;top1..4mayhavehigherconditionaledge,whilefixedcapitalinsurance testsriskcompatibility',
      'prediction':prediction,'signal':'unchangedoriginalexpanding/R17rolling3 annualHGB','space':'2forecasts×N1/2/3/4/5×period5/10/20×cash100k/1m×ATRoff/3×insuranceoff/on=240',
      'insurance':'originalfixedm8highwater80%floor,priorNAV only,dailytrim,weight<=95%;gapscanbreachfloor,not NAVclip;50%initialnoentryfloor retained',
      'other':'buffer4,originalcosts/capacity/legacyfills/T+1,no leverage;N5controlsallreported',
      'configs':240,'cumulative_conservative_scenarios':4834,'range':['2018-01-01','2025-12-31'],
      'stop':'no furtherconcentration/riskmultiplierthresholds afterresult;phaseaudit anyimprovement andcost2required',
      'history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R28 · {now}\n假设：此前学习型网格遗漏1至4只，头部排序可能有更高单笔优势。\n预测（运行前）：{prediction}\n改动：补齐1／2／3／4／5只；保险m8和20%预算沿用已登记固定值，不调倍数。240行，结果待运行。\n')


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'rolling3-concentration' if m else 'expanding-concentration','slots':n,'period':p,'cash':c,'atr_on':at,'insurance':b,'buffer':4}
      for i,(m,n,p,c,at,b) in enumerate(itertools.product([0,1],[1,2,3,4,5],[5,10,20],[100000,1000000],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.,rank_inputs=None,
            enforce_daily_capacity=False,allow_final_open=False,carry_rank_exit=False):
    hi=len(a['open']) if hi is None else hi
    if rank_inputs is None:
        cache=BASE/'cache' if p['model']==0 else ROLL/'rolling/cache'
        rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r')
        orders=np.load(cache/'orders.npy',mmap_mode='r')
    else:
        rank,orders=rank_inputs
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r') if p['atr_on'] else None
    weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,p['buffer'],mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,8. if p['insurance'] else 0.,.2,bool(p['insurance']),
      enforce_daily_capacity=enforce_daily_capacity,allow_final_open=allow_final_open,carry_rank_exit=carry_rank_exit)


def run():run_grid(OUT,configurations(),execute,'R28',4834)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
