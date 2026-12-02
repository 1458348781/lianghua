"""R32: maintain holdings without mechanical equal-weight topups/trims."""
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

OUT=Path('reports/iter-v2/no-topup')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='只在换股／ATR退出时交易，可能减少无信息补仓缩仓并保留赢家；也可能使赢家风险集中，必须按实际最大回撤验收。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R32','hypothesis':'mechanical equalweighttopup/trim may spend edge and truncate winners;letting retainedpositionsdrift may improve netreturn without newforecasting',
      'prediction':prediction,'signal':'sameoriginalR6/R17rolling3annualHGB','change':'topup/trim onvsoff;off retainednamesnever mechanicallyrebalanced,onlyrankbufferexit/ATR/riskunavailable;newslot budgetoriginalequityopen*.95/N,cashlimited',
      'risk':'weightsmaydrift andconcentrate,no artificialriskcap;actual20DDrequired;no accountinsuranceclaimwhen topupoff',
      'space':'2forecasts×2topuprules×N5/10/30×period5/20×cash100k/1m×ATRoff/3=96;buffer4,originalcost/capacity/legacyfills,T+1',
      'configs':96,'cumulative_conservative_scenarios':5266,'range':['2018-01-01','2025-12-31'],
      'stop':'no newretentionbuffers orthresholds afterresult;compareturnover/fees anddistribution','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R32 · {now}\n假设：机械等金额补仓／缩仓消耗费用并截断赢家。\n预测（运行前）：{prediction}\n改动：仅比较等金额再平衡开／关，选股与退出不变；96行含48对照，结果待运行。\n')


def configurations():
    return [{'trial_id':i,'model':m,'topup':u,'model_name':('rolling3' if m else 'expanding')+('-rebalance' if u else '-letdrift'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,u,n,p,c,at) in enumerate(itertools.product([0,1],[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=BASE/'cache' if p['model']==0 else ROLL/'rolling/cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,bool(p['topup']),atr,3. if p['atr_on'] else 0.)


def run():run_grid(OUT,configurations(),execute,'R32',5266)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
