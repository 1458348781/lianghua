"""R19: qualify an unchanged forecast by causal stock absolute momentum."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json
from research.target_return_research import load_execution,simulate
from research.nonlinear_factor_research import OUT as BASE
from research.turnover_tail_research import OUT as TAIL
from research.factor_census import cache_data
from research.p0_constants import DEFECTS
from research.bounded_grid import run_grid

OUT=Path('reports/iter-v2/stock-trend')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='只买长期均线上方股票可能避开下跌趋势中的反转陷阱，但可能错失强反弹并降低年化，不预设成功。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R19','hypothesis':'unchanged HGB reversal picks may be falling knives;stock-level absolute trend eligibility may separate pullbacks in strongstocks from structurallyweakstocks',
      'prediction':prediction,'signal':'same originalR6 annualpurged HGB27, no retrain;no filter/control,adjustedclose>=trailingMA120,>=trailingMA250;each separately not crossed',
      'timing':'Tclose trend and ranks ->T+1open;belowtrend holdings get invalidrank and canexit nextrebalance,not magicallysame-day;ATR optional original3',
      'space':'3trendmodes×N5/10/30×period5/20×cash100k/1m×ATRoff/3=72;buffer4,95%,originalcosts/capacity,legacyfills',
      'configs':72,'baseline_controls':24,'cumulative_conservative_scenarios':3940,'range':['2018-01-01','2025-12-31'],
      'stop':'do not add trendwindows or thresholds afterresult;all72includingcontrols reported','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R19 · {now}\n假设：强势股回撤可能优于弱势股反弹。\n预测（运行前）：{prediction}\n改动：只增加个股长期均线资格；120／250日分开检验，不交叉、不追加窗口。\n72行含24对照，结果待运行。\n')


def prepare():
    meta,a=load_execution();_,m=cache_data();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);D,N=a['open'].shape
    old=np.load(BASE/'cache/prediction-ranks.npy',mmap_mode='r');close=np.asarray(m['close']);start=meta['start'];orders=np.full((3,D,60),-1,dtype='int16')
    for mode,window in enumerate([0,120,250]):
        allowed=np.ones((D,N),bool) if window==0 else close[start:]>=pd.DataFrame(close).rolling(window,min_periods=window).mean().to_numpy(dtype='float32')[start:]
        rank=np.lib.format.open_memmap(cache/f'ranks-{mode}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        for t in range(D):
            ids=np.flatnonzero((old[t]<32767)&allowed[t]);seq=ids[np.argsort(old[t,ids],kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[mode,t,:min(60,len(seq))]=seq[:60]
        rank.flush()
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'past_only':True})


def configurations():
    return [{'trial_id':i,'model':mode,'model_name':['unfiltered-control','aboveMA120','aboveMA250'][mode],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(mode,n,p,c,at) in enumerate(itertools.product(range(3),[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['model']]
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
       p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R19',3940)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
