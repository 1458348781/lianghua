"""R22: replace an arbitrary pool liquidity floor with actual order participation."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import rankdata
from research.common import write_json
from research.factor_census import cache_data,FACTORS,OUT as CENSUS
from research.nonlinear_factor_research import OUT as BASE,prepare as fit
from research.target_return_research import load_execution,simulate
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/capacity-universe')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='2000万元成交额硬池门槛可能排除了低关注度信息；取消它后，实际历史参与率与整手规则仍可能使资金无法投入，收益未必改善。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R22','hypothesis':'fixed pool20mliquidityfloor can hide lowattention alpha even where small cash orders meet actualcapacity;test removing poolfloor without weakeningorderconstraints',
      'prediction':prediction,'change':'only pool floor20m vsno fixedfloor;age250,rawprice3..500,noSTAR/BJ,activeT,all27finite,positive finite prior20amount/volume retained;featuresreranked within ownpool',
      'execution':'same orders <=.5% prior20meanamount AND volume,100shares,cashno borrowing,openinggap -4..4%,legacy4.8sellblock;not assume fullinvestment inilliquid stocks',
      'training':'same annualexpandingpurged20dayrank HGB7;oldpooloriginalforecasts are control;expandedpool eightannualfits,no feature/loss/hyperparameter change',
      'space':'2pools×N5/10/30×period5/20×cash100k/1m×ATRoff/3=48;buffer4,95%target,feesunchanged',
      'configs':48,'baseline_controls':24,'cumulative_conservative_scenarios':4072,'range':['2018-01-01','2025-12-31'],
      'risk':'lessliquid pool subjectto delist survivorship and auctioncapacity uncertainty;not claim microcap alpha tradable without audit',
      'stop':'no testingalternative monetary floors afteroutcome;only20mvsnone','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R22 · {now}\n假设：固定股票池成交额门槛可能遮挡低关注度信息。\n预测（运行前）：{prediction}\n改动：只取消股票池2000万元门槛；每笔历史0.5%参与率、现金与整手限制完全保留。\n48行含24旧对照，结果待运行；低流动性不等于可成交alpha。\n')


def prepare():
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if not (OUT/'features-ready.json').exists():
        meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;start=meta['start'];allowed=np.array([not s.startswith(('688','689')) and not s.endswith('.BJ') for s in meta['symbols']])
        valid=(m['age'][start:]>=250)&(a['raw_open']>=3)&(a['raw_open']<=500)&(m['vol'][start:]>0)&np.isfinite(a['amount20'])&(a['amount20']>0)&np.isfinite(a['volume20'])&(a['volume20']>0)&allowed[None,:]
        fs=[np.load(CENSUS/'cache'/(name+'.npy'),mmap_mode='r') for name in FACTORS]
        for x in fs:valid&=np.isfinite(x)
        cube=np.lib.format.open_memmap(cache/'rank-features.npy',mode='w+',dtype='float32',shape=(D,N,27));cube[:]=np.nan
        for t in range(D):
            ids=np.flatnonzero(valid[t]);n=len(ids)
            if n:
                for j,x in enumerate(fs):cube[t,ids,j]=(rankdata(x[t,ids])-.5)/n-.5
        cube.flush();np.save(cache/'valid.npy',valid);write_json(OUT/'features-ready.json',{'complete':True,'mean_eligible':float(valid.sum(axis=1).mean())})
    if not (OUT/'expanded/prepared.json').exists():fit(out=OUT/'expanded',negative_control=False,feature_cache=cache)
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':8,'actualcapacity_unchanged':True})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'capacity-only-pool' if m else 'old20m-floor-control','slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,n,p,c,at) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=BASE/'cache' if p['model']==0 else OUT/'expanded/cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R22',4072)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
