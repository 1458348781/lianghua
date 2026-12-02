"""R23: fixed inverse-volatility budgets versus equal cash per holding."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.common import write_json
from research.target_return_research import simulate,load_execution
from research.nonlinear_factor_research import OUT as BASE
from research.adaptive_window_research import OUT as ROLL
from research.factor_census import OUT as CENSUS
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/inverse-vol')


def capped_inverse_vol(sigma,cap):
    inv=np.divide(1.,sigma,out=np.zeros(len(sigma),float),where=np.isfinite(sigma)&(sigma>0));weights=np.zeros(len(inv));free=inv>0
    while free.any():
        proposal=inv[free]/inv[free].sum()*(1-weights.sum());above=proposal>cap
        ids=np.flatnonzero(free)
        if not above.any():weights[ids]=proposal;break
        weights[ids[above]]=cap;free[ids[above]]=False
    return weights


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='个股逆波动分配可能降低高波动尾部贡献，但也可能稀释收益；保留等金额对照，不用结果调波动窗口和上限。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R23','hypothesis':'equalcash slots can concentrate volatility in a few stocks;fixed inversevol budgets may improve risk-return independentlyof forecasting',
      'prediction':prediction,'sources':'originalexpandingHGB and R17rolling3year20closeHGB,unchangedranks',
      'weighting':'equalcash vs inversecausalstd60;normalize inversevol across currenttopN,capeach2/N viawaterfill;retainedbufferstocks get inversevol entitlement relative same topNnormalizer capped2/N',
      'cash_semantics':'bufferretained names can make intendedentitlement sum>1;actual orders cashlimited sequentially,never borrow;may leavecash;not exactequalrisk/covarianceneutral',
      'space':'2forecasts×2weightings×N5/10/30×period5/20×cash100k/1m×ATRoff/3=96;buffer4,95%target,originalfees/capacity/legacyfills',
      'configs':96,'baseline_controls':48,'cumulative_conservative_scenarios':4168,'range':['2018-01-01','2025-12-31'],
      'stop':'no testingotherstdwindows/caps afterresults;allrowsreported','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R23 · {now}\n假设：等金额持仓会让高波动股主导风险。\n预测（运行前）：{prediction}\n改动：只改个股资金分配，60日波动与2/N上限固定，不拟合权重。96行含48对照，结果待运行。\n')


def sources(model):
    if model==0:return BASE/'cache/prediction-ranks.npy',BASE/'cache/orders.npy'
    return ROLL/'rolling/cache/prediction-ranks.npy',ROLL/'rolling/cache/orders.npy'


def prepare():
    meta,a=load_execution();D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);sigma=np.load(CENSUS/'cache/std_60.npy',mmap_mode='r')
    for model in [0,1]:
        ranks_path,order_path=sources(model);orders=np.load(order_path,mmap_mode='r');ranks=np.load(ranks_path,mmap_mode='r')
        for count in [5,10,30]:
            allocation=np.lib.format.open_memmap(cache/f'alloc-{model}-{count}.npy',mode='w+',dtype='float32',shape=(D,N));allocation[:]=0
            for t in range(D):
                ids=orders[t,:count];ids=ids[ids>=0]
                if not len(ids):continue
                vol=sigma[t,ids];w=capped_inverse_vol(vol,2/count);uncapped=(w<2/count-1e-8)&(w>0)
                # The waterfill multiplier is inferred only from uncapped members.
                if uncapped.any():normalizer=float(np.median(w[uncapped]*vol[uncapped]))
                else:normalizer=float(1/np.sum(1/vol))
                valid=(ranks[t]<32767)&np.isfinite(sigma[t])&(sigma[t]>0)
                allocation[t,valid]=np.minimum(2/count,normalizer/sigma[t,valid]);allocation[t,ids]=w
            allocation.flush()
    write_json(OUT/'prepared.json',{'complete':True,'causal':True})


def configurations():
    return [{'trial_id':i,'model':m,'weighting':w,'model_name':('rolling3' if m else 'expanding')+('-inversevol' if w else '-equalcontrol'),'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,w,n,p,c,at) in enumerate(itertools.product([0,1],[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rp,op=sources(p['model']);rank=np.load(rp,mmap_mode='r');orders=np.load(op,mmap_mode='r')
    allocation=np.load(OUT/f'cache/alloc-{p["model"]}-{p["slots"]}.npy',mmap_mode='r') if p['weighting'] else None
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,0.,.2,False,None,None,None,0,0,allocation)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R23',4168)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
