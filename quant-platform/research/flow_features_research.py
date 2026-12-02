"""R30: fixed cash-flow and path-efficiency information block, no window search."""
from __future__ import annotations
import argparse,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json
from research.factor_census import cache_data
from research.regularized_factor_research import OUT as LINEAR
from research.nonlinear_factor_research import prepare as fit
from research.target_return_research import load_execution,simulate
from research.turnover_tail_research import OUT as TAIL
from research.bounded_grid import run_grid
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/flow-features')
NAMES=['ret_logamountchange_corr20','signed_amount_share20','range_location_moneyflow20','trend_efficiency20','downside_square_share20','amount_cv20','overnight_intraday_corr20','return_autocorr20']


def flow_features(op,hi,lo,cl,amount):
    c=pd.DataFrame(cl);o=pd.DataFrame(op);h=pd.DataFrame(hi);l=pd.DataFrame(lo);a=pd.DataFrame(amount)
    prev=c.shift();ret=c/prev-1;night=o/prev-1;day=c/o-1
    denom=a.rolling(20).sum();logchange=np.log(a.where(a>0)).diff();range_=h-l
    location=((2*c-h-l)/range_.where(range_>0)).where(range_>0,0.)
    square=(ret**2).rolling(20).sum()
    return {'ret_logamountchange_corr20':ret.rolling(20).corr(logchange),
      'signed_amount_share20':(np.sign(ret)*a).rolling(20).sum()/denom,
      'range_location_moneyflow20':(location*a).rolling(20).sum()/denom,
      'trend_efficiency20':(c/c.shift(20)-1)/ret.abs().rolling(20).sum(),
      'downside_square_share20':(ret.clip(upper=0)**2).rolling(20).sum()/square,
      'amount_cv20':a.rolling(20).std()/a.rolling(20).mean(),
      'overnight_intraday_corr20':night.rolling(20).corr(day),
      'return_autocorr20':ret.rolling(20).corr(ret.shift())}


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='资金流向代理与趋势效率可能区分相同反转幅度背后的供求，但不等于真实订单流或机构持仓；未必能在费用后增加收益。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R30','hypothesis':'marginal dailyreturn/amountfeatures miss price-flow coordination and path-efficiency;fixedadditionalblock may improve ranking beyond original27',
      'prediction':prediction,'features':NAMES,'window':'all20observedcalendar tradingdays,fullvalidwindows,no tuning',
      'formulas':['corr(ret,delta log amount)','sum(sign ret * amount)/sumamount','sum((2close-high-low)/(high-low)*amount)/sumamount;zerorange location0',
       '(close/close20-1)/sumabsret','sumnegative_ret_squared/sumret_squared','stdamount/meanamount','corr(open/prevadjclose-1,close/open-1)','corr(ret,lag1ret)'],
      'data':'adjustedOHLC,currentcashamount,signalTonly;flowproxiesnotactualorderflow;amountratherrawsharesavoidsstocksplitsmechanicalsharevolumeshift',
      'control':'original27andaugmented35bothretrainedonsamefinite35pool;currentdaynewfeaturespercentileranked;allwindows/costunchanged',
      'training':'fixed7leafHGB20daycloseforwardrank,annualexpanding2016..prior,purge21,originaldailyweights',
      'space':'2featuresets×N5/10/30×period5/20×cash100k/1m×ATRoff/3=48;buffer4,95%,originalcost/capacity/legacyfills/T+1',
      'configs':48,'cumulative_conservative_scenarios':4978,'range':['2018-01-01','2025-12-31'],
      'stop':'no factorablation/sign/windowselection afterresult;all8asfixedblock','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R30 · {now}\n假设：价量协同、资金流向代理和趋势效率提供原因子以外的信息。\n预测（运行前）：{prediction}\n改动：固定8特征作为整体加入；原27和增强35使用同池重训；48行，不挑因子和窗口。\n')


def prepare():
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if not (OUT/'features-ready.json').exists():
        meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;old=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r').copy()
        raw=flow_features(m['open'],m['high'],m['low'],m['close'],m['amount']);new=[raw[name].to_numpy(dtype='float32')[meta['start']:] for name in NAMES]
        for x in new:valid&=np.isfinite(x)
        cube=np.lib.format.open_memmap(cache/'rank-features.npy',mode='w+',dtype='float32',shape=(D,N,35));cube[:,:,:27]=old;cube[:,:,27:]=np.nan
        for t in range(D):
            ids=np.flatnonzero(valid[t]);n=len(ids)
            if n:
                for j,x in enumerate(new):cube[t,ids,27+j]=(rankdata(x[t,ids])-.5)/n-.5
        cube.flush();np.save(cache/'valid.npy',valid);write_json(OUT/'features-ready.json',{'complete':True,'features':35,'new_invalid_count':int((np.load(LINEAR/'cache/valid.npy')&~valid).sum())})
        del raw,new,cube
    for model in [0,1]:
        folder=OUT/('augmented' if model else 'matched')
        if not (folder/'prepared.json').exists():fit(out=folder,negative_control=False,feature_cache=cache,feature_count=None if model else 27)
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':16,'same_pool':True})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'flow35' if m else 'matched27-control','slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,n,p,c,at) in enumerate(itertools.product([0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/('augmented' if p['model'] else 'matched')/'cache';rank=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    run_grid(OUT,configurations(),execute,'R30',4978)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
