"""R13: causal price-correlation diversification of an unchanged predictor."""
from __future__ import annotations
import argparse
import itertools
import sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,read_json,digest
from research.factor_census import cache_data
from research.nonlinear_factor_research import OUT as HGB
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/correlation-diversification')


def greedy_diverse(correlation,count,penalty):
    n=len(correlation);quality=1-np.arange(n)/max(n,1)
    selected=[]
    for k in range(min(count,n)):
        redundancy=np.maximum(correlation[:,selected],0).mean(axis=1) if selected else np.zeros(n)
        score=quality-penalty*redundancy
        if selected:score[selected]=-np.inf
        selected.append(int(np.argmax(score)))
    return np.asarray(selected,int)


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R13','goal':{'netCAGR':.30,'DD':.20},
      'hypothesis':'top forecast stocks may share price risk;correlation-aware greedy selection can reduce common exposure without uniform cash deleveraging',
      'prediction':'correlation may help diversity but unstable during crashes;return may decline;not assumedindustryneutral',
      'predictor':'samefrozenR6annualHGB,no retraining','pool':'top60predictedatTclose','correlation':'trailing60adjustedclose daily returns,prior-onlycarriedmarks forhalts,offdiag shrink50%towardzero;zero variance treated unknowncorr1',
      'selection':'quality=1-(candidate_rank0)/60;greedy maximizequality-.5*meanpositivecorrelationtoselected;fixedpenalty.5vs0baseline,no lambda grid',
      'space':'selectionbaseline/diverse×N5/10/30×cash100k/1m×ATRoff/on3=24;period5,buffer4,95%equalweight,originalfees/capacity/Tplus1/conservative sell',
      'new_scenarios':24,'prior_conservative_scenarios':3180,'cumulative_conservative_scenarios':3204,
      'primary_eval':['2018-01-01','2025-12-31'],'independence':'baseline and diversified paired;no globalfuturecorrelation or industry classification',
      'validation':'cost2,minfee5,annualtrain-onlyselectionDD20positive120closed12eachyear,minuteaudit,conditionalDSR/PBO;priorhistorycontaminated',
      'stop':'24only,notune correlation horizon/shrink/penaltyafteroutcome','defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R13 价格相关性分散选股

目标仍为净年化30%以上、最大回撤20%以内。预测模型保持原R6年度HGB不变，不新增拟合。只在信号日top60预测股票中比较原顺序与相关性分散：质量分1−候选名次/60，逐只最大化质量−0.5×与已选股的平均正相关。相关仅用过去60日复权收益，非未来全样本；向零收缩50%，固定不调。
没有历史行业分类，所以只称价格相关性分散，不称行业中性。停牌风险估计用当时已有最后报价延续，可能低估复牌跳空，须披露；若波动为0，视未知高相关而非免费分散。
原序/分散×5/10/30只×10万/100万×ATR无/3=24。5日调仓、缓冲4、95%目标、等权，原费用与历史量能限制不变；保守跌4.8%卖出限制继续保留。新股票只在信号后的下一交易日开盘买，不当天卖。
只置换top60前缀，其他股票排名不变，保留持仓逻辑可复现。基线选择必须重现原顺序；全部24行保存，若失败继续新机制，不细化相关门槛。历史已经看过，不把结果称清洁OOS或实盘确认。
''',encoding='utf-8')


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    old=np.load(HGB/'cache/prediction-ranks.npy',mmap_mode='r');pool=np.load(HGB/'cache/orders.npy',mmap_mode='r')
    marks=pd.DataFrame(np.asarray(m['close'])).ffill().to_numpy(dtype='float32');ret=np.full(marks.shape,np.nan,dtype='float32')
    np.divide(marks[1:],marks[:-1],out=ret[1:],where=(marks[1:]>0)&(marks[:-1]>0));ret[1:]-=1
    orders=np.full((2,3,D,60),-1,dtype='int16')
    for policy in [0,1]:
        for j,count in enumerate([5,10,30]):
            r=np.lib.format.open_memmap(cache/f'ranks-p{policy}-n{count}.npy',mode='w+',dtype='int16',shape=(D,N));r[:]=old
            for t in range(D):
                ids=pool[t];ids=ids[ids>=0]
                if not len(ids):continue
                if policy:
                    absolute=meta['start']+t;h=np.nan_to_num(ret[absolute-59:absolute+1,ids],nan=0.).astype(float)
                    h-=h.mean(axis=0);sd=np.sqrt((h*h).sum(axis=0));valid=sd>1e-10
                    z=np.divide(h,sd,out=np.zeros_like(h),where=valid[None,:]);corr=(z.T@z)*.5;np.fill_diagonal(corr,1.)
                    corr[~valid,:]=1.;corr[:,~valid]=1.
                    chosen=greedy_diverse(corr,count,.5)
                    remaining=np.array([k for k in range(len(ids)) if k not in set(chosen)],int);permutation=np.r_[chosen,remaining]
                else:permutation=np.arange(len(ids))
                sequence=ids[permutation];r[t,sequence]=np.arange(1,len(sequence)+1);orders[policy,j,t,:len(sequence)]=sequence
            r.flush();print('R13ranks',policy,count,flush=True)
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'baseline_is_original_prefix':True})


def configurations():
    return [{'trial_id':i,'model_name':'HGB-price-correlation','policy':p,'slots':n,'cash':c,'atr_on':atr,'period':5,'buffer':4}
      for i,(p,n,c,atr) in enumerate(itertools.product([0,1],[5,10,30],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/'cache';j=[5,10,30].index(p['slots'])
    ranks=np.load(cache/f'ranks-p{p["policy"]}-n{p["slots"]}.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')[p['policy'],j]
    weights=np.full(len(a['open']),.95,dtype='float32');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,a['risk_on'],lo,hi,p['slots'],5,0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    legacy=pd.read_csv(TAIL/'trials.csv');old=np.load(TAIL/'returns.npy',mmap_mode='r');deltas=[]
    for p in configurations():
        z=execute(a,p,lo);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        if p['policy']==0:
            mode='atr3' if p['atr_on'] else 'none';row=legacy[(legacy.slots==p['slots'])&(legacy.period==5)&(legacy.cash==p['cash'])&(legacy.buffer==4)&(legacy.risk_mode==mode)].iloc[0]
            delta=float(np.max(np.abs(r-old[int(row.trial_id)])));assert delta<1e-12;deltas.append(delta)
        for year in range(2018,2026):
            ok=years==year;s=stats(r[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),'bankrupt':bool(ms[7]),
          'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R13','baseline_duplicate':p['policy']==0,
          'params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'evaluations':24,'baseline_repeats':12,'max_baseline_delta':max(deltas),'cumulative_conservative_scenarios':3204})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
