"""R7: fixed HGB predictions plus prespecified risk penalty, no model refit."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json,read_json,digest
from research.factor_census import OUT as CENSUS,cache_data
from research.target_return_research import load_execution,stats
from research.regularized_factor_research import execute as execute_cached
from research.nonlinear_factor_research import OUT as HGB,configurations as hgb_configs
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/risk-adjusted-factor')
PENALTIES=[.25,.5,1.]


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已预注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R7','hypothesis':'rank return forecast alone may overweight volatile names; predicted-rank minus volatility-rank may raise capital efficiency within16%DD',
      'prediction':'penalty may lower DD and raw return;20/16 not guaranteed; do not add finer lambdas',
      'score':'HGBprediction_percentile - lambda*std60_percentile, ranks formed in same signal-day finite-prediction pool',
      'penalties':PENALTIES,'all_other_configs':'same48 R6 portfolios, samepredictor, sameannualpurge, no retraining, same2retentionbuffer',
      'new_configurations':144,'cumulative_target_configurations':2280,'data_eval':['2018-01-01','2025-12-31'],'features_train_only':['2016-01-01','2017-12-31'],
      'execution_risk_cost':'unchanged R6 execution and original fees, no leverage,DD16admission,50%floor;allnew adjusted-target buys/trims costed',
      'validation':'20/16 gate,cost2,minfee5,neighbors,strict annualtrain-only reselect across240new learnedconfigs (48ridge+48HGB+144riskpenalty); cumulativeDSR/PBO2280/10000,minuteaudit',
      'stop':'144only;no refinedriskpenalties,no additional modeltypes this turn;allfailuresretained','sample_contamination':True,'defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R7 预测排名与风险惩罚

R6有预测信息，但17.85%年化伴随33.25%回撤，不达标。本轮不改模型、不改树参数、不重新训练，也不利用测试标签决定权重。只把已年度训练预测秩减去固定风险惩罚：lambda取0.25/0.5/1，风险为截至信号日的60日波动横截面秩。
每个lambda套用R6同48个持仓/调仓/资金/市场/波动控制配置，共144，全报。其他交易规则和成本不变，保留2倍排名缓冲，先前1040等已失败结果不删除。累计目标配置2280。日线容量仍需分钟核对；16%是验收门槛，不是实盘止损保证。
若无20/16合格，不继续细化lambda或再加新模型。最终年度流程仅用此前训练策略收益在240个已冻结学习型配置中选择，不用当年好坏选择model/lambda。所有历史已被看过，没有清洁未来样本，不能宣传确认收益。
''',encoding='utf-8')


def configurations():
    result=[]
    for index,penalty in enumerate(PENALTIES):
        for p in hgb_configs():
            result.append({**p,'trial_id':len(result),'model_name':f'HGB27-riskpenalty{penalty}','penalty':penalty,'penalty_index':index})
    return result


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    old=np.load(HGB/'cache/prediction-ranks.npy',mmap_mode='r');vol=np.load(CENSUS/'cache/std_60.npy',mmap_mode='r')
    orders=np.full((3,D,60),-1,dtype='int16');weights=np.full((3,3,D),.95,dtype='float32')
    ranks=[np.lib.format.open_memmap(cache/f'rank-{j}.npy',mode='w+',dtype='int16',shape=(D,N)) for j in range(3)]
    for r in ranks:r[:]=32767
    history=np.full(m['close'].shape,np.nan,dtype='float32');np.divide(m['close'][1:],m['close'][:-1],out=history[1:],where=(m['close'][1:]>0)&(m['close'][:-1]>0));history[1:]-=1
    for t in range(D):
        ids=np.flatnonzero((old[t]<32767)&np.isfinite(vol[t]));n=len(ids)
        if not n:continue
        pred=1-(old[t,ids]-.5)/n;vr=(rankdata(vol[t,ids])-.5)/n
        for j,penalty in enumerate(PENALTIES):
            order=ids[np.argsort(-(pred-penalty*vr),kind='stable')]
            ranks[j][t,order]=np.arange(1,len(order)+1);orders[j,t,:min(60,len(order))]=order[:60]
            absolute=meta['start']+t
            for k,count in enumerate([5,10,30]):
                z=history[absolute-59:absolute+1,order[:count]];cc=np.isfinite(z).sum(axis=1)
                basket=np.divide(np.nansum(z,axis=1),cc,out=np.full(60,np.nan),where=cc>0);sigma=np.nanstd(basket,ddof=1)*np.sqrt(252)
                weights[j,k,t]=min(.95,.12/sigma) if np.isfinite(sigma) and sigma>0 else 0.
    for r in ranks:r.flush()
    np.save(cache/'orders.npy',orders);np.save(cache/'weights.npy',weights);write_json(OUT/'prepared.json',{'complete':True,'prediction_models_refit':0,'penalties':PENALTIES})


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    from research.target_return_research import simulate
    hi=len(a['open']) if hi is None else hi;cache=OUT/'cache';j=p['penalty_index']
    rank=np.load(cache/f'rank-{j}.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')[j]
    weights=np.load(cache/'weights.npy',mmap_mode='r')[j,[5,10,30].index(p['slots'])] if p['vol_target'] else np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],p['market'],2,mult,float(p['cash']),record,False,minfee,weights,True)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(d[:4]) for d in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);ret,nav,ex,to,ms,_,_,_,_,closed=z;rr.append(ret);cc.append(closed);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),
          'capacity_events':int(ms[4]),'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(ex.mean()),
          'annual_turnover':float(to.mean()*252),'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R7','eval_start':'2018-01-01',
          'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'new_configs':144,'cumulative_target_configs':2280,'models_refit':0})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
