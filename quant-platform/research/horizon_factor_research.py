"""R11: prediction targets aligned to open-to-open holding periods, no tree tuning."""
from __future__ import annotations
import argparse
import itertools
import sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,read_json,digest
from research.target_return_research import load_execution,simulate,stats
from research.nonlinear_factor_research import prepare as prepare_HGB,MODEL
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/horizon-alignment')


def open_to_open_labels(meta,m,horizon):
    start=meta['start'];D,N=meta['shape'];count=D-start-horizon-1
    x=m['open'][start+1:start+1+count];y=m['open'][start+1+horizon:start+1+horizon+count]
    valid=(x>0)&(y>0)&(m['vol'][start+1:start+1+count]>0)&(m['vol'][start+1+horizon:start+1+horizon+count]>0)
    result=np.full((D-start,N),np.nan,dtype='float32');np.divide(y,x,out=result[:count],where=valid);result[:count]-=1;result[:count][~valid]=np.nan
    return result


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已预注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R11','human_target':{'netCAGR':.30,'maxDD':.20},
      'hypothesis':'existingHGBlearns20dayopen-close ranks but highestportfolio often exits5dayslateratopen;alignfixedpredictiontargettoactual5/10sessionopenexit',
      'prediction':'alignment may improve temporal relevance, but shorter labels noisier and turnovercost may dominate;30/20unlikelywithoutstrongfresh evidence',
      'horizons':[5,10],'label':'adjusted open atsignalT+1 -> adjustedopen atT+1+h; no same-day exits',
      'model':MODEL,'tree_hyperparameters_unchanged':True,'features':'same27crosssectionalranks,2016-2017initialtrain,annualpurged2018..2025;trainingexit strictly beforepredictionyear',
      'space':'h5/10 ×N5/10/30 ×cash100k/1m ×buffer2/4/8 ×ATRoff/on3 ×CPPIoff/on8budget20;rebalanceperiod=h,nomarketfilter',
      'new_configurations':144,'prior_conservative_evaluations':2988,'cumulative_conservative_evaluations':3132,
      'execution':'primary legacyconservative4.8%sellblock,notR10optimisticchanges;cash95max,wholelots,Tplus1,history20participation*.005,originalfees;alltopups/trimscharged',
      'CPPI':'onlyoptional risk-sizer,maxstock95%,m8,floor.8*highwaterdailypriorNAV;notleverage,notguaranteedDD20',
      'validation':'cost2,minfee5,neighborbuffer,annualtrain-only2020..2025chooseR11onlyfromprior2018..year-1CAGRpositive/DD20/worstyear-10/120closed/12eachyear;DSR3132/10000,conditionalPBO,minuteaudit;no cleanfuture',
      'stop':'exact144,no otherhorizon/treehyperparams/tighterlambda after results','history_contaminated':True,'defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R11 预测期限与实际持有匹配

用户新目标是净年化>=30%、最大回撤<=20%，旧20/16不混报。R10执行边界敏感性没有显著改善，不能靠放松卖出假设创造alpha。本轮主结果继续采用旧保守卖出撮合。

已有HGB学习20日开盘到收盘收益秩，但最高组合每5日开盘调仓，预测目标与实际持有有错配。本轮仅改变目标：T+1开盘到T+1+h开盘，h固定5/10，与调仓周期相同。所有27因子、浅层树参数、年度前推训练和标签purge保持；不调树深度/学习率。
2016—2017训练，2018—2025评估，包含熊市。每年拟合时最后训练退出必须早于预测年首交易日。标签只在训练阶段按已到期数据构造，预测不按未来可见性筛股票。
2期限×3持仓数×2资金×3缓冲×2ATR×2风险仓位=144组；风险仓位只取无缩仓/高水位80%底线m8，最高股票权重95%、无融资杠杆。原费用/容量/T+1保留。变更成20%风险预算来自用户明确要求。
年度选参仅用此前策略收益，历史已经多次看过，不称清洁样本外。成本、最低佣金、邻域、累计检验和成交量核对完整保存。144组后停止，不因未达30而追加期限。
''',encoding='utf-8')


def configurations():
    return [{'trial_id':i,'model_name':f'HGB-open-open{h}','horizon':h,'period':h,'slots':n,'cash':c,'buffer':b,'atr_on':atr,'budget_on':budget}
       for i,(h,n,c,b,atr,budget) in enumerate(itertools.product([5,10],[5,10,30],[100000,1000000],[2,4,8],[0,1],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/f'h{p["horizon"]}'/'cache'
    ranks=np.load(cache/'prediction-ranks.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,a['risk_on'],
       lo,hi,p['slots'],p['period'],0,p['buffer'],mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,8. if p['budget_on'] else 0.,.20,bool(p['budget_on']))


def run():
    for h in [5,10]:
        folder=OUT/f'h{h}'
        if not (folder/'prepared.json').exists():prepare_HGB(out=folder,horizon=h,open_exit=True,negative_control=False)
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);ret,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(ret);cc.append(closed);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),
          'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R11','params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'new_configs':144,'cumulative_conservative_evaluations':3132,'target':'30/20'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
