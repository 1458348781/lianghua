"""R9: high-water-mark drawdown budget, cash-only CPPI-style sizing."""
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
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.nonlinear_factor_research import OUT as HGB
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/drawdown-budget')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已有预注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R9','hypothesis':'R8canexceed20butDD29;causalratchetingdrawdownbudgetmaypreserveupsidewhiletrimmingtailriskwithoutleverage',
      'prediction':'DD may improve at cost of CAGR;floor may be breached by gaps/limit/suspension/participationconstraints;no guarantee20/16',
      'risk_budget':.16,'CPPI_formula':'floor=.84*previous observed equity highwater;weight=min(.95,m*max(0,previouscloseequity-floor)/previouscloseequity);m6/8/10;onlycash,noborrow,noshort',
      'execution':'risk reduction every next open,not onlyrebalancedays;onlypriorclosingNAV/HWM drives target;buy/topup only scheduledrebalance;alltradecostsandhistoricalcapacityunchanged;nopeakreset',
      'space':'same36 R8baseportfolios (N5/10/30,period5/20,cash100k/1m,buffer2/4/8) × ATRoff/on3 × CPPI6/8/10',
      'new_configs':216,'prior_unique_target_configs':2412,'cumulative_unique_target_configs':2628,
      'target':{'netCAGR':.20,'maxDD':.16},'eval':['2018-01-01','2025-12-31'],'model':'samefixedR6annualHGB,no retraining/no modeltuning',
      'no_breadth_filter':'R8breadthalltimefilterreducededge;R9testsdrawdownadaptiveallocationinstead,notchangingthresholds',
      'validation':'cost2,minfee5,neighborCPPIandbuffer,annualtrain-only2020..2025,CPIIfloorbreachaudit,drawdownaudit,minuteaudit,multiplicitycumulative2628/10000',
      'stop':'216exact full grid;noafterresultDDthresholdchange,no extra multipliers','future_confirmed':False,'defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R9 16%回撤预算与现金风险缓冲

R8首次得到21.59%净年化，但回撤29.49%不合格。新轮只改变账户级仓位风险预算，保持R8固定HGB预测、股票池与成本。风险预算固定16%，不能为让组合过关改成20/30%。

每天用昨天权益E、历史已知权益高点H，计算风险底线0.84H、现金缓冲E−0.84H，股票目标权重min(95%,m×max(0,E−0.84H)/E)，m只取6/8/10。所谓m不是融资杠杆倍数，股票权重始终<=95%，现金>=0。高水位从不重置。
对已有仓位，下一交易日开盘每天尝试减至风险目标；加仓仍只在原定5/20日调仓时执行。每笔减仓同样受卖出限制、停牌、历史参与率与费用约束；新股不当天卖。若跳空跌停导致穿越底线，必须照实记失败，不能把权益裁剪到84%。

36个原组合（5/10/30只、5/20日、10万/100万、缓冲2/4/8）×ATR无/3倍×m6/8/10=216个新组合，全跑不抽样。累计独特目标配置2628。模型不重训，不新增因子、不调树。
预测回撤可能降低，也可能因锁定亏损、空仓错过修复而损失收益；不保证20/16同时达到。费用翻倍、最低佣金、邻域、年度历史选参、分钟容量和累计检验完整报告。历史已污染，任何历史达标只算待未来验证。
''',encoding='utf-8')


def configurations():
    return [{'trial_id':i,'model_name':'frozenHGB-CPPIbudget','slots':n,'period':p,'cash':c,'buffer':b,'atr_on':atr,'cppi_multiplier':m}
       for i,(n,p,c,b,atr,m) in enumerate(itertools.product([5,10,30],[5,20],[100000,1000000],[2,4,8],[0,1],[6,8,10]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    ranks=np.load(HGB/'cache/prediction-ranks.npy',mmap_mode='r');orders=np.load(HGB/'cache/orders.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,a['risk_on'],
       lo,hi,p['slots'],p['period'],0,p['buffer'],mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,float(p['cppi_multiplier']),.16,True)


def run():
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];returns=[];closed=[]
    for p in configurations():
        z=execute(a,p,lo);ret,nav,exp,turn,ms,_,_,_,_,cc=z;returns.append(ret);closed.append(cc);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(cc[ok].sum())})
        equity=np.r_[p['cash'],nav];dd=equity/np.maximum.accumulate(equity)-1
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),
          'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(turn.mean()*252),
          'floor_breach_days':int((dd<-.16).sum()),'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R9',
          'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
        if (p['trial_id']+1)%72==0:print('R9',p['trial_id']+1,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(returns));np.save(OUT/'closed_daily.npy',np.asarray(closed));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'newconfigs':216,'cumulative_unique_configs':2628})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
