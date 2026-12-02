"""R10: explicit alternate execution-boundary scenario, never infer historical ST labels."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.target_return_research import load_execution,simulate,stats
from research.nonlinear_factor_research import OUT as HGB
from research.turnover_tail_research import OUT as TAIL,configurations as tailconfigs
from research.drawdown_budget_research import configurations as budgetconfigs
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/quote-boundary')


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已预注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R10','human_target_change':'user往年化30以上回撤20以内努力',
      'prior_goal':{'netCAGR':.20,'DD':.16},'goal':{'netCAGR':.30,'DD':.20},
      'hypothesis':'legacyallstock-4.8%sellblock may defer genuine ordinary-stock exits and worsen tailrisk; price-boundary consistency may be a more accurate scenario, not a known-alpha improvement',
      'prediction':'could improve or worsen returns; fewer deferals not guarantee; do not present higher assumption return as signal alpha',
      'space':'same144 R8and216 R9configurations, unchangedmodel/risk/cost/cash;only change sell matching profile;360scenario runs',
      'execution_scenario':'ordinarynormal10%lower;ChiNextafter2020-08-24normal20%;roundhalfup0.01;skipopen<=normal lower+.005;main/pre-reformChi also skip possible5%lower±.005;a validprintstrictlybelow5%lower but above10%lower contradicts5%locking,allow sellestimate;not STstatus reconstruction',
      'source_assumptions':'pre_close and observedopen are reliable; aged250noSTARnoBJ;specialresumption/nolimitdaysunknown=>remainblockedifbelowstandardnormal lower;notexacthistoricalrulesfullreconstruction',
      'Tplus1_cash_capacity':'samepreviousclose signals/cash/wholelots/history20participationandfees;quoteusedonlyexecutionmatching,notfeature;auctionfillnotcertified',
      'new_execution_scenarios':360,'conservative_cumulative_evaluations':2988,
      'validation':'matchedlegacycurves preserved;targetedminuteaudits of newlyallowedsells,cost2,minfee5,annualtrain-only selection,DSR/PBOandfuturecaveats;allfailuresreport',
      'stop':'360exact;no alterthresholdsafterrun','defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R10 卖出交易边界敏感性与新目标

用户将目标明确改为净年化>=30%、最大回撤<=20%。旧20/16结果保留，不能混报。新目标并非助手因结果不好自行放宽，记录在frozen.json。

本轮不调模型、不改费用，不改变R8/R9的360个策略规则，只对卖出撮合的保守代理做配对敏感性。旧模型所有开盘跌4.8%以上都拒卖，会把正常股票跌6%/7%也挡住。新情景仅检查已知前收、板块及实际开盘价是否与可交易价格区间一致：正常10%跌停附近及以下拒卖；可能5%跌停价±半分钱也拒卖。真实有效报价低于5%限价而高于正常10%限价，不能同时是5%锁板，允许估计卖出。创业板2020-08-24后按已知20%限价，但不声称重建了历史ST状态。
这依赖源pre_close/open正确，对特殊无涨跌幅限制、退市整理、除权参考价异常未完整覆盖；不能把执行情景提高的收益称因子alpha。买入限制、容量、费用、资金和T+1均保留，所有旧曲线不改。新允许的卖出必须定向核对分钟价格/量，行情有成交仍不等于自己在竞价队列能成交。
精确执行144+216=360情景，不追加更细限制；作为额外的研究自由度保守计入累计2988。若目标未通过照实报告，不更改风险参数或假称已剔ST。
''',encoding='utf-8')


def configurations():
    result=[]
    for source,pp in [('R8',tailconfigs()),('R9',budgetconfigs())]:
        for p in pp:
            result.append({**p,'source_trial_id':p['trial_id'],'source_round':source,'trial_id':len(result),'model_name':'HGB-quote-boundary-scenario'})
    return result


def prepare(meta,a):
    dates=np.array(meta['calendar'][meta['start']:]);pre=a['pre_close'];D,N=pre.shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    band=np.full((D,N),.1,dtype='float32');chi=np.array([s.startswith(('300','301')) for s in meta['symbols']])
    for t in range(D):
        if dates[t]>='2020-08-24':band[t,chi]=.2
    normal=np.floor(np.round(pre*(1-band)*100,5)+.5)/100
    possible=np.floor(np.round(pre*.95*100,5)+.5)/100
    possible[band>.15]=np.nan
    np.save(cache/'lower-normal.npy',normal.astype('float32'));np.save(cache/'lower-possibleST.npy',possible.astype('float32'))
    write_json(OUT/'prepared.json',{'complete':True,'uses_current_preclose_and_calendar_only':True,'does_not_create_ST_labels':True})


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/'cache'
    ranks=np.load(HGB/'cache/prediction-ranks.npy',mmap_mode='r');orders=np.load(HGB/'cache/orders.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    normal=np.load(cache/'lower-normal.npy',mmap_mode='r');possible=np.load(cache/'lower-possibleST.npy',mmap_mode='r')
    if p['source_round']=='R8':
        has_atr=p['mode_index'] in [1,3];breadth=p['mode_index'] in [2,3];risk=np.load(TAIL/'cache/riskon.npy',mmap_mode='r');m=0.;daily=False
    else:has_atr=bool(p['atr_on']);breadth=False;risk=a['risk_on'];m=float(p['cppi_multiplier']);daily=True
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,risk,
      lo,hi,p['slots'],p['period'],int(breadth),p['buffer'],mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if has_atr else 0.,m,.16,daily,normal,possible)


def run():
    meta,a=load_execution()
    if not (OUT/'prepared.json').exists():prepare(meta,a)
    calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    old8=pd.read_csv(TAIL/'trials.csv');old9=pd.read_csv('reports/iter-v2/drawdown-budget/trials.csv')
    for p in configurations():
        z=execute(a,p,lo);ret,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(ret);cc.append(closed);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        old=(old8 if p['source_round']=='R8' else old9).iloc[p['source_trial_id']]
        rows.append({**p,**stats(ret),'legacy_cagr':float(old.cagr),'legacy_drawdown':float(old.drawdown),'closed_holdings':int(ms[0]),'worst_trade':ms[1],
          'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),
          'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R10','params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
        if (p['trial_id']+1)%120==0:print('R10',p['trial_id']+1,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'execution_scenarios':360,'conservative_cumulative_evaluations':2988,'new_human_target':'30/20'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
