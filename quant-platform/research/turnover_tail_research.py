"""R8: frozen turnover buffers and causal ATR/breadth tail-risk controls."""
from __future__ import annotations
import sys
import argparse
import itertools
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.factor_census import cache_data
from research.target_return_research import load_execution,simulate,stats
from research.nonlinear_factor_research import OUT as HGB
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/turnover-tail')
MODES=['none','atr3','breadth50','atr3+breadth50']


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已有预注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R8','hypothesis':'existingHGBforecast has information but turnover30x and tail shocks dominate; larger retention buffers may reduce fee drag, causal ATR/breadth may reduce tail losses',
      'prediction':'turnover buffers should lower tradecount, may dilute forecasts; ATR/breadth may reduce DD while cost/whipsaw can destroy return. No outcome guarantee.',
      'unchanged_model':'R6 fixed annual purgedHGB, no refits/no new tree parameters','evaluation':['2018-01-01','2025-12-31'],
      'stage_A':'buffers2/4/8 only across existing12 base portfolios slots5/10/30×period5/20×cash100k/1m; no marketMA,no volscaling;36 runs,12 baseline duplicates',
      'stage_B':'same36 × risknone/ATR3/breadth50/ATR3+breadth50;144rows includingstageA;no parameterselection betweenlayers',
      'novel_configurations':132,'evaluated_configurations':144,'baseline_duplicates':12,'prior_targetconfigs':2280,'cumulative_unique_configurations':2412,
      'ATR':'true range max(high-low,abs(high-prevclose),abs(low-prevclose)),simplemean20 adjustedcalendarbars;previousclose <=highestobservedclosingmarks sinceentry -3ATR signal then sellnextopen;cannotuse todayhighlow;skip missingATR;no same-day reentry afterATRstop',
      'breadth':'ratio of valid activelytradedobservedA stocks adjustedclose>=theirtrailing20dayMA,pointintime,full20window;less.50=>sellnextopen/no buy;atleast.50=>normal;no thresholdgrid',
      'execution':'R6samehistoricalcapacity,cash,wholelot,Tplus1,topup/trimallcosted,95%max;none7%stop,noportfolio10%stop;50%equityfloorretained;no leverage/no short',
      'target':{'netCAGR':.20,'maxDD':.16},'cost':{'commission_each':.0003,'stamp_sell':.001,'slippage_each':.001},
      'validation':'cost2,minfee5,one-stepbufferneighbors,annual2020..2025 onlyselecttraining2018..prior across144newconfigs inclbaseline,trainDD16/positive/worstyear-10/120closed/12eachyear,Sharpeturnoveridtie;conditionalcumulativePBOandDSR,no cleanfuture',
      'stop':'144full rows;no finerbuffer/no ATRkgrid/no breadththresholds;report failure if needed','defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R8 交易成本与尾部控制

## 审计依据
旧最高17.85%组合年单边换手约30倍，完整平仓均值约0.62%、胜率53.1%，部分个股和2024急跌造成大回撤。不能假设降低成本必然保持收益，但这给出可归因的实验方向。

## 运行前冻结两层
A层只测保留排名缓冲2/4/8：原有5/10/30只×5/20日调仓×10万/100万元，共36行，其中12行为旧R6基线重复，必须逐日收益一致。
B层将同36配置分别配无新增风控、ATR3、市场宽度50%、两者组合，共144行（包含A层，不另算A层为新假设）。132个新配置+12基线，累计独特目标配置2412。模型不改，不重新训练。

ATR20采用真实波幅简单20日均值。仅用昨天收盘与自买入以来已知最高收盘，低于最高收盘−3ATR则今天开盘尝试卖；遇停牌/跌停/历史容量限制仍延后，不用今天最高最低回填昨日信号。触发ATR退出的同一天禁止再买回同一股票。3不是网格参数，固定。
市场宽度为当日有成交并有完整20日均线的观测A股中，收盘>=MA20的比例。昨天低于50%，今天退出/不开仓，反之正常。50%表示多数，不试40/60等边界。

## 保持交易约束与验证
原佣金印花滑点、现金、整手、T+1、历史0.5%参与率和95%目标不变，补仓缩仓都收费；不加杠杆、不做空。50%权益保护保留；16%是实际回测验收门槛，ATR不能保证实盘封顶。
同一144行全报，不在层间看结果再加规则。成本翻倍、最低佣金、邻域、原基线回归、年度只用此前选参、累计检验、分钟抽查均完成。历史2018—2025已经看过，只能作受污染的回溯证据。即使20/16历史达到，也不能称未来确认。
''',encoding='utf-8')


def configurations():
    return [{'trial_id':i,'model_name':'frozenHGB-turnover-tail','slots':n,'period':p,'cash':c,'buffer':b,'risk_mode':mode,'mode_index':MODES.index(mode)}
      for i,(n,p,c,b,mode) in enumerate(itertools.product([5,10,30],[5,20],[100000,1000000],[2,4,8],MODES))]


def prepare():
    meta,a=load_execution();_,m=cache_data();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);start=meta['start']
    c=np.asarray(m['close']);prev=np.vstack([np.full((1,c.shape[1]),np.nan),c[:-1]])
    tr=np.maximum(m['high']-m['low'],np.maximum(np.abs(m['high']-prev),np.abs(m['low']-prev)))
    atr=pd.DataFrame(tr).rolling(20,min_periods=20).mean().to_numpy(dtype='float32')[start:]
    ma=pd.DataFrame(c).rolling(20,min_periods=20).mean().to_numpy(dtype='float32')
    valid=np.isfinite(ma)&(c>0)&(m['vol']>0)
    above=(valid&(c>=ma)).sum(axis=1);den=valid.sum(axis=1)
    breadth=np.divide(above,den,out=np.zeros(len(den)),where=den>0)
    np.save(cache/'atr20.npy',atr);np.save(cache/'breadth.npy',breadth[start:]);np.save(cache/'riskon.npy',breadth[start:]>=.5)
    write_json(OUT/'prepared.json',{'complete':True,'ATRonlypast':True,'breadth_onlypast':True})


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/'cache'
    ranks=np.load(HGB/'cache/prediction-ranks.npy',mmap_mode='r');orders=np.load(HGB/'cache/orders.npy',mmap_mode='r')
    atr=np.load(cache/'atr20.npy',mmap_mode='r');risk=np.load(cache/'riskon.npy',mmap_mode='r')
    weights=np.full(len(a['open']),.95,dtype='float32')
    has_atr=p['mode_index'] in [1,3];has_breadth=p['mode_index'] in [2,3]
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,risk,
      lo,hi,p['slots'],p['period'],int(has_breadth),p['buffer'],mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if has_atr else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];returns=[];closed=[]
    baseline=pd.read_csv(HGB/'trials.csv');baseret=np.load(HGB/'returns.npy',mmap_mode='r');deltas=[]
    for p in configurations():
        z=execute(a,p,lo);ret,nav,exp,turn,ms,_,_,_,_,cc=z;returns.append(ret);closed.append(cc);yr=[]
        for year in range(2018,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(cc[ok].sum())})
        duplicate=p['buffer']==2 and p['risk_mode']=='none'
        if duplicate:
            match=baseline[(baseline.slots==p['slots'])&(baseline.period==p['period'])&(baseline.cash==p['cash'])&(baseline.market==0)&(baseline.vol_target==0)].iloc[0]
            delta=float(np.max(np.abs(ret-baseret[int(match.trial_id)])));assert delta<1e-12;deltas.append(delta)
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),
          'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(turn.mean()*252),
          'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R8','baseline_duplicate':duplicate,'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(returns));np.save(OUT/'closed_daily.npy',np.asarray(closed));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'evaluations':144,'new_configs':132,'baseline_duplicates':12,'all_baselines_max_delta':max(deltas),'cumulative_unique_configs':2412})
    print('R8 COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
