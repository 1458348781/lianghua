"""R4: bounded faster/concentrated trend with causal volatility sizing."""
from __future__ import annotations
import sys
import argparse
import itertools
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json,read_json,digest
from research.factor_census import OUT as CENSUS,cache_data
from research.target_return_research import OUT as R1,load_execution,simulate,stats
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/trend20')
NAMES=['trend20','trend60','trend120','trend60+near_high250']


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('本轮已有预注册')
    spec={'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R4','target_net_cagr':.20,'user_max_drawdown':.16,
      'prediction':'concentration may lift sample CAGR, but DD16 and costs/capacity may reject it; volatility sizing may reduce DD at cost of return',
      'models':NAMES,'formula':'ranks of ret20/ret60/ret120 positive; model4 equal percentile ranks of ret60 and dist_high250',
      'slots':[1,3,5],'period':[5,20,60],'market':[0,1],'volatility_target':[0,.12],
      'cash':[100000,1000000],'buffer':[1,2],'new_trials':576,'prior_target_trials':1464,'cumulative_target_trials':2040,
      'data':['2016-01-01','2025-12-31'],'universe':'unchanged causal250day/.5%historical volume capacity/amount>=20m/noSTARnoBJ/known signal day price3..500; no ST claim',
      'execution':'Tclose ranks -> T+1 open; whole100buy shares; cash,95%max; per-order history20 amount/volume*.005; opening buy gap+-4%; conservative ST-unknown opening down4.8% prevents sale; original costs unchanged',
      'sizing':'at rebalance trim to previous-close-equity*target/N; buy/top-up only topN up to same previous equity target; never lever; capacity may prevent full target; all adjustments incur commission/tax/slippage',
      'volatility':'for the current Tclose-ranked topN basket, compute trailing60 trading-day mean adjusted close-to-close daily return; estimate annualized std(ddof1)*sqrt252; target=min(.95,.12/sigma) or .95 unscaled; all input dates<=signal day. Vol control only applied at rebalance, no guaranteed risk cap.',
      'risk':'admission actualDD<=16%; equity<50%initial stops entries; no7% individual or10%portfolio shortstop; mark missing60days to0 until recovery; residual not assumed sold',
      'cost':{'commission_each':.0003,'stamp_sell':.001,'slippage_each':.001,'minimum_commission_baseline':0},
      'validation':'cost2,minfee5,neighbors,PBOcumulative,DSR2040/10000,expanding annual2020..2025 train-only reselect across entire2040space; highestCAGR raw and withinDD16 both report;minute24fill audit;no futurepaper yet',
      'training_selection':'CAGR>0,DD<=16,worstyear>=-10,closed>=120,eachyear>=12; maxtrainSharpe, lowerturnover andidtie; no candidate=>cash',
      'sample_contamination':'all history already inspected; walkforward has causal row selection but architecture informed by fullsample; cannot call clean OOS',
      'stop':'576 once; no threshold rescue or after-result direction inversion','defects':DEFECTS,
      'data_version':read_json(R1/'frozen.json')['data_version']}
    write_json(OUT/'frozen.json',spec)
    (OUT/'方案.md').write_text('''# 年化20%以上阶段目标：R4快趋势、集中度与波动仓位

## 运行前锁定
目标为费用后净CAGR>=20%、最大回撤<=16%。目标不是保证。此前累计1464组未达到20%；本轮再限定576组，不根据结果追加阈值。

4评分：20/60/120日动量，以及60日动量+距250日高点的等权秩；全部正向，无事后反转。每个评分枚举1/3/5只、5/20/60日调仓、市场MA60过滤有/无、波动目标12%或不缩仓、10万/100万元、保留排名缓冲1/2，共576。

## 交易结构
昨日收盘排名，今天开盘订单，100股整手，目标股票权重最多95%，不借贷、不做空。保留过去20日均金额>=2000万元、订单不超过均金额及均股数0.5%、买入开盘差+-4%、保守下跌拒卖和停牌延后。佣金双边0.03%、卖出印花0.1%、滑点双边0.1%不变。持仓增减都收费。

新结构在调仓时允许补齐原来容量未买足的已持仓股票，也会按已知波动目标减仓。目标金额采用昨日权益，不用当天收盘权益决定开盘数量；已有仓位先减再加，不把今天新买份额当天卖出。单次历史容量限制仍生效。旧轮结果保持，新增默认关闭的补仓/缩仓选项不改旧行为。

波动目标：对昨天排名选中的N只，用截至昨天的60个交易日复权日收益，算等权篮子日收益标准差×sqrt252；目标权重min(95%,12%/估计波动)。该篮子股票在信号日已知，用其过去价格估计风险合法；不得用于过去选股或回填过去成交。调仓间跳空和相关性变化仍可能使回撤超16%。

## 验证与失败纪律
全576组和失败原因入台账。实际DD16%内最高及全期最高分开报告；若只提高收益却超回撤，不算阶段目标完成。费用翻倍、每单最低佣金5元敏感性、参数邻域、累计2040组PBO/DSR、每年只用此前数据选择、分钟24笔核对均要完成。历史都已用过，任何历史达标仍待未来确认。
训练要求正CAGR、DD<=16%、最差年>=−10%、120次完整平仓、每年12次；按训练Sharpe选，换手和id打破并列。每折独立名义资金重启和调仓相位，不能伪称连续同容量实盘。无候选则空仓。
预测：集中度可能提高某些样本内CAGR，但DD和容量可能拒绝；缩仓可能改善风险但降低收益。不得为凑20%用杠杆、减费用或删除坏年份。
''',encoding='utf-8')


def configurations():
    return [{'trial_id':i,'model':m,'model_name':NAMES[m],'slots':n,'period':p,'market':market,'vol_target':v,'cash':cash,'buffer':b}
      for i,(m,n,p,market,v,cash,b) in enumerate(itertools.product(range(4),[1,3,5],[5,20,60],[0,1],[0.,.12],[100000,1000000],[1,2]))]


def prepare():
    meta,a=load_execution();_,prices=cache_data();D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    raw=[np.load(CENSUS/'cache'/(name+'.npy'),mmap_mode='r') for name in ['ret_20','ret_60','ret_120','dist_high250']]
    valid=np.load(R1/'cache/rank-00.npy',mmap_mode='r')<32767;rr=[]
    for x in raw:
        z=np.full((D,N),np.nan,dtype='float32')
        for t in range(D):
            ids=np.flatnonzero(valid[t]&np.isfinite(x[t]))
            if len(ids):z[t,ids]=(rankdata(x[t,ids])-.5)/len(ids)
        rr.append(z)
    scores=[rr[0],rr[1],rr[2],(rr[1]+rr[3])/2]
    orders=np.full((4,D,10),-1,dtype='int16');voltarget=np.full((4,3,D),.95,dtype='float32')
    # Historical prices retain pre2016 warmup. No lookahead forward label.
    c=prices['close'];history_return=np.full(c.shape,np.nan,dtype='float32')
    np.divide(c[1:],c[:-1],out=history_return[1:],where=(c[1:]>0)&(c[:-1]>0));history_return[1:]-=1
    for j,x in enumerate(scores):
        rank=np.lib.format.open_memmap(cache/f'rank-{j}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        for t in range(D):
            ids=np.flatnonzero(np.isfinite(x[t]));order=ids[np.argsort(-x[t,ids],kind='stable')]
            rank[t,order]=np.arange(1,len(order)+1);orders[j,t,:min(10,len(order))]=order[:10]
            absolute=meta['start']+t
            for k,n in enumerate([1,3,5]):
                selected=order[:n]
                hist=history_return[absolute-59:absolute+1,selected]
                counts=np.isfinite(hist).sum(axis=1)
                basket=np.divide(np.nansum(hist,axis=1),counts,out=np.full(60,np.nan),where=counts>0)
                sigma=np.nanstd(basket,ddof=1)*np.sqrt(252)
                voltarget[j,k,t]=min(.95,.12/sigma) if np.isfinite(sigma) and sigma>0 else 0.
        rank.flush();print('R4rank',j+1,flush=True)
    np.save(cache/'orders.npy',orders);np.save(cache/'weights.npy',voltarget)
    write_json(OUT/'prepared.json',{'complete':True,'shape':[D,N],'volatility_uses_only_past':True})


def execute(a,p,lo=1,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    cache=OUT/'cache';rank=np.load(cache/f'rank-{p["model"]}.npy',mmap_mode='r');order=np.load(cache/'orders.npy',mmap_mode='r')
    if p['vol_target']>0:weights=np.load(cache/'weights.npy',mmap_mode='r')[p['model'],[1,3,5].index(p['slots'])]
    else:weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,order[p['model']],a['risk_on'],
      lo,hi,p['slots'],p['period'],p['market'],p['buffer'],mult,float(p['cash']),record,False,minfee,weights,True)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']+1:]);years=np.array([int(d[:4]) for d in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        ret,nav,ex,to,ms,_,_,_,_,closed=execute(a,p);rr.append(ret);cc.append(closed);yr=[]
        for year in range(2016,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),
          'capacity_events':int(ms[4]),'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(ex.mean()),
          'annual_turnover':float(to.mean()*252),'worst_year':min(yr),'positive_years':sum(y>0 for y in yr),'round':'R4',
          'data_version':read_json(OUT/'frozen.json')['data_version'],'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
        if (p['trial_id']+1)%96==0:print('R4trials',p['trial_id']+1,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc))
    write_json(OUT/'search_status.json',{'complete':True,'trials':576,'cumulative_configurations':2040})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
