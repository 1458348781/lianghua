"""R2: prior-close ranking, closing limit entry, next-session opening exit."""
from __future__ import annotations
import argparse
import sys
import itertools
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from numba import njit
from research.common import write_json,read_json,digest
from research.target_return_research import OUT as PRIOR,MODELS,BASES,load_execution,stats
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/overnight-structure')
MODEL_IDS=[6,MODELS.index((0,6)),MODELS.index((4,6)),MODELS.index((5,6))]


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('本轮已注册，不覆盖')
    spec={'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R2','hypothesis':'overnight factor has opposite-signed intraday exposure; capturing overnight with old information may retain edge',
      'prediction_before_run':'net overnight edge may fail daily0.36% costs, or be consumed by closing liquidity; do not adjust thresholds after seeing results',
      'range':['2016-01-01','2025-12-31'],'initial_cash':1000000,'new_trials':24,'prior_round_trials':1296,'factors_inspected_before':27,
      'models':MODEL_IDS,'model_names':['+'.join(BASES[i][0] for i in MODELS[m]) for m in MODEL_IDS],
      'slots':[10,30,60],'market_filter':[0,1],'score':'all scores and universe are from T-1 close, no T-close features used for T close buy',
      'order':'T closing limit order, buy limit1.04*current raw reference pre_close, lower acceptable closing price .96*pre_close; order qty fixed from prior NAV95%/slots and afternoon known cash, limit price and prior20 capacity; fills at closing price+0.1% only if below limit; not claim queue guarantee',
      'exit':'earliest T+1 open, full exit subject to opening limit and prior20 participation cap; no intraday entry/exit on same date',
      'gap_sell':'unknownST conservative all-stock opening<=95.2%pre_close blocks sale; no proof exact historical ST exclusion',
      'capacity':'daily rough screen .5% prior20 average amount and share volume, NOT certified close auction capacity; realistic minute capacity stage if any rowpositive; original roughstage remains archived',
      'risk':'cash only,95%target; integer100share buy; no fresh last-day entry; net equity floor50% stops fresh orders; daily mark and >60day missing mark0 causal; final residual not invented sold',
      'cost':{'commission_each':.0003,'stamp_sell':.001,'slippage_each':.001},
      'promotion':'target>=40% net CAGR,DD<=10%,per-year>=12 complete trades and >=120 all; cost2 positive; annual walkforward and cumulative multiplicity; all historical2016-2025 contaminated, future paper required',
      'walkforward':'2020..2025 expanding train only before testyear; require train CAGR>0,DD<=10%,worstyear>=-10%,>=120 closed,eachyear>=12; select trainSharpe tie id; no eligible=>cash',
      'no_clean_holdout':True,'data_version':read_json(PRIOR/'frozen.json')['data_version'],'defects':DEFECTS}
    write_json(OUT/'frozen.json',spec)
    (OUT/'方案.md').write_text('''# R2 隔夜持有结构实验

机制：上一轮隔夜因子在隔夜段正IC、日内段负IC；多日持有同时暴露两段。本轮只改持有结构，检验前日信息能否在次日收盘买、再隔日开盘卖后覆盖成本。不重开涨停事件族，不用收盘后新算出的因子回填当日收盘成交。

冻结24组：隔夜、隔夜+反转日内、隔夜+低成交额、隔夜+Amihud四种已存在评分×10/30/60只×是否MA60市场过滤。沿用100万元、0.03%佣金双边/0.1%印花卖/0.1%滑点双边；买入整手、现金95%目标，信号T-1收盘，T收盘限价买，最早T+1开盘卖。下单量按昨日权益、下午可知现金、买单限价和历史20日成交容量确定，不按未来量或收盘后排名确定。

先做日线粗筛并披露集合竞价成交未验证；有正净值再按候选交易分钟数据核验，不得把源收盘价相等当作量能足够。若分钟容量不可支持，按成交限制失败报告；不得为赚钱提高容量假设。

目标40%—60%仍需回撤<=10%、成本翻倍、滚动再选和统计/未来确认。日均成本约0.36%很苛刻，预测可能无净边际；预测在运行前登记，不事后改。旧1296组和普查的信息使用要计入累计检验。历史年度已污染，没有清洁样本外；收盘限价填写成交是估计，最终不能当实盘保证。
''',encoding='utf-8')


@njit(cache=True)
def simulate_overnight(op,cl,rawop,pre,amount,volume,orders,risk,lo,hi,slots,market,mult=1.,record=False):
    commission=.0003*mult;tax=.001*mult;slip=.001*mult
    n=hi-lo;r=np.zeros(n);nav=np.zeros(n);expo=np.zeros(n);closed_days=np.zeros(n,dtype=np.int16)
    sid=np.full(slots,-1,dtype=np.int32);units=np.zeros(slots);mark=np.zeros(slots);buyday=np.zeros(slots,dtype=np.int32)
    cost=np.zeros(slots);proceeds=np.zeros(slots);missing=np.zeros(slots,dtype=np.int32)
    cash=1e6;last=1e6;floor=False
    trades=np.zeros((200000,10));nt=0;closed=0;worst=0.;blockedbuy=0;blockedsell=0;cap=0;writes=0;turn=np.zeros(n)
    for k in range(n):
        t=lo+k;s=t-1
        if last<5e5:floor=True
        for j in range(slots):
            stock=sid[j]
            if stock<0 or buyday[j]>=t:continue
            price=op[t,stock];raw=rawop[t,stock];ref=pre[t,stock]
            if not np.isfinite(price) or price<=0 or not np.isfinite(ref) or ref<=0 or raw<=ref*.952:
                blockedsell+=1;continue
            limitamount=amount[s,stock]*.005
            if not np.isfinite(limitamount) or limitamount<=0:blockedsell+=1;continue
            q=min(units[j],limitamount/price)
            if q<units[j]*.999999:
                cap+=1;q=np.floor(q*price/raw/100)*100*raw/price
            if q<=0:continue
            value=q*price*(1-slip);fee=value*(commission+tax);cash+=value-fee;proceeds[j]+=value-fee;units[j]-=q
            complete=0.;pr=0.
            if units[j]<=1e-9:
                complete=1.;pr=proceeds[j]/cost[j]-1;worst=min(worst,pr);closed+=1;closed_days[k]+=1;sid[j]=-1;units[j]=0
            turn[k]+=q*price/max(last,1)/2
            if record and nt<len(trades):trades[nt]=np.array([t,stock,-1.,q*price/raw,raw*(1-slip),value-fee,fee,pr,t-buyday[j],complete]);nt+=1
        permit=(market==0 or risk[s]) and not floor
        if permit and t<hi-1:
            for rank in range(slots):
                stock=int(orders[s,rank])
                if stock<0:continue
                owned=False;empty=-1
                for j in range(slots):
                    if sid[j]==stock:owned=True
                    if sid[j]<0 and empty<0:empty=j
                if owned or empty<0:continue
                adjopen=op[t,stock];ro=rawop[t,stock];price=cl[t,stock];ref=pre[t,stock]
                if not np.isfinite(adjopen) or adjopen<=0 or not np.isfinite(price) or price<=0 or not np.isfinite(ro) or ro<=0 or not np.isfinite(ref) or ref<=0:
                    blockedbuy+=1;continue
                raw=price*ro/adjopen;limitprice=ref*1.04
                # The limit price is enforceable before the closing print;
                # refusing an unexpectedly low final print is not.
                if raw*(1+slip)>limitprice or ref<3 or ref>500:blockedbuy+=1;continue
                budget=min(last*.95/slots,cash/(1+commission),amount[s,stock]*.005)
                if not np.isfinite(budget) or budget<=0:continue
                qty=np.floor(budget/limitprice/100)*100
                qty=min(qty,np.floor(volume[s,stock]*.005/100)*100)
                if qty<100:cap+=1;continue
                value=qty*raw*(1+slip);fee=value*commission
                if value+fee>cash+1e-6:continue
                sid[empty]=stock;units[empty]=qty*raw/price;mark[empty]=price;buyday[empty]=t
                cost[empty]=value+fee;proceeds[empty]=0;missing[empty]=0;cash-=value+fee
                turn[k]+=value/max(last,1)/2
                if record and nt<len(trades):trades[nt]=np.array([t,stock,1.,qty,raw*(1+slip),-(value+fee),fee,0.,0.,0.]);nt+=1
        invested=0.
        for j in range(slots):
            stock=sid[j]
            if stock<0:continue
            price=cl[t,stock]
            if np.isfinite(price) and price>0:mark[j]=price;missing[j]=0
            else:
                missing[j]+=1
                if missing[j]==61:writes+=1
                if missing[j]>60:mark[j]=0
            invested+=units[j]*mark[j]
        equity=cash+invested
        r[k]=equity/last-1 if last>0 else 0.;nav[k]=equity;expo[k]=invested/max(equity,1);last=equity
    metrics=np.array([closed,worst,blockedbuy,blockedsell,cap,writes,np.sum(sid>=0),1. if floor else 0.,cash])
    return r,nav,expo,turn,metrics,trades[:nt],closed_days


def configurations():
    return [{'trial_id':i,'model':m,'model_name':'+'.join(BASES[j][0] for j in MODELS[m]),'slots':n,'market':f}
            for i,(m,n,f) in enumerate(itertools.product(MODEL_IDS,[10,30,60],[0,1]))]


def execute(a,p,lo=1,hi=None,mult=1.,record=False):
    hi=len(a['open']) if hi is None else hi
    return simulate_overnight(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['orders'][p['model']],a['risk_on'],lo,hi,p['slots'],p['market'],mult,record)


def run():
    meta,a=load_execution();D=len(a['open']);dates=np.array(meta['calendar'][meta['start']+1:]);years=np.array([int(d[:4]) for d in dates])
    rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        ret,nav,ex,to,ms,tr,closed=execute(a,p)
        rr.append(ret);cc.append(closed)
        yr=[]
        for year in range(2016,2026):
            ok=years==year;stat=stats(ret[ok]);yr.append(stat['total_return'])
            annual.append({**p,'year':year,**stat,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],
             'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),
             'worst_year':min(yr),'positive_years':sum(v>0 for v in yr),'exposure':float(ex.mean()),'annual_turnover':float(to.mean()*252),
             'round':'R2','data_version':read_json(OUT/'frozen.json')['data_version'],'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
        print('R2',p['trial_id'],p['model_name'],p['slots'],p['market'],rows[-1]['cagr'],flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.array(rr));np.save(OUT/'closed_daily.npy',np.array(cc))
    # Coverage diagnostic: prevent the permanent equity floor from hiding
    # all later regimes. These are fresh annual accounts, not a strategy
    # switching to each year's best parameter.
    reset=[]
    for p in configurations():
        for year in range(2016,2026):
            ids=np.flatnonzero(years==year);lo=int(ids[0]+1);hi=int(ids[-1]+2)
            z=execute(a,p,lo,hi)
            reset.append({**p,'year':year,**stats(z[0]),'closed_holdings':int(z[4][0]),'floor':bool(z[4][7])})
    pd.DataFrame(reset).to_csv(OUT/'annual-reset-diagnostic.csv',index=False,encoding='utf-8-sig')
    best=f.sort_values(['cagr','trial_id'],ascending=[False,True]).iloc[0];p=configurations()[int(best.trial_id)]
    result=execute(a,p,record=True);double=execute(a,p,mult=2)
    write_json(OUT/'best_params.json',p)
    pd.DataFrame({'date':dates,'return':result[0],'equity':result[1],'exposure':result[2],'turnover':result[3],'closed_holdings':result[6]}).to_csv(OUT/'best-equity.csv',index=False,encoding='utf-8-sig')
    tr=pd.DataFrame(result[5],columns=['day_index','symbol_index','side','quantity','price','cashflow','fee','closed_return','age_days','complete'])
    alldates=np.array(meta['calendar'][meta['start']:]);tr['date']=tr.day_index.map(lambda x:alldates[int(x)]);tr['symbol']=tr.symbol_index.map(lambda x:meta['symbols'][int(x)])
    tr.to_csv(OUT/'best-trades.csv',index=False,encoding='utf-8-sig')
    assert (tr.loc[tr.side<0,'age_days']>=1).all();assert (tr.loc[tr.side>0,'quantity']%100==0).all()
    assert (1e6+tr.cashflow.cumsum()).min()>=-1e-6
    summary={'daily_screen_complete':True,'trial_count':24,'cumulative_target_trials':1320,'best_trial':int(best.trial_id),'best':stats(result[0]),'cost2':stats(double[0]),
      'requires_minute_review':bool(best.cagr>0),'auction_execution_verified':False,'target_confirmed':False,'defects':DEFECTS}
    write_json(OUT/'daily_summary.json',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
