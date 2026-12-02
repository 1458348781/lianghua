"""Bounded long-only research with causal daily execution and walk-forward selection."""
from __future__ import annotations
import argparse
import gc
import itertools
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import rankdata,norm,skew,kurtosis
from research.common import write_json,read_json,digest,code_version
from research.factor_census import cache_data,OUT as CENSUS
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/target-return')
BASES=[('reversal_intraday','intraday_mean_20',-1),('reversal5','ret_5',-1),
       ('reversal20','ret_20',-1),('low_volatility','std_20',-1),
       ('low_amount','log_amount_20',-1),('illiquidity','amihud_20',1),
       ('overnight','overnight_mean_20',1),('reverse_rsrs','rsrs_right',-1)]
MODELS=[(i,) for i in range(8)]+list(itertools.combinations(range(8),2))


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('研究已登记，不覆盖定义或扩展预算')
    spec={'timestamp':datetime.now(timezone.utc).isoformat(),'objective':'net CAGR40%-60% aspirational, never guaranteed',
      'range':['2016-01-01','2025-12-31'],'initial_cash':1000000,'no_leverage':True,'long_only':True,
      'bases':BASES,'models':MODELS,'positions':[10,30,60],'rebalance':[5,10,20],
      'market_filter':['none','proxy_above_MA60'],'retention_buffer':[1,2],'trials':1296,'additional_rounds':0,
      'prediction':'Reversal and low attention may carry cross-sectional information, but costs/execution and bad years likely prevent robust40%-60%; illiquidity gains may disappear under capacity.',
      'universe':'census point-in-time observed universe;>=250 market-day age, prior20 amount>=20million yuan; current raw price3..500; main-board+ChiNext; exclude STAR/BJ to avoid permissions and alternate lot rules; missing ST unknown, no claim excluded',
      'score':'within-day percentile ranks, equalweighted pair; no fit weights. Stable symbol tie; full windows. No revised limit-up event family.',
      'risk':'95% target stock weight; equal max slot weight .95/N; no margin/short; next-open exit if previous close >=7% below filled cost; prior-close account drawdown>=10% triggers sell-all next open and20 trading-session cooldown; equity<50%initial stops new entry permanently. No intraday stop assumptions.',
      'trading':'T close signals execute next open; sell positions purchased earlier day only; whole100-share buys; at most60; retain if score rank<=N*buffer; buy only topN, skip unfillable without future-ranking replacement; mark to close; no end liquidation same-day buys',
      'rebalance':'fixed calendar modulo period; past-close market MA60 filter only; warmup initial state no positions; yearly folds restart cash to avoid training-position transfer',
      'liquidity':'buy/sell order<=0.5% previous20 observed mean raw amount; buys constrained prior20 mean raw volume too, no same-day total volume for sizing; no minimum commission beyond frozen0.03%; 1million capacity nominal',
      'limit_execution':'buy only gap between-4% and+4% of current pre_close, hence conservative relative commonST5% upper; sells blocked opening <=95.2%pre_close on ALL stocks (conservative unknownST), including normal-board down moves above true lower limit; no fill at locked down open; market orders are estimates, not opening auction volume verified',
      'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},
      'adjustment':'reuse94-row causal validated-factor census cache; adjusted share units preserve corporate-action total return approximation, raw shares enforce lots; no future adjusted-price factor selection',
      'missing':'carry last known adjusted mark; if missing>60 market days mark0 until reappearance, no invented sell; report unresolved and write-down positions; trading cannot use future resumption. This conservative rule can overstate temporary halt drawdown.',
      'selection':'expanding annual walkforward2020..2025; train2016..prior year; require train CAGR>0,drawdown<=10%,worstyear>=-10%,trades>=120,minyeartrades>=12; rank train Sharpe, ties lower turnover then trial_id; no viable => cash, do not lower gates. Also export raw best CAGR for illustration only.',
      'full_gate':'CAGR>=40%,DD<=10%,worstyear>=-10%,closedholdings>=120,eachyear>=12,cost2 positive,PBO<=.30,DSR>=.95,neighborhood median CAGR>=.6best,walkforward positive>=4/6 years and aggregate>=40%; pending future confirmation always',
      'pbo':'10 sequential daily-return blocks,252 balanced5/5 combinatorial train-test splits; rank Sharpe; train best rank in test <=median = overfit; descriptive broad-space PBO',
      'dsr':'daily skew/kurtosis-aware probabilistic Sharpe vs expected noise maximum, N1296 new configurations plus all prior1296? actual prior counts inventoried, use conservative at least10000 lifetime evidence searches; report N1296 and N10000; no discard failed trials',
      'bootstrap':'walkforward daily returns block20,1000 draws fixedseed20261030; CAGR interval, no independent-observation t',
      'contamination':'all2016-2025 seen in earlier census; annual walkforward reselects without future rows but historical architecture already informed, not clean OOS.2026 not used for selection. Future paper confirmation required.',
      'minute_check':'daily open-only execution has no OHLC path ambiguity but auction capacity not certified. Export representative actual fills for localminute audit if affordable; missing minute coverage must remain unverified.',
      'data_version':read_json(CENSUS/'status.json')['effective_data_version'],'code_version':code_version(),'defects':DEFECTS}
    write_json(OUT/'frozen.json',spec)
    plan='''# 年化40%—60%目标研究方案（执行前冻结）

## 目标与停止规则
目标是检验扣费后40%—60%年复合收益是否存在可复现依据，不承诺达成。仅一轮1296组，失败也交付完整结果，不扩网格、不改费用、不以杠杆补收益。只做多、不借款。保持既定10%最大回撤门槛，市场跳空可使实际回撤超限，必须失败而非修改阈值。

## 研究假设
此前高值Q5普查多数为负，反向关系可能有信息。将反转日内均值、5/20日反转、低波动、低成交额、Amihud、隔夜均值、反向RSRS作为八个机制方向；各单因子和全部28个等权双因子，共36评分。不再重开已证伪的涨停事件族。

## 组合空间
36评分×10/30/60只×5/10/20日调仓×是否全市场MA60过滤×1/2倍保留缓冲=1296。日内信息在收盘后可知，只能次日开盘下单；持仓续持和新买分开。95%仓位，现金5%，不拟合因子权重、不加止盈。止损仅次日开盘执行，无当天买当天卖。

## 交易与容量
初始100万元、100股整手买入，排除科创及北交，上市250日预热，前20日平均成交额>=2000万元，价格3—500元。佣金双边0.03%、卖出印花0.1%、双边滑点0.1%保持不变。单次订单至多前20日均成交额0.5%且不超过历史均量容量；不得按当日全量成交额决定开盘可买多少。开盘缺失/不能成交则跳过；跌停或保守下跌代理下不能卖则延后。历史ST未知，不声称剔除。未核实退市全集、开盘集合竞价容量等限制须报告。

## 过拟合控制
所有1296组入台账，训练期和逐年结果不删。2020—2025六次扩展窗：2016—2019选2020、2016—2020选2021，依此类推；每折只取此前收益，21日调仓最长周期以上不跨选参边界继承持仓。训练满足正CAGR、回撤<=10%、最差年>=−10%、120次完整持仓、每年12次，否则下一年空仓。训练按Sharpe选，依次以低换手和小trial_id打破并列；不因下一年结果更换规则。

PBO采用10块5/5组合全部252次；DSR同时报1296新增和保守10000累计检验口径。对原始最高候选报告成本×2、邻域和年度。滚动流程收益采用20日区块1000次bootstrap。旧样本已普查，不能称清洁样本外，最终只能待未来前推。

## 交付及达标
计划、冻结空间、完整台账、原始最高与合规候选、逐笔成交、逐日权益、年度收益、滚动选择记录、PBO/DSR/成本邻域/容量和结论。正面认定必须同时通过收益、回撤、稳健性及滚动检验；不能将样本内40%叫达成目标。没有通过则明确报告“目标未实现”，定位收益来自beta、拥挤小票、反转还是执行假设。

用户允许使用2023—2025，按授权执行；这些年份不再是未使用验证集。价格采用已登记修复的复权因子；源文件不改。完整定义和例外见frozen.json。
'''
    (OUT/'详细研究方案.md').write_text(plan,encoding='utf-8')


def prepare():
    meta,m=cache_data();start=meta['start'];D,N=meta['eval_shape'];calendar=meta['calendar'];symbols=meta['symbols']
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    raw={k:np.lib.format.open_memmap(cache/(k+'.npy'),mode='w+',dtype='float32',shape=(D,N)) for k in ['raw_open','pre_close','raw_high','raw_low','raw_volume']}
    for a in raw.values():a[:]=np.nan
    symbol_index={v:i for i,v in enumerate(symbols)}
    for t,date in enumerate(calendar[start:]):
        p=Path('D:/BaiduNetdiskDownload/lianghua/1d_price')/(date.replace('-','')+'.parquet')
        f=pd.read_parquet(p,columns=['code','open','pre_close','high','low','vol']);f=f[f.code.isin(symbol_index)]
        ii=f.code.map(symbol_index).to_numpy(int)
        for key,col in [('raw_open','open'),('pre_close','pre_close'),('raw_high','high'),('raw_low','low'),('raw_volume','vol')]:raw[key][t,ii]=f[col].to_numpy(float)
        if (t+1)%600==0:print('execution daily files',t+1,flush=True)
    for v in raw.values():v.flush()
    amount=np.asarray(m['amount'][start:],dtype='float64');volume=np.asarray(m['vol'][start:],dtype='float64')
    # Calendar windows include suspensions as unavailable, conservative liquid screen.
    avgamount=pd.DataFrame(amount).rolling(20,min_periods=20).mean().to_numpy(dtype='float32')
    avgvolume=pd.DataFrame(volume).rolling(20,min_periods=20).mean().to_numpy(dtype='float32')
    np.save(cache/'amount20.npy',avgamount);np.save(cache/'volume20.npy',avgvolume)
    universe=(m['age'][start:]>=250)&(avgamount>=20e6)&(raw['raw_open']>=3)&(raw['raw_open']<=500)&(m['vol'][start:]>0)
    allowed=np.array([not s.startswith(('688','689')) and not s.endswith('.BJ') for s in symbols])
    universe&=allowed[None,:]
    ranks=[]
    for label,name,sign in BASES:
        x=np.load(CENSUS/'cache'/(name+'.npy'),mmap_mode='r');a=np.full((D,N),np.nan,dtype='float32')
        for t in range(D):
            ids=np.flatnonzero(universe[t]&np.isfinite(x[t]))
            if len(ids):a[t,ids]=(rankdata(sign*x[t,ids])-.5)/len(ids)
        ranks.append(a);print('base ranks',label,flush=True)
    orders=np.full((len(MODELS),D,120),-1,dtype='int16')
    for number,parts in enumerate(MODELS):
        target=np.lib.format.open_memmap(cache/f'rank-{number:02d}.npy',mode='w+',dtype='int16',shape=(D,N));target[:]=32767
        for t in range(D):
            score=sum(ranks[i][t] for i in parts)/len(parts);ids=np.flatnonzero(np.isfinite(score))
            order=ids[np.argsort(-score[ids],kind='stable')]
            target[t,order]=np.arange(1,len(order)+1);orders[number,t,:min(120,len(order))]=order[:120]
        target.flush()
        print('model ranks',number+1,flush=True)
    np.save(cache/'orders.npy',orders)
    # Warmed-up equal-weight price series, only past closes for timing.
    index=np.ones(len(calendar),dtype='float64')
    for t in range(1,len(calendar)):
        valid=(m['close'][t]>0)&(m['close'][t-1]>0)&(m['vol'][t]>0)
        index[t]=index[t-1]*np.mean(m['close'][t,valid]/m['close'][t-1,valid]) if valid.any() else index[t-1]
    above=index>=pd.Series(index).rolling(60,min_periods=60).mean().to_numpy()
    np.save(cache/'risk_on.npy',above[start:])
    write_json(OUT/'prepared.json',{'complete':True,'D':D,'N':N,'models':len(MODELS),'code_version':code_version()})
    print('PREPARED',D,N,flush=True)


@njit(cache=True)
def sell_quote_blocked(price,reference,normal_lower=np.nan,possible_st_lower=np.nan):
    if not np.isfinite(normal_lower):
        return price<=reference*.952  # Legacy deliberately conservative profile.
    if price<=normal_lower+.005:
        return True
    if np.isfinite(possible_st_lower) and abs(price-possible_st_lower)<=.005:
        return True
    return False


@njit(cache=True)
def simulate(op,cl,rawop,pre,amount20,volume20,ranks,orders,riskon,lo,hi,
             slots,period,market,buffer,cost_mult=1.,cash_start=1e6,record=False,stop_rule=True,minimum_commission=0.,
             target_weights=None,rebalance_topup=False,atr20=None,atr_trail_k=0.,
             cppi_multiplier=0.,risk_drawdown_budget=.16,daily_risk_trim=False,
             sell_lower_limits=None,possible_st_lower_limits=None,
             group_ids=None,max_group_positions=0,atr_cooldown_days=0,stock_allocations=None,entry_execution=None,candidate_order_count=0,risk_trim_retained=False,
             external_risk_trim=False,daily_rank_exit_days=0,staggered_slot_groups=0,fill_free_slots_daily=False,risk_trim_proportional=False,
             order_half_spread=None,enforce_daily_capacity=False,allow_final_open=False,carry_rank_exit=False):
    """Only T-1 signal inputs or observable opening quotes can drive open orders."""
    commission=.0003*cost_mult;tax=.001*cost_mult;slip=.001*cost_mult
    n=hi-lo;returns=np.zeros(n);navs=np.zeros(n);exposure=np.zeros(n);turns=np.zeros(n)
    held=np.full(slots,-1,dtype=np.int32);units=np.zeros(slots);marks=np.zeros(slots);bought=np.full(slots,-1,dtype=np.int32)
    entrycost=np.zeros(slots);entrynet=np.zeros(slots);entryqty=np.zeros(slots);proceeds=np.zeros(slots)
    missing=np.zeros(slots,dtype=np.int32)
    no_free_slot=0;occupied_slot_days=0
    # [day,symbol,side,rawqty,rawprice,cashflow,fee,closedreturn,position_age]
    trades=np.zeros((100000,10));nt=0;closed=0;worst=0.;blockedbuy=0;blockedsell=0;capacity=0;writes=0
    closed_daily=np.zeros(n,dtype=np.int16)
    peakclose=np.zeros(slots);stopped_today=np.full(slots,-1,dtype=np.int32)
    atr_block_until=np.full(op.shape[1],-1,dtype=np.int32)
    weak_rank_days=np.zeros(slots,dtype=np.int32)
    pending_rank_exit=np.zeros(slots,dtype=np.bool_)
    capacity_size=op.shape[1] if enforce_daily_capacity else 0
    capacity_day=np.full(capacity_size,-1,np.int32)
    used_shares=np.zeros(capacity_size)
    used_amount=np.zeros(capacity_size)
    cash=cash_start;previous=cash_start;peak=cash_start;cooldown=-1;floor=False;dd=0.;holdsum=0.
    for k in range(n):
        t=lo+k;s=t-1
        stopped_today[:]=-1
        rebalance=((t-lo)%period)==0
        if staggered_slot_groups>0:rebalance=((t-lo)%(period//staggered_slot_groups))==0
        lastdd=previous/peak-1
        emergency=stop_rule and lastdd<=-.10 and t>cooldown
        if emergency:cooldown=t+20;peak=previous
        if previous<cash_start*.5:floor=True
        permit=(market==0 or riskon[s]) and t>=cooldown and not floor
        target_weight=.95 if target_weights is None else min(.95,max(0.,target_weights[s]))
        if cppi_multiplier>0:
            cushion=previous-(1-risk_drawdown_budget)*peak
            insurance_weight=max(0.,cppi_multiplier*cushion/max(previous,1e-12))
            target_weight=min(target_weight,insurance_weight)
        # float32(.95) differs by 1.2e-8: nominal full risk is not a derisk signal.
        risk_budget_active=target_weight<.95-1e-7
        previous_invested=0.
        if risk_trim_proportional:
            for j in range(slots):
                if held[j]>=0:previous_invested+=units[j]*marks[j]
        # Sell stale or risk-triggered holdings at actual next open; capacity limited.
        for j in range(slots):
            sid=held[j]
            if sid<0:continue
            stop=stop_rule and marks[j]<entrynet[j]*(1-.07)
            atr_stop=False
            if atr20 is not None and atr_trail_k>0:
                atr=atr20[s,sid]
                atr_stop=np.isfinite(atr) and atr>0 and marks[j]<=peakclose[j]-atr_trail_k*atr
            if atr_stop:
                stopped_today[j]=sid
                if atr_cooldown_days>0:atr_block_until[sid]=t+atr_cooldown_days
            if ranks[s,sid]>slots*buffer:weak_rank_days[j]+=1
            else:weak_rank_days[j]=0
            rank_exit=daily_rank_exit_days>0 and weak_rank_days[j]>=daily_rank_exit_days
            slot_rebalance=rebalance
            if staggered_slot_groups>0:slot_rebalance=((t-lo)%period)==(j%staggered_slot_groups)*(period//staggered_slot_groups)
            scheduled_exit=slot_rebalance and ranks[s,sid]>slots*buffer
            if carry_rank_exit and slot_rebalance:
                pending_rank_exit[j]=scheduled_exit
            desired_sell=(not permit) or emergency or stop or atr_stop or rank_exit or scheduled_exit or pending_rank_exit[j]
            if group_ids is not None and max_group_positions>0 and rebalance:
                group=int(group_ids[s,sid]);better=0
                if group>=0:
                    for q in range(slots):
                        other=held[q]
                        if other>=0 and int(group_ids[s,other])==group:
                            if ranks[s,other]<ranks[s,sid] or (ranks[s,other]==ranks[s,sid] and other<sid):better+=1
                    if better>=max_group_positions:desired_sell=True
            opening=op[t,sid]
            fraction=1./slots if stock_allocations is None else stock_allocations[s,sid]
            trim_fraction=fraction
            if risk_trim_proportional and previous_invested>0:trim_fraction=units[j]*marks[j]/previous_invested
            excess=units[j]-previous*target_weight*trim_fraction/opening if np.isfinite(opening) and opening>0 else 0.
            insurance_trim=risk_trim_retained and cppi_multiplier>0 and risk_budget_active
            external_trim=external_risk_trim and risk_budget_active
            trim=((rebalance_topup and (rebalance or daily_risk_trim)) or insurance_trim or external_trim) and excess>0
            if (desired_sell or trim) and bought[j]<t:
                price=op[t,sid];rp=rawop[t,sid];pc=pre[t,sid]
                normal_lower=np.nan;st_lower=np.nan
                if sell_lower_limits is not None:normal_lower=sell_lower_limits[t,sid]
                if possible_st_lower_limits is not None:st_lower=possible_st_lower_limits[t,sid]
                if not np.isfinite(price) or price<=0 or not np.isfinite(pc) or pc<=0 or sell_quote_blocked(rp,pc,normal_lower,st_lower):
                    blockedsell+=1;continue
                available=amount20[s,sid]*.005
                if not np.isfinite(available) or available<=0:blockedsell+=1;continue
                wanted=units[j] if desired_sell else max(0.,excess)
                qty=min(wanted,available/price)
                sell_slip=slip if order_half_spread is None else slip+order_half_spread[s,sid]
                if enforce_daily_capacity:
                    if capacity_day[sid]!=t:
                        capacity_day[sid]=t
                        used_shares[sid]=0.
                        used_amount[sid]=0.
                    remaining_shares=volume20[s,sid]*.005-used_shares[sid]
                    if not np.isfinite(remaining_shares) or remaining_shares<=0:
                        blockedsell+=1
                        continue
                    remaining_amount=available-used_amount[sid]
                    quantity_limit=min(remaining_shares,remaining_amount/(rp*(1-sell_slip)))
                    qty=min(qty,max(0.,quantity_limit)*rp/price)
                if qty<units[j]*.999999:
                    capacity+=1
                    qty=np.floor(qty*price/rp/100)*100*rp/price
                if qty<=0:continue
                value=qty*price*(1-sell_slip);fee=max(value*commission,minimum_commission)+value*tax
                if enforce_daily_capacity:
                    used_shares[sid]+=qty*price/rp
                    used_amount[sid]+=value
                cash+=value-fee;proceeds[j]+=value-fee;units[j]-=qty
                turns[k]+=qty*price/max(previous,1)/2
                pr=0.;complete=0.
                if units[j]<=1e-9:
                    pr=proceeds[j]/entrycost[j]-1;closed+=1;worst=min(worst,pr);holdsum+=t-bought[j]
                    held[j]=-1;units[j]=0;closed_daily[k]+=1;complete=1.
                    pending_rank_exit[j]=False
                if record and nt<len(trades):
                    trades[nt]=np.array([t,sid,-1.,qty*price/rp,rp*(1-sell_slip),value-fee,fee,pr,t-bought[j],complete]);nt+=1
        equityopen=cash
        for j in range(slots):
            sid=held[j]
            if sid>=0:
                p=op[t,sid]
                equityopen+=units[j]*(p if np.isfinite(p) and p>0 else marks[j])
        if (rebalance or fill_free_slots_daily) and permit and (t<hi-1 or allow_final_open):
            number_of_orders=slots if candidate_order_count<=0 else min(candidate_order_count,orders.shape[1])
            for order in range(number_of_orders):
                sid=int(orders[s,order])
                if sid<0:continue
                if atr_cooldown_days>0 and t<atr_block_until[sid]:continue
                if atr_trail_k>0:
                    blocked_reentry=False
                    for j in range(slots):
                        if stopped_today[j]==sid:blocked_reentry=True
                    if blocked_reentry:continue
                owned=False;empty=-1;owned_slot=-1
                for j in range(slots):
                    if held[j]==sid:owned=True;owned_slot=j
                    slot_due=staggered_slot_groups<=0 or ((t-lo)%period)==(j%staggered_slot_groups)*(period//staggered_slot_groups)
                    if held[j]<0 and empty<0 and slot_due:empty=j
                if owned and not rebalance_topup:continue
                if owned:empty=owned_slot
                if empty<0:
                    no_free_slot+=1
                    continue
                if group_ids is not None and max_group_positions>0 and not owned:
                    group=int(group_ids[s,sid]);count_group=0
                    if group<0:continue
                    for q in range(slots):
                        other=held[q]
                        if other>=0 and int(group_ids[s,other])==group:count_group+=1
                    if count_group>=max_group_positions:continue
                price=op[t,sid];rp=rawop[t,sid];pc=pre[t,sid]
                if entry_execution is not None:
                    price=entry_execution[0][t,sid];rp=entry_execution[1][t,sid]
                if not np.isfinite(price) or price<=0 or not np.isfinite(rp) or rp<=0 or not np.isfinite(pc) or pc<=0:
                    blockedbuy+=1;continue
                gap=rp/pc-1
                if gap<-.04 or gap>.04:blockedbuy+=1;continue
                fraction=1./slots if stock_allocations is None else stock_allocations[s,sid]
                allocation=previous*target_weight*fraction if rebalance_topup else equityopen*.95*fraction
                if not rebalance_topup and (external_risk_trim or (risk_trim_retained and cppi_multiplier>0)) and risk_budget_active:
                    allocation=previous*target_weight*fraction
                if owned:allocation=max(0.,allocation-units[empty]*price)
                budget=min(allocation,cash/(1+commission),amount20[s,sid]*.005)
                share_limit=volume20[s,sid]*.005
                if enforce_daily_capacity and capacity_day[sid]==t:
                    budget=min(budget,amount20[s,sid]*.005-used_amount[sid])
                    share_limit-=used_shares[sid]
                if enforce_daily_capacity and not np.isfinite(share_limit):
                    blockedbuy+=1
                    continue
                if not np.isfinite(budget) or budget<=0:continue
                buy_slip=slip if order_half_spread is None else slip+order_half_spread[s,sid]
                rawshares=np.floor(budget/(rp*(1+buy_slip))/100)*100
                rawshares=min(rawshares,np.floor(share_limit/100)*100)
                if entry_execution is not None:rawshares=min(rawshares,np.floor(entry_execution[2][t,sid]/100)*100)
                if rawshares<100:capacity+=1;continue
                value=rawshares*rp*(1+buy_slip);fee=max(value*commission,minimum_commission)
                if value+fee>cash+1e-5:continue
                if enforce_daily_capacity:
                    if capacity_day[sid]!=t:
                        capacity_day[sid]=t
                        used_shares[sid]=0.
                        used_amount[sid]=0.
                    used_shares[sid]+=rawshares
                    used_amount[sid]+=value
                q=rawshares*rp/price
                if owned:
                    units[empty]+=q;entrycost[empty]+=value+fee;entryqty[empty]+=q
                    entrynet[empty]=entrycost[empty]/entryqty[empty]
                else:
                    held[empty]=sid;units[empty]=q;entrycost[empty]=value+fee
                    entrynet[empty]=price*(1+buy_slip)*(1+commission);entryqty[empty]=q;proceeds[empty]=0.
                    peakclose[empty]=0.  # Closing-only watermark starts at today's actual closing mark.
                    weak_rank_days[empty]=0
                marks[empty]=price;bought[empty]=t;missing[empty]=0
                cash-=value+fee;turns[k]+=value/max(previous,1)/2
                if record and nt<len(trades):
                    trades[nt]=np.array([t,sid,1.,rawshares,rp*(1+buy_slip),-(value+fee),fee,0.,0.,0.]);nt+=1
        equity=cash;invested=0.
        for j in range(slots):
            sid=held[j]
            if sid<0:continue
            price=cl[t,sid]
            if np.isfinite(price) and price>0:marks[j]=price;missing[j]=0;peakclose[j]=max(peakclose[j],price)
            else:
                missing[j]+=1
                if missing[j]==61:writes+=1
                if missing[j]>60:marks[j]=0.
            invested+=units[j]*marks[j]
        equity+=invested
        if equity<0:raise ValueError('Negative equity')
        returns[k]=equity/previous-1 if previous>0 else 0.;navs[k]=equity;exposure[k]=invested/max(equity,1)
        occupied_slot_days+=np.count_nonzero(held>=0)
        previous=equity;peak=max(peak,equity)
    # Do not invent last-close liquidation; residual positions explicitly exported.
    residual=0
    for j in range(slots):
        if held[j]>=0:residual+=1
    # First ten metric indices retain their original meaning; append frequency diagnostics.
    metrics=np.array([closed,worst,blockedbuy,blockedsell,capacity,writes,residual,1. if floor else 0.,holdsum/max(closed,1),cash,
                      no_free_slot,occupied_slot_days/max(1,n*slots)])
    return returns,navs,exposure,turns,metrics,trades[:nt],held,units,marks,closed_daily


def load_execution():
    meta,m=cache_data();start=meta['start'];cache=OUT/'cache'
    a={k:np.load(cache/(k+'.npy'),mmap_mode='r') for k in ['raw_open','pre_close','amount20','volume20','orders','risk_on']}
    a['open']=np.ascontiguousarray(m['open'][start:]);a['close']=np.ascontiguousarray(m['close'][start:])
    return meta,a


def run_trial(meta,a,p,lo=0,hi=None,mult=1.,record=False):
    D=len(a['open']);hi=hi if hi is not None else D
    r=np.load(OUT/'cache'/f'rank-{p["model"]:02d}.npy',mmap_mode='r')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],r,a['orders'][p['model']],a['risk_on'],
        max(lo,1),hi,p['slots'],p['period'],p['market'],p['buffer'],mult,1e6,record)


def stats(ret):
    r=np.asarray(ret,float);nav=np.r_[1.,np.cumprod(1+r)];sd=r.std(ddof=1)
    return {'cagr':float(nav[-1]**(252/len(r))-1) if nav[-1]>0 else -1.,'drawdown':float(np.min(nav/np.maximum.accumulate(nav)-1)),
      'sharpe':float(r.mean()/sd*np.sqrt(252)) if sd>0 else 0.,'total_return':float(nav[-1]-1)}


def params():
    return [{'trial_id':i,'model':m,'model_name':'+'.join(BASES[j][0] for j in MODELS[m]),'slots':n,'period':h,'market':f,'buffer':b}
        for i,(m,n,h,f,b) in enumerate(itertools.product(range(36),(10,30,60),(5,10,20),(0,1),(1,2)))]


def search():
    meta,a=load_execution();D=len(a['open']);dates=np.array(meta['calendar'][meta['start']:]);dates=dates[1:]
    matrix=np.lib.format.open_memmap(OUT/'returns.npy',mode='w+',dtype='float64',shape=(1296,D-1))
    closedmatrix=np.lib.format.open_memmap(OUT/'closed_daily.npy',mode='w+',dtype='int16',shape=(1296,D-1));rows=[];yearrows=[]
    begun=time.perf_counter()
    for p in params():
        ret,nav,exp,to,ms,_,_,_,_,closed_days=run_trial(meta,a,p)
        i=p['trial_id'];matrix[i]=ret;closedmatrix[i]=closed_days
        years=[]
        for year in range(2016,2026):
            ok=np.char.startswith(dates,str(year));s=stats(ret[ok]);years.append(s['total_return'])
            yearrows.append({**p,'year':year,**s,'closed_holdings':int(closed_days[ok].sum())})
        # Complete holding count per year is verified with detailed finalists,
        # coarse train gate conservatively requires completed exits proxy counts later.
        row={**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],
          'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_skips_or_partials':int(ms[4]),
          'stale_write_downs':int(ms[5]),'residual_positions':int(ms[6]),'bankrupt':bool(ms[7]),
          'average_hold_days':ms[8],'annual_turnover':float(to.mean()*252),'mean_exposure':float(exp.mean()),
          'worst_year':min(years),'positive_years':int(sum(y>0 for y in years)),
          'behavior_hash':digest(np.round(ret,12).tolist()),'data_version':read_json(OUT/'frozen.json')['data_version']}
        rows.append(row)
        if (i+1)%108==0:
            pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig')
            print('trials',i+1,'elapsed',round(time.perf_counter()-begun,1),flush=True)
    matrix.flush();closedmatrix.flush();pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(yearrows).to_csv(OUT/'trial_years.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'search_status.json',{'complete':True,'trials':1296,'runtime_seconds':time.perf_counter()-begun,'code_version':code_version()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','prepare','search']);args=p.parse_args()
    {'freeze':freeze,'prepare':prepare,'search':search}[args.stage]()
