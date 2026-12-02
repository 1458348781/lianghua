"""Independent cash accounts for a registered 30-minute execution schedule."""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from research.common import digest, read_json, write_json
from research.opening_slices_cache_20261124 import WALLET
from research.opening_slices_20261124 import ORIG,ROOT
from research.target_return_research import load_execution, simulate, stats
from research.p0_constants import DEFECTS


@dataclass
class Position:
    units: float
    mark: float
    bought: int
    missing: int = 0


def quote_ok(price):
    return np.isfinite(price) and price>0


def run_wallet(a, ranks, orders, minute, start, end, mode, mult, actual_volume=None):
    prices,prints,caps=minute
    slip=.001*mult
    commission=.0003*mult
    tax=.001*mult
    cash=previous=100000.
    positions={}
    trades=[]
    navs=[]
    parents=[]
    partial_matched=[]
    holdings=[]
    bankrupt=False
    for d in range(start,end):
        s=d-1
        review=(d-start)%20==0
        bankrupt |= previous<50000
        for sid,p in list(positions.items()):
            if not bankrupt and not (review and ranks[s,sid]>40):
                continue
            adj=float(a["open"][d,sid])
            raw=float(a["raw_open"][d,sid])
            pre=float(a["pre_close"][d,sid])
            available=float(a["amount20"][s,sid])*.005
            if not all(map(quote_ok,[adj,raw,pre,available])) or raw<=pre*.952:
                continue
            assert p.bought<d
            sold=min(p.units,available/adj)
            if sold<p.units*.999999:
                sold=np.floor(sold*adj/raw/100)*100*raw/adj
            if sold<=0:continue
            shares=sold*adj/raw
            actual=raw*(1-slip)
            amount=shares*actual
            fee=amount*(commission+tax)
            cash+=amount-fee
            trades.append((d,-1,sid,-1,shares,actual,fee,amount-fee))
            p.units-=sold
            if p.units<=1e-9:
                del positions[sid]
        if review and not bankrupt and d<end-1:
            opening_equity=cash+sum(p.units*(float(a["open"][d,sid]) if quote_ok(a["open"][d,sid]) else p.mark)
                                    for sid,p in positions.items())
            free_cash=cash
            scheduled=[]
            for j,sid in enumerate(orders[s,:10]):
                sid=int(sid)
                if sid<0 or sid in positions or len(scheduled)+len(positions)>=10:continue
                raw=float(a["raw_open"][d,sid])
                adj=float(a["open"][d,sid])
                pre=float(a["pre_close"][d,sid])
                daily_amount=float(a["amount20"][s,sid])*.005
                daily_shares=float(a["volume20"][s,sid])*.005
                if not all(map(quote_ok,[raw,adj,pre,daily_amount,daily_shares])):continue
                if not .96*pre<=raw<=1.04*pre:continue
                first=prices[d,j,0]
                if not quote_ok(first) or abs(raw-first)>max(.011,.001*raw):continue
                worst=pre*1.04*(1+slip)
                allotted=min(opening_equity*.095,free_cash/(1+commission),daily_amount)
                lots=int(min(np.floor(allotted/worst/100),np.floor(daily_shares/100)))
                if lots<=0:continue
                reserved=lots*100*worst*(1+commission)
                free_cash-=reserved
                assert free_cash>=-1e-6
                scheduled.append((sid,j,lots,adj/raw,pre,reserved))
            filled=np.zeros(len(scheduled),int)
            spent=np.zeros(len(scheduled))
            for k in range(30 if mode=="slices" else 1):
                for i,(sid,j,lots,factor,pre,reserved) in enumerate(scheduled):
                    due=lots*(k+1)//30-lots*k//30 if mode=="slices" else lots
                    price=prices[d,j,k]
                    if not due or not prints[d,j,k] or not .96*pre<=price<=1.04*pre:continue
                    requested=min(due,int(caps[d,j,k]))*100
                    quantity=requested
                    if actual_volume is not None:
                        printed=float(actual_volume[d,j,k])
                        quantity=min(requested,100*int(printed//100))
                        if quantity != requested:
                            partial_matched.append((d,k,sid,requested,quantity,printed))
                        assert quantity<=printed
                    if not quantity:continue
                    actual=price*(1+slip)
                    amount=quantity*actual
                    fee=amount*commission
                    cash-=amount+fee
                    spent[i]+=amount+fee
                    filled[i]+=quantity
                    assert spent[i]<=reserved+1e-6 and cash>=-1e-6
                    if sid not in positions:
                        positions[sid]=Position(0.,price*factor,d)
                    p=positions[sid]
                    p.units+=quantity/factor
                    p.mark=price*factor
                    trades.append((d,k,sid,1,quantity,actual,fee,-amount-fee))
            for i,(sid,j,lots,factor,pre,reserved) in enumerate(scheduled):
                parents.append((d,sid,lots,filled[i],reserved,spent[i]))
        assert len(positions)<=10
        invested=0.
        for sid,p in positions.items():
            close=float(a["close"][d,sid])
            if quote_ok(close):
                p.mark=close
                p.missing=0
            else:
                p.missing+=1
                if p.missing>60:p.mark=0.
            invested+=p.units*p.mark
        equity=cash+invested
        navs.append((d,equity/previous-1,equity,cash,invested/equity,len(positions)))
        previous=equity
    return (pd.DataFrame(navs,columns=["day","ret","equity","cash","exposure","holdings"]),
            pd.DataFrame(trades,columns=["day","minute","sid","side","shares","price","fee","cashflow"]),
            pd.DataFrame(parents,columns=["day","sid","target_lots","filled_shares","reserved","spent"]),
            pd.DataFrame(partial_matched,columns=["day","minute","sid","requested","matched","printed"]))


def audit(trades,nav,a,parents,slip,dates):
    assert not trades.empty
    assert (100000.+trades.cashflow.cumsum()).min()>=-1e-6
    assert (trades[trades.side==1].shares%100==0).all()
    assert (parents.spent<=parents.reserved+1e-6).all()
    cash=100000.+trades.groupby("day").cashflow.sum().reindex(nav.day,fill_value=0.).cumsum()
    np.testing.assert_allclose(nav.cash,cash,rtol=0,atol=1e-6)
    # Reconstruct closing equity independently from raw filled shares and the
    # entry-day conversion into adjusted price units, including partial sales.
    units={}
    marks={}
    missing={}
    grouped={d:g for d,g in trades.groupby("day")}
    for n,row in enumerate(nav.itertuples(index=False)):
        d=row.day
        if d in grouped:
            for trade in grouped[d].itertuples(index=False):
                sid=trade.sid
                factor=float(a["open"][d,sid])/float(a["raw_open"][d,sid])
                units[sid]=units.get(sid,0.)+trade.side*trade.shares/factor
                if trade.side==1:
                    marks[sid]=trade.price/(1+slip)*factor
                    missing[sid]=0
                if abs(units[sid])<1e-8:
                    del units[sid]
        for sid in units:
            close=float(a["close"][d,sid])
            if quote_ok(close):
                marks[sid]=close
                missing[sid]=0
            else:
                missing[sid]+=1
                if missing[sid]>60:marks[sid]=0.
        independent=float(cash.iloc[n])+sum(q*marks[k] for k,q in units.items())
        assert abs(independent-row.equity)<1e-5,(dates[d],independent,row.equity)
    summed=trades.assign(amount=trades.price*trades.shares).groupby(["day","sid"])[["shares","amount"]].sum()
    ids=summed.index.get_level_values("sid").to_numpy(int)
    prior=summed.index.get_level_values("day").to_numpy(int)-1
    violations=(summed.shares.to_numpy()>a["volume20"][prior,ids]*.005+.01) | (summed.amount.to_numpy()>a["amount20"][prior,ids]*.005+.01)
    return int(violations.sum())


def main(physical=False):
    spec=read_json(WALLET/"frozen.json")
    dest=WALLET/"physical" if physical else WALLET
    actual_volume=None
    if physical:
        read_json(dest/"protocol.json")
        identity=read_json(dest/"actual-cache.json")
        source=dest/"actual-shares.npy"
        assert hashlib.sha256(source.read_bytes()).hexdigest()==identity["sha256"]
        actual_volume=np.load(source,mmap_mode="r")
    meta,a=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    start=int(np.searchsorted(dates,"2018-01-01"))
    end=int(np.searchsorted(dates,"2023-01-01"))
    ranks=np.load(ORIG/"prediction-ranks.npy",mmap_mode="r")
    orders=np.load(ORIG/"orders.npy",mmap_mode="r")
    file=np.load(WALLET/"minute-cache.npz")
    minute=tuple(file[k] for k in ["prices","prints","caps"])
    assert minute[0].shape==(end,10,30)
    old=pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query("trial_id==0 and category=='devphase'").set_index("start")
    frames={k:[] for k in ["nav","trades","parents","physical_rejections"]}
    records=[]
    for phase in range(20):
        lo=start+phase
        z=simulate(a["open"],a["close"],a["raw_open"],a["pre_close"],a["amount20"],a["volume20"],ranks,orders,np.ones(end,bool),lo,end,10,20,0,4,1.,100000.,True,False)
        behavior=digest(np.round(z[5][:,:7],8).tolist())
        assert old.loc[dates[lo],"behavior_hash"]==behavior
        records.append({"mode":"daily","mult":1.,"phase":phase,"exposure":np.r_[np.zeros(phase),z[2]].mean(),
                        "behavior_hash":behavior,"capacity_excesses":int(old.loc[dates[lo],"capacity_excesses"]),
                        **stats(np.r_[np.zeros(phase),z[0]])})
        for mode in ["open","slices"]:
            for mult in [1.,2.]:
                nav,tr,pa,rejected=run_wallet(a,ranks,orders,minute,lo,end,mode,mult,actual_volume)
                cap=audit(tr,nav,a,pa,mult*.001,dates)
                behavior=digest(np.round(tr.to_numpy(),8).tolist())
                records.append({"mode":mode,"mult":mult,"phase":phase,"exposure":np.r_[np.zeros(phase),nav.exposure].mean(),
                                "target_shares":100*pa.target_lots.sum(),"filled_shares":pa.filled_shares.sum(),"cash_min":nav.cash.min(),
                                "capacity_excesses":cap,"behavior_hash":behavior,**stats(np.r_[np.zeros(phase),nav.ret])})
                for k,frame in zip(["nav","trades","parents","physical_rejections"],[nav,tr,pa,rejected]):
                    if frame.empty:continue
                    frame["date"]=dates[frame.day]
                    if "sid" in frame:frame["symbol"]=np.array(meta["symbols"])[frame.sid]
                    frames[k].append(frame.assign(mode=mode,mult=mult,phase=phase))
        if phase%5==0:print("wallet phase",phase,flush=True)
    result=pd.DataFrame(records)
    result.to_csv(dest/"development.csv",index=False)
    for tag,parts in frames.items():
        if parts:pd.concat(parts,ignore_index=True).to_parquet(dest/(tag+".parquet"),index=False)
    summary=[]
    for (mode,mult),g in result.groupby(["mode","mult"]):
        p=g[g.phase==0].iloc[0]
        summary.append({"mode":mode,"mult":mult,"phase0_cagr":p.cagr,"phase0_dd":p.drawdown,
                        "median_cagr":g.cagr.median(),"median_dd":g.drawdown.median(),"n_dd20":int((g.drawdown>=-.2).sum()),
                        "phase0_exposure":p.exposure,"cap_breaches":int(g.capacity_excesses.sum()),
                        "phase0_fill_share":p.filled_shares/p.target_shares if mode!="daily" else None})
    summary=pd.DataFrame(summary)
    summary.to_csv(dest/"summary.csv",index=False)
    x=summary[(summary["mode"]=="slices")&(summary.mult==1)].iloc[0]
    y=summary[(summary["mode"]=="slices")&(summary.mult==2)].iloc[0]
    gates={"phase0_return":bool(x.phase0_cagr>=.225),"phase0_drawdown":bool(x.phase0_dd>=-.2),
           "median_return":bool(x.median_cagr>=.225),"drawdown_16_of_20":bool(x.n_dd20>=16),
           "all_caps":bool(x.cap_breaches==0 and y.cap_breaches==0),
           "cost2_positive":bool(y.phase0_cagr>0 and y.median_cagr>0)}
    write_json(dest/"result.json",{"timestamp":datetime.now(timezone.utc).isoformat(),"frozen_protocol":spec,
               "actual_market_volume_physical_cap_applied":physical,
               "dev_passed":all(gates.values()),"checks":gates,"history_end":dates[end-1],"reference_replays":20,
               "new_wallet_calls":80,"phases":20,"action_order":"sell 09:30, reserve all parents, process children clock then original rank",
               "independent_nav_reconstruction_passed":True,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    display=summary.copy()
    for c in ["phase0_cagr","phase0_dd","median_cagr","median_dd","phase0_exposure","phase0_fill_share"]:
        display[c]*=100
    report=f"""# 独立账户的首30分钟分单复核

2018—2022开发期判定{'通过' if all(gates.values()) else '淘汰'}。原基准费用下，分单账户固定起点年化{x.phase0_cagr:.2%}、最大回撤{abs(x.phase0_dd):.2%}，全部20起点年化中位{x.median_cagr:.2%}、回撤中位{abs(x.median_dd):.2%}，{int(x.n_dd20)}/20起点满足20%上限。双倍费用的固定起点年化{y.phase0_cagr:.2%}、20起点年化中位{y.median_cagr:.2%}。

{display.to_markdown(index=False,floatfmt='.2f')}

表中收益、回撤、仓位与成交比例均为百分数。daily为原日线账户，open为按同一事前预算的09:30一次成交，slices为首30分钟顺序分单。三者均从10万元起步。mult为费用倍数。phase0_fill_share分母为该账户自行生成的所有拟买股数，因部分成交会影响以后的权益、现金和仓位，各账户未来订单与分母均可不同。

每个调仓日先卖出不符合条件的持仓，随后以09:30可见权益和剩余现金确定并锁定所有父单的现金与空位，以最坏允许价格确定整手后，按时间和股票排名依次成交。每份子单按真实数量付费，未成交份额不追加。现金及收盘权益已用逐笔成交独立重建，对每个账户逐日核对。原日线20条开发期成交指纹全部复现。完整证据见冻结方案、分钟行情来源清单、每个账户逐笔成交、父单、现金及权益。每个策略起点只是一条回放序列，20个起点不独立。

半小时成交覆盖仍是模拟结果，历史同钟容量和报价不能证明竞价排队成交。卖出用原有日线开盘假设，复权数量近似，退市股票历史全集不全。{DEFECTS}
"""
    if physical:
        report+="\n本版先用历史同钟量计算请求，撮合时用当分钟市场实际全部成交量给出整手物理上限。超过实际量的部分未成交，也未重新分配剩余分钟。后续调仓使用实际现金与持仓重新计算，所有20起点及双倍费用均已重放。此口径仍允许单笔占用该分钟全部成交，属于乐观上界。原无物理上限账本保留在上一级目录。\n"
    (dest/"结论.md").write_text(report,encoding="utf-8")
    print(summary.to_string(index=False))
    print(gates)


if __name__=="__main__":
    import sys
    main(physical=sys.argv[1:]==["physical"])
