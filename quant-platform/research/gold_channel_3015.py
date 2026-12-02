"""An integer-share gold/cash account and a separate perfect-foresight terminal bound."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import read_json,write_json
from research.p0_constants import DEFECTS
from research.target_return_research import stats

ROOT=Path("reports/iter-v2")
OUT=ROOT/"target3015-20261124/R74"
DATA=ROOT/"gold-diversification-20261106/data"
INITIAL=100000.


def state(close):
    price=pd.Series(close)
    high=price.shift(1).rolling(20,min_periods=20).max()
    low=price.shift(1).rolling(10,min_periods=10).min()
    changes=np.select([price>high,price<low],[1.,0.],default=np.nan)
    return pd.Series(changes).ffill().fillna(0).astype(bool).to_numpy(),high.to_numpy(),low.to_numpy()


def ideal_segments(op,cl,start,end):
    # Index of the final close is end-1. The last segment can be a single intraday mark.
    rows=[]
    for t in range(start,end,20):
        next_t=t+20
        final=next_t>=end
        exit_day=end-1 if final else next_t
        terminal=cl[exit_day] if final else op[exit_day]
        relative=terminal/op[t]
        rows.append((t,exit_day,final,relative,max(1.,relative)))
    return rows


def simulate_etf(a,signal,start,end,cost):
    cash=INITIAL;shares=0
    equity=np.full(end-start,np.nan)
    volume_cap=a["vol20"];amount_cap=a["amount20"]
    fills=[];residual=[];orders=[]
    slip=.001*cost;comm=.0003*cost;stamp=.001*cost
    last_buy=-1
    for t in range(start,end):
        op=a["open"][t];cl=a["close"][t]
        if (t-start)%20==0:
            desired=int(np.floor(.95*(cash+shares*op)/op/100)*100) if signal[t-1] else 0
            diff=desired-shares
            pre=a["pre_close"][t]
            quota=int(np.floor(min(volume_cap[t-1],amount_cap[t-1]/op)*.005/100)*100)
            assert quota>=0
            qty=0
            if diff>0 and abs(op/pre-1)<=.04:
                price=op*(1+slip)
                affordable=int(np.floor(cash/(price*(1+comm))/100)*100)
                qty=min(diff,quota,affordable)
            elif diff<0 and op>pre*.952:
                price=op*(1-slip)
                qty=-min(-diff,quota,shares)
            if qty:
                value=abs(qty)*price
                fee=value*(comm+(stamp if qty<0 else 0))
                cashflow=-qty*price-fee
                cash+=cashflow
                shares+=qty
                if qty>0:
                    last_buy=t
                else:
                    assert last_buy<t
                fills.append((t,qty,price,fee,cashflow,cash,shares))
            assert shares>=0 and shares%100==0 and cash>=-1e-8
            residual.append((t,diff-qty))
            orders.append((t,int(signal[t-1]),desired,diff,qty,quota))
        equity[t-start]=cash+shares*cl
    tr=pd.DataFrame(fills,columns=["day","signed_shares","price","fee","cashflow","cash","shares"])
    # Independently rebuild balances over each trading day directly from all signed fills.
    indices=np.arange(start,end)
    increments=tr.set_index("day")[["signed_shares","cashflow"]].reindex(indices,fill_value=0)
    reconstructed=INITIAL+increments.cashflow.cumsum().to_numpy()+increments.signed_shares.cumsum().to_numpy()*a["close"][start:end]
    np.testing.assert_allclose(reconstructed,equity,atol=2e-8,rtol=0)
    return equity,tr,np.array(orders,dtype=int)


def main():
    read_json(OUT/"frozen.json")
    day_file=DATA/"quotes.csv"
    frame=pd.read_csv(day_file).query("date<='2022-12-30'").reset_index(drop=True)
    calendar=read_json(ROOT/"factor-census/input_identity.json")["calendar"]
    calendar=[x for x in calendar if frame.date.iloc[0]<=x<=frame.date.iloc[-1]]
    assert list(frame.date)==calendar and not frame.date.duplicated().any()
    dates=frame.date.to_numpy()
    lo=int(np.searchsorted(dates,"2018-01-01")); end=len(dates)
    assert dates[lo]=="2018-01-02" and dates[-1]=="2022-12-30"
    frame["vol20"]=frame.volume_shares.rolling(20,min_periods=20).mean()
    frame["amount20"]=frame.amount_yuan.rolling(20,min_periods=20).mean()
    a={k:frame[k].to_numpy() for k in ("open","close","pre_close","vol20","amount20")}
    assert all(np.isfinite(x[lo-1:]).all() and (x[lo-1:]>0).all() for x in a.values())
    signal,upper,lower=state(a["close"])
    # Equal the previous high for the first 21 days, break out, remain on a tie, break down.
    example=np.r_[np.ones(21),1.1,1.,.9]
    np.testing.assert_array_equal(state(example)[0],np.r_[np.zeros(21,bool),True,True,False])
    for cut in (lo,lo+208,end-41):
        np.testing.assert_array_equal(state(a["close"][:cut])[0],signal[:cut])
    pd.DataFrame({"date":dates,"close":a["close"],"prior20_high":upper,"prior10_low":lower,
                  "holding_at_close":signal}).to_csv(OUT/"daily-state.csv",index=False)
    # Scheduled opens 10, 8, then terminal close 12. Holding only the last leg yields 1.5.
    test_open=np.ones(25)*10;test_open[20]=8;test_close=np.ones(25)*10;test_close[-1]=12
    np.testing.assert_allclose(np.prod([x[-1] for x in ideal_segments(test_open,test_close,0,25)]),1.5)
    rows=[];annual=[];fills=[];schedule=[];curves={};oracles=[];segments=[]
    for phase in range(20):
        start=lo+phase
        intervals=ideal_segments(a["open"],a["close"],start,end)
        bound=np.prod([x[-1] for x in intervals])
        holding=np.prod([x[-2] for x in intervals])
        np.testing.assert_allclose(holding,a["close"][-1]/a["open"][start],atol=1e-13)
        for t,last,is_close,r,m in intervals:
            segments.append(dict(phase=phase,entry=dates[t],end=dates[last],end_mark="close" if is_close else "open",
                                 realized_gold_multiplier=r,foreknowledge_multiplier=m))
        oracles.append(dict(phase=phase,terminal_upper=bound,cagr_upper=bound**(252/(end-lo))-1,
                            full_gold_gross=holding,segments=len(intervals)))
        for name,flags in (("candidate",signal),("buy_hold_control",np.ones(end,dtype=bool))):
            for cost in (1.,2.):
                equity,tr,orders=simulate_etf(a,flags,start,end,cost)
                total=np.r_[np.full(phase+1,INITIAL),equity]
                ret=total[1:]/total[:-1]-1
                assert total[-1]/INITIAL<=bound+1e-10
                tr["phase"],tr["cost"],tr["name"]=phase,cost,name
                tr["date"]=dates[tr.day.astype(int)]
                fills.append(tr)
                order=pd.DataFrame(orders,columns=["day","hold_requested","target","delta","filled","share_cap"])
                order["date"]=dates[order.day]
                order["signal_date"]=dates[order.day-1]
                order["phase"],order["cost"],order["name"]=phase,cost,name
                schedule.append(order)
                assert ((order.filled.abs()<=order.share_cap)&(order.filled%100==0)).all()
                rows.append(dict(name=name,phase=phase,cost=cost,fee_yuan=tr.fee.sum(),total_fills=len(tr),
                                 signed_int_lots=True,held_reviews=int(orders[:,1].sum()),total_reviews=len(orders),**stats(ret)))
                curves[f"{name}_{cost}_{phase}"]=ret
                for year in range(2018,2023):
                    rr=ret[np.char.startswith(dates[lo:].astype(str),str(year))]
                    annual.append(dict(name=name,cost=cost,phase=phase,year=year,annual_return=np.prod(1+rr)-1))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"development.csv",index=False)
    pd.concat(fills,ignore_index=True).to_parquet(OUT/"trades.parquet",index=False)
    pd.concat(schedule,ignore_index=True).to_parquet(OUT/"orders.parquet",index=False)
    pd.DataFrame(annual).to_csv(OUT/"annual.csv",index=False)
    pd.DataFrame(curves,index=dates[lo:]).to_parquet(OUT/"returns.parquet")
    pd.DataFrame(segments).to_csv(OUT/"oracle-intervals.csv",index=False)
    oracle=pd.DataFrame(oracles)
    oracle.to_csv(OUT/"oracle-by-phase.csv",index=False)
    rows=[]
    for (name,cost),g in df.groupby(["name","cost"],sort=False):
        one=g[g.phase.eq(0)].iloc[0];risk=g.drawdown.ge(-.15)
        rows.append(dict(name=name,cost=cost,phase0_cagr=one.cagr,phase0_dd=one.drawdown,
                         median_cagr=g.cagr.median(),median_dd=g.drawdown.median(),n_dd15=int(risk.sum()),
                         n_joint30=int((risk&g.cagr.ge(.30)).sum()),n_joint27=int((risk&g.cagr.ge(.27)).sum()),
                         all20_joint30=bool((risk&g.cagr.ge(.30)).all()),capacity_excesses=0))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/"summary.csv",index=False)
    case=summary.query("name=='candidate' and cost==1").iloc[0]
    ref=summary.query("name=='buy_hold_control' and cost==1").iloc[0]
    passed=bool(case.n_joint30>=16 and summary.query("name=='candidate' and cost==2").iloc[0].median_cagr>0)
    limits=dict(minimum=oracle.cagr_upper.min(),median=oracle.cagr_upper.median(),maximum=oracle.cagr_upper.max(),
                count30=int(oracle.cagr_upper.ge(.30).sum()),count27=int(oracle.cagr_upper.ge(.27).sum()))
    write_json(OUT/"result.json",dict(round="R74",dev_pass=passed,history_end=dates[-1],post2022_candidate_evaluated=False,
               oracle=limits,integer_100_shares_all_trades=True,independent_nav_reconstructed_accounts=80,
               max_daily_cash_or_short_violations=0,all_ledger_terminals_below_oracle=True,
               boundary_and_prefix_checks=True,source_through=dates[-1],source_file_sha256=sha256(day_file.read_bytes()).hexdigest(),
               source_code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),frozen_sha256=sha256((OUT/"frozen.json").read_bytes()).hexdigest()))
    pretty=summary.copy();cols=["phase0_cagr","phase0_dd","median_cagr","median_dd"];pretty[cols]*=100
    (OUT/"结论.md").write_text(f"""# 黄金通道与交易频率的事后上界

2018—2022 开发期，518880 黄金 ETF 通道的 20 起点费用后年化中位 {case.median_cagr:.2%}，最大回撤中位 {abs(case.median_dd):.2%}；回撤低于或等于 15% 的 {int(case.n_dd15)}/20 个，同时过 30% 年化的 {int(case.n_joint30)}/20 个，同时过 27% 年化的 {int(case.n_joint27)}/20 个。相同账户固定持有 95% 黄金的年化和回撤中位分别是 {ref.median_cagr:.2%} 和 {abs(ref.median_dd):.2%}。按事前判据该规则{'通过' if passed else '淘汰'}。

{pretty.to_markdown(index=False,floatfmt='.2f')}

信号只比较当日收盘与此前20日或10日的收盘高低界，等于边界时保留原状态。各起点每20个交易日才按前收状态确定开盘持仓，其间持有到下一查验日。账户以实际未复权交易价、100股份额、现金和成交费用重建全部每日权益。买卖均检查历史股数和成交额容量，期末按市值。黄金沿用股票卖出印花税这一保守研究假设。成交价仍属开盘模拟。交易日历与既有行情一致，单位与历史公司行动依据原审计。[ETF 行情审计](../../gold-diversification-20261106/data/数据审计.md)

## 理想交易者的黄金／现金终值上界

对每个起点独立允许提前知道每个持有区间的黄金涨跌，上涨就持有全部黄金，下跌就持有全部现金；同一段内不得再次换仓。从开盘到下个调仓开盘，末段持有到样本末收盘。任意合法的无杠杆黄金份额 f∈[0,1]，区间财富倍率 1+f×(黄金倍率−1) 都不超过 max(1,黄金倍率)。这些单段上界可以逐段相乘；20起点的理想年化上界范围 {limits['minimum']:.2%} 至 {limits['maximum']:.2%}，中位 {limits['median']:.2%}。能够触及 30% 的上界仅 {limits['count30']}/20 个，能触及 27% 的仅 {limits['count27']}/20 个。年化分母使用共有的 {end-lo} 个交易日，各起点启动前持现金。

该上界忽略交易费用、整手、95%上限、排队与15%回撤，且使用了未来涨跌。只要不足16个起点触及目标，便可排除在当前资产、同一日历与频率下存在符合多起点目标的黄金／现金规则；上界过线的起点也只表示数学上尚未排除。不能外推到不同资产或不同交易日期。[逐起点界](oracle-by-phase.csv) · [逐段价格与倍率](oracle-intervals.csv)

只用原数据、未调窗、未计算候选2023年以后的结果。{DEFECTS} 黄金账户仅交易ETF，开发期股票复权股数、ST和退市资料不进入其净值。
""",encoding="utf8")
    print(summary.to_string(index=False));print(limits)


if __name__=="__main__":main()
