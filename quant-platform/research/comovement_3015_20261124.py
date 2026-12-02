"""One frozen stock/cash rule based on the fraction of variance shared by the market."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import digest, read_json, write_json
from research.p0_constants import DEFECTS
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, simulate, stats

ROOT = Path("reports/iter-v2")
OUT = ROOT / "comovement-3015-20261124"


def observed_returns(close, volume):
    values = np.full(close.shape, np.nan)
    ok = ((volume[1:] > 0) & (volume[:-1] > 0) & (close[1:] > 0) & (close[:-1] > 0)
          & np.isfinite(close[1:]) & np.isfinite(close[:-1]))
    values[1:][ok] = close[1:][ok].astype(float) / close[:-1][ok] - 1
    return values


def market_state(close, volume, dates):
    # Chunking over columns preserves the same cross-sectional sums and dates.
    n = len(close)
    total = np.zeros(n)
    names = np.zeros(n, dtype=int)
    sum_var = np.zeros(n)
    var_names = np.zeros(n, dtype=int)
    for left in range(0, close.shape[1], 256):
        ret = observed_returns(close[:, left:left+256], volume[:, left:left+256])
        total += np.nansum(ret, axis=1)
        names += np.isfinite(ret).sum(axis=1)
        rolling = pd.DataFrame(ret).rolling(60, min_periods=60).var().to_numpy()
        sum_var += np.nansum(rolling, axis=1)
        var_names += np.isfinite(rolling).sum(axis=1)
    daily = pd.Series(np.divide(total, names, where=names>0, out=np.full(n, np.nan)), index=dates)
    market_var = daily.rolling(60, min_periods=60).var()
    stock_var = np.divide(sum_var, var_names, where=var_names>0, out=np.full(n, np.nan))
    ratio = market_var.where(market_var.gt(0)).div(np.where(stock_var>0, stock_var, np.nan))
    median = ratio.shift(1).rolling(252, min_periods=252).median()
    stocks = ratio.le(median) & median.gt(0) & ratio.gt(0)
    return pd.DataFrame(dict(market_n=names, stock_var_n=var_names, market_return=daily,
                             market_variance=market_var, stock_variance_mean=stock_var,
                             ratio=ratio, previous_median=median, stocks=stocks))


def validate_signal(close, volume, state, check_days):
    for day in check_days:
        # Calculate a complete 60-return window again straight from its 61 closing prices.
        returns = observed_returns(close[day-60:day+1], volume[day-60:day+1])[1:]
        complete = np.isfinite(returns).all(axis=0)
        numerator = np.nanmean(returns, axis=1).var(ddof=1)
        denominator = returns[:,complete].var(axis=0, ddof=1).mean()
        np.testing.assert_allclose(state.ratio.iloc[day], numerator/denominator, rtol=1e-10)
        np.testing.assert_allclose(state.previous_median.iloc[day], state.ratio.iloc[day-252:day].median())
        prefix = market_state(close[:day+1], volume[:day+1], state.index[:day+1])
        pd.testing.assert_series_equal(prefix.stocks, state.stocks.iloc[:day+1])


def main():
    protocol = read_json(OUT/"frozen.json")
    meta, arrays = load_execution()
    calendar = np.array(meta["calendar"][meta["start"]:])
    end = int(calendar.searchsorted("2023-01-01"))
    start = int(calendar.searchsorted("2018-01-01"))
    dates = calendar[:end]
    trade_inputs = [arrays[key][:end] for key in ("open","close","raw_open","pre_close","amount20","volume20")]
    volume = np.load(ROOT/"target-return/cache/raw_volume.npy", mmap_mode="r")[:end]
    state = market_state(trade_inputs[1], volume, dates)
    validate_signal(trade_inputs[1], volume, state, [start, (end+start)//2, end-1])
    state.to_csv(OUT/"market-state.csv", index_label="date")
    cache = ROOT/"long-horizon/h20/cache"
    original_ranks = np.load(cache/"prediction-ranks.npy", mmap_mode="r")[:end]
    original_orders = np.load(cache/"orders.npy", mmap_mode="r")[:end]
    permit = state.stocks.to_numpy()
    ranks = np.where(permit[:,None], original_ranks, np.int16(32767))
    orders = np.where(permit[:,None], original_orders, np.int16(-1))
    previous = pd.read_csv(ROOT/"liquidity-leadership-20261124/development.csv").query("candidate == 0").set_index("phase")
    rows, annual, paths, fills = [], [], {}, []
    for name, cost, rank, order in (("control",1.,original_ranks,original_orders),
                                    ("common_variance",1.,ranks,orders),
                                    ("common_variance",2.,ranks,orders)):
        for phase in range(20):
            lo = start + phase
            result = simulate(*trade_inputs, rank, order, np.ones(end,dtype=bool), lo, end,
                              10,20,0,4,cost,100000.,True,False)
            returns = np.r_[np.zeros(phase), result[0]]
            paths[f"{name}_{cost:g}_{phase}"] = returns
            tr = result[5]
            behavior = digest(np.round(tr[:,:7],8).tolist())
            buys = tr[tr[:,2]>0]
            assert ((tr[:,0]-lo)%20==0).all() and (buys[:,3]%100 == 0).all()
            assert (tr[tr[:,2]<0,8]>=1).all() and (100000+tr[:,5].cumsum()>=-1e-7).all()
            metrics = stats(returns)
            if name == "control":
                assert behavior == previous.loc[phase,"behavior_hash"]
                np.testing.assert_allclose(metrics["cagr"], previous.loc[phase,"cagr"])
            else:
                assert permit[buys[:,0].astype(int)-1].all()
            review = np.arange(lo, end, 20)-1
            rows.append(dict(name=name,cost=cost,phase=phase,start=dates[lo],capacity_excesses=aggregate_capacity(tr, arrays,lo,end),
                             closed=int(result[4][0]),signal_stock_reviews=int(permit[review].sum()),
                             reviews=len(review),behavior_hash=behavior,exposure=float(result[2].sum()/len(returns)),
                             **metrics))
            for year in range(2018,2023):
                values = returns[np.char.startswith(dates[start:],str(year))]
                annual.append(dict(name=name,cost=cost,phase=phase,year=year,annual_return=np.prod(1+values)-1))
            if name == "common_variance":
                trades = pd.DataFrame(tr,columns=["day","symbol_index","side","quantity","price","cashflow","fee","closed_return","age","complete"])
                trades["date"] = dates[tr[:,0].astype(int)]
                trades["symbol"] = np.array(meta["symbols"])[tr[:,1].astype(int)]
                trades["phase"], trades["cost"] = phase,cost
                fills.append(trades)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"development.csv", index=False)
    pd.DataFrame(paths,index=dates[start:]).to_csv(OUT/"daily-returns.csv",index_label="date")
    pd.concat(fills,ignore_index=True).to_parquet(OUT/"trades.parquet",index=False)
    pd.DataFrame(annual).to_csv(OUT/"annual.csv",index=False)
    summary = []
    for (name,cost), g in result.groupby(["name","cost"],sort=False):
        one = g.loc[g.phase.eq(0)].iloc[0]
        acceptable = g.drawdown.ge(-.15)
        summary.append(dict(name=name,cost=cost,phase0_cagr=one.cagr,phase0_dd=one.drawdown,
                            median_cagr=g.cagr.median(),median_dd=g.drawdown.median(),n_dd15=int(acceptable.sum()),
                            n_joint30=int((acceptable & g.cagr.ge(.30)).sum()),
                            n_joint27=int((acceptable & g.cagr.ge(.27)).sum()),
                            all20_joint30=bool((acceptable & g.cagr.ge(.30)).all()),
                            exposure=one.exposure,phase0_closures=one.closed,capacity_excesses=int(g.capacity_excesses.sum())))
    comparison = pd.DataFrame(summary)
    comparison.to_csv(OUT/"summary.csv",index=False)
    c = comparison.iloc[1]
    passed = bool(c.n_joint30 >=16 and comparison.iloc[2].median_cagr>0 and (result.capacity_excesses==0).all())
    one = result.query("name=='common_variance' and cost==1 and phase==0").iloc[0]
    write_json(OUT/"result.json", dict(round=protocol["round"],dev_pass=passed,dev_end=dates[-1],
               strict_joint=int(c.n_joint30),approximate_joint=int(c.n_joint27),candidate_runs=40,
               original_replays=20,complete_trade_hash_matches=20,check_dates=dates[[start,(end+start)//2,end-1]].tolist(),
               prefix_and_direct_variance_checks=True,post2022_evaluated=False,history_version=meta["data_version"],
               frozen_sha256=sha256((OUT/"frozen.json").read_bytes()).hexdigest(),
               code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               recorded_utc=datetime.now(timezone.utc).isoformat()))
    display = comparison.copy()
    for col in ["phase0_cagr","phase0_dd","median_cagr","median_dd","exposure"]:
        display[col] *= 100
    (OUT/"结论.md").write_text(f"""# 共同方差比与股票仓位

2018—2022 年，费用后年化至少 30%、最大回撤至多 15% 同时过线的起点有 {int(c.n_joint30)}/20 个。按年化至少 27% 复核，同时过线的有 {int(c.n_joint27)}/20 个。开发判定为{'通过' if passed else '淘汰'}。

{display.to_markdown(index=False,floatfmt=".2f")}

表中收益、回撤及平均股票敞口以百分数表示。固定起点 {int(one.reviews)} 次计划调仓中，有 {int(one.signal_stock_reviews)} 次允许持股。多数股票在同一天同涨同跌时，等权市场波动会占个股波动的较大份额。该指标同时含上涨和下跌行情。分母仅包括过去 60 日个股收益完整的股票，缺少相邻报价或成交时舍弃该股票的对应观察。相对过去 252 日中位数超过时，账户在既定调仓日尝试卖股，限制成交仍会留下存量。完整回撤依连续权益计算。

逐笔检查 T+1、现金、整手、成交容量、调仓时点及先前收盘的买入许可。20 条对照成交指纹逐一复现。3 个截断窗口手工重算方差比并重建全部前缀开关。20 种起点共享市场数据，仅表征调仓日敏感性。所有开发历史已反复研究。{DEFECTS} 退市全集及真实排队成交仍未知。
""",encoding="utf-8")
    print(comparison.to_string(index=False))


if __name__=="__main__":
    main()
