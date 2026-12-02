"""Replay the frozen three-stock account, changing only rank-exit resubmission."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from research import concentration_research
from research.concentration_opening_capacity import build_quotes, minute_ceiling
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, stats


ROOT = Path("reports/iter-v2")
OUT = ROOT / "concentration-next-20261124"
CACHE = ROOT / "adaptive-window/rolling/cache"
LEGACY = ROOT / "two-strategies-2026-20261124/concentration/capacity-corrected-daily.csv"


def main(opening=False):
    if not (OUT / "卖单顺延预登记.md").is_file():
        raise FileNotFoundError("missing research registration")
    meta, arrays = load_execution()
    dates = np.array(meta["calendar"][meta["start"]:])
    first = dates.searchsorted("2018-01-01")
    end = dates.searchsorted("2026-01-01")
    assert dates[end - 1] == "2025-12-31"
    timeline = dates[first:end]
    periods = {"2018–2022": timeline < "2023-01-01", "2023–2025": timeline >= "2023-01-01",
               "2018–2025": np.ones(len(timeline), bool)}
    prefix = "卖单顺延"
    base_name = "原日容量"
    if opening:
        assert (OUT / "卖单顺延开盘复核预登记.md").is_file()
        prefix = "开盘双限卖单顺延"
        base_name = "原开盘双限"
        volumes, matched = build_quotes(dates, np.array(meta["symbols"]), arrays["raw_open"], first)
        ceiling, _ = minute_ceiling(volumes, matched, first)
        minute_cap = np.asarray(arrays["volume20"], dtype=np.float64).copy()
        minute_cap[:-1] = np.minimum(minute_cap[:-1], ceiling[1:]/.005)
        arrays = dict(arrays, volume20=minute_cap)
        reference = pd.read_parquet(OUT / "开盘执行逐日净值.parquet",
                                    filters=[("mode","=","开盘容量")])
    ranks = np.load(CACHE / "prediction-ranks.npy", mmap_mode="r")
    orders = np.load(CACHE / "orders.npy", mmap_mode="r")
    params = concentration_research.configurations()[184]
    if not opening:
        symbol = meta["symbols"].index("603389.SH")
        day = np.arange(first+15, end, params["period"])
        day = day[(dates[day] >= "2025-03-31") & (dates[day] <= "2025-10-28")]
        day = np.sort(np.r_[day, dates.searchsorted(["2025-06-03","2025-06-04"])])
        pd.DataFrame({"日期":dates[day], "前日模型排名":ranks[day-1,symbol],
                      "原定调仓":(day-first-15)%params["period"]==0,
                      "开盘":arrays["raw_open"][day,symbol], "参考前收":arrays["pre_close"][day,symbol],
                      "前20日均量":arrays["volume20"][day-1,symbol],
                      "前20日均额":arrays["amount20"][day-1,symbol]}).to_csv(
                          OUT/"亚振家居清仓条件.csv", index=False, encoding="utf-8-sig")
    fills_out, rows, yearly = [], [], []
    for phase in range(params["period"]):
        start = first + phase
        for cost in (1, 2):
            for retry in (False, True):
                arm = "顺延" if retry else base_name
                account = concentration_research.execute(
                    arrays, params, start, end, mult=cost, record=True, rank_inputs=(ranks, orders),
                    enforce_daily_capacity=True, allow_final_open=True, carry_rank_exit=retry)
                returns = np.r_[np.zeros(phase), account[0]]
                trades = account[5]
                assert aggregate_capacity(trades, arrays, start, end) == 0
                np.testing.assert_allclose((1+returns).cumprod()[-1]*params["cash"], account[1][-1])
                if cost == 1 and not retry and (opening or phase == 15):
                    old = (reference.loc[reference.phase.eq(phase) & reference.date.ge(dates[start])]
                           if opening else pd.read_csv(LEGACY,usecols=["date","nav"],nrows=end-start))
                    np.testing.assert_array_equal(old.date, dates[start:end])
                    np.testing.assert_allclose(old.nav, account[1], atol=2e-8, rtol=0)
                day = trades[:,0].astype(int)
                side = trades[:,2]
                off_cycle = (day - start) % params["period"] != 0
                prior_low = np.minimum.accumulate(np.r_[params["cash"], account[1][:-1]])
                forced = prior_low[day-start] < params["cash"]*.5
                delayed = off_cycle & ~forced
                assert (side[off_cycle] < 0).all()
                assert (trades[side<0,8] >= 1).all()
                assert account[4][9] >= -1e-6
                if not retry:
                    assert not delayed.any()
                if phase == 15 and cost == 1:
                    for fill, date, late in zip(trades, dates[day], delayed):
                        fills_out.append(dict(方案=arm, 日期=date, 代码=meta["symbols"][int(fill[1])],
                                              买卖="买" if fill[2]>0 else "卖", 股数=fill[3],
                                              含滑点价格=fill[4], 净现金流=fill[5], 顺延成交=late))
                for label, take in periods.items():
                    s = stats(returns[take])
                    on_sample = take[day-first]
                    rows.append(dict(方案=arm, 费用倍数=cost, 起点=phase, 区间=label,
                                     净年化=s["cagr"], 最大回撤=-s["drawdown"],
                                     累计收益=s["total_return"], 顺延卖单数=sum(delayed & on_sample),
                                     容量违规=0, 双目标达标=s["cagr"]>=.30 and -s["drawdown"]<=.15))
                for year in range(2018,2026):
                    take=np.char.startswith(timeline, str(year))
                    yr=stats(returns[take])
                    yearly.append(dict(方案=arm, 费用倍数=cost, 起点=phase, 年份=year,
                                       净收益=yr["total_return"], 年内最大回撤=-yr["drawdown"]))
    def save(frame, name):
        frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    results = pd.DataFrame(rows)
    save(results, prefix+"各起点.csv")
    save(pd.DataFrame(yearly), prefix+"各年度.csv")
    save(pd.DataFrame(fills_out), prefix+"原起点逐笔.csv")
    keys=["费用倍数","区间","起点"]
    base=results[results.方案.eq(base_name)].set_index(keys)
    trial=results[results.方案.eq("顺延")].set_index(keys)
    pairs=trial[["净年化","最大回撤"]]-base[["净年化","最大回撤"]]
    pairs["年化提高和回撤缩小"]=(pairs.净年化>1e-12)&(pairs.最大回撤< -1e-12)
    save(pairs.reset_index(), prefix+"配对差.csv")
    print(results.groupby(["费用倍数","区间","方案"])[["净年化","最大回撤"]].median().to_string())
    print(pairs.groupby(level=[0,1]).年化提高和回撤缩小.sum().to_string())


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--opening", action="store_true")
    main(parser.parse_args().opening)
