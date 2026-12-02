"""Year and drawdown attribution of a fixed, already studied stock strategy."""
from pathlib import Path
import numpy as np
import pandas as pd
from research.common import digest, write_json, read_json
from research.target_return_research import load_execution, simulate, stats
from research.p0_constants import DEFECTS


ROOT = Path("reports/iter-v2")
OUT = ROOT / "phase-attribution-20261124"
REFERENCE = ROOT / "asset-momentum-20261106"


def replay():
    read_json(OUT / "protocol.json")
    meta, arrays = load_execution()
    calendar = np.array(meta["calendar"][meta["start"]:])
    cache = ROOT / "long-horizon/h20/cache"
    ranks = np.load(cache / "prediction-ranks.npy", mmap_mode="r")
    orders = np.load(cache / "orders.npy", mmap_mode="r")
    lo = int(np.searchsorted(calendar, "2018-01-01"))
    end = int(np.searchsorted(calendar, "2026-01-01"))
    dates = pd.to_datetime(calendar[lo:end])
    frozen = pd.read_csv(REFERENCE / "ledger.csv").query(
        "trial_id == 0 and category == 'fullphase'").set_index("start")
    scores = pd.read_csv(REFERENCE / "full-phases.csv").query("trial_id == 0").set_index("phase")
    paths = pd.DataFrame(index=dates)
    manifest = []
    for phase in range(20):
        start = lo + phase
        result = simulate(arrays["open"], arrays["close"], arrays["raw_open"],
                          arrays["pre_close"], arrays["amount20"], arrays["volume20"],
                          ranks, orders, np.ones(len(calendar), dtype=bool),
                          start, end, 10, 20, 0, 4, 1., 100000., True, False)
        returns = np.r_[np.zeros(phase), result[0]]
        behavior = digest(np.round(result[5][:, :7], 8).tolist())
        assert behavior == frozen.loc[calendar[start], "behavior_hash"]
        full = stats(returns)
        np.testing.assert_allclose([full[k] for k in ["cagr","drawdown"]],
                                   scores.loc[phase, ["cagr","drawdown"]].to_numpy(dtype=float),
                                   rtol=0, atol=1e-11)
        paths[phase] = returns
        manifest.append({"phase": phase, "initial_date": calendar[start], "behavior_hash": behavior, **full})
    pd.DataFrame(manifest).to_csv(OUT / "replay-verification.csv", index=False)
    return paths


def annual_tables(paths):
    logs = np.log1p(paths)
    annual = logs.groupby(logs.index.year).sum()
    excess = annual.sub(annual.mean(axis=1), axis=0)
    total = logs.sum()
    np.testing.assert_allclose(excess.sum(), total - total.mean(), rtol=0, atol=1e-12)
    yearly = pd.concat([frame.rename_axis(index="year", columns="phase").stack().rename(name)
                        for name,frame in [("return",np.expm1(annual)),("log",annual),
                                          ("excess_log",excess),("rank",annual.rank(axis=1, ascending=False,method="min"))]],axis=1)
    yearly.to_csv(OUT / "all-phases-by-year.csv")
    leaveouts = []
    for year in annual.index:
        remaining = logs.loc[logs.index.year != year]
        difference = remaining.sum() - remaining.sum().mean()
        cagr = np.expm1(remaining.sum() * (252. / len(remaining)))
        ranks = cagr.rank(ascending=False,method="min")
        for phase in paths:
            leaveouts.append({"omit_year":year, "phase":phase, "cagr":cagr[phase],
                              "rank":int(ranks[phase]), "excess_log":difference[phase]})
    leaveouts = pd.DataFrame(leaveouts)
    leaveouts.to_csv(OUT / "all-phases-leave-one-year-out.csv", index=False)
    return logs, excess, yearly, leaveouts


def drawdown_windows(paths, logs):
    """Choose each phase's deepest underwater point. Peak day return is excluded."""
    windows = []
    for phase in paths:
        wealth = np.r_[1., (1 + paths[phase]).cumprod()]
        prior_peak = np.maximum.accumulate(wealth)
        trough = int(np.argmin(wealth / prior_peak))
        peak = int(np.flatnonzero(wealth[:trough+1] == prior_peak[trough])[-1])
        interval = logs.iloc[peak:trough].sum()
        windows.append({"phase":phase,"peak":str(paths.index[peak-1].date()) if peak else "initial",
                        "trough":str(paths.index[trough-1].date()),"sessions":trough-peak,
                        "own_drawdown":wealth[trough]/prior_peak[trough]-1,
                        "geometric_phase_center_during_window":np.expm1(interval.mean()),
                        "own_excess_log_during_window":interval[phase]-interval.mean()})
    windows = pd.DataFrame(windows)
    windows.to_csv(OUT / "phase-drawdown-windows.csv", index=False)
    return windows


def main():
    paths = replay()
    logs, excess, yearly, omissions = annual_tables(paths)
    dd = drawdown_windows(paths, logs)
    base = yearly.xs(0,level="phase").copy()
    base["geometric_center_return"] = np.expm1(base.log - base.excess_log)
    base["cumulative_relative_log"] = base.excess_log.cumsum()
    base = base.join(omissions.query("phase == 0").set_index("omit_year")[["cagr","rank"]].add_prefix("omit_"))
    base.to_csv(OUT / "phase-zero-summary.csv")
    contributions = excess[0].sort_values(ascending=False)
    total = contributions.sum()
    span = dd.iloc[0]
    extremes = (dd.trough.str[:7] == span.trough[:7]).sum()
    result = {"phase0_excess_log_total":total,"year_count_positive":int((contributions>0).sum()),
              "largest_year":int(contributions.index[0]),"top_two_years":[int(n) for n in contributions.index[:2]],
              "two_largest_share_of_net":contributions.iloc[:2].sum()/total,
              "two_largest_share_of_positives":contributions.iloc[:2].sum()/contributions[contributions>0].sum(),
              "one_year_omission_phase0_rank_range":[int(base.omit_rank.min()),int(base.omit_rank.max())],
              "one_year_omission_phase0_cagr_min":base.omit_cagr.min(),"one_year_omission_phase0_cagr_max":base.omit_cagr.max(),
              "phase0_drawdown_window":span.to_dict(),"phases_with_same_trough_month":int(extremes),
              "phase0_excess_log_outside_own_drawdown":total-span.own_excess_log_during_window,
              "replay_count":20,"new_strategies":0}
    write_json(OUT / "result.json", result)
    print(result)
    display=base[["return","geometric_center_return","excess_log","rank","omit_cagr","omit_rank"]].copy()
    for col in ["return","geometric_center_return","excess_log","omit_cagr"]:
        display[col]*=100
    display.columns=["起点0年收益%","相位几何中心年收益%","贡献（对数百分点）","当年排名","删除该年后的年化%","删除该年后的排名"]
    report=f"""# 固定起点的收益从哪里来

2018—2025年，原模型固定起点相对20个起点的等权对数收益中心累计领先{total*100:.2f}个对数百分点。{int((contributions>0).sum())}个年份贡献为正，贡献最大的两个年份是{contributions.index[0]}及{contributions.index[1]}，合计占净领先的{result['two_largest_share_of_net']:.1%}，占所有正贡献的{result['two_largest_share_of_positives']:.1%}。逐次删除一个完整年份，起点0剩余时段的年化介于{base.omit_cagr.min():.2%}至{base.omit_cagr.max():.2%}，在20个起点中排第{int(base.omit_rank.min())}至第{int(base.omit_rank.max())}。

{display.to_markdown(floatfmt='.2f')}

起点0最大回撤从{span.peak}收盘至{span.trough}收盘，共{int(span.sessions)}个交易日，累计{span.own_drawdown:.2%}。同期20个起点收益的几何中心为{span.geometric_phase_center_during_window:.2%}，起点0贡献{span.own_excess_log_during_window*100:+.2f}个对数百分点。移除这段后，其余历史仍有{result['phase0_excess_log_outside_own_drawdown']*100:+.2f}个对数百分点领先。20个起点中有{extremes}个的最大回撤谷底出现在{span.trough[:7]}。这些交易日高度重叠，代表共同风险。

账户均从10万元起步，所有交易按原模型撮合。20份逐笔行为指纹及年化／回撤均复现既有报告。几何中心取20个实际账户的对数收益均值，供归因使用。留一年计算保留原成交轨迹，从已实现收益中删除该年并按剩余交易日折年。不同起点重叠持有同一市场股票，不能按20个独立样本计算显著性。本分析固定解释研究开始前已指定的起点0。

{DEFECTS} 退市全集与开盘真实成交容量仍无法完全核验。历史已用于历轮研究。
"""
    (OUT / "归因.md").write_text(report,encoding="utf-8")


if __name__ == "__main__":
    main()
