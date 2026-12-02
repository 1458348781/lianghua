"""Compare matched account paths, and render the risk-return point for every start."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


OUT = Path("reports/iter-v2/concentration-next-20261124")


def main():
    core = pd.read_csv(OUT / "开盘执行逐起点.csv")
    core = core[core.period.eq("2018-2025")].copy()
    core["rule"] = core["mode"].map({"日容量":"原日容量", "开盘容量":"09:30 限量"})
    queued = pd.read_csv(OUT / "开盘双限卖单顺延各起点.csv")
    queued = queued[(queued.费用倍数==1) & queued.区间.eq("2018–2025") & queued.方案.eq("顺延")].copy()
    queued["drawdown"] = -queued.最大回撤
    queued["rule"] = "09:30 限量、余单顺延"
    queued = queued.rename(columns={"起点":"phase", "净年化":"cagr"})
    sliced = pd.read_csv(OUT / "三股分单逐起点.csv")
    sliced = sliced[sliced.period.eq("2018-2025")]
    reference = sliced[sliced["mode"].eq("开盘单点")].sort_values("phase")
    bound = core[core["mode"].eq("开盘容量")].sort_values("phase")
    np.testing.assert_array_equal(reference.phase, bound.phase)
    np.testing.assert_allclose(reference[["cagr","drawdown"]], bound[["cagr","drawdown"]], atol=1e-8,rtol=0)
    sliced = sliced[sliced["mode"].eq("30分钟分单")].copy()
    sliced["rule"] = "买单分 30 分钟"
    together = pd.read_csv(OUT / "买卖分单逐起点.csv")
    together = together[together.period.eq("2018-2025")].copy()
    together["rule"] = "买卖同时分 30 分钟"
    sequential = pd.read_csv(OUT / "先卖后买逐起点.csv")
    sequential = sequential[sequential.period.eq("2018-2025")].copy()
    sequential["rule"] = "先卖 30 分钟，再买 30 分钟"
    features = ["rule","phase","cagr","drawdown"]
    paths = pd.concat([df[features] for df in (core,queued,sliced,together,sequential)], ignore_index=True)
    assert paths.groupby("rule").size().eq(20).all() and len(paths)==120
    paths["max_drawdown"] = -paths.pop("drawdown")
    paths["joint_target"] = paths.cagr.ge(.30) & paths.max_drawdown.le(.15)
    paths.to_csv(OUT / "执行对照逐起点.csv", index=False, encoding="utf-8-sig")

    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False})
    fig, axes = plt.subplots(2,3,figsize=(13.2,7),sharex=True,sharey=True)
    colors = ["#64748b","#227ea4","#7f5ca8","#00856a","#ad7138","#006285"]
    peak = max(.43, paths.cagr.max()+.03)
    right = max(.55, paths.max_drawdown.max()+.04)
    for ax,(name,g),color in zip(axes.flat,paths.groupby("rule",sort=False),colors):
        ax.fill_between([0,.15],.30,peak,color="#d6f2df")
        ax.axvline(.15,linestyle=":",linewidth=1,color="#618277")
        ax.axhline(.30,linestyle=":",linewidth=1,color="#618277")
        ax.scatter(g.max_drawdown, g.cagr, color=color, alpha=.76,s=35,edgecolor="white",linewidth=.5)
        focus=g[g.phase.eq(15)].iloc[0]
        ax.scatter(focus.max_drawdown, focus.cagr, s=92, marker="*", c="#b74913",zorder=4)
        ax.set_title(name,loc="left",fontsize=12)
        ax.grid(color="#d7dee3",alpha=.4,linewidth=.6)
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_xlim(0,right)
        ax.set_ylim(min(-.12,paths.cagr.min()-.03),peak)
        for edge in ["right","top"]: ax.spines[edge].set_visible(False)
    for ax in axes[-1]: ax.set_xlabel("最大回撤（逐日收盘净值）")
    for ax in axes[:,0]: ax.set_ylabel("费用后复合年化")
    fig.suptitle("三股策略在 20 个调仓起点的表现",x=.075,ha="left",fontsize=17)
    fig.text(.075,.905,"2018—2025 年 · 每点一个起点 · 星号为原先关注的起点 · 绿色区域为年化 30% 及回撤 15% 的目标",fontsize=10)
    fig.tight_layout(rect=[0,0,1,.9])
    fig.savefig(OUT / "各起点收益回撤.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
