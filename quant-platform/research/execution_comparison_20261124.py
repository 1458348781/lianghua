"""Paired descriptive comparison of the physically capped execution accounts."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[1] / "reports" / "iter-v2"
OUT = ROOT / "research-continuation-20261124"
PHYSICAL = ROOT / "opening-slices-20261124" / "wallet" / "physical"


def direction_summary(executions):
    sources = {
        "对照 原股票模型": executions.query("mode == 'daily'"),
        "R61 下跌日市场敏感度": pd.read_csv(ROOT / "downside-beta-20261124/development-phases.csv").query("trial_id == 1"),
        "R62 因子动量": pd.read_csv(ROOT / "factor-momentum-20261124/development-phases.csv").query("name == '因子动量'"),
        "R63 成交额风格择时": pd.read_csv(ROOT / "liquidity-leadership-20261124/development.csv").query("candidate == 1"),
        "R64 开盘分单": executions.query("mode == 'slices'"),
        "R65 价格反应迟滞": pd.read_csv(ROOT / "price-delay-20261124/development.csv").query("name == 'high_delay' and cost == 1"),
        "R66 分钟成交均价排序": pd.read_csv(ROOT / "minute-price-impact-20261124/development.csv").query("name == 'low_Q' and cost == 1"),
    }
    rows = []
    for label, account in sources.items():
        a = account.set_index("phase").sort_index()
        if list(a.index) != list(range(20)) or a[["drawdown", "cagr"]].isna().any().any():
            raise ValueError(f"Incomplete phase record for {label}")
        dd = a.drawdown.abs()
        dd_pass = dd.le(.20)
        rows.append({
            "方向": label, "固定年化": a.cagr.loc[0], "固定回撤": dd.loc[0],
            "起点中位年化": a.cagr.median(), "起点中位回撤": dd.median(),
            "回撤达标起点数": int(dd_pass.sum()), "年化25%且回撤达标数": int((a.cagr.ge(.25) & dd_pass).sum()),
            "年化22.5%且回撤达标数": int((a.cagr.ge(.225) & dd_pass).sum()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "全部方向.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(PHYSICAL / "development.csv")
    base = frame.loc[frame.mult.eq(1)].copy()
    direction_summary(base)
    base["max_dd"] = base.drawdown.abs()
    base["joint_target"] = base.cagr.ge(.25) & base.max_dd.le(.20)
    base["joint_reporting_floor"] = base.cagr.ge(.225) & base.max_dd.le(.20)
    base[["phase", "mode", "cagr", "max_dd", "joint_target", "joint_reporting_floor"]].to_csv(
        OUT / "成交方式逐起点.csv", index=False, encoding="utf-8-sig"
    )
    if base.groupby("mode").phase.nunique().to_dict() != {"daily": 20, "open": 20, "slices": 20}:
        raise ValueError("The three arms must each contain 20 complete phases.")
    w = base.pivot(index="phase", columns="mode", values=["cagr", "max_dd"])
    paired = pd.DataFrame({
        "net_cagr_change": w["cagr"]["slices"] - w["cagr"]["open"],
        "max_dd_change": w["max_dd"]["slices"] - w["max_dd"]["open"],
        "cagr_change_vs_baseline": w["cagr"]["slices"] - w["cagr"]["daily"],
    })
    paired.to_csv(OUT / "分单配对差.csv", encoding="utf-8-sig")
    summary = base.groupby("mode").agg(
        median_cagr=("cagr", "median"), median_maxdd=("max_dd", "median"),
        phases_at_target=("joint_target", "sum"),
        phases_at_reporting_floor=("joint_reporting_floor", "sum"),
    )
    summary.to_csv(OUT / "成交方式汇总.csv", encoding="utf-8-sig")
    daily = pd.read_parquet(PHYSICAL / "nav.parquet", columns=["date", "phase", "mode", "mult", "ret"])
    daily = daily.loc[daily.mult.eq(1)].copy()
    daily["year"] = pd.to_datetime(daily.date).dt.year
    daily["gross_multiplier"] = 1 + daily.ret
    if daily.duplicated(["date", "phase", "mode"]).any():
        raise ValueError("Duplicate account marks on a trade date.")
    years = daily.groupby(["mode", "phase", "year"]).gross_multiplier.prod().sub(1).rename("return").reset_index()
    years.to_csv(OUT / "成交方式各起点逐年累计.csv", index=False, encoding="utf-8-sig")
    annual = years.groupby(["mode", "year"])["return"].agg(
        phase_median="median", positive_phases=lambda r: int(r.gt(0).sum())
    ).join(years.loc[years.phase.eq(0)].set_index(["mode", "year"])["return"].rename("fixed_phase"))
    annual.to_csv(OUT / "成交方式逐年比较.csv", encoding="utf-8-sig")

    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 11})
    fig, ax = plt.subplots(figsize=(8.4, 5.25))
    fig.subplots_adjust(left=.12, right=.97, bottom=.19, top=.9)
    for phase in w.index:
        ax.plot([w.loc[phase, ("max_dd", mode)] for mode in ("open", "slices")],
                [w.loc[phase, ("cagr", mode)] for mode in ("open", "slices")],
                color="#bcc6d0", linewidth=0.8, zorder=1)
    for mode, label, color in (("open", "09:30 一次买入", "#4c718c"), ("slices", "首30分钟分单", "#bd562c")):
        sub = base.loc[base["mode"].eq(mode)]
        ax.scatter(sub.max_dd, sub.cagr, color=color, s=36, label=label, zorder=3)
        first = sub.loc[sub.phase.eq(0)].iloc[0]
        ax.scatter(first.max_dd, first.cagr, marker="o", s=93, facecolor="none",
                   edgecolor=color, linewidth=1.6, zorder=4)
    ax.axvline(.20, linestyle="--", color="#666666", linewidth=1)
    ax.axhline(.25, linestyle="--", color="#666666", linewidth=1)
    ax.xaxis.set_major_locator(MultipleLocator(.02))
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(xlabel="最大回撤（越靠左越小）", ylabel="费用后复合年化收益",
           title="同一调仓起点下，两种买入方式的收益与回撤")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=.95, edgecolor="none")
    ax.spines[["right", "top"]].set_visible(False)
    fig.text(.01, .002, "2018—2022 年，20 个起点。连线连接同一起点，外圈标出原起点，虚线标出 25% 年化和 20% 回撤。", fontsize=8)
    fig.savefig(OUT / "分单与开盘买入.png", dpi=175, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)
    print(summary.to_string())
    print("Paired CAGR increases, drawdown increases:", tuple((paired.iloc[:, :2] > 0).sum()))
    print("Median paired changes:", np.round(paired.median(), 5).to_dict())


if __name__ == "__main__":
    main()
