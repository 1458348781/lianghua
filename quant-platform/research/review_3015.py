"""Reconcile both targets on individual accounts before aggregating over phases."""
import hashlib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from research.common import write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path("reports/iter-v2")
OUT = ROOT/"target3015-20261124"
CONFIG = [
    ("R67", "市场同步性择时", ROOT/"comovement-3015-20261124", "common_variance"),
    ("R68", "关联股票补涨", ROOT/"peer-leadlag-3015-20261124", "peer_leadlag"),
    ("R69", "历年同月选股", OUT/"R69", "candidate"),
    ("R70", "股票黄金等风险", OUT/"R70", "candidate"),
    ("R71", "渐进上涨动量", ROOT/"pan-continuity-3015-20261124", "continuity"),
    ("R72", "按历史峰谷约束配股", OUT/"R72", "candidate"),
    ("R73", "股票黄金动态配置", OUT/"R73", "candidate"),
    ("R74", "黄金与现金通道择时", OUT/"R74", "candidate"),
    ("R75", "市场流动性风险溢价", OUT/"R75", "candidate"),
    ("R76", "隐含买卖价差补偿", OUT/"R76", "candidate"),
]


def daily_audit(folder, name, cost, rows, daily):
    calendar = pd.DatetimeIndex(daily.index)
    assert len(calendar) == 1215 and calendar.is_unique and calendar.is_monotonic_increasing
    assert calendar[0] == pd.Timestamp('2018-01-02') and calendar[-1] == pd.Timestamp('2022-12-30')
    for phase, record in rows.iterrows():
        keys = (f'{name}_{cost:.1f}_{phase}', f'{name}_{cost:g}_{phase}', f'{name}-{cost:.1f}-{phase}')
        existing = [key for key in keys if key in daily]
        if len(existing) != 1:
            raise KeyError(f'{folder}: could not uniquely identify {keys}')
        r = daily[existing[0]].to_numpy(dtype=float)
        if not np.isfinite(r).all() or (r <= -1).any():
            raise ValueError(f'Invalid daily returns at {existing[0]}')
        nav = np.r_[1., np.cumprod(1+r)]
        dd = nav / np.maximum.accumulate(nav) - 1
        trough = int(np.argmin(dd))
        # With tied highs, use the last peak before the lowest close.
        peak = int(np.flatnonzero(nav[:trough+1] == nav[:trough+1].max())[-1])
        np.testing.assert_allclose([dd[trough], nav[-1]-1], [record.drawdown, record.total_return], atol=1e-9, rtol=0)
        rows.at[phase, 'dd_peak'] = calendar[peak-1].date().isoformat() if peak else '期初'
        rows.at[phase, 'dd_trough'] = calendar[trough-1].date().isoformat() if trough else '期初'
        recoveries = np.flatnonzero(nav[trough+1:] >= nav[peak])
        if len(recoveries):
            rows.at[phase, 'dd_recovery'] = calendar[trough+int(recoveries[0])].date().isoformat()
        for year in range(2018, 2023):
            rows.at[phase, f'return_{year}'] = np.prod(1+r[calendar.year == year])-1


def main():
    parts, rows, hashes = [], [], {}
    for code, title, folder, name in CONFIG:
        path = folder/"development.csv"
        data = pd.read_csv(path)
        selected = data.loc[data.name.eq(name)].copy()
        selected["direction"], selected["label"] = code, title
        parquet = folder/'returns.parquet'
        daily = pd.read_parquet(parquet) if parquet.is_file() else pd.read_csv(folder/'daily-returns.csv', index_col='date')
        for cost, a in selected.groupby("cost"):
            a = a.set_index("phase").sort_index()
            assert list(a.index) == list(range(20))
            assert a[["cagr", "drawdown"]].notna().all().all()
            if code == "R74":
                verified = pd.read_csv(folder/"summary.csv").set_index(["name", "cost"])
                assert a.signed_int_lots.all() and verified.loc[(name, cost), "capacity_excesses"] == 0
            else:
                assert a.capacity_excesses.eq(0).all()
            cap = a.drawdown.ge(-.15)
            joint = cap & a.cagr.ge(.30)
            near = cap & a.cagr.ge(.27)
            # The five complete calendar years include each phase's initial idle cash.
            if a.total_return.isna().any():
                raise ValueError(f"Missing final wealth for {code}")
            a["calendar_cagr"] = (1 + a.total_return) ** (1 / 5) - 1
            compounding_error = ((1 + a.cagr) ** (1215 / 252) - (1 + a.total_return)).abs()
            if compounding_error.max() > 1e-7:
                raise ValueError(f"Trading calendar mismatch for {code}")
            a["drawdown15"], a["joint30"], a["joint27"] = cap, joint, near
            daily_audit(folder, name, cost, a, daily)
            parts.append(a.reset_index())
            rows.append(dict(direction=code, name=title, cost=cost, fixed_cagr=a.cagr.loc[0],
                             fixed_mdd=-a.drawdown.loc[0], median_cagr=a.cagr.median(), median_mdd=-a.drawdown.median(),
                             phases_dd15=int(cap.sum()), phases_joint30=int(joint.sum()), phases_joint27=int(near.sum()),
                             best_net_given_dd15=a.loc[cap, "cagr"].max(),
                             median_calendar_cagr=a.calendar_cagr.median(),
                             calendar_phases_joint27=int((cap & a.calendar_cagr.ge(.27)).sum()),
                             calendar_phases_joint30=int((cap & a.calendar_cagr.ge(.30)).sum())))
        assert set(selected.cost) == {1., 2.}
        hashes[code] = {"source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    all_accounts = pd.concat(parts, ignore_index=True)
    all_accounts.to_csv(OUT/"全部起点.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"方向总表.csv", index=False, encoding="utf-8-sig")
    write_json(OUT/"汇总来源.json", hashes)
    view = all_accounts.loc[all_accounts.cost.eq(1)].copy()
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False, "font.size":10})
    fig, ax = plt.subplots(figsize=(9.2, 5.4), constrained_layout=True)
    right = max(.35, -view.drawdown.min()+.02)
    left = min(.10, -view.drawdown.max()-.02)
    top = max(.345, view.cagr.max()+.025)
    ax.fill_between([left, .15], .27, .30, color="#eff2df", zorder=0)
    ax.fill_between([left, .15], .30, top, color="#cce6d5", zorder=0)
    ax.text((left+.15)/2, .308, "目标区域", color="#2c5944", ha="center", fontsize=9)
    ax.axhline(.30, ls="--", color="#3c4a55", lw=1.2)
    ax.axvline(.15, ls="--", color="#3c4a55", lw=1.2)
    colors = ["#68775b","#007b7d","#a77747","#2869a2","#8975aa","#a2443f","#577895","#956b13", "#ad3674", "#323c7a"]
    for (code, label, _, _), color in zip(CONFIG, colors):
        a = view.loc[view.direction.eq(code)]
        ax.scatter(-a.drawdown, a.cagr, s=18, c=color, alpha=.66, linewidth=0, label=label)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(xlabel="最大回撤", ylabel="费用后复合年化收益", title="同一账户能否同时守住回撤并取得目标收益")
    ax.set_xlim(left, right)
    ax.set_ylim(top=top)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="center left",bbox_to_anchor=(1.0,.5),frameon=False)
    fig.savefig(OUT/"各起点风险收益.png", dpi=160)
    plt.close(fig)
    print(summary.query("cost==1").to_string(index=False))


if __name__ == "__main__":
    main()
