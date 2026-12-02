"""Use paired calendar blocks to preserve cross-phase dependence."""
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("reports/iter-v2/concentration-next-20261124")


def block_interval(delta):
    width = 20
    rng = np.random.default_rng(20261124)
    n = len(delta)
    full, tail = divmod(n, width)
    prefix = np.r_[0., np.cumsum(np.r_[delta, delta[:width-1]])]
    positions = np.arange(n)
    blocks = prefix[positions+width] - prefix[positions]
    simulated = blocks[rng.integers(n, size=(5000, full))].sum(axis=1)
    if tail:
        starts = rng.integers(n, size=5000)
        simulated += prefix[starts+tail] - prefix[starts]
    interval = np.quantile(np.expm1(simulated * (252/n)), [.025,.975])
    return np.expm1(252*delta.mean()), interval


def main():
    assert (OUT / "跨起点不确定性口径.md").exists()
    nav = pd.read_parquet(OUT / "三股分单净值.parquet",columns=["date","phase","mode","nav"])
    panels = {}
    for label, group in nav.groupby("mode"):
        paths = group.pivot(index="date",columns="phase",values="nav").sort_index()
        assert paths.count().eq(len(paths)-np.arange(20)).all()
        paths = np.log(paths.fillna(100000.)/100000.)
        changes = paths.diff()
        changes.iloc[0] = paths.iloc[0]
        panels[label] = changes
    advantage=(panels["30分钟分单"] - panels["开盘单点"]).mean(axis=1)
    rows = []
    for cutoff in ["2024-12-31","2025-12-31"]:
        sample=advantage.loc[:cutoff]
        point, ci = block_interval(sample.to_numpy())
        rows.append(dict(截止日期=cutoff, 交易日数=len(sample), 相对年增长=point,
                         下限=ci[0], 上限=ci[1], 区块长度=20, 次数=5000))
    pd.DataFrame(rows).to_csv(OUT/"买单分批配对区间.csv", index=False, encoding="utf-8-sig")


if __name__=="__main__":
    main()
