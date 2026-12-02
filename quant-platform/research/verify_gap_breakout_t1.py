"""复核 gap×突破定位分析：收益归因 / 触发价高度曲线 / T+1 约束下的卖出时点 / 镜像假设

不重跑定位分析，只复用其事件级产出 event_labels_returns.parquet，补三类它没做的检验：
  A 突破组的收益到底发生在哪一段（开盘→当日收盘 vs 当日收盘→第5日）
  B 触发价高度 0%~6% 的完整曲线（回答"确认价位有没有救"）
  C A股 T+1 约束下最早可卖时点，以及镜像假设（跳空低开后买入）

用法:
  python research/verify_gap_breakout_t1.py \
      --report reports/iter-v2/gap-breakout-diagnosis \
      --price-root D:/BaiduNetdiskDownload/lianghua/1d_price
"""
from __future__ import annotations

import argparse
import bisect
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

COMMISSION, STAMP, SLIP = 0.0003, 0.001, 0.001
ROUND_TRIP = COMMISSION * 2 + STAMP + SLIP * 2  # 0.36%


def net(entry, exit_price):
    """买卖双边滑点+佣金+印花，与定位分析口径一致"""
    return (exit_price * (1 - SLIP)) / (entry * (1 + SLIP)) - 1 - COMMISSION * 2 - STAMP


def cluster_t(values, groups, min_days: int = 20) -> float:
    frame = pd.DataFrame({"x": values, "g": groups}).dropna()
    per_day = frame.groupby("g")["x"].mean()
    if len(per_day) < min_days or per_day.std(ddof=1) == 0:
        return float("nan")
    return float(per_day.mean() / (per_day.std(ddof=1) / np.sqrt(len(per_day))))


def trading_calendar(price_root: Path) -> list[str]:
    return sorted(os.path.basename(f)[:8] for f in glob.glob(str(price_root / "*.parquet")))


def next_day_prices(events: pd.DataFrame, price_root: Path, calendar: list[str]):
    """给每个事件补 T+3（次一交易日）的开盘与收盘"""
    dates = pd.to_datetime(events["t2_date"]).dt.strftime("%Y%m%d")
    mapping = {}
    for d in dates.unique():
        idx = bisect.bisect_right(calendar, d)
        if idx < len(calendar):
            mapping[d] = calendar[idx]
    wanted = sorted(set(mapping.values()))
    table = {}
    for d in wanted:
        try:
            frame = pd.read_parquet(price_root / f"{d}.parquet", columns=["code", "open", "close"])
        except Exception:
            continue
        frame = frame[(frame["open"] > 0) & (frame["close"] > 0)]
        table[d] = dict(zip(frame["code"], zip(frame["open"], frame["close"])))
    out = events.copy()
    out["_d"] = dates
    out["_nd"] = out["_d"].map(mapping)
    pairs = [table.get(nd, {}).get(sym, (np.nan, np.nan)) for nd, sym in zip(out["_nd"], out["symbol"])]
    out["next_open"] = [p[0] for p in pairs]
    out["next_close"] = [p[1] for p in pairs]
    return out.drop(columns=["_d", "_nd"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="reports/iter-v2/gap-breakout-diagnosis")
    ap.add_argument("--price-root", default=r"D:/BaiduNetdiskDownload/lianghua/1d_price")
    args = ap.parse_args()

    report_dir, price_root = Path(args.report), Path(args.price_root)
    data = pd.read_parquet(report_dir / "event_labels_returns.parquet")
    data["trigger"] = pd.concat([data["high_t1"], data["open_t2"] * 1.024], axis=1).max(axis=1)
    data["breakout"] = data["observed_high_t2"] >= data["trigger"]
    band = data[(data["gap"] >= -6) & (data["gap"] < 2)].copy()      # 8 个初筛候选所在区间

    print("=" * 78)
    print("A. 突破组收益归因（gap∈[-6,2)，n=%d，突破占比 %.1f%%）"
          % (len(band), band["breakout"].mean() * 100))
    print("=" * 78)
    hits = band[band["breakout"]]
    open_to_close = hits["observed_close_t2"] / hits["open_t2"] - 1
    close_to_exit = hits["path_close_d5"] / hits["observed_close_t2"] - 1
    trig_to_exit = hits["path_close_d5"] / hits["trigger"] - 1
    print(f"  开盘→T+2收盘    均值 {open_to_close.mean():+.2%}   中位 {open_to_close.median():+.2%}")
    print(f"  T+2收盘→第5日    均值 {close_to_exit.mean():+.2%}   中位 {close_to_exit.median():+.2%}")
    print(f"  突破价→第5日(毛) 均值 {trig_to_exit.mean():+.2%}   中位 {trig_to_exit.median():+.2%}")
    premium = hits["trigger"] / hits["open_t2"] - 1
    print(f"  触发价相对开盘   中位 {premium.median():+.2%}   均值 {premium.mean():+.2%}  ← 追价成本")

    print()
    print("=" * 78)
    print("B. 触发价高度曲线（gap∈[-6,2)，n=%d，费用后，持5日）" % len(band))
    print("=" * 78)
    print(f"{'触发':>7}{'成交率':>9}{'n':>8}{'均值':>10}{'中位':>10}{'胜率':>8}{'t_cluster':>11}")
    for h in [0, 0.005, 0.01, 0.015, 0.02, 0.024, 0.03, 0.04, 0.05, 0.06]:
        price = band["open_t2"] * (1 + h)
        filled = band["observed_high_t2"] >= price
        ret = net(price[filled], band.loc[filled, "path_close_d5"])
        t = cluster_t(ret, band.loc[filled, "t2_date"])
        print(f"{h*100:>6.1f}%{filled.mean():>9.1%}{int(filled.sum()):>8}"
              f"{ret.mean():>10.3%}{ret.median():>10.3%}{(ret > 0).mean():>8.1%}{t:>11.2f}")
    filled = band["breakout"]
    ret = net(band.loc[filled, "trigger"], band.loc[filled, "path_close_d5"])
    print(f"{'T+1高':>7}{filled.mean():>9.1%}{int(filled.sum()):>8}"
          f"{ret.mean():>10.3%}{ret.median():>10.3%}{(ret > 0).mean():>8.1%}"
          f"{cluster_t(ret, band.loc[filled, 't2_date']):>11.2f}")

    print()
    print("=" * 78)
    print("C. T+1 约束下的卖出时点（T+2开盘买入，gap∈[-6,-1)）")
    print("=" * 78)
    calendar = trading_calendar(price_root)
    data = next_day_prices(data, price_root, calendar)
    zone = data[(data["gap"] >= -6) & (data["gap"] < -1)].dropna(subset=["next_open", "next_close"])
    for label, series, legal in [
        ("T+2收盘卖（当日）", net(zone["open_t2"], zone["observed_close_t2"]), "违反T+1"),
        ("T+3开盘卖", net(zone["open_t2"], zone["next_open"]), "合规"),
        ("T+3收盘卖（最短合法持有）", net(zone["open_t2"], zone["next_close"]), "合规"),
    ]:
        t = cluster_t(series, zone["t2_date"])
        print(f"  {label:<24}n={len(zone):>6}  均值 {series.mean():+.3%}  中位 {series.median():+.3%}"
              f"  胜率 {(series > 0).mean():.1%}  t={t:+.2f}  [{legal}]")

    print()
    print("=" * 78)
    print("D. 镜像假设：T+3 跳空后开盘买入，持到第5日收盘（合规）")
    print("=" * 78)
    zone2 = data.dropna(subset=["next_open"]).copy()
    zone2["overnight_gap"] = (zone2["next_open"] / zone2["observed_close_t2"] - 1) * 100
    zone2["mirror"] = net(zone2["next_open"], zone2["path_close_d5"])
    for lo, hi in [(-99, -6), (-6, -4), (-4, -2), (-2, 0), (0, 2), (2, 5), (5, 99)]:
        sub = zone2[(zone2["overnight_gap"] >= lo) & (zone2["overnight_gap"] < hi)]
        if len(sub) < 100:
            continue
        print(f"  隔夜缺口 {lo:>4}~{hi:<3}%  n={len(sub):>6}  均值 {sub['mirror'].mean():+.3%}"
              f"  中位 {sub['mirror'].median():+.3%}  胜率 {(sub['mirror'] > 0).mean():.1%}"
              f"  t={cluster_t(sub['mirror'], sub['t2_date']):+.2f}")

    print()
    print("=" * 78)
    print("E. 不加任何突破条件：T+2开盘买入持5日")
    print("=" * 78)
    rows = []
    for label, sub in data.groupby("gap_bin", sort=True):
        ret = net(sub["open_t2"], sub["path_close_d5"])
        rows.append((label, len(sub), ret.mean(), ret.median(), (ret > 0).mean(),
                     cluster_t(ret, sub["t2_date"])))
    table = pd.DataFrame(rows, columns=["gap", "n", "mean", "median", "win", "t"])
    print(table.round(4).to_string(index=False))
    print(f"\n  为正的档位数：{int((table['mean'] > 0).sum())} / {len(table)}")

    print()
    print("注：全部收益已扣 0.36% 往返（佣金0.03%%×2 + 印花0.1%% + 滑点0.1%%×2）；t 值按入场日聚类。")
    print(f"    ROUND_TRIP={ROUND_TRIP:.4%}")


if __name__ == "__main__":
    main()
