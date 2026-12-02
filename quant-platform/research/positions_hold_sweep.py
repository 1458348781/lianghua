"""持仓股票数 × 持仓天数 的证伪扫描（事件级 + 组合层）

回答两个从未被联合测过的问题：
  A 持有 1~10 日，单笔期望怎么走（事件级，不受仓位约束）
  B 限制持仓只数 M 后，组合层面能否转正（组合层，含跨日仓位占用）

口径：
  入场  T+2 开盘（+滑点）
  退出  第 H 日收盘（path_close_dH），另有「次日开盘」作为 T+1 最短合法持有
  成本  佣金0.03%×2 + 印花0.1% + 滑点0.1%×2 = 0.36% 往返
  选股  同日候选按 gap 升序取前 M（gap 在开盘即可知）；对照组按代码序取前 M

用法: python research/positions_hold_sweep.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EVENTS = Path("reports/exploration-20261029/events")
COMMISSION, STAMP, SLIP = 0.0003, 0.001, 0.001


def net(entry, exit_price):
    return (exit_price * (1 - SLIP)) / (entry * (1 + SLIP)) - 1 - COMMISSION * 2 - STAMP


def cluster_t(values, groups, min_days: int = 20) -> float:
    frame = pd.DataFrame({"x": values, "g": groups}).dropna()
    per_day = frame.groupby("g")["x"].mean()
    if len(per_day) < min_days or per_day.std(ddof=1) == 0:
        return float("nan")
    return float(per_day.mean() / (per_day.std(ddof=1) / np.sqrt(len(per_day))))


def load() -> pd.DataFrame:
    cols = (["symbol", "t_date", "t2_date", "open_gap", "open_t2", "high_t1", "trigger_price"]
            + [f"path_close_d{d}" for d in range(1, 11)]
            + [f"path_date_d{d}" for d in range(1, 11)]
            + ["path_open_d1"])
    frames = []
    for year in range(2016, 2023):
        path = EVENTS / f"part-{year}.parquet"
        if not path.exists():
            continue
        have = pd.read_parquet(path, columns=None).columns
        frames.append(pd.read_parquet(path, columns=[c for c in cols if c in have]))
    data = pd.concat(frames, ignore_index=True)
    data["t2_date"] = pd.to_datetime(data["t2_date"])
    return data


def section_a(data: pd.DataFrame) -> pd.DataFrame:
    print("=" * 90)
    print("A. 持有天数曲线（T+2 开盘买入，事件级，不受仓位约束）")
    print("=" * 90)
    prints = [("次日开盘", lambda f: net(f["open_t2"], f["path_open_d1"]))]
    prints += [(f"持{h}日收盘", (lambda h: (lambda f: net(f["open_t2"], f[f"path_close_d{h}"])))(h))
               for h in range(1, 11)]
    bands = {"全池": (-99, 99), "gap∈[-6,-1)": (-6, -1), "gap∈[-1,2)": (-1, 2)}
    rows = []
    for name, fn in prints:
        row = {"口径": name}
        for band, (lo, hi) in bands.items():
            sub = data[(data["open_gap"] >= lo) & (data["open_gap"] < hi)]
            ret = fn(sub)
            row[band] = f"{ret.mean():+.2%}"
            row[band + " t"] = round(cluster_t(ret, sub["t2_date"]), 2)
            row[band + " n"] = int(ret.notna().sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table[["口径", "全池", "全池 t", "gap∈[-6,-1)", "gap∈[-6,-1) t",
                 "gap∈[-1,2)", "gap∈[-1,2) t"]].to_string(index=False))
    return table


def portfolio(data: pd.DataFrame, max_pos: int, hold: int, order: str = "gap") -> dict:
    """简单的槽位模拟：每天补仓至 max_pos，持有 hold 日，等权"""
    frame = data.dropna(subset=["path_date_d" + str(hold)]).copy()
    frame["ret"] = net(frame["open_t2"], frame[f"path_close_d{hold}"])
    frame["exit_date"] = pd.to_datetime(frame[f"path_date_d{hold}"])
    frame = frame.dropna(subset=["ret"])
    by_day = {d: g for d, g in frame.groupby("t2_date")}

    cash, open_pos, trades = 1.0, [], []
    equity_curve = []
    for day in sorted(by_day):
        # 先平仓
        still = []
        for pos in open_pos:
            if pos["exit"] <= day:
                cash += pos["capital"] * (1 + pos["ret"])
                trades.append((day, pos["ret"]))
            else:
                still.append(pos)
        open_pos = still
        # 再开仓
        cands = by_day[day]
        if order == "gap":
            cands = cands.sort_values(["open_gap", "symbol"])
        else:
            cands = cands.sort_values("symbol")
        slots = max_pos - len(open_pos)
        if slots > 0 and len(cands):
            equity_ref = cash + sum(p["capital"] for p in open_pos)
            size = equity_ref / max_pos
            for row in cands.head(slots).itertuples():
                capital = min(size, cash)
                if capital <= 0:
                    break
                cash -= capital
                open_pos.append({"capital": capital, "ret": row.ret, "exit": row.exit_date})
        equity_curve.append(cash + sum(p["capital"] for p in open_pos))
    for pos in open_pos:
        cash += pos["capital"] * (1 + pos["ret"])
        trades.append((day, pos["ret"]))
    equity = cash
    arr = np.asarray(equity_curve) if equity_curve else np.array([1.0])
    peak = np.maximum.accumulate(arr)
    rets = np.array([t[1] for t in trades]) if trades else np.array([])
    days = [t[0] for t in trades]
    return {"max_pos": max_pos, "hold": hold, "order": order, "trades": len(trades),
            "avg": float(rets.mean()) if len(rets) else np.nan,
            "win": float((rets > 0).mean()) if len(rets) else np.nan,
            "t": cluster_t(pd.Series(rets), pd.Series(days)) if len(rets) else np.nan,
            "equity": float(equity),
            "cagr": float(equity ** (1 / 7) - 1) if equity > 0 else -1.0,
            "mdd": float((arr / peak - 1).min())}


def section_b(data: pd.DataFrame) -> None:
    print()
    print("=" * 90)
    print("B. 每日候选数（同一交易日有多少个可买标的）")
    print("=" * 90)
    per_day = data.groupby("t2_date").size()
    qs = per_day.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(0).astype(int)
    print(f"  交易日 {len(per_day)}  均值 {per_day.mean():.1f}  "
          f"分位 P10={qs.loc[0.1]} P25={qs.loc[0.25]} 中位={qs.loc[0.5]} "
          f"P75={qs.loc[0.75]} P90={qs.loc[0.9]}  最大 {per_day.max()}")
    print(f"  当日只有 1 个候选的交易日占比：{(per_day == 1).mean():.1%}；"
          f"≤2 个：{(per_day <= 2).mean():.1%}")

    print()
    print("=" * 90)
    print("C. 持仓只数 × 股票池（组合层，H=5，等权，同日按 gap 升序取前 M）")
    print("=" * 90)
    universes = {"全池": (-99, 99), "gap∈[-6,2)": (-6, 2), "gap∈[-2,0)": (-2, 0)}
    for name, (lo, hi) in universes.items():
        sub = data[(data["open_gap"] >= lo) & (data["open_gap"] < hi)]
        print(f"\n  股票池 {name}（事件 {len(sub):,}，日均候选 {len(sub)/sub['t2_date'].nunique():.1f}）")
        print(f"  {'M':>4}{'笔数':>8}{'单笔均值':>10}{'胜率':>8}{'7年净值':>11}{'年化':>9}{'最大回撤':>10}")
        for max_pos in (1, 2, 3, 5, 10):
            r = portfolio(sub, max_pos, 5)
            print(f"  {r['max_pos']:>4}{r['trades']:>8}{r['avg']:>10.3%}"
                  f"{r['win']:>8.1%}{r['equity']:>11.3f}{r['cagr']:>9.2%}{r['mdd']:>10.2%}")

    print()
    print("=" * 90)
    print("D. 最佳股票池 gap∈[-2,0) 上的 持仓只数 × 持有天数 全表")
    print("=" * 90)
    sub = data[(data["open_gap"] >= -2) & (data["open_gap"] < 0)]
    print(f"  {'M':>4}{'H':>4}{'笔数':>8}{'单笔均值':>10}{'t':>7}{'胜率':>8}{'7年净值':>11}{'年化':>9}{'最大回撤':>10}")
    for hold in (1, 2, 3, 5):
        for max_pos in (1, 2, 3, 5, 10):
            r = portfolio(sub, max_pos, hold)
            print(f"  {r['max_pos']:>4}{r['hold']:>4}{r['trades']:>8}{r['avg']:>10.3%}{r['t']:>7.2f}"
                  f"{r['win']:>8.1%}{r['equity']:>11.3f}{r['cagr']:>9.2%}{r['mdd']:>10.2%}")

    print()
    print("=" * 90)
    print("E. 选股顺序对照（M=1，H=5，全池）：gap 升序 / gap 降序 / 代码序")
    print("=" * 90)
    for order in ("gap", "code"):
        r = portfolio(data, 1, 5, order=order)
        print(f"  {order:>4}: 笔数 {r['trades']:>5}  单笔均值 {r['avg']:+.3%}  "
              f"胜率 {r['win']:.1%}  7年净值 {r['equity']:.3f}  年化 {r['cagr']:+.2%}")


def main() -> None:
    data = load()
    print(f"事件表载入 {len(data):,} 行，区间 {data['t2_date'].min():%Y-%m-%d} ~ {data['t2_date'].max():%Y-%m-%d}")
    section_a(data)
    section_b(data)
    print()
    print("注：全部收益已扣 0.36% 往返；事件级 t 值按入场日聚类；组合层为槽位模拟，未计冲击成本。")


if __name__ == "__main__":
    main()
