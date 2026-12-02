"""因子与事件审计（只读）。

用途：把《因子体系与回测实验设计方案》里的假设换成实测数字。
不做参数搜索、不产出交易信号，只做统计事实核对。

运行：
    D:\anconda3\python.exe research\audit_factors.py --root "D:\BaiduNetdiskDownload\lianghua" \
        --start 2016-01-01 --end 2026-03-13 --out reports\audit
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DAILY_COLUMNS = ["code", "date", "open", "high", "low", "close", "pre_close", "pct_chg", "vol", "amount"]

PARAMS = {
    "min_price": 3.0,
    "max_price": 500.0,
    "day1_min_volume_ratio": 0.54,
    "day1_max_volume_ratio": 3.0,
    "range_min_amplitude_30": 0.194,
    "range_min_return_20": 0.106,
    "day2_min_pct_chg": -2.1,
    "day2_max_pct_chg": 9.1,
    "day2_max_volume_ratio": 1.69,
    "day2_min_close_position": 0.66,
    "day2_max_upper_shadow": 0.078,
    "day2_min_close_vs_day1_close": 0.998,
    "entry_min_open_gap_pct_chg": 1.55,
    "entry_max_open_gap_pct_chg": 4.1,
    "entry_min_high_from_open_pct_chg": 2.4,
}

COST = {"commission": 0.0003, "stamp_tax": 0.001, "slippage": 0.001}


def limit_pct(code: str) -> float:
    c = code.split(".")[0]
    if c.startswith(("300", "301", "688", "689")):
        return 0.20
    if c.startswith(("4", "8", "920")):
        return 0.30
    return 0.10


def load_daily(root: Path, start: str, end: str) -> pd.DataFrame:
    files = sorted((root / "1d_price").glob("*.parquet"))
    frames = []
    for path in files:
        day = path.stem
        if not (start.replace("-", "") <= day <= end.replace("-", "")):
            continue
        frames.append(pd.read_parquet(path, columns=DAILY_COLUMNS))
    if not frames:
        raise SystemExit("没有匹配的日线文件")
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.rename(columns={"vol": "volume"})
    for col in ("open", "high", "low", "close", "pre_close", "pct_chg", "volume", "amount"):
        frame[col] = frame[col].astype("float64")
    frame = frame.sort_values(["code", "date"]).reset_index(drop=True)
    return frame


def build_symbols(frame: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, group in frame.groupby("code", sort=False):
        out[code] = {
            "date": group["date"].to_numpy(),
            "open": group["open"].to_numpy(),
            "high": group["high"].to_numpy(),
            "low": group["low"].to_numpy(),
            "close": group["close"].to_numpy(),
            "pre_close": group["pre_close"].to_numpy(),
            "volume": group["volume"].to_numpy(),
            "amount": group["amount"].to_numpy(),
        }
    return out


def series_stats(symbols: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, float]]:
    stats = {}
    for code, arr in symbols.items():
        close = arr["close"]
        high = arr["high"]
        low = arr["low"]
        prev = arr["pre_close"]
        n = len(close)
        true_range = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        atr20 = pd.Series(true_range).rolling(20, min_periods=20).mean().to_numpy()
        high250 = pd.Series(high).rolling(250, min_periods=60).max().to_numpy()
        amount_pct60 = pd.Series(arr["amount"]).rolling(60, min_periods=30).rank(pct=True).to_numpy()
        limit = np.array([limit_pct(code)])
        is_limit = close >= np.round(prev * (1 + limit[0]), 2) - 0.005
        board = np.zeros(n)
        run = 0
        for i in range(n):
            run = run + 1 if is_limit[i] else 0
            board[i] = run
        last_idx = np.full(n, -1)
        last = -1
        for i in range(n):
            if is_limit[i]:
                last = i
            last_idx[i] = last
        stats[code] = {
            "atr20": atr20,
            "high250": high250,
            "amount_pct60": amount_pct60,
            "is_limit": is_limit.astype(float),
            "board": board,
            "last_limit_idx": last_idx,
            "close": close,
            "high": high,
            "low": low,
            "open": arr["open"],
            "pre_close": prev,
            "volume": arr["volume"],
            "amount": arr["amount"],
            "date": arr["date"],
        }
    return stats


def net_return(entry: float, exit_price: float) -> float:
    buy = entry * (1 + COST["slippage"]) * (1 + COST["commission"])
    sell = exit_price * (1 - COST["slippage"]) * (1 - COST["commission"] - COST["stamp_tax"])
    return sell / buy - 1 if buy > 0 else 0.0


def scan(stats: dict[str, dict[str, np.ndarray]], start: str, end: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    start_key = start.replace("-", "")
    end_key = end.replace("-", "")
    for code, arr in stats.items():
        dates = arr["date"]
        n = len(dates)
        if n < 60:
            continue
        close = arr["close"]
        high = arr["high"]
        low = arr["low"]
        open_ = arr["open"]
        prev = arr["pre_close"]
        volume = arr["volume"]
        is_limit = arr["is_limit"] > 0
        for i in range(40, n - 14):
            key = str(dates[i])
            if not (start_key <= key <= end_key):
                continue
            if not is_limit[i]:
                continue
            # 非一字：要求当日有价格区间
            if not (open_[i] < high[i] or low[i] < high[i]):
                continue
            price = close[i]
            if not (PARAMS["min_price"] <= price <= PARAMS["max_price"]):
                continue
            vol_base = volume[i - 5 : i].mean()
            if vol_base <= 0:
                continue
            day1_vr = volume[i] / vol_base
            hi30 = high[i - 30 : i].max()
            lo30 = low[i - 30 : i].min()
            amp30 = hi30 / lo30 - 1 if lo30 > 0 else 0.0
            ret20 = price / close[i - 20] - 1 if close[i - 20] > 0 else 0.0

            t1_pct = (close[i + 1] / prev[i + 1] - 1) * 100 if prev[i + 1] > 0 else 0.0
            rng1 = high[i + 1] - low[i + 1]
            t1_pos = (close[i + 1] - low[i + 1]) / rng1 if rng1 > 0 else 0.0
            t1_shadow = (high[i + 1] - close[i + 1]) / close[i + 1] if close[i + 1] > 0 else 1.0

            prev_c2 = prev[i + 2] if prev[i + 2] > 0 else close[i + 1]
            gap = (open_[i + 2] / prev_c2 - 1) * 100 if prev_c2 > 0 else 0.0
            from_open = (high[i + 2] / open_[i + 2] - 1) * 100 if open_[i + 2] > 0 else 0.0
            trigger = max(high[i + 1], open_[i + 2] * (1 + PARAMS["entry_min_high_from_open_pct_chg"] / 100))
            filled = (
                high[i + 2] >= trigger
                and high[i + 2] > high[i + 1]
                and PARAMS["entry_min_open_gap_pct_chg"] <= gap <= PARAMS["entry_max_open_gap_pct_chg"]
                and from_open >= PARAMS["entry_min_high_from_open_pct_chg"]
            )

            f_turnover = np.nan  # 本数据源无换手率字段
            f_vr = PARAMS["day1_min_volume_ratio"] <= day1_vr <= PARAMS["day1_max_volume_ratio"]
            f_amp = amp30 >= PARAMS["range_min_amplitude_30"]
            f_ret = ret20 >= PARAMS["range_min_return_20"]
            f_t1_pct = PARAMS["day2_min_pct_chg"] <= t1_pct <= PARAMS["day2_max_pct_chg"]
            f_t1_vol = volume[i + 1] <= volume[i] * PARAMS["day2_max_volume_ratio"]
            f_t1_pos = t1_pos >= PARAMS["day2_min_close_position"]
            f_t1_shadow = t1_shadow <= PARAMS["day2_max_upper_shadow"]
            f_t1_close = close[i + 1] >= price * PARAMS["day2_min_close_vs_day1_close"]

            row = {
                "code": code,
                "t_date": key,
                "year": key[:4],
                "board": limit_pct(code),
                "price": price,
                "board_count": float(arr["board"][i]),
                "days_since_limit": float(i - arr["last_limit_idx"][i - 1]) if i > 0 else 999.0,
                "amount_pct60": float(arr["amount_pct60"][i]) if not math.isnan(arr["amount_pct60"][i]) else np.nan,
                "atr20_pct": float(arr["atr20"][i] / price) if arr["atr20"][i] > 0 else np.nan,
                "dist_high250": float(price / arr["high250"][i] - 1) if arr["high250"][i] > 0 else np.nan,
                "close_position_t": float((price - low[i]) / (high[i] - low[i])) if high[i] > low[i] else 0.0,
                "day1_volume_ratio": float(day1_vr),
                "range_amplitude_30": float(amp30),
                "range_return_20": float(ret20),
                "day2_pct_chg": float(t1_pct),
                "day2_close_position": float(t1_pos),
                "day2_upper_shadow": float(t1_shadow),
                "day2_close_vs_day1": float(close[i + 1] / price),
                "open_gap": float(gap),
                "high_from_open": float(from_open),
                "f_vr": bool(f_vr),
                "f_amp": bool(f_amp),
                "f_ret": bool(f_ret),
                "f_t1_pct": bool(f_t1_pct),
                "f_t1_vol": bool(f_t1_vol),
                "f_t1_pos": bool(f_t1_pos),
                "f_t1_shadow": bool(f_t1_shadow),
                "f_t1_close": bool(f_t1_close),
                "filled": bool(filled),
                "filtered": bool(f_vr and f_amp and f_ret and f_t1_pct and f_t1_vol and f_t1_pos and f_t1_shadow and f_t1_close),
                "trigger": float(trigger),
            }
            if filled:
                j = i + 2
                for h in (1, 3, 5, 10):
                    if j + h < n:
                        row[f"ret_{h}d"] = net_return(trigger, close[j + h])
                stop_price = trigger * (1 - 0.02)
                exit_px = None
                for k in range(j + 1, min(j + 11, n)):
                    if low[k] <= stop_price:
                        exit_px = min(open_[k], stop_price)
                        break
                if exit_px is None:
                    exit_px = close[min(j + 10, n - 1)]
                row["ret_stop2"] = net_return(trigger, exit_px)
                window_high = high[j + 1 : min(j + 11, n)]
                window_low = low[j + 1 : min(j + 11, n)]
                row["mfe_10d"] = float(window_high.max() / trigger - 1) if len(window_high) else np.nan
                row["mae_10d"] = float(window_low.min() / trigger - 1) if len(window_low) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def binding(frame: pd.DataFrame) -> list[dict[str, Any]]:
    steps = [
        ("T日 涨停(非一字)", None),
        ("+ 价格 3-500", None),
        ("+ 量比 0.54-3.0", "f_vr"),
        ("+ 30日振幅 ≥19.4%", "f_amp"),
        ("+ 20日收益 ≥10.6%", "f_ret"),
        ("+ T+1 涨跌幅 -2.1~9.1", "f_t1_pct"),
        ("+ T+1 量能 ≤1.69x", "f_t1_vol"),
        ("+ T+1 收盘位置 ≥0.66", "f_t1_pos"),
        ("+ T+1 上影 ≤0.078", "f_t1_shadow"),
        ("+ T+1 收盘 ≥0.998x", "f_t1_close"),
        ("+ T+2 触发成交", "filled"),
    ]
    out = []
    mask = pd.Series(True, index=frame.index)
    prev_n = len(frame)
    for label, col in steps:
        if col:
            mask = mask & frame[col]
        n = int(mask.sum())
        out.append({"step": label, "remain": n, "removed": prev_n - n, "keep_pct": round(n / max(1, len(frame)), 4)})
        prev_n = n
    return out


def quantile_table(frame: pd.DataFrame, col: str, target: str = "ret_stop2", buckets: int = 5) -> list[dict[str, Any]]:
    data = frame[[col, target]].dropna()
    if len(data) < 200:
        return []
    try:
        data["bin"] = pd.qcut(data[col], buckets, labels=False, duplicates="drop")
    except ValueError:
        return []
    grouped = data.groupby("bin")[target]
    out = []
    for b, values in grouped:
        lo, hi = data.loc[data["bin"] == b, col].min(), data.loc[data["bin"] == b, col].max()
        out.append(
            {
                "bin": int(b),
                "range": f"{lo:.3f} ~ {hi:.3f}",
                "n": int(len(values)),
                "mean": round(float(values.mean()), 4),
                "median": round(float(values.median()), 4),
                "win": round(float((values > 0).mean()), 4),
                "t": round(float(values.mean() / (values.std(ddof=1) / math.sqrt(len(values)))), 2) if len(values) > 2 else 0.0,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2026-03-13")
    parser.add_argument("--out", default="reports/audit")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] 载入日线 ...", flush=True)
    frame = load_daily(root, args.start, args.end)
    symbols = build_symbols(frame)
    last_date = frame.groupby("code")["date"].max()
    print(f"  行数={len(frame):,} 股票数={frame['code'].nunique():,} 区间={frame['date'].min()}~{frame['date'].max()}")

    universe = {
        "rows": int(len(frame)),
        "symbols": int(frame["code"].nunique()),
        "date_range": [str(frame["date"].min()), str(frame["date"].max())],
        "symbols_last_traded_before_end": int((last_date < frame["date"].max()).sum()),
        "symbols_per_year": {str(k): int(v) for k, v in frame.groupby(frame["date"].str[:4])["code"].nunique().items()},
        "delisted_examples": last_date[last_date < frame["date"].max()].sort_values().tail(8).index.tolist(),
    }
    print(f"  末次交易日早于数据末尾的股票数（退市/长停）={universe['symbols_last_traded_before_end']}")

    print("[2/4] 计算滚动统计 ...", flush=True)
    stats = series_stats(symbols)
    print("[3/4] 扫描事件 ...", flush=True)
    events = scan(stats, args.start, args.end)
    print(f"  涨停事件（非一字、价格合规）= {len(events):,}")

    report: dict[str, Any] = {"universe": universe, "params": PARAMS, "cost": COST}
    report["events_per_year"] = {str(k): int(v) for k, v in events.groupby("year").size().items()}
    report["binding"] = binding(events)

    filled = events[events["filled"]].copy()
    report["filled"] = {
        "count": int(len(filled)),
        "rate_of_events": round(len(filled) / max(1, len(events)), 4),
        "by_year": {str(k): int(v) for k, v in filled.groupby("year").size().items()},
    }
    for h in (1, 3, 5, 10):
        col = f"ret_{h}d"
        series = filled[col].dropna()
        if len(series) > 10:
            report.setdefault("hold_return", {})[f"{h}d"] = {
                "n": int(len(series)),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "win": round(float((series > 0).mean()), 4),
                "t": round(float(series.mean() / (series.std(ddof=1) / math.sqrt(len(series)))), 2),
                "p05": round(float(series.quantile(0.05)), 4),
                "p95": round(float(series.quantile(0.95)), 4),
            }
    if "mae_10d" in filled:
        report["stop_hit"] = {
            "mae_le_-2pct": round(float((filled["mae_10d"] <= -0.02).mean()), 4),
            "mae_le_-5pct": round(float((filled["mae_10d"] <= -0.05).mean()), 4),
            "mfe_ge_8pct": round(float((filled["mfe_10d"] >= 0.08).mean()), 4),
        }

    print("[4/4] 分层检验 ...", flush=True)
    filter_cols = ["f_vr", "f_amp", "f_ret", "f_t1_pct", "f_t1_vol", "f_t1_pos", "f_t1_shadow", "f_t1_close"]
    base_all = filled["ret_stop2"].dropna()
    base_f = filled[filled["filtered"]]["ret_stop2"].dropna()
    report["groups"] = {
        "all_entries": {
            "n": int(len(base_all)),
            "mean_stop": round(float(base_all.mean()), 4),
            "median_stop": round(float(base_all.median()), 4),
            "win": round(float((base_all > 0).mean()), 4),
            "t": round(float(base_all.mean() / (base_all.std(ddof=1) / math.sqrt(len(base_all)))), 2),
        },
        "filtered_entries": {
            "n": int(len(base_f)),
            "mean_stop": round(float(base_f.mean()), 4),
            "median_stop": round(float(base_f.median()), 4),
            "win": round(float((base_f > 0).mean()), 4),
            "t": round(float(base_f.mean() / (base_f.std(ddof=1) / math.sqrt(len(base_f)))), 2) if len(base_f) > 2 else 0.0,
        },
    }
    report["filter_effect"] = []
    for col in filter_cols:
        passed = filled[filled[col]]["ret_stop2"].dropna()
        failed = filled[~filled[col]]["ret_stop2"].dropna()
        if len(passed) < 30 or len(failed) < 30:
            continue
        diff = passed.mean() - failed.mean()
        se = math.sqrt(passed.var(ddof=1) / len(passed) + failed.var(ddof=1) / len(failed))
        report["filter_effect"].append(
            {
                "filter": col,
                "pass_n": int(len(passed)),
                "pass_mean": round(float(passed.mean()), 4),
                "fail_n": int(len(failed)),
                "fail_mean": round(float(failed.mean()), 4),
                "diff": round(float(diff), 4),
                "t_diff": round(float(diff / se), 2) if se > 0 else 0.0,
            }
        )

    factors = [
        "board_count",
        "days_since_limit",
        "amount_pct60",
        "atr20_pct",
        "dist_high250",
        "close_position_t",
        "day1_volume_ratio",
        "range_amplitude_30",
        "range_return_20",
        "day2_pct_chg",
        "day2_close_position",
        "day2_upper_shadow",
        "open_gap",
    ]
    report["layers"] = {}
    for factor in factors:
        table = quantile_table(filled, factor)
        if table:
            report["layers"][factor] = table

    corr_cols = [
        "board_count",
        "amount_pct60",
        "atr20_pct",
        "dist_high250",
        "close_position_t",
        "day1_volume_ratio",
        "range_amplitude_30",
        "range_return_20",
        "day2_close_position",
        "day2_upper_shadow",
        "open_gap",
    ]
    corr = filled[corr_cols].corr(method="spearman").round(2)
    report["correlation"] = corr.to_dict()

    (out_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    events.to_parquet(out_dir / "events.parquet", index=False)

    print(json.dumps({k: report[k] for k in ("universe", "events_per_year", "binding", "filled", "groups", "filter_effect")}, ensure_ascii=False, indent=2, default=str)[:6000])
    print(f"\n输出：{out_dir.resolve()}")


if __name__ == "__main__":
    main()
