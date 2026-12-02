"""补齐 1d_price / 分钟 parquet（与现有 Baidu 数据同源、同 schema）。

日线：新浪 stock_zh_a_daily（不复权），逐日重建 pre_close / change / pct_chg / vwap，
      adj_factor 按除权日 adj_new = adj_prev * prev_close / pre_close 递推。
分钟：新浪 getKLineData scale=1（窗口约 1970 根），只落覆盖率 >=230 根的整天。

用法：
  python scripts/download_recent_parquet.py --root D:/BaiduNetdiskDownload/lianghua \
         --daily-start 2026-03-14 --workers 6
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

DAILY_COLUMNS = ["code", "date", "open", "high", "low", "close", "pre_close",
                 "change", "pct_chg", "vol", "amount", "adj_factor", "vwap"]
MINUTE_COLUMNS = ["code", "trade_time", "close", "open", "high", "low",
                  "vol", "amount", "date", "pre_close", "change", "pct_chg"]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
           "Referer": "https://finance.sina.com.cn"}


def sina_symbol(code: str) -> str:
    num, ex = code.split(".")
    return {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(ex, "sh") + num


def fetch_daily(code: str, start: str, end: str, retries: int = 2):
    import akshare as ak
    for attempt in range(retries + 1):
        try:
            frame = ak.stock_zh_a_daily(symbol=sina_symbol(code), start_date=start,
                                        end_date=end, adjust="")
            if frame is None or frame.empty:
                return code, None, ""
            frame = frame.copy()
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            frame = frame.dropna(subset=["date"])
            return code, frame, ""
        except Exception as exc:  # noqa: BLE001
            if attempt >= retries:
                return code, None, f"{type(exc).__name__}: {exc}"[:120]
            time.sleep(0.5 * (attempt + 1))


def fetch_minute(code: str, datalen: int = 1970, retries: int = 2):
    url = ("https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
           f"?symbol={sina_symbol(code)}&scale=1&ma=no&datalen={datalen}")
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
            data = json.loads(raw) if raw else []
            if not data:
                return code, None, ""
            frame = pd.DataFrame(data)
            for col in ("open", "high", "low", "close", "volume", "amount"):
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame["day"] = pd.to_datetime(frame["day"], errors="coerce")
            frame["code"] = code
            return code, frame.dropna(subset=["day"]), ""
        except Exception as exc:  # noqa: BLE001
            if attempt >= retries:
                return code, None, f"{type(exc).__name__}: {exc}"[:120]
            time.sleep(0.5 * (attempt + 1))


def build_daily_rows(code, frame, baseline_close, baseline_adj, cutoff, stats):
    """把单只股票的新增日线拼成标准列，pre_close/adj_factor 按链递推。"""
    frame = frame.sort_values("date").reset_index(drop=True)
    cut = pd.to_datetime(cutoff, format="%Y%m%d")
    before = frame[frame["date"] <= cut]
    prev_close = float(before["close"].iloc[-1]) if len(before) else baseline_close
    adj = float(baseline_adj)
    out = []
    for row in frame[frame["date"] > cut].itertuples(index=False):
        pre = prev_close
        close = float(row.close)
        if pre <= 0 or close <= 0:
            prev_close = close if close > 0 else prev_close
            continue
        if abs(pre / prev_close - 1) > 0.0005:
            adj = adj * (prev_close / pre)
            stats["adjustments"] += 1
        vol = float(row.volume)
        amount = float(row.amount) if pd.notna(row.amount) else 0.0
        out.append({
            "code": code,
            "date": row.date.strftime("%Y%m%d"),
            "open": float(row.open), "high": float(row.high), "low": float(row.low),
            "close": close, "pre_close": pre, "change": close - pre,
            "pct_chg": close / pre - 1, "vol": vol, "amount": amount,
            "adj_factor": adj, "vwap": amount / vol if vol > 0 else close,
        })
        prev_close = close
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=r"D:/BaiduNetdiskDownload/lianghua")
    parser.add_argument("--daily-start", default="2026-03-14")
    parser.add_argument("--minute-keep-rows", type=int, default=230)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk", type=int, default=500)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-daily", action="store_true")
    parser.add_argument("--skip-minute", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="只抽样校验，不写文件")
    args = parser.parse_args()

    root = Path(args.root)
    daily_dir, tmp_dir = root / "1d_price", root / "_tmp_minute"
    daily_files = sorted(daily_dir.glob("*.parquet"))
    if not daily_files:
        raise SystemExit("未找到 1d_price")
    last_daily = daily_files[-1]
    cutoff = last_daily.stem  # 20260313
    print(f"现有日线末个文件 {cutoff}", flush=True)

    base = pd.read_parquet(last_daily, columns=["code", "close", "adj_factor"])
    base_close = dict(zip(base["code"], base["close"].astype(float)))
    base_adj = dict(zip(base["code"], base["adj_factor"].astype(float)))
    codes = list(base["code"])
    if args.limit:
        codes = codes[: args.limit]
    print(f"股票池 {len(codes)} 只（取自 {cutoff}）", flush=True)

    today = datetime.now().strftime("%Y-%m-%d")
    stats = {"adjustments": 0}
    failures: list[tuple[str, str]] = []
    daily_ref: dict[str, dict[str, tuple[float, float]]] = {}

    if not args.skip_daily:
        tmp_daily = root / "_tmp_daily"
        if args.dry_run and tmp_daily.exists():
            shutil.rmtree(tmp_daily, ignore_errors=True)
        tmp_daily.mkdir(parents=True, exist_ok=True)
        started = time.time()
        total = len(codes)
        for offset in range(0, total, args.chunk):
            marker = tmp_daily / f"d_{offset:06d}.parquet"
            if marker.exists():
                print(f"  daily {offset}/{total} 已完成，跳过", flush=True)
                continue
            batch = codes[offset: offset + args.chunk]
            rows: list[dict] = []
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(fetch_daily, c, "2026-01-01", today) for c in batch]
                for future in as_completed(futures):
                    code, frame, err = future.result()
                    if err or frame is None:
                        if err:
                            failures.append(("daily", f"{code} {err}"))
                        continue
                    rows.extend(build_daily_rows(code, frame, base_close.get(code, 0.0),
                                                 base_adj.get(code, 0.0), cutoff, stats))
            for item in rows:
                daily_ref.setdefault(item["date"], {})[item["code"]] = (item["pre_close"], item["open"])
            if rows:
                pd.DataFrame(rows).to_parquet(marker, index=False)
            done = min(offset + args.chunk, total)
            eta = (time.time() - started) / max(done, 1) * (total - done)
            print(f"  daily {done}/{total} fail={len(failures)} {time.time()-started:.0f}s ETA {eta:.0f}s", flush=True)

        parts = sorted(tmp_daily.glob("d_*.parquet"))
        merged = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
        if not merged.empty:
            merged["date"] = merged["date"].astype(str)
            merged = merged.sort_values(["date", "code"]).reset_index(drop=True)
            written = 0
            for date, group in merged.groupby("date"):
                path = daily_dir / f"{date}.parquet"
                if path.exists():
                    continue
                frame = group[DAILY_COLUMNS]
                if args.dry_run:
                    print(f"  [dry-run] {path.name}: {len(frame)} 行", flush=True)
                    written += 1
                    continue
                frame.to_parquet(path, index=False)
                written += 1
                print(f"  write {path.name}: {len(frame)} 行", flush=True)
            print(f"日线完成：新增 {written} 个日期文件，除权递推 {stats['adjustments']} 次", flush=True)
        if not args.dry_run:
            shutil.rmtree(tmp_daily, ignore_errors=True)

    if not args.skip_minute:
        if args.dry_run and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        existing = {p.stem for p in (root / "2026").glob("*.parquet")}
        started = time.time()
        minute_fail = 0
        total = len(codes)
        for offset in range(0, total, args.chunk):
            marker = tmp_dir / f"_m_{offset:06d}.done"
            if marker.exists():
                print(f"  minute {offset}/{total} 已完成，跳过", flush=True)
                continue
            batch = codes[offset: offset + args.chunk]
            records: dict[str, list[pd.DataFrame]] = {}
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(fetch_minute, c) for c in batch]
                for future in as_completed(futures):
                    code, frame, err = future.result()
                    if err or frame is None:
                        minute_fail += 1
                        if minute_fail <= 20 and err:
                            failures.append(("minute", f"{code} {err}"))
                        continue
                    frame["date"] = frame["day"].dt.strftime("%Y%m%d")
                    for date, part in frame.groupby("date"):
                        if date <= "20260417" or date in existing:
                            continue
                        if len(part) < args.minute_keep_rows:
                            continue
                        records.setdefault(date, []).append(part)
            for date, parts in records.items():
                frame = pd.concat(parts, ignore_index=True)
                frame.to_parquet(tmp_dir / f"{date}_{offset:05d}.parquet", index=False)
            marker.write_text("ok", encoding="utf-8")
            done = min(offset + args.chunk, total)
            eta = (time.time() - started) / max(done, 1) * (total - done)
            print(f"  minute {done}/{total} fail={minute_fail} {time.time()-started:.0f}s ETA {eta:.0f}s", flush=True)

        target = root / "2026"
        target.mkdir(parents=True, exist_ok=True)
        for date in sorted({p.name.split("_")[0] for p in tmp_dir.glob("*.parquet")}):
            parts = sorted(tmp_dir.glob(f"{date}_*.parquet"))
            frames = []
            for part in parts:
                frame = pd.read_parquet(part)
                frame = frame.rename(columns={"open": "o", "high": "h", "low": "l",
                                              "close": "c", "volume": "vol", "amount": "a",
                                              "day": "trade_time"})
                frames.append(frame[["code", "trade_time", "o", "h", "l", "c",
                                     "vol", "a", "date"]])
            merged = pd.concat(frames, ignore_index=True)
            merged = merged.rename(columns={"o": "open", "h": "high", "l": "low",
                                            "c": "close", "a": "amount"})
            merged["trade_time"] = merged["trade_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
            merged["code"] = merged["code"].astype(str)
            merged = merged.sort_values(["trade_time", "code"]).reset_index(drop=True)
            # 分钟口径：pre_close 取当日日线前收；pct_chg 用百分数（与现有文件一致）
            daily_path = daily_dir / f"{date}.parquet"
            ref_map = daily_ref.get(date) or {}
            if ref_map:
                ref = pd.DataFrame([{"code": c, "pre_close": v[0], "day_open": v[1]} for c, v in ref_map.items()])
            elif daily_path.exists():
                ref = pd.read_parquet(daily_path, columns=["code", "pre_close", "open"]).rename(columns={"open": "day_open"})
            else:
                ref = None
            if ref is not None and not ref.empty:
                merged = merged.merge(ref, on="code", how="left")
                # 新浪 1 分钟缺 09:30 那根（原有数据为 241 根）；用官方日开盘补回，
                # 否则分钟引擎会把 09:31 的开盘当成当日开盘，影响高开条件与首根判定。
                open_row = merged.drop_duplicates("code", keep="first")[["code", "date", "pre_close", "day_open"]]
                open_row = open_row.dropna(subset=["day_open"])
                open_row["trade_time"] = pd.to_datetime(open_row["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d") + " 09:30:00"
                open_row["open"] = open_row["high"] = open_row["low"] = open_row["close"] = open_row["day_open"]
                open_row["vol"] = 0.0
                open_row["amount"] = 0.0
                merged = pd.concat([merged.drop(columns=["day_open"]),
                                    open_row[["code", "trade_time", "open", "high", "low", "close",
                                              "vol", "amount", "date", "pre_close"]]], ignore_index=True)
                merged = merged.sort_values(["trade_time", "code"]).reset_index(drop=True)
            else:
                merged["pre_close"] = merged.groupby("code")["close"].transform("first")
            merged["pre_close"] = merged["pre_close"].fillna(merged["close"])
            merged["change"] = merged["close"] - merged["pre_close"]
            merged["pct_chg"] = merged["change"] / merged["pre_close"] * 100
            for col in ["close", "open", "high", "low", "vol", "amount",
                        "pre_close", "change", "pct_chg"]:
                merged[col] = merged[col].astype("float32")
            merged = merged[MINUTE_COLUMNS]
            out = target / f"{date}.parquet"
            if out.exists():
                print(f"  skip existing {out.name}", flush=True)
                continue
            if args.dry_run:
                print(f"  [dry-run] {out.name}: {len(merged)} 行 {merged['code'].nunique()} 只，样例 {merged.iloc[0].to_dict()}", flush=True)
                continue
            merged.to_parquet(out, index=False)
            print(f"  write {out.name}: {len(merged)} 行 {merged['code'].nunique()} 只", flush=True)
        if not args.dry_run:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\n失败样本（前 30）：", flush=True)
    for kind, item in failures[:30]:
        print(f"  [{kind}] {item}", flush=True)
    print(f"总计失败记录 {len(failures)}", flush=True)


if __name__ == "__main__":
    main()
