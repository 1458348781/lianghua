"""R83 minute factors, yearly caches, and rolling cross-sectional ranks."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import rankdata

REPORTS = Path(__file__).resolve().parents[1] / "reports" / "iter-v2"
CACHE = REPORTS / "opt-20261202-r83" / "cache"
SOURCE = Path("D:/BaiduNetdiskDownload/lianghua")
YEARS = range(2016, 2026)
BARS = ["open", "high", "low", "close", "vol", "amount"]
FACTORS = ("smart_money_spread", "downside_rv_share", "intraday_skew",
           "intraday_max_dd", "corr_pv_ret", "minute_amihud")


@njit(nogil=True, cache=True)
def _compute_day(bars, offsets, selected):
    result = np.full((len(offsets) - 1, 6), np.nan, dtype=np.float32)
    for stock in selected:
        b = bars[offsets[stock]:offsets[stock + 1]]
        close, v, a = b[:, 3], b[:, 4], b[:, 5]
        r = np.log(close / b[:, 0])
        total_v, total_a = v.sum(), a.sum()
        target, cum_v, sub_a = 0.20 * total_v, 0.0, 0.0
        for i in np.argsort(-np.abs(r) / np.sqrt(v), kind="mergesort"):
            take = min(v[i], target - cum_v)
            sub_a += a[i] * (take / v[i])
            cum_v += take
            if cum_v >= target:
                break
        if cum_v > 0 and total_v > 0 and total_a > 0:
            result[stock, 0] = (sub_a / cum_v) / (total_a / total_v) - 1.0
        squared = r * r
        if squared.sum() > 0:
            result[stock, 1] = squared[r < 0].sum() / squared.sum()
        centered = r - r.mean()
        std = np.sqrt((centered ** 2).mean())
        if std > 1e-12:
            result[stock, 2] = (centered ** 3).mean() / std ** 3
            log_v = np.log(v)
            log_v -= log_v.mean()
            std_v = np.sqrt((log_v ** 2).mean())
            if std_v > 1e-12:
                result[stock, 4] = (centered * log_v).mean() / (std * std_v)
        peak, drawdown = 0.0, 0.0
        for price in close:
            peak = max(peak, price)
            drawdown = max(drawdown, 1.0 - price / peak)
        result[stock, 3] = drawdown
        result[stock, 5] = (np.abs(r) / a).mean()
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_day(day, sym_index):
    day = str(day)[:10]
    name = day.replace("-", "") + ".parquet"
    minute_path, daily_path = SOURCE / day[:4] / name, SOURCE / "1d_price" / name
    bars = pd.read_parquet(minute_path, columns=["code", "trade_time", *BARS])
    in_session = bars["trade_time"].between(f"{day} 09:30:00", f"{day} 15:00:00")
    bars = bars.loc[in_session].drop_duplicates(["code", "trade_time"], keep="last")
    bars["symbol"] = bars["code"].map(sym_index)
    values = bars[BARS].to_numpy(dtype=np.float64, na_value=np.nan)
    usable = bars["symbol"].notna() & (np.isfinite(values) & (values > 0)).all(axis=1)
    bars = bars.loc[usable].sort_values(["symbol", "trade_time"])
    values = bars[BARS].to_numpy(dtype=np.float64)
    counts = np.bincount(bars["symbol"].to_numpy(dtype=np.intp), minlength=len(sym_index))
    offsets = np.r_[0, counts.cumsum()]
    eligible = np.flatnonzero(counts >= 200)
    daily = pd.read_parquet(daily_path, columns=["code", "close"]).drop_duplicates("code", keep="last")
    raw = daily.set_index("code")["close"].reindex(bars["code"].to_numpy()[offsets[eligible + 1] - 1])
    raw = raw.to_numpy(dtype=np.float64, na_value=np.nan)
    has_close = np.isfinite(raw) & (raw > 0)
    last = values[offsets[eligible + 1] - 1, 3]
    matched = has_close & (np.abs(last - raw) <= np.maximum(0.011, 0.001 * raw))
    out = _compute_day(values, offsets, eligible[matched])
    return out, dict(day=day, minute_sha256=_sha256(minute_path), daily_sha256=_sha256(daily_path),
                     valid_stocks=int(matched.sum()), close_mismatches=int((~matched).sum()),
                     missing_raw_close=int((~has_close).sum()))


def _identity():
    meta = json.loads((REPORTS / "factor-census" / "input_identity.json").read_text(encoding="utf-8"))
    dates = np.asarray(meta["calendar"][meta["start"]:])
    return dates[dates <= "2025-12-31"], meta["symbols"]


def _atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            write(handle)
            handle.close()
            os.replace(tmp, path)
        finally:
            handle.close()
            tmp.unlink(missing_ok=True)


def _write_json(path, data):
    _atomic(path, lambda handle: handle.write(json.dumps(data, separators=(",", ":")).encode("utf-8")))


def _year_paths(year):
    stem = CACHE / f"advmin-{year}"
    return tuple(stem.with_suffix(suffix) for suffix in (".npy", ".meta.json", ".partial.npz"))


def extract_all(seconds=None, bench_days=0):
    dates, symbols = _identity()
    run = partial(extract_day, sym_index={code: i for i, code in enumerate(symbols)})
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        if bench_days:
            sample = dates[:bench_days]
            for array, info in pool.map(run, sample):
                print(f"{info['day']} {array.shape} {array.dtype}, valid={info['valid_stocks']}, "
                      f"close_mismatch={info['close_mismatches']}", flush=True)
            elapsed = time.monotonic() - start
            print(f"{len(sample)} days in {elapsed:.2f}s, estimated {len(dates)} days: "
                  f"{elapsed * len(dates) / len(sample) / 3600:.2f}h (4 workers, includes JIT)")
            return
        CACHE.mkdir(parents=True, exist_ok=True)
        for year in YEARS:
            data_path, meta_path, pending_path = _year_paths(year)
            days = [day for day in dates if day.startswith(str(year))]
            if data_path.is_file() and meta_path.is_file():
                continue
            rows, records = [], []
            if pending_path.is_file():
                with np.load(pending_path) as pending:
                    rows, records = list(pending["rows"]), json.loads(str(pending["records"]))
            resumed = len(records)
            for i in range(resumed, len(days), 4):
                if seconds is not None and time.monotonic() - start >= seconds:
                    if len(records) > resumed:
                        _atomic(pending_path, lambda handle: np.savez(handle, rows=np.stack(rows),
                                                                     records=json.dumps(records)))
                    print(f"Paused at {year}, {len(records)}/{len(days)} days cached.")
                    return
                for row, info in pool.map(run, days[i:i + 4]):
                    rows.append(row)
                    records.append(info)
            _atomic(data_path, lambda handle: np.save(handle, np.stack(rows)))
            _write_json(meta_path, {"days": records})
            pending_path.unlink(missing_ok=True)
        _write_json(CACHE / "advmin-manifest.json", {"years": list(YEARS), "dates": dates.tolist(),
                                                   "symbols": symbols, "factors": FACTORS})


def build_ranked_features(dates, valid, cutoff=None, *, from_raw=False):
    dates = np.asarray(dates, dtype="U10")
    if cutoff is not None:
        dates = dates[:np.searchsorted(dates, str(cutoff)[:10], side="right")]
    _, symbols = _identity()
    valid = np.asarray(valid[:len(dates)], dtype=bool)
    raw = np.empty((len(dates), len(symbols), len(FACTORS)), dtype=np.float32)
    if valid.shape != raw.shape[:2]:
        raise ValueError("valid must align with dates and symbols")
    if not len(dates):
        return raw
    if from_raw:
        sym_index = {code: i for i, code in enumerate(symbols)}
        for i, day in enumerate(dates):
            raw[i] = extract_day(day, sym_index)[0]
    else:
        years = np.array([day[:4] for day in dates])
        for year in np.unique(years):
            data_path, meta_path, _ = _year_paths(year)
            records = json.loads(meta_path.read_text(encoding="utf-8"))["days"]
            positions = {info["day"]: i for i, info in enumerate(records)}
            rows = np.flatnonzero(years == year)
            raw[rows] = np.load(data_path, mmap_mode="r")[[positions[dates[i]] for i in rows]]
    ranked = np.zeros_like(raw)
    for factor in range(raw.shape[2]):
        smooth = pd.DataFrame(raw[:, :, factor]).rolling(20, min_periods=10).mean().to_numpy()
        for i, row in enumerate(smooth):
            mask = valid[i] & np.isfinite(row)
            if mask.any():
                ranked[i, mask, factor] = (rankdata(row[mask]) - 0.5) / mask.sum() - 0.5
    return ranked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--bench-days", type=int, default=0)
    extract_all(**vars(parser.parse_args()))
