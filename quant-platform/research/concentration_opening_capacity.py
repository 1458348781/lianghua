"""Replay R28 #184 with the registered two-sided 09:30 participation bound."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from research import concentration_research
from research.common import write_json
from research.replay_concentration_2026 import OUT as OLD, TRADE_FIELDS
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, stats


DEST = Path("reports/iter-v2/concentration-next-20261124")
DATA = Path("D:/BaiduNetdiskDownload/lianghua")


def read_opening(date):
    path = DATA / date[:4] / (date.replace("-", "") + ".parquet")
    source = pq.ParquetFile(path, read_dictionary=["code", "trade_time"])
    rows = []
    for rg in range(source.num_row_groups):
        table = source.read_row_group(rg, columns=["code", "trade_time", "open", "vol"], use_threads=False)
        for batch in table.to_batches():
            stamp = batch["trade_time"]
            index = pc.index(stamp.dictionary, pa.scalar(date + " 09:30:00")).as_py()
            if index >= 0:
                rows.append(batch.filter(pc.equal(stamp.indices, index)).select(["code", "open", "vol"]))
    if not rows:
        raise ValueError(f"Missing entire opening minute {date}")
    frame = pa.Table.from_batches(rows).to_pandas().drop_duplicates().set_index("code", verify_integrity=True)
    return frame, path.stat().st_size


def build_quotes(dates, symbols, raw_open, start):
    cache = DEST / "opening-market.npz"
    if cache.exists():
        with np.load(cache) as data:
            np.testing.assert_array_equal(data["dates"], dates)
            np.testing.assert_array_equal(data["symbols"], symbols)
            return data["volume"], data["matched"]
    volumes = np.zeros(raw_open.shape, dtype=np.float64)
    matched = np.zeros(raw_open.shape, dtype=bool)
    coverage = []
    days = range(start - 20, len(dates))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for day, (frame, size) in zip(days, pool.map(read_opening, dates[days])):
            rows = frame.reindex(symbols)
            vol = rows.vol.to_numpy(float)
            volumes[day] = np.where(np.isfinite(vol) & (vol > 0), vol, 0.)
            daily = raw_open[day].astype(float)
            opening = rows.open.to_numpy(float)
            matched[day] = ((daily > 0) & (opening > 0) &
                            (np.abs(opening - daily) <= np.maximum(.011, .001 * daily)))
            coverage.append((dates[day], size, len(frame), int((volumes[day] > 0).sum()),
                             int((matched[day] & (volumes[day] > 0)).sum())))
            if (day - start + 20) % 250 == 0:
                print("09:30", dates[day], flush=True)
    pd.DataFrame(coverage, columns=["date", "bytes", "raw_rows", "positive_volume", "positive_and_matched"]
                 ).to_csv(DEST / "开盘分钟来源.csv", index=False)
    np.savez_compressed(cache, dates=dates, symbols=symbols, volume=volumes, matched=matched)
    return volumes, matched


def minute_ceiling(volumes, matched, start):
    historical = np.zeros_like(volumes)
    window = volumes[start - 20:start].sum(axis=0)
    for day in range(start, len(volumes)):
        historical[day] = window / 20.
        window += volumes[day] - volumes[day - 20]
    return np.where(matched, .05 * np.minimum(historical, volumes), 0.), historical


def main():
    assert (DEST / "开盘执行方案.md").is_file()
    meta, daily = load_execution()
    dates = np.array(meta["calendar"][meta["start"]:])
    symbols = np.array(meta["symbols"])
    assert dates[-1] == "2025-12-31"
    start = int(np.searchsorted(dates, "2018-01-01"))
    volumes, matched = build_quotes(dates, symbols, daily["raw_open"], start)
    cap, historical = minute_ceiling(volumes, matched, start)
    bounded = dict(daily)
    # The existing engine draws its capacity at s=t-1. Supply t's fill limit
    # only to its matcher. Ranks, portfolio budgets, opens and marks stay fixed.
    # Buys and sells consume one shared daily share cap and one notional cap.
    limit_input = daily["volume20"].astype(np.float64)
    limit_input[:-1] = np.minimum(limit_input[:-1], cap[1:] / .005)
    bounded["volume20"] = limit_input
    params = concentration_research.configurations()[184]
    records, fills, all_nav = [], [], []
    old_account = pd.read_csv(OLD / "capacity-corrected-daily.csv", usecols=["date", "nav"],
                              nrows=len(dates) - (start + 15))
    for phase in range(20):
        for name, data in [("日容量", daily), ("开盘容量", bounded)]:
            wallet = concentration_research.execute(data, params, start + phase, record=True,
                                                    enforce_daily_capacity=True, allow_final_open=True)
            ret = np.r_[np.zeros(phase), wallet[0]]
            nav = np.r_[np.full(phase, params["cash"]), wallet[1]]
            exposure = np.r_[np.zeros(phase), wallet[2]]
            all_nav.append(pd.DataFrame(dict(phase=phase, mode=name, date=dates[start:], nav=nav, exposure=exposure)))
            if phase == 15 and name == "日容量":
                np.testing.assert_array_equal(dates[start + phase:], old_account.date)
                np.testing.assert_allclose(wallet[1], old_account.nav, rtol=1e-13)
            tr = pd.DataFrame(wallet[5], columns=TRADE_FIELDS)
            tr["day_index"] = tr.day_index.astype(int)
            tr["symbol_index"] = tr.symbol_index.astype(int)
            tr["date"] = dates[tr.day_index]
            tr["code"] = symbols[tr.symbol_index]
            tr["phase"], tr["mode"] = phase, name
            tr["printed_shares"] = volumes[tr.day_index, tr.symbol_index]
            tr["prior20_open_mean"] = historical[tr.day_index, tr.symbol_index]
            tr["minute_limit"] = cap[tr.day_index, tr.symbol_index]
            fills.append(tr)
            by_stock_day = tr.groupby(["day_index", "symbol_index"]).agg(volume=("quantity", "sum"), limit=("minute_limit", "first"))
            excess = int((by_stock_day.volume > by_stock_day.limit + 1e-5).sum())
            assert aggregate_capacity(wallet[5], daily, start + phase, len(dates)) == 0
            if name == "开盘容量":
                assert excess == 0
            assert tr.loc[tr.side.eq(-1), "age_days"].min() >= 1
            assert (params["cash"] + tr.cashflow.cumsum()).min() >= -1e-5
            for period, low, high in [("2018-2025", "2018", "2026"), ("2018-2022", "2018", "2023"),
                                      ("2023-2025", "2023", "2026"), ("2025", "2025", "2026")]:
                active = (dates[start:] >= low) & (dates[start:] < high)
                td = tr[(tr.date >= low) & (tr.date < high)]
                grp = td.groupby(["day_index", "symbol_index"]).agg(vol=("quantity", "sum"), lim=("minute_limit", "first"))
                records.append(dict(phase=phase, mode=name, period=period, buys=int(td.side.eq(1).sum()),
                                    sells=int(td.side.eq(-1).sum()), exposure=float(exposure[active].mean()),
                                    minute_excesses=int((grp.vol > grp.lim + 1e-5).sum()), **stats(ret[active])))
    out = pd.DataFrame(records)
    trades = pd.concat(fills, ignore_index=True)
    out.to_csv(DEST / "开盘执行逐起点.csv", index=False, encoding="utf-8-sig")
    trades.to_parquet(DEST / "开盘执行成交.parquet", index=False)
    pd.concat(all_nav).to_parquet(DEST / "开盘执行逐日净值.parquet", index=False)
    az = trades[(trades.phase == 15) & (trades.code == "603389.SH") & (trades.date >= "2025")]
    az.to_csv(DEST / "开盘执行亚振家居.csv", index=False, encoding="utf-8-sig")
    summaries = []
    for (name, period), g in out.groupby(["mode", "period"], sort=False):
        special = g[g.phase.eq(15)].iloc[0]
        summaries.append(dict(mode=name, period=period, median_cagr=float(g.cagr.median()),
                              median_drawdown=float(g.drawdown.median()), median_total=float(g.total_return.median()),
                              median_exposure=float(g.exposure.median()), phases_dd15=int(g.drawdown.ge(-.15).sum()),
                              phases_joint=int((g.cagr.ge(.30) & g.drawdown.ge(-.15)).sum()),
                              phase15_total=special.total_return, phase15_cagr=special.cagr, phase15_dd=special.drawdown,
                              phase15_exposure=special.exposure, phase15_buys=int(special.buys), phase15_sells=int(special.sells),
                              minute_excess_stock_days_across_accounts=int(g.minute_excesses.sum())))
    report = pd.DataFrame(summaries)
    report.to_csv(DEST / "开盘执行汇总.csv", index=False, encoding="utf-8-sig")
    write_json(DEST / "开盘执行核验.json", dict(initial_cash=params["cash"], frozen=params, phases=20,
               first=dates[start], last=dates[-1], trade_sessions=len(dates)-start, minute_source_sessions=len(dates)-start+20,
               reproduced_existing_phase15_daily_nav=True, no_daily_share_or_notional_excess=True,
               no_minute_excess_in_treatment=True, account2026_read=False))
    print(report.to_string(index=False), flush=True)
    print(az[["mode","date","side","quantity","cashflow","minute_limit"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
