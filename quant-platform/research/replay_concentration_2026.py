"""Carry the archived three-stock account through the last local close."""
from pathlib import Path

import numpy as np
import pandas as pd

from research import concentration_research, trial16_2026
from research.common import digest, read_json, write_json
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, stats


ROOT = Path("reports/iter-v2")
BATCH = ROOT / "two-strategies-2026-20261124"
OUT = BATCH / "concentration"
ARCHIVE = ROOT / "continuation-30-20/phase-followup/all-phases.csv"
RANK_ARCHIVE = ROOT / "adaptive-window/rolling/cache"
TRADE_FIELDS = ["day_index", "symbol_index", "side", "quantity", "price", "cashflow",
                "fee", "closed_return", "age_days", "complete"]


def export_account(name, wallet, dates, symbols, cash_start, index_start):
    daily = pd.DataFrame({"date": dates, "net_return": wallet[0], "nav": wallet[1],
                          "exposure": wallet[2], "closed": wallet[9]})
    trades = pd.DataFrame(wallet[5], columns=TRADE_FIELDS)
    trades["date"] = dates[trades.day_index.astype(int) - index_start]
    trades["code"] = np.asarray(symbols)[trades.symbol_index.astype(int)]
    assert trades.loc[trades.side.lt(0), "age_days"].ge(1).all()
    assert trades.loc[trades.side.gt(0), "quantity"].mod(100).eq(0).all()
    assert cash_start + trades.cashflow.cumsum().min() >= -1e-5
    np.testing.assert_allclose((1+daily.net_return).cumprod() * cash_start, daily.nav, rtol=1e-11)
    daily.to_csv(OUT/f"{name}-daily.csv", index=False)
    trades.to_csv(OUT/f"{name}-trades.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    features = BATCH / "extended-features"
    history, arrays = load_execution()
    historical_dates = np.array(history["calendar"][history["start"]:])
    ready = read_json(features/"daily-ready.json")
    dates = np.r_[historical_dates, ready["dates"]]
    end = dates[-1]
    forecasts = BATCH / "concentration-model" / end
    np.testing.assert_array_equal(np.load(forecasts/"dates.npy"), ready["dates"])
    for key in ("open", "close", "raw_open", "pre_close", "amount20", "volume20"):
        new = np.load(features/"cache"/f"{key}.npy", mmap_mode="r")
        old = np.load(trial16_2026.OUT/"cache"/f"{key}.npy", mmap_mode="r")
        np.testing.assert_array_equal(new[:len(old)], old)
        arrays[key] = np.vstack([arrays[key], new])
    arrays["risk_on"] = np.ones(len(dates), dtype=bool)
    ranks = np.vstack([np.load(RANK_ARCHIVE/"prediction-ranks.npy", mmap_mode="r"),
                       np.load(forecasts/"ranks-2026.npy", mmap_mode="r")])
    orders = np.vstack([np.load(RANK_ARCHIVE/"orders.npy", mmap_mode="r"),
                        np.load(forecasts/"orders-2026.npy", mmap_mode="r")])
    assert ranks.shape == arrays["open"].shape and len(orders) == len(dates)
    dates_index = pd.DatetimeIndex(dates)
    assert dates_index.is_unique and dates_index.is_monotonic_increasing
    phase = 15
    original_start = int(np.searchsorted(dates, "2018-01-01"))
    start = original_start + phase
    boundary = len(historical_dates)
    assert dates[start] == "2018-01-23" and dates[boundary-1] == "2025-12-31"
    params = concentration_research.configurations()[184]
    kwargs = {"record": True, "rank_inputs": (ranks, orders)}

    recorded = pd.read_csv(ARCHIVE)
    expected = recorded.loc[(recorded.source == "research.concentration_research")
                            & (recorded.trial == 184) & (recorded.phase == phase)
                            & (recorded.cost_multiple == 1)].iloc[0]
    historical = concentration_research.execute(arrays, params, start, boundary, **kwargs)
    archived_stats = stats(np.r_[np.zeros(phase), historical[0]])
    fields = ["cagr", "drawdown", "total_return"]
    np.testing.assert_allclose([archived_stats[key] for key in fields],
                               expected[fields].to_numpy(float), atol=1e-12, rtol=0)
    assert aggregate_capacity(historical[5], arrays, start, boundary) == 14

    audit = {}
    for name, strict in (("capacity-corrected", True), ("legacy-control", False)):
        account = concentration_research.execute(arrays, params, start, **kwargs,
                                                enforce_daily_capacity=strict, allow_final_open=True)
        trades = account[5]
        touched_dates, touched_symbols = trades[:, :2].astype(int).T
        for key in ("amount20", "volume20"):
            caps = arrays[key][touched_dates-1, touched_symbols]
            assert np.isfinite(caps).all() and (caps>0).all()
        caps = aggregate_capacity(trades, arrays, start, len(dates), daily=True)
        if strict:
            assert caps.sum() == 0
        else:
            np.testing.assert_array_equal(account[0][:boundary-start], historical[0])
        export_account(name, account, dates[start:], history["symbols"], params["cash"], start)
        audit[name] = {"through_2025_cagr": stats(np.r_[np.zeros(phase), account[0][:boundary-start]])["cagr"],
                       "violations_2026": int(caps[boundary-start:].sum()),
                       "violations_all": int(caps.sum()),
                       "behavior_hash": digest(np.round(trades[:, :7], 8).tolist()),
                       "final_day_orders_filled": int((touched_dates == len(dates)-1).sum()),
                       "final_cash": account[4][9],
                       "final_holdings": dict(zip(np.asarray(history["symbols"])[account[6][account[6] >= 0]],
                                                  (account[7]*account[8])[account[6] >= 0]))}
    write_json(OUT/"audit.json", {"params": params, "phase": phase, "original_start": dates[start],
                                "archive_reproduced": True, "last_date": end,
                                "last_open_scheduled": (len(dates)-1-start) % params["period"] == 0,
                                "capacity_ceiling": "0.5% of trailing 20-day daily shares and notional, known at prior close",
                                "applied_from_inception": True, "accounts": audit})
    print(audit, flush=True)


if __name__ == "__main__":
    main()
