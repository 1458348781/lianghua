"""Continue the R59 phase-five account on the already archived 2026 quotes."""
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from research import asset_momentum_20261106 as rotation
from research.common import digest, read_json, write_json
from research.forward_account_20261124 import extended_inputs
from research.forward_predictions_20261124 import MODEL, forecast
from research.p0_constants import DEFECTS
from research.staggered_research import aggregate_capacity
from research.target_return_research import stats


SOURCE = Path("reports/iter-v2/forward-data-20261124")
BATCH = Path("reports/iter-v2/two-strategies-2026-20261124")
OUT = BATCH / "rotation"
FEATURES = BATCH / "extended-features"
PHASE = 5


def drawdown(returns, dates, opening_date):
    nav = np.r_[1., np.cumprod(1 + returns)]
    dd = nav / np.maximum.accumulate(nav) - 1
    trough = int(dd.argmin())
    peak = int(np.flatnonzero(nav[:trough + 1] == nav[:trough + 1].max())[-1])
    return dict(net_return=float(nav[-1] - 1), max_drawdown=float(-dd[trough]),
                peak_date=str(dates[peak - 1]) if peak else str(opening_date),
                trough_date=str(dates[trough - 1]) if trough else str(opening_date))


def main():
    meta, data, dates, extension, origin, new_dates, quotes = extended_inputs()
    original_quotes = pd.read_csv(rotation.GOLD / "data/quotes.csv", dtype={"date": str})
    pd.testing.assert_frame_equal(quotes.iloc[:len(original_quotes)], original_quotes)
    np.testing.assert_array_equal(quotes.loc[quotes.date.isin(new_dates), "date"], new_dates)

    history_end = int(np.searchsorted(dates, "2026-01-01"))
    feature_dates = np.array(read_json(FEATURES / "daily-ready.json")["dates"])
    np.testing.assert_array_equal(feature_dates, dates[history_end:])
    all_features = np.load(FEATURES / "cache/features.npy", mmap_mode="r")
    all_valid = np.load(FEATURES / "cache/valid.npy", mmap_mode="r")
    assert len(all_features) == len(all_valid) == len(feature_dates)
    evidence = read_json(SOURCE / "predictions/replay-and-forward-1030.json")
    model_hash = sha256(MODEL.read_bytes()).hexdigest()
    assert model_hash == evidence["model_sha256"]
    model = joblib.load(MODEL)

    rebalance_days = np.arange(origin + PHASE, len(dates), 20)
    appended_rebalances = rebalance_days[rebalance_days >= extension]
    assert dates[appended_rebalances].tolist() == ["2026-11-09"]
    for day in ["2026-10-29", "2026-10-30", *dates[appended_rebalances - 1]]:
        n = int(np.searchsorted(dates, day))
        features_row = n - history_end
        ranks, orders = forecast(model, all_features[features_row], all_valid[features_row])
        if day in ("2026-10-29", "2026-10-30"):
            np.testing.assert_array_equal(ranks, data["ranks"][n])
            np.testing.assert_array_equal(orders, data["prediction_orders"][n])
        else:
            data["ranks"][n] = ranks
            data["prediction_orders"][n] = orders
    del all_features, all_valid

    meta, data = rotation.install_context(meta, data, dates, quotes=quotes)
    params = rotation.configurations()[1]
    start = origin + PHASE
    rebalance = rotation.execute(data, params, start, record=True)
    historical = rotation.execute(data, params, start, hi=history_end, record=True)
    old_end = rotation.execute(data, params, start, hi=extension, record=True)
    prefix = history_end - start
    np.testing.assert_array_equal(historical[0], rebalance[0][:prefix])
    np.testing.assert_array_equal(old_end[0], rebalance[0][:extension-start])
    hist_trades = rebalance[5][rebalance[5][:, 0] < history_end]
    np.testing.assert_array_equal(historical[5], hist_trades)
    old = pd.read_csv(rotation.OUT / "full-phases.csv").query("trial_id == 1 and phase == @PHASE").iloc[0]
    old_stats = stats(np.r_[np.zeros(PHASE), historical[0]])
    np.testing.assert_allclose([old_stats["cagr"], old_stats["drawdown"], old_stats["total_return"]],
                               old[["cagr", "drawdown", "total_return"]].to_numpy(float), atol=1e-12, rtol=0)
    old_ledger = pd.read_csv(rotation.OUT / "ledger.csv")
    hist_date = dates[start]
    reference = old_ledger.query("trial_id == 1 and category == 'fullphase' and start == @hist_date and cost_multiple == 1").iloc[0]
    behavior_hash = digest(np.round(hist_trades[:, :7], 8).tolist())
    assert behavior_hash == reference.behavior_hash

    tr = rebalance[5]
    assert aggregate_capacity(tr, data, start, len(dates)) == 0
    np.testing.assert_array_less(-.001, params["cash"] + np.cumsum(tr[:, 5]))
    assert (tr[tr[:, 2] > 0, 3] % 100 == 0).all()
    assert (tr[tr[:, 2] < 0, 8] >= 1).all()
    all_trades = pd.DataFrame(tr, columns=["day_index", "symbol_index", "side", "quantity", "price", "cashflow",
                                           "fee", "closed_return", "age_days", "complete"])
    all_trades["date"] = dates[tr[:, 0].astype(int)]
    all_trades["symbol"] = np.asarray(meta["symbols"])[tr[:, 1].astype(int)]

    OUT.mkdir(parents=True, exist_ok=True)
    contract = rotation.ensure_context(data, start)
    nav = rebalance[1]
    returns = rebalance[0]
    year_dates = dates[history_end:]
    year_nav = nav[prefix:]
    year_r = returns[prefix:]
    previous = dates[history_end - 1]
    opening_nav = float(nav[prefix - 1])
    np.testing.assert_allclose(np.cumprod(1+year_r)*opening_nav, year_nav, atol=1e-8, rtol=1e-12)
    month = pd.DatetimeIndex(year_dates).month
    monthly = []
    for m in np.unique(month):
        ids = np.flatnonzero(month == m)
        last_close = previous if ids[0] == 0 else year_dates[ids[0]-1]
        value = drawdown(year_r[ids], year_dates[ids], last_close)
        monthly.append({"month": f"2026-{m:02d}", "start": year_dates[ids[0]], "end": year_dates[ids[-1]],
                        "days": len(ids), **value, "end_nav": year_nav[ids[-1]]})
    np.testing.assert_allclose(np.prod([1+x["net_return"] for x in monthly]), year_nav[-1]/opening_nav,
                               atol=1e-12, rtol=0)

    trade_days = all_trades.groupby("date", sort=True).cashflow.sum().reindex(dates[start:], fill_value=0)
    cash = params["cash"] + trade_days.cumsum().to_numpy()
    # Rebuild held units and cash independently from the booked executions.
    hold_rows = []
    units, marks, missing = {}, {}, {}
    by_day = all_trades.groupby("day_index", sort=False).indices
    for n, t in enumerate(range(start, len(dates))):
        for k in by_day.get(float(t), ()):
            symbol, side, quantity = int(tr[k, 1]), tr[k, 2], tr[k, 3]
            opening = float(data["open"][t, symbol])
            raw_open = float(data["raw_open"][t, symbol])
            units[symbol] = units.get(symbol, 0.) + side*quantity*raw_open/opening
            if side > 0:
                marks[symbol], missing[symbol] = opening, 0
            if abs(units[symbol]) <= 1e-8:
                del units[symbol], marks[symbol], missing[symbol]
        holding_value = 0.
        for symbol, amount in units.items():
            close = float(data["close"][t, symbol])
            quoted = np.isfinite(close) and close > 0
            if quoted:
                marks[symbol], missing[symbol] = close, 0
            else:
                missing[symbol] += 1
                if missing[symbol] > 60:
                    marks[symbol] = 0.
            holding_value += amount*marks[symbol]
            if n >= prefix-1:
                hold_rows.append({"date": dates[t], "code": meta["symbols"][symbol], "units": amount,
                                  "mark": marks[symbol], "market_value": amount*marks[symbol],
                                  "quote_available": bool(quoted)})
        np.testing.assert_allclose(cash[n]+holding_value, nav[n], atol=2e-7, rtol=1e-11)
    hold = pd.DataFrame(hold_rows)
    hold.to_csv(OUT / "daily-positions.csv", index=False)
    first = hold.loc[hold.date == previous, ["code", "market_value"]]

    pd.DataFrame({"date": year_dates, "net_return": year_r, "nav": year_nav, "cash": cash[prefix:],
                  "exposure": rebalance[2][prefix:], "stock_momentum": contract["stock_momentum"][history_end:],
                  "gold_momentum": contract["gold_momentum"][history_end:], "asset_choice": contract["choice"][history_end:],
                  "rebalance_day": np.isin(np.arange(history_end, len(dates)), rebalance_days)
                  }).to_csv(OUT / "daily.csv", index=False)
    pd.DataFrame(monthly).to_csv(OUT / "monthly.csv", index=False)
    all_trades.to_csv(OUT / "all-history-trades.csv", index=False)
    choices = pd.DataFrame({"review_day": dates[rebalance_days], "signal_day": dates[rebalance_days-1],
                            "stock_momentum": contract["stock_momentum"][rebalance_days-1],
                            "gold_momentum": contract["gold_momentum"][rebalance_days-1],
                            "choice": contract["choice"][rebalance_days-1]})
    choices.query("review_day >= '2026-01-01'").to_csv(OUT / "rebalance-signals.csv", index=False)
    details = {"parameters": params, "phase": PHASE, "history_start": dates[start],
               "historical_behavior_hash": behavior_hash, "historical_return_and_trades_exact": True,
               "prior_2026_cutoff_returns_exact": True, "frozen_stock_model_hash": model_hash,
               "start": year_dates[0], "end": year_dates[-1], "opening_date": previous,
               "opening_nav": opening_nav, "ending_nav": float(year_nav[-1]), "opening_cash": float(cash[prefix-1]),
               "closing_cash": float(cash[-1]), "opening_positions": first.to_dict(orient="records"),
               "days": len(year_dates), **drawdown(year_r, year_dates, previous),
               "capacity_excesses": 0, "new_signal_date": dates[appended_rebalances-1].tolist(),
               "missing_held_close_count": int((~hold.quote_available).sum()),
               "quote_convention": "原项目复权价格账。以2025年末持仓和现金续算。分红未逐笔加现金，送转股未逐笔重建。",
               "defects": DEFECTS}
    write_json(OUT / "audit.json", details)
    print(pd.DataFrame(monthly).to_string(index=False))
    print(details)


if __name__ == "__main__":
    main()
