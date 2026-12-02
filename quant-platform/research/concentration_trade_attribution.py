"""Reconcile the saved capacity-corrected fills to daily marked equity."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import read_json, write_json
from research.factor_census import cache_data
from research.replay_concentration_2026 import BATCH


SOURCE = BATCH / "concentration"
EXTENSION = BATCH / "extended-features"
OUT = SOURCE / "trade-attribution-2025-2026"
FILLS = SOURCE / "capacity-corrected-trades.csv"
DAILY = SOURCE / "capacity-corrected-daily.csv"
NAMES = Path("data/database/stock_display_names.json")
LOCAL_MARKET = Path("D:/BaiduNetdiskDownload/lianghua")


@dataclass
class Position:
    episode: int
    units: float = 0.
    mark: float = 0.
    missing: int = 0

    @property
    def value(self):
        return self.units * self.mark


def load_prices():
    meta, history = cache_data()
    dates = np.array(meta["calendar"][meta["start"]:])
    extended = read_json(EXTENSION/"daily-ready.json")["dates"]
    cache = EXTENSION/"cache"
    market = {key: np.vstack([history[key][meta["start"]:], np.load(cache/f"{key}.npy", mmap_mode="r")])
              for key in ("open", "close")}
    raw = np.load("reports/iter-v2/target-return/cache/raw_open.npy", mmap_mode="r")
    market["raw_open"] = np.vstack([raw, np.load(cache/"raw_open.npy", mmap_mode="r")])
    return np.r_[dates, extended], np.asarray(meta["symbols"]), market


def rebuild(trades, equity, dates, symbols, market, initial_cash):
    cash = initial_cash
    previous_nav = cash
    held = {}
    closed_episodes = {}
    day_rows = []
    checks = []
    by_day = {int(day): block for day, block in trades.groupby("day_index", sort=False)}
    for day in range(int(np.searchsorted(dates, equity.index[0])), len(dates)):
        date = dates[day]
        # Keep separate episodes when a name is fully sold and then re-entered.
        marks_before = {(sid, pos.episode): pos.value for sid, pos in held.items()}
        flows, fees = {}, {}
        if day in by_day:
            for fill in by_day[day].itertuples():
                sid = int(fill.symbol_index)
                assert fill.date == date and symbols[sid] == fill.code
                amount = fill.quantity * float(market["raw_open"][day, sid]) / float(market["open"][day, sid])
                if fill.side > 0:
                    pos = held.setdefault(sid, Position(fill.Index))
                    pos.units += amount
                    pos.mark = float(market["open"][day, sid])
                    pos.missing = 0
                else:
                    pos = held[sid]
                    pos.units -= amount
                    if fill.complete:
                        np.testing.assert_allclose(pos.units, 0., atol=1e-7, rtol=0)
                        del held[sid]
                        closed_episodes[pos.episode] = date
                key = (sid, pos.episode)
                trades.at[fill.Index, "episode_id"] = pos.episode
                cash += fill.cashflow
                flows[key] = flows.get(key, 0.) + fill.cashflow
                fees[key] = fees.get(key, 0.) + fill.fee
        for sid, pos in held.items():
            mark = float(market["close"][day, sid])
            if np.isfinite(mark) and mark > 0:
                pos.mark = mark
                pos.missing = 0
            else:
                pos.missing += 1
                if pos.missing > 60:
                    pos.mark = 0.
        marks_after = {(sid, pos.episode): pos.value for sid, pos in held.items()}
        day_pnl = 0.
        for key in sorted(marks_before.keys() | marks_after.keys() | flows.keys()):
            opening = marks_before.get(key, 0.)
            ending = marks_after.get(key, 0.)
            flow = flows.get(key, 0.)
            pnl = flow + ending - opening
            day_pnl += pnl
            if date >= "2025-01-01":
                day_rows.append(dict(date=date, code=symbols[key[0]], episode_id=key[1],
                                     opening_market_value=opening, closing_market_value=ending,
                                     net_cashflow=flow, fees=fees.get(key, 0.), net_pnl=pnl))
        nav = cash + sum(marks_after.values())
        booked_nav = equity.at[date, "nav"]
        checks.append((date, nav - booked_nav, day_pnl - (booked_nav - previous_nav)))
        previous_nav = booked_nav
    errors = pd.DataFrame(checks, columns=["date", "nav_error", "daily_pnl_error"])
    assert errors[["nav_error", "daily_pnl_error"]].abs().to_numpy().max() < .001
    trades["episode_id"] = trades.episode_id.astype(int)
    return pd.DataFrame(day_rows), closed_episodes, errors


def summarize(day_rows, trades, nav, through, names, closed_episodes):
    summaries, stocks, episodes = [], [], []
    completed = trades.loc[trades.complete.eq(1)].set_index("episode_id")
    assert completed.index.is_unique
    comparison = nav.loc["2025-01-01":f"2025-{through[5:]}"].index[-1]
    periods = [("2025全年", "2025-01-01", "2025-12-31"),
               ("2025同期", "2025-01-01", comparison), ("2026年内", "2026-01-01", through)]
    for label, first, last in periods:
        wallet = nav.loc[first:last]
        baseline = nav.loc[nav.index < first].iloc[-1]
        p = day_rows.loc[day_rows.date.between(first, last)]
        fills = trades.loc[trades.date.between(first, last)]
        before, after = wallet.index[[0, -1]]
        aggregate = p.groupby(["code", "episode_id"], sort=False).agg(
            net_pnl=("net_pnl", "sum"), net_cashflow=("net_cashflow", "sum"), fees=("fees", "sum"))
        aggregate["opening_market_value"] = p.loc[p.date.eq(before)].groupby("episode_id")["opening_market_value"].sum().reindex(
            aggregate.index.get_level_values("episode_id"), fill_value=0.).to_numpy()
        aggregate["closing_market_value"] = p.loc[p.date.eq(after)].groupby("episode_id")["closing_market_value"].sum().reindex(
            aggregate.index.get_level_values("episode_id"), fill_value=0.).to_numpy()
        np.testing.assert_allclose(aggregate.net_cashflow + aggregate.closing_market_value -
                                   aggregate.opening_market_value, aggregate.net_pnl, atol=.001, rtol=0)
        np.testing.assert_allclose(aggregate.net_pnl.sum(), wallet.iloc[-1]-baseline, atol=.001, rtol=0)
        aggregate = aggregate.reset_index()
        aggregate["period"] = label
        aggregate["name"] = aggregate.code.map(names).fillna("")
        aggregate["entry_date"] = aggregate.episode_id.map(trades.date)
        aggregate["exit_date"] = aggregate.episode_id.map(closed_episodes)
        aggregate.loc[aggregate.exit_date.gt(last), "exit_date"] = None
        aggregate["whole_holding_return"] = aggregate.episode_id.map(completed.closed_return).where(aggregate.exit_date.notna())
        aggregate["carry_in"] = aggregate.entry_date.lt(first)
        aggregate["open_at_cutoff"] = aggregate.closing_market_value.gt(0.)
        aggregate["entry_fills"] = aggregate.episode_id.map(fills.loc[fills.side.gt(0)].groupby("episode_id").size()).fillna(0).astype(int)
        aggregate["exit_fills"] = aggregate.episode_id.map(fills.loc[fills.side.lt(0)].groupby("episode_id").size()).fillna(0).astype(int)
        aggregate["contribution"] = aggregate.net_pnl / baseline
        episodes.append(aggregate)
        stock = aggregate.groupby(["code", "name"], as_index=False).agg(
            net_pnl=("net_pnl", "sum"), contribution=("contribution", "sum"),
            entry_fills=("entry_fills", "sum"), exit_fills=("exit_fills", "sum"),
            period_holdings=("episode_id", "size"), fees=("fees", "sum"),
            opening_market_value=("opening_market_value", "sum"), closing_market_value=("closing_market_value", "sum"))
        stock["period"] = label
        stocks.append(stock)
        positive = stock.loc[stock.net_pnl.gt(0), "net_pnl"]
        negative = stock.loc[stock.net_pnl.lt(0), "net_pnl"]
        closed = aggregate.loc[aggregate.exit_date.notna()]
        exposure = p.groupby("date").closing_market_value.sum().reindex(wallet.index, fill_value=0.) / wallet
        summaries.append(dict(period=label, first=before, last=last, days=len(wallet), opening_nav=baseline,
                              ending_nav=wallet.iloc[-1], return_net=wallet.iloc[-1]/baseline-1,
                              pnl=stock.net_pnl.sum(), gain=positive.sum(), loss=negative.sum(),
                              positive_stocks=len(positive), negative_stocks=len(negative),
                              average_exposure=exposure.mean(), stock_count=len(stock), fills=len(fills),
                              buy_fills=fills.side.gt(0).sum(), sell_fills=fills.side.lt(0).sum(),
                              completed_holdings=len(closed), completed_positive=int(closed.net_pnl.gt(0).sum()),
                              completed_whole_holding_wins=int(closed.whole_holding_return.gt(0).sum()),
                              completed_whole_holding_median=closed.whole_holding_return.median(),
                              carry_in=int(aggregate.carry_in.sum()), open_at_cutoff=int(aggregate.open_at_cutoff.sum()),
                              top3_share_of_stock_gains=positive.nlargest(3).sum()/positive.sum()))
    return pd.DataFrame(summaries), pd.concat(stocks), pd.concat(episodes)


def verify_execution(trades, nav, names):
    fills = trades.loc[trades.date.ge("2025-01-01")].copy()
    assert fills.loc[fills.side.gt(0)].groupby(["date", "code"]).size().max() == 1
    current = fills.day_index.to_numpy(int)
    symbol = fills.symbol_index.to_numpy(int)
    for key in ("amount20", "volume20"):
        prior = np.load(Path("reports/iter-v2/target-return/cache")/f"{key}.npy", mmap_mode="r")
        new = np.load(EXTENSION/"cache"/f"{key}.npy", mmap_mode="r")
        market = np.vstack([prior, new])
        fills[key+"_cap"] = market[current-1, symbol]*.005
    trades_before = fills.assign(
        traded_quantity=fills.quantity, traded_amount=fills.quantity*fills.price)
    group = trades_before.groupby(["date", "code"], sort=False)
    remaining_quantity = fills.volume20_cap - (group.traded_quantity.cumsum() - fills.quantity)
    remaining_amount = fills.amount20_cap - (group.traded_amount.cumsum() - trades_before.traded_amount)
    fills["maximum_buy_lot"] = np.floor(np.minimum(remaining_quantity, remaining_amount/fills.price)/100)*100
    buys = fills.loc[fills.side.gt(0)].copy()
    buys["hit_capacity"] = buys.quantity.eq(buys.maximum_buy_lot)
    buys["prior_nav"] = buys.date.map(nav.shift(1))
    buys["buy_cost_fraction_of_nav"] = -buys.cashflow/buys.prior_nav
    buys["name"] = buys.code.map(names).fillna("")
    buys[["date", "code", "name", "quantity", "maximum_buy_lot", "hit_capacity", "price", "cashflow",
          "prior_nav", "buy_cost_fraction_of_nav"]].to_csv(OUT/"买入容量对账.csv", index=False, encoding="utf-8-sig")

    az = fills.loc[fills.code.eq("603389.SH") & fills.date.str.startswith("2025")].copy()
    for index, fill in az.iterrows():
        minute_file = LOCAL_MARKET/"2025"/(fill.date.replace("-", "")+".parquet")
        minute = pd.read_parquet(minute_file, columns=["code", "trade_time", "vol", "open"])
        candle = minute.loc[minute.code.eq(fill.code) & pd.to_datetime(minute.trade_time).dt.strftime("%H:%M").eq("09:30")]
        assert len(candle)==1 and candle.vol.iloc[0]>0
        az.at[index, "opening_minute_volume"] = candle.vol.iloc[0]
        az.at[index, "opening_minute_price"] = candle.open.iloc[0]
    az["opening_minute_fraction"] = az.quantity / az.opening_minute_volume
    az[["date", "code", "side", "quantity", "price", "cashflow",
        "opening_minute_price", "opening_minute_volume", "opening_minute_fraction"]].to_csv(
        OUT/"亚振家居开盘成交量.csv", index=False, encoding="utf-8-sig")

    # The 2026 company notice specifies 10-for-4 bonus shares and 1 yuan per 10 shares.
    z = fills.loc[fills.code.eq("001238.SZ") & fills.date.str.startswith("2026")]
    entry, exit = z.iloc[0], z.iloc[1]
    assert len(z)==2 and entry.side==1 and exit.side==-1
    assert entry.date=="2026-05-28" and exit.date=="2026-07-24" and exit.complete==1
    assert np.isclose(entry.quantity, exit.quantity, atol=.001, rtol=0)
    extra_shares = entry.quantity*.4
    gross_dividend = entry.quantity*.1
    extra_net_sale = extra_shares*exit.price*(1-.0003-.001)
    actual_quantity = entry.quantity+extra_shares
    assert actual_quantity<=exit.volume20_cap and actual_quantity*exit.price<=exit.amount20_cap
    original_pnl = z.cashflow.sum()
    adjustment = gross_dividend+extra_net_sale
    opening_nav, ending_nav = nav.loc["2025-12-31"], nav.iloc[-1]
    write_json(OUT/"浙江正特除权敏感度.json", {
        "source": "https://disc.static.szse.cn/disc/disk03/finalpage/2026-05-27/c87fef27-fe5c-4771-af8f-4d0cdd832ea5.PDF",
        "record_date": "2026-06-02", "ex_date": "2026-06-03", "entry_shares": entry.quantity,
        "extra_shares": extra_shares, "gross_dividend": gross_dividend, "exit_date": exit.date,
        "fixed_exit_quantity": actual_quantity, "exit_share_cap": exit.volume20_cap,
        "fixed_exit_turnover": actual_quantity*exit.price, "exit_turnover_cap": exit.amount20_cap,
        "extra_net_sale_after_trading_costs": extra_net_sale, "original_net_pnl": original_pnl,
        "adjustment_before_dividend_tax": adjustment, "estimated_net_pnl_before_dividend_tax": original_pnl+adjustment,
        "original_ytd": ending_nav/opening_nav-1, "sensitivity_ytd_before_dividend_tax": (ending_nav+adjustment)/opening_nav-1,
        "fix_other_fills": True})

    hotata = fills.loc[fills.code.eq("603848.SH") & fills.date.between("2026-05-28", "2026-07-24")]
    paid = hotata.loc[hotata.side.gt(0)]
    sold = hotata.loc[hotata.side.lt(0)]
    assert paid.date.tolist()==["2026-05-28"] and sold.date.tolist()==["2026-06-26", "2026-07-24"]
    np.testing.assert_allclose(sold.quantity.sum(),paid.quantity.iloc[0],atol=.001,rtol=0)
    # The announcement specifies 20% up to one month and 10% thereafter for these sales.
    hotata_dividend = paid.quantity.iloc[0]*.20
    hotata_tax = float(np.dot(sold.quantity.round(), [.20*.20, .20*.10]))
    runner = fills.loc[fills.code.eq("603408.SH") & fills.date.between("2026-05-28", "2026-06-26")]
    assert runner.date.tolist()==["2026-05-28", "2026-06-26"] and runner.side.tolist()==[1, -1]
    runner_dividend = runner.quantity.iloc[0]*.45
    adjustment_rows = pd.DataFrame([
        dict(code="001238.SZ", name=names["001238.SZ"], record_date="2026-06-02", ex_date="2026-06-03",
             original_pnl=original_pnl, additional_shares=extra_shares, extra_net_sale=extra_net_sale,
             gross_dividend=gross_dividend, individual_dividend_tax=gross_dividend*.10,
             source="https://disc.static.szse.cn/disc/disk03/finalpage/2026-05-27/c87fef27-fe5c-4771-af8f-4d0cdd832ea5.PDF"),
        dict(code="603848.SH", name=names["603848.SH"], record_date="2026-06-09", ex_date="2026-06-10",
             original_pnl=hotata.cashflow.sum(), additional_shares=0, extra_net_sale=0.,
             gross_dividend=hotata_dividend, individual_dividend_tax=hotata_tax,
             source="https://dataclouds.cninfo.com.cn/shgonggao/hsomarket/2026/20260602/3200eea157c746599457d32d822bc122.PDF"),
        dict(code="603408.SH", name=names["603408.SH"], record_date="2026-06-02", ex_date="2026-06-03",
             original_pnl=runner.cashflow.sum(), additional_shares=0, extra_net_sale=0.,
             gross_dividend=runner_dividend, individual_dividend_tax=runner_dividend*.20,
             source="https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=12357124&stockid=603408"),
    ])
    adjustment_rows["net_adjustment"] = (adjustment_rows.extra_net_sale +
                                          adjustment_rows.gross_dividend - adjustment_rows.individual_dividend_tax)
    adjustment_rows["adjusted_pnl"] = adjustment_rows.original_pnl + adjustment_rows.net_adjustment
    for index, item in adjustment_rows.iterrows():
        for key, date in (("record", item.record_date), ("ex", item.ex_date)):
            price_file = LOCAL_MARKET/"1d_price"/(date.replace("-", "")+".parquet")
            prices = pd.read_parquet(price_file, columns=["code", "adj_factor", "close", "pre_close"])
            mark = prices.loc[prices.code.eq(item.code)]
            assert len(mark)==1
            adjustment_rows.loc[index, f"adj_factor_{key}"] = mark.adj_factor.iloc[0]
            adjustment_rows.loc[index, f"close_{key}"] = mark.close.iloc[0]
            adjustment_rows.loc[index, f"pre_close_{key}"] = mark.pre_close.iloc[0]
    np.testing.assert_array_equal(adjustment_rows.adj_factor_record, adjustment_rows.adj_factor_ex)
    np.testing.assert_allclose(adjustment_rows.close_record, adjustment_rows.pre_close_ex, atol=1e-6, rtol=0)
    adjustment_rows.to_csv(OUT/"已核实权益分派.csv", index=False, encoding="utf-8-sig")
    write_json(OUT/"权益分派合计敏感度.json", {"verified_events": len(adjustment_rows),
               "pnl_adjustment": adjustment_rows.net_adjustment.sum(),
               "fixed_trade_2026_ytd": (ending_nav+adjustment_rows.net_adjustment.sum())/opening_nav-1,
               "fixed_trade_2026_pnl": ending_nav+adjustment_rows.net_adjustment.sum()-opening_nav,
               "other_orders_and_trade_prices_held_fixed": True, "dividend_tax_assumption": "ordinary individual"})


def main():
    audit = read_json(SOURCE/"audit.json")
    trades = pd.read_csv(FILLS)
    equity = pd.read_csv(DAILY).set_index("date")
    dates, symbols, market = load_prices()
    assert equity.index[-1] == dates[-1] == audit["last_date"]
    day_rows, closed, errors = rebuild(trades, equity, dates, symbols, market, audit["params"]["cash"])
    names = read_json(NAMES)
    summary, stocks, episodes = summarize(day_rows, trades, equity.nav, dates[-1], names, closed)
    OUT.mkdir(parents=True, exist_ok=True)
    trades["name"] = trades.code.map(names).fillna("")
    selection = trades.loc[trades.date.ge("2025-01-01")]
    exports = {"年内汇总": summary, "股票盈亏": stocks.sort_values(["period", "net_pnl"], ascending=[True, False]),
               "持仓逐笔盈亏": episodes.sort_values(["period", "entry_date", "episode_id"]),
               "逐笔成交": selection, "每日股票盈亏": day_rows}
    for name, frame in exports.items():
        frame.to_csv(OUT/f"{name}.csv", index=False, encoding="utf-8-sig")
    verify_execution(trades, equity.nav, names)
    write_json(OUT/"reconciliation.json", {"equity_max_error": errors.nav_error.abs().max(),
               "daily_pnl_max_error": errors.daily_pnl_error.abs().max(), "days_reconciled": len(errors),
               "original_trade_count": len(trades), "trade_count_2025_2026": len(selection),
               "uses_original_saved_fills": True, "parameters": audit["params"]})
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
