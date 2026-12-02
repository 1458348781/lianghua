"""Two separately registered hypotheses run through the existing A-share account engine."""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from research.common import digest, write_json
from research.factor_census import cache_data
from research.gold_mix_20261106 import install_gold
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, simulate, stats


ROOT = Path("reports/iter-v2")
BATCH = ROOT / "target3015-20261124"
ORIGINAL = ROOT / "long-horizon/h20/cache"
GOLD = ROOT / "gold-diversification-20261106"
PRICE_KEYS = ("open", "close", "raw_open", "pre_close", "amount20", "volume20")
ABSENT = np.iinfo(np.int16).max


def season_scores(calendar, close, volume, first_date, signal_dates):
    """Past five same-month cross-sectional ranks at traded month-end endpoints."""
    months = pd.DatetimeIndex(calendar).to_period("M")
    ends = pd.Series(np.arange(len(months)), index=months).groupby(level=0).last()
    decision_months = (pd.DatetimeIndex(signal_dates) + pd.Timedelta(days=14)).to_period("M")
    scores = {}
    audit = []
    for month in decision_months.unique():
        ranks = []
        used = []
        for years_back in range(1, 6):
            past = month - 12 * years_back
            start, end = int(ends.loc[past-1]), int(ends.loc[past])
            prev, last = close[start], close[end]
            ok = (np.isfinite(prev) & np.isfinite(last) & (prev > 0) & (last > 0)
                  & (volume[start] > 0) & (volume[end] > 0))
            r = np.full(close.shape[1], np.nan)
            r[ok] = rankdata(last[ok].astype(float)/prev[ok], method="average")/ok.sum()
            ranks.append(r)
            used.append(calendar[end])
        first_signal = str(signal_dates[np.flatnonzero(decision_months == month)[0]])
        if max(used) >= first_signal or first_signal < first_date:
            raise ValueError("Seasonal factor uses an unavailable close")
        scores[month] = np.mean(np.stack(ranks), axis=0)
        audit.append(dict(target_month=str(month), first_signal=first_signal,
                          historical_endpoints="|".join(used), n_five_years=int(np.isfinite(scores[month]).sum())))
    return decision_months, scores, pd.DataFrame(audit)


def season_routes(calendar, quotes, dates, valid, original_rank, first):
    decisions, by_month, audit = season_scores(calendar, quotes["close"], quotes["vol"],
                                               str(dates[first]), dates[first:])
    routes = [(np.full_like(original_rank, ABSENT), np.full((len(dates), 10), -1, np.int16)) for _ in range(2)]
    coverage = []
    for t, month in enumerate(decisions, first):
        scores = by_month[month]
        ids = np.flatnonzero(valid[t] & (original_rank[t] < ABSENT) & np.isfinite(scores))
        for (ranks, orders), key in zip(routes, [original_rank[t, ids], -scores[ids]]):
            selected = ids[np.argsort(key, kind="stable")]
            ranks[t, selected] = np.arange(1, len(selected)+1)
            orders[t, :min(len(selected), 10)] = selected[:10]
        coverage.append((dates[t], len(ids)))
    return routes, audit, pd.DataFrame(coverage, columns=["date", "eligible_five_years"])


def simulate_leg(a, rank, orders, start, end, cost, gold_weights=None):
    extra = {}
    if gold_weights is not None:
        extra = dict(stock_allocations=gold_weights, rebalance_topup=True,
                     group_ids=a["mix_groups"], max_group_positions=10, candidate_order_count=11)
    return simulate(*(a[key] for key in PRICE_KEYS), rank, orders, np.ones(end, bool), start, end,
                    10 if not extra else 11, 20, 0, 4 if not extra else 40/11,
                    cost, 100000., True, False, **extra)


def gold_fraction(stock_daily, gold_daily):
    stock_vol = pd.Series(stock_daily).rolling(60, min_periods=60).std()
    gold_vol = pd.Series(gold_daily).rolling(60, min_periods=60).std()
    alloc = (stock_vol / (stock_vol + gold_vol)).where((stock_vol > 0) & (gold_vol > 0), .5)
    return alloc.to_numpy()


def run(direction):
    seasonal = direction == "R69"
    out = BATCH / direction
    out.mkdir(parents=True, exist_ok=True)
    meta, full = load_execution()
    dates = np.asarray(meta["calendar"][meta["start"]:])
    lo = int(np.searchsorted(dates, "2018-01-01"))
    end = int(np.searchsorted(dates, "2023-01-01"))
    dates = dates[:end]
    a = {k: full[k][:end] for k in PRICE_KEYS}
    original_rank = np.load(ORIGINAL/"prediction-ranks.npy", mmap_mode="r")[:end]
    original_orders = np.load(ORIGINAL/"orders.npy", mmap_mode="r")[:end]
    gold_ref = pd.read_csv(GOLD/"ledger.csv").query("category == 'devphase'").set_index(["trial_id", "start"])
    yearly, rows, daily, positions = [], [], {}, []
    if seasonal:
        meta, q = cache_data()
        calendar = meta["calendar"][:meta["start"] + end]
        valid = np.load(ROOT/"regularized-factor/cache/valid.npy", mmap_mode="r")[:end]
        routes, audit, coverage = season_routes(calendar, q, dates, valid, original_rank, lo-1)
        audit.to_csv(out/"month-sources.csv", index=False)
        coverage.to_csv(out/"coverage.csv", index=False)
        cut = lo + 106
        prefix, _, _ = season_routes(calendar[:meta["start"]+cut], q, dates[:cut], valid[:cut],
                                     original_rank[:cut], lo-1)
        for short, whole in zip(prefix, routes):
            np.testing.assert_array_equal(short[0], whole[0][:cut])
            np.testing.assert_array_equal(short[1], whole[1][:cut])
    else:
        gold = pd.read_csv(GOLD/"data/quotes.csv")
        gold = gold[gold.date.le(dates[-1])]
        a["ranks"], a["prediction_orders"] = original_rank, original_orders
        _, a = install_gold(meta, a, dates, gold)
        gold_returns = gold.set_index("date").close.pct_change(fill_method=None).reindex(dates).to_numpy()
        size = a["ranks"].shape[1]
        equal = np.broadcast_to(np.r_[np.full(size-1, .05, np.float32), np.float32(.5)], (end, size))
    for phase in range(20):
        start = lo + phase
        control = simulate_leg(a, original_rank, original_orders, start, end, 1.)
        runs = [("original", 1., control)]
        if seasonal:
            for name, (rank, order) in zip(("same_universe_control", "candidate"), routes):
                for cost in ((1., 2.) if name == "candidate" else (1.,)):
                    runs.append((name, cost, simulate_leg(a, rank, order, start, end, cost)))
        else:
            shadow = np.full(end, np.nan)
            shadow[start:end] = control[0]
            weights = gold_fraction(shadow, gold_returns)
            np.testing.assert_array_equal(weights[:start+91], gold_fraction(shadow[:start+91],gold_returns[:start+91]))
            allocation = np.empty((end, size), np.float32)
            allocation[:, :-1] = ((1-weights)/10)[:, None]
            allocation[:, -1] = weights
            for name, w, cost in [("gold60_40_ref", a["mix_weights_gold"], 1.), ("equal_control", equal, 1.),
                                  ("candidate", allocation, 1.), ("candidate", allocation, 2.)]:
                runs.append((name, cost, simulate_leg(a, a["ranks"], a["mix_orders"], start, end, cost, w)))
            for t in range(start, end, 20):
                positions.append(dict(phase=phase, date=dates[t], signal_date=dates[t-1], gold_fraction=weights[t-1],
                                      fully_warmed=t-1>=start+59))
        for name, cost, wallet in runs:
            ret = np.r_[np.zeros(phase), wallet[0]]
            tr = wallet[5]
            identity = digest(np.round(tr[:, :7], 8).tolist())
            if name in ("original", "gold60_40_ref"):
                ref_id = 0 if name == "original" else 3
                if identity != gold_ref.loc[(ref_id, dates[start]), "behavior_hash"]:
                    raise ValueError(f"Reference trades changed in {name} at phase {phase}")
            assert np.all(tr[tr[:,2]>0,3] % 100 == 0) and np.all(tr[tr[:,2]<0,8] >= 1)
            assert (100000+np.cumsum(tr[:,5]) >= -.001).all()
            capacity = aggregate_capacity(tr, a, start, end)
            rows.append(dict(direction=direction, name=name, cost=cost, phase=phase, **stats(ret),
                             complete=int(wallet[4][0]), exposure=float(wallet[2].sum()/len(ret)),
                             capacity_excesses=capacity, behavior_hash=identity))
            daily[f"{name}_{cost}_{phase}"] = ret
            if phase == 0:
                pd.DataFrame(tr, columns=["day","symbol_index","side","shares","price","cashflow","fee",
                             "closed_return","age","complete"]).to_csv(out/f"phase0-{name}-{cost}-transactions.csv",index=False)
            for year in range(2018, 2023):
                part = np.char.startswith(dates[lo:], str(year))
                yearly.append(dict(phase=phase, name=name, cost=cost, year=year, **stats(ret[part])))
    if positions:
        pd.DataFrame(positions).to_csv(out/"gold-weights.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(out/"development.csv", index=False)
    pd.DataFrame(yearly).to_csv(out/"years.csv", index=False)
    pd.DataFrame(daily, index=dates[lo:]).to_parquet(out/"returns.parquet")
    root = Path(__file__)
    write_json(out/"identity.json", dict(first=dates[lo], last=dates[-1], phases=20, amount=100000,
               signal_prefix_validated=True, data_version=meta["data_version"],
               source_sha256=hashlib.sha256(root.read_bytes()).hexdigest(),
               registration_sha256=hashlib.sha256((BATCH/"研究登记.md").read_bytes()).hexdigest()))
    print(result.groupby(["name","cost"])[["cagr","drawdown","capacity_excesses"]].median().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("direction", choices=["R69", "R70"])
    run(parser.parse_args().direction)
