"""Replay the frozen R28 entry execution wallets at their original and doubled costs."""
import numpy as np
import pandas as pd

from research.common import write_json
from research.concentration_opening_capacity import DEST, build_quotes, minute_ceiling
from research.concentration_opening_children import audit, candidate_data, run_wallet
from research.replay_concentration_2026 import RANK_ARCHIVE
from research.target_return_research import load_execution, stats


OUT = DEST / "分单费用压力"
MODES = (("开盘单点", False), ("30分钟分单", True))


def main():
    (OUT / "预登记.md").read_text(encoding="utf-8")
    meta, a = load_execution()
    dates = np.asarray(meta["calendar"][meta["start"]:])
    symbols = np.asarray(meta["symbols"])
    assert dates[-1] == "2025-12-31"
    start = int(np.searchsorted(dates, "2018-01-01"))
    opening_volume, matched = build_quotes(dates, symbols, a["raw_open"], start)
    cap, _ = minute_ceiling(opening_volume, matched, start)
    ranks = np.load(RANK_ARCHIVE / "prediction-ranks.npy", mmap_mode="r")
    orders = np.load(RANK_ARCHIVE / "orders.npy", mmap_mode="r")
    children = candidate_data(dates, symbols, orders, start)
    stored = [pd.read_parquet(DEST / f"三股分单{name}.parquet").groupby(["phase", "mode"])
              for name in ("净值", "逐笔", "父单")]
    records, pairs, runtime, changed_paths = [], [], [], []
    doubled_nav, doubled_trades = [], []
    for phase in range(20):
        for multiplier in (1., 2.):
            for mode, sliced in MODES:
                nav, trades, parents = run_wallet(a, ranks, orders, cap, opening_volume, matched, children,
                                                 start + phase, len(dates), sliced, cost_multiplier=multiplier)
                audit(a, trades, nav, children, cap, orders, cost_multiplier=multiplier)
                nominal = trades.quantity * trades.price
                amounts = np.where(trades.side.gt(0), .0003, .0013) * multiplier * nominal
                np.testing.assert_allclose(trades.fee, amounts, atol=1e-8, rtol=1e-12)
                if multiplier == 1:
                    for frame, archive in zip((nav, trades, parents), stored):
                        original = archive.get_group((phase, mode))[frame.columns].reset_index(drop=True)
                        pd.testing.assert_frame_equal(frame, original, check_exact=True)
                else:
                    for frame, store in [(nav, doubled_nav), (trades, doubled_trades)]:
                        store.append(frame.assign(mode=mode, phase=phase, date=dates[frame.day]))
                    previous = stored[1].get_group((phase, mode))
                    keys = ["day", "sid", "side"]
                    baseline = previous.groupby(keys).quantity.sum()
                    new = trades.groupby(keys).quantity.sum()
                    changes = baseline.sub(new, fill_value=0).abs()
                    changes = changes[changes.gt(.005)]
                    changed_paths.append(dict(phase=phase, mode=mode,
                        first_changed_trade=dates[changes.index[0][0]] if len(changes) else "",
                        n_stock_days_diverged=len(changes),
                        only_one_cost=len(baseline.index.symmetric_difference(new.index)),
                        base_fees=previous.fee.sum(), double_fees=trades.fee.sum(),
                        base_rows=len(previous), double_rows=len(trades)))
                adjusted_nav = np.r_[np.repeat(100000., phase+1), nav.nav]
                returns = adjusted_nav[1:] / adjusted_nav[:-1] - 1
                runtime.append(dict(phase=phase, mode=mode, multiplier=multiplier, fills=len(trades),
                                    fees=float(trades.fee.sum())))
                for label, begin, end in [("2018-2025","2018","2026"), ("2018-2024","2018","2025"),
                                          ("2025","2025","2026")]:
                    take = (begin <= dates[start:]) & (dates[start:] < end)
                    records.append(dict(phase=phase, mode=mode, multiplier=multiplier, period=label,
                                        **stats(returns[take])))
        print("verified", phase, flush=True)
    results = pd.DataFrame(records)
    results.to_csv(OUT / "逐起点.csv", index=False, encoding="utf-8-sig")
    for (period, multiplier), group in results.groupby(["period", "multiplier"]):
        cagr = group.pivot(index="phase", columns="mode", values="cagr")
        dd = group.pivot(index="phase", columns="mode", values="drawdown")
        advantage = cagr["30分钟分单"] - cagr["开盘单点"]
        drawdown_diff = dd["30分钟分单"] - dd["开盘单点"]
        for name, _ in MODES:
            pairs.append(dict(period=period, multiplier=multiplier, mode=name,
                              median_cagr=cagr[name].median(), median_mdd=-dd[name].median(),
                              dd15=int(dd[name].ge(-.15).sum()),
                              joint=int((dd[name].ge(-.15) & cagr[name].ge(.30)).sum()),
                              median_paired_cagr_diff=advantage.median(),
                              n_slices_higher=int(advantage.gt(0).sum()),
                              n_slices_lower_dd=int(drawdown_diff.gt(0).sum())))
    summary = pd.DataFrame(pairs)
    summary.to_csv(OUT / "汇总.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(runtime).to_csv(OUT / "成交费用.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(changed_paths).to_csv(OUT / "费率改变后的交易路径.csv", index=False, encoding="utf-8-sig")
    pd.concat(doubled_nav, ignore_index=True).to_parquet(OUT / "双倍费用逐日净值.parquet", index=False)
    pd.concat(doubled_trades, ignore_index=True).to_parquet(OUT / "双倍费用逐笔.parquet", index=False)
    write_json(OUT / "核验.json", dict(reproduced_frozen_wallets_exactly=40, cost_stress_wallets=40,
                 daily_and_minute_limits_validated=True, independently_rebuilt_cash_nav=True,
                 source_cutoff=dates[-1], base_commission=.0003, base_stamp=.001, base_slippage=.001,
                 cost_multipliers=[1.,2.]))
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
