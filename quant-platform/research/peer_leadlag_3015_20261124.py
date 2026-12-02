"""One pre-registered monthly peer-map experiment, with only development-period outcomes."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.common import digest, read_json, write_json
from research.p0_constants import DEFECTS
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, simulate, stats

ROOT = Path("reports/iter-v2")
OUT = ROOT / "peer-leadlag-3015-20261124"


def correlations(window, targets):
    """Pairwise-complete Pearson correlation; both means use the exact common days."""
    valid = np.isfinite(window).astype(float)
    value = np.nan_to_num(window, nan=0.)
    square = np.square(value)
    tx, tv = value[:, targets].T, valid[:, targets].T
    count = tv @ valid
    safe_count = np.maximum(count, 1)
    sumx, sumy = tx @ valid, tv @ value
    varx = (tx * tx) @ valid - sumx * sumx / safe_count
    vary = tv @ square - sumy * sumy / safe_count
    cov = tx @ value - sumx * sumy / safe_count
    denom = np.sqrt(np.maximum(varx, 0.) * np.maximum(vary, 0.))
    rho = np.divide(cov, denom, out=np.full_like(cov, np.nan),
                    where=(count >= 200) & (denom > np.finfo(float).eps))
    rho[np.arange(len(targets)), targets] = np.nan
    return rho


def peer_map(window, targets):
    rho = correlations(window, targets)
    result = np.full((len(targets), 10), -1, dtype=np.int32)
    for i, row in enumerate(rho):
        ids = np.flatnonzero(row > 0)
        if len(ids) >= 10:
            order = np.argsort(-row[ids], kind="stable")
            result[i] = ids[order[:10]]
    return result


def build_queue(dates, close, volume, old, first_signal, audit=False):
    prices = np.where(np.isfinite(close) & (close > 0) & (volume > 0), close, np.nan).astype(float)
    daily = np.full_like(prices, np.nan)
    daily[1:] = prices[1:] / prices[:-1] - 1
    monthly = np.array(dates, dtype="datetime64[M]")
    starts = np.r_[0, np.flatnonzero(monthly[1:] != monthly[:-1]) + 1]
    ends = np.r_[starts[1:] - 1, len(dates) - 1]
    routed = np.full((len(dates), 10), -1, dtype=np.int16)
    coverage, lookup_records = [], []
    for f, e in zip(starts, ends):
        if e < first_signal:
            continue
        days = np.arange(max(f, first_signal), e + 1)
        cutoff = ends[ends <= f - 20][-1]
        assert cutoff - 251 > 0 and days[0] - cutoff >= 20
        window = daily[cutoff - 251:cutoff + 1]
        # Monthly batching only reuses the same row-wise computation across current candidates.
        targets = np.unique(old[days, :40])
        targets = targets[targets >= 0]
        if not len(targets):
            continue
        neighbors = peer_map(window, targets)
        ids_to_row = np.full(close.shape[1], -1, dtype=np.int32)
        ids_to_row[targets] = np.arange(len(targets))
        if audit:
            for sid, peers in zip(targets, neighbors):
                lookup_records.append((str(monthly[f]), dates[cutoff], sid, *peers))
        for t in days:
            ids = old[t, :40]
            ids = ids[ids >= 0]
            if not len(ids):
                continue
            peers = neighbors[ids_to_row[ids]]
            horizon = prices[t] / prices[t - 20] - 1
            spread = horizon[np.maximum(peers, 0)].mean(axis=1) - horizon[ids]
            spread[(peers < 0).any(axis=1)] = np.nan
            sortkey = np.where(np.isfinite(spread), -spread, np.inf)
            chosen = ids[np.argsort(sortkey, kind="stable")[:10]]
            routed[t, :len(chosen)] = chosen
            coverage.append((dates[t], dates[cutoff], len(ids), int(np.isfinite(spread).sum()),
                             len(set(chosen) & set(ids[:10]))))
    fields = ["signal_date", "peer_map_asof", "n", "estimated", "top10_overlap"]
    map_fields = ["month", "peer_map_asof", "stock"] + [f"peer{k+1}" for k in range(10)]
    return routed, pd.DataFrame(coverage, columns=fields), pd.DataFrame(lookup_records, columns=map_fields)


def check_math():
    rng = np.random.default_rng(27)
    sample = rng.normal(size=(252, 40))
    sample[::10, 0] = np.nan
    sample[::6, 1] = np.nan
    sample[:100, 2] = np.nan
    ref = pd.DataFrame(sample).corr(min_periods=200).values
    np.fill_diagonal(ref, np.nan)
    np.testing.assert_allclose(correlations(sample, np.array([0, 1, 2])),
                               ref[:3], atol=1e-12, rtol=0, equal_nan=True)
    expected = np.full((3, 10), -1)
    for j in range(3):
        ok = np.flatnonzero(ref[j] > 0)
        if len(ok) >= 10:
            expected[j] = ok[np.argsort(-ref[j, ok], kind="stable")[:10]]
    np.testing.assert_array_equal(peer_map(sample, np.array([0, 1, 2])), expected)


def main():
    assert read_json(OUT/"frozen.json")["round"] == "R68"
    check_math()
    meta, a = load_execution()
    dates = np.array(meta["calendar"][meta["start"]:])
    lo, end = np.searchsorted(dates, ["2018-01-01", "2023-01-01"]).astype(int)
    dates = dates[:end]
    close = a["close"][:end]
    volume = np.load(ROOT/"target-return/cache/raw_volume.npy", mmap_mode="r")[:end]
    model = ROOT/"long-horizon/h20/cache"
    ranks = np.load(model/"prediction-ranks.npy", mmap_mode="r")[:end]
    orders = np.load(model/"orders.npy", mmap_mode="r")[:end]
    with threadpool_limits(limits=2):
        queue, coverage, maps = build_queue(dates, close, volume, orders, lo-1, audit=True)
        cut = lo + 78
        prefix, _, _ = build_queue(dates[:cut], close[:cut], volume[:cut], orders[:cut], lo-1)
    np.testing.assert_array_equal(queue[lo-1:cut], prefix[lo-1:])
    assert ((ranks[np.arange(end)[:,None], np.maximum(queue, 0)] <= 40) | (queue < 0)).all()
    maps.to_parquet(OUT/"monthly-peer-map.parquet", index=False)
    coverage.to_csv(OUT/"daily-coverage.csv", index=False)
    np.save(OUT/"orders.npy", queue)
    ref = pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query(
        "trial_id == 0 and category == 'devphase'").set_index("start")
    results, paths = [], {}
    for phase in range(20):
        start = lo + phase
        for name, route, cost in [("original", orders, 1.), ("peer_leadlag", queue, 1.),
                                  ("peer_leadlag", queue, 2.)]:
            z = simulate(a["open"][:end], close, a["raw_open"][:end], a["pre_close"][:end],
                         a["amount20"][:end], a["volume20"][:end], ranks, route, np.ones(end, bool),
                         start, end, 10, 20, 0, 4, cost, 100000., True, False)
            behavior = digest(np.round(z[5][:, :7], 8).tolist())
            if name == "original":
                assert behavior == ref.loc[dates[start], "behavior_hash"]
            path = np.r_[np.zeros(phase), z[0]]
            paths[f"{name}-{cost}-{phase}"] = path
            results.append({"name": name, "phase": phase, "cost": cost,
                            "behavior_hash": behavior, "closed": int(z[4][0]),
                            "capacity_excesses": aggregate_capacity(z[5], a, start, end), **stats(path)})
    trials = pd.DataFrame(results)
    trials.to_csv(OUT/"development.csv", index=False)
    pd.DataFrame(paths, index=dates[lo:]).to_csv(OUT/"daily-returns.csv", index_label="date")
    summary = []
    for (name, cost), g in trials.groupby(["name", "cost"]):
        fixed = g[g.phase == 0].iloc[0]
        ok = g.drawdown >= -.15
        summary.append({"name": name, "cost": cost, "fixed_cagr": fixed.cagr, "fixed_dd": fixed.drawdown,
                        "median_cagr": g.cagr.median(), "median_dd": g.drawdown.median(),
                        "max_cagr": g.cagr.max(), "min_cagr": g.cagr.min(), "worst_dd": g.drawdown.min(),
                        "n_dd15": int(ok.sum()), "joint_30_15": int((ok & g.cagr.ge(.30)).sum()),
                        "joint_27_15": int((ok & g.cagr.ge(.27)).sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT/"summary.csv", index=False)
    cand = summary.query("name=='peer_leadlag' and cost==1").iloc[0]
    double = summary.query("name=='peer_leadlag' and cost==2").iloc[0]
    passed = bool(cand.joint_30_15 >= 16 and cand.fixed_cagr >= .30 and cand.fixed_dd >= -.15
                  and min(double.median_cagr, double.fixed_cagr) > 0 and trials.capacity_excesses.sum()==0)
    write_json(OUT/"result.json", {"round":"R68", "as_of":datetime.now(timezone.utc).isoformat(),
               "passed_dev":passed, "end":dates[-1], "fixed_definition":True, "control_hashes_verified":20,
               "common_day_correlation_math":True, "truncated_future_ranks_exact":True,
               "data_version":read_json(ROOT/"target-return/frozen.json")["data_version"],
               "code_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
               "new_hypotheses":1, "candidate_account_runs":40, "baseline_replays":20,
               "n_common_dates":len(coverage), "eligible_stock_days":int(coverage.n.sum()),
               "estimated_stock_days":int(coverage.estimated.sum()), "capacity_excesses":int(trials.capacity_excesses.sum()),
               "strict_joint_count":int(cand.joint_30_15), "approx_joint_count":int(cand.joint_27_15)})
    verdict = "通过开发预检" if passed else "开发淘汰"
    report = f"""# 相关股票领先收益与滞后买入

2018—2022 年按冻结规则实际模拟，{verdict}。原起点净年化 {cand.fixed_cagr:.2%}，最大回撤 {abs(cand.fixed_dd):.2%}。20 起点净年化中位 {cand.median_cagr:.2%}，最大回撤中位 {abs(cand.median_dd):.2%}。同时达到 30% 年化与 15% 回撤的有 {int(cand.joint_30_15)}/20 个，下沿 27% 时有 {int(cand.joint_27_15)}/20 个。费用翻倍后年化中位为 {double.median_cagr:.2%}。

每天在原候选前40中比较股票与其历史价格相关的10只股票。月内映射使用至少早于本月首个交易日20个交易日的历史月末。每对股票按过去252日内至少200个共同可观测收益计算相关，成员当月固定。以同伴过去20日收益的等权平均减去本股收益，优先买入分数高的股票，已有仓位继续使用原前40排名。该代理未使用行业、财务或股本资料。关键信号数据在前一收盘可知。

有分数的候选股票日为 {int(coverage.estimated.sum()):,}/{int(coverage.n.sum()):,}。每天新前10名与原前10名平均重叠 {coverage.top10_overlap.mean():.2f} 只。任意同伴缺少必要端点或正相关同伴不足10只，分数记缺失并置于候选队尾。已逐一复现20个原起点的成交指纹，相关系数按共同观测日期经独立实现核准，截断未来行情后历史买单相同。完整结果见 development.csv、summary.csv 和 daily-returns.csv。

20个起点共用行情，不是独立重复试验。{DEFECTS} 退市全集不完整，价格的相关性也可能随市场变化。12月末持仓按账面收盘估值，成交仍为模拟开盘，历史样本已经参与多轮研究。
"""
    (OUT/"结论.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
