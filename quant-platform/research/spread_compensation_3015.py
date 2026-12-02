"""Test one fixed Corwin–Schultz wide-spread priority with dated order costs."""
from datetime import datetime, timezone
from hashlib import sha256
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import digest, read_json, write_json
from research.factor_census import cache_data
from research.p0_constants import DEFECTS
from research.staggered_research import aggregate_capacity
from research.target_return_research import simulate, stats

ROOT = Path("reports/iter-v2")
OUT = ROOT / "target3015-20261124/R76"
KEYS = ("open", "close", "raw_open", "pre_close", "amount20", "volume20")


def pair_spreads(high, low, close, vol):
    high, low, close = [v.astype("float64") for v in (high, low, close)]
    valid = (vol > 0) & np.isfinite(high) & (high > low) & (low > 0)
    good = valid[1:] & valid[:-1] & np.isfinite(close[:-1]) & (close[:-1] > 0)
    gap_shift = close[:-1] - np.clip(close[:-1], low[1:], high[1:])
    h2, l2 = high[1:] + gap_shift, low[1:] + gap_shift
    k = 3 - 2 * np.sqrt(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.log(high[:-1] / low[:-1])**2 + np.log(h2 / l2)**2
        gamma = np.log(np.maximum(high[:-1], h2) / np.minimum(low[:-1], l2))**2
        alpha = (np.sqrt(2*beta) - np.sqrt(beta)) / k - np.sqrt(gamma/k)
    return np.where(good & (l2 > 0), 2 * np.tanh(np.maximum(alpha, 0)/2), np.nan)


def spread20(high, low, close, vol):
    out = np.full(high.shape, np.nan, dtype=np.float32)
    for col in range(0, high.shape[1], 256):
        sl = slice(col, col+256)
        pairs = pair_spreads(high[:,sl], low[:,sl], close[:,sl], vol[:,sl])
        out[1:,sl] = pd.DataFrame(pairs).rolling(20, min_periods=20).mean()
    return out


def scalar_pair(h1, l1, c1, h2, l2):
    if c1 < l2:
        h2, l2 = h2-(l2-c1), c1
    elif c1 > h2:
        h2, l2 = c1, l2+(c1-h2)
    beta = log(h1/l1)**2 + log(h2/l2)**2
    gamma = log(max(h1,h2)/min(l1,l2))**2
    k = 3-2*sqrt(2)
    alpha = max(0.,(sqrt(2*beta)-sqrt(beta))/k-sqrt(gamma/k))
    return 2*(exp(alpha)-1)/(1+exp(alpha))


def check_pair_examples():
    rows = [[11,10,10,11,10], [11,10,10,13,12], [11,10,11,9,8], [11,10,11,12,11]]
    for row, answer in zip(rows, [2/21,2/21,2/21,0.]):
        h1,l1,c1,h2,l2 = row
        arr = [np.array(v)[:,None] for v in ([h1,h2],[l1,l2],[c1,h2],[1,1])]
        np.testing.assert_allclose(pair_spreads(*arr)[0,0],answer,atol=1e-10)
        np.testing.assert_allclose(scalar_pair(*row),answer,atol=1e-10)
    for high, low, volume in [([11, np.nan],[10,10],[1,1]),([11,10],[10,10],[1,1]),
                              ([11,11],[10,10],[1,0])]:
        assert np.isnan(pair_spreads(*[np.array(v)[:,None] for v in (high,low,[10,10],volume)])[0,0])


def buy_queue(orders, score):
    chosen = np.full((len(orders),10), -1, dtype=orders.dtype)
    for day, sequence in enumerate(orders[:,:40]):
        ids = sequence[sequence>=0]
        values = score[day,ids]
        ok = np.isfinite(values)
        ranked = ids[ok][np.argsort(-values[ok],kind="stable")][:10]
        chosen[day,:len(ranked)] = ranked
    return chosen


def laggable_costs(score, first):
    table = pd.DataFrame(score)
    prev = table.ffill().to_numpy(dtype="float32")
    for day in range(first,len(prev)):
        # Fallback for an asset with no past usable spread; current market once closed.
        no_history = ~np.isfinite(prev[day])
        prev[day,no_history] = np.nanmedian(score[day])
    assert np.isfinite(prev[first:]).all() and (prev[first:] >= 0).all() and (prev[first:] < 1.998).all()
    return np.ascontiguousarray(prev*.5)


def main():
    assert read_json(OUT/"frozen.json")["direction"] == "R76"
    check_pair_examples()
    meta, m = cache_data()
    dates = np.array(meta["calendar"][meta["start"]:])
    end = int(dates.searchsorted("2023-01-01"))
    dates = dates[:end]
    lo = int(dates.searchsorted("2018-01-01"))
    source = slice(meta["start"], meta["start"]+end)
    hh, ll, cc, vv = [m[k][source] for k in ("high","low","close","vol")]
    score = spread20(hh,ll,cc,vv)
    cache = ROOT/"long-horizon/h20/cache"
    ranks = np.load(cache/"prediction-ranks.npy", mmap_mode="r")[:end]
    original = np.load(cache/"orders.npy", mmap_mode="r")[:end]
    route = buy_queue(original, score)
    cap_cache = ROOT/"target-return/cache"
    a = {k:np.load(cap_cache/f"{k}.npy", mmap_mode="r")[:end] for k in KEYS[2:]}
    a.update(open=m["open"][source],close=cc)
    half = laggable_costs(score,lo-1)
    cut = lo+62
    prefix_score = spread20(hh[:cut],ll[:cut],cc[:cut],vv[:cut])
    np.testing.assert_array_equal(prefix_score, score[:cut])
    np.testing.assert_array_equal(buy_queue(original[:cut],prefix_score),route[:cut])
    np.testing.assert_array_equal(laggable_costs(prefix_score,lo-1)[lo-1:],half[lo-1:cut])
    independent = []
    for day in (lo,lo+252,end-2):
        for sid in route[day,:3]:
            assert sid >= 0
            vals = [scalar_pair(*map(float,(hh[d-1,sid],ll[d-1,sid],cc[d-1,sid],hh[d,sid],ll[d,sid])))
                    for d in range(day-19,day+1)]
            independent.append(dict(date=dates[day],symbol=meta["symbols"][sid],
                                    scalar=np.mean(vals),vector=float(score[day,sid])))
            np.testing.assert_allclose(score[day,sid],np.mean(vals),rtol=1e-6,atol=1e-9)
    coverage = []
    for day in range(lo-1,end-1):
        pool = original[day,:40]
        pool = pool[pool>=0]
        picked, old = route[day],pool[:10]
        picked = picked[picked>=0]
        assert np.all(ranks[day,picked]<=40)
        line = dict(date=dates[day],pool=len(pool),estimable=int(np.isfinite(score[day,pool]).sum()),
                    selected=len(picked),overlap=len(set(old) & set(picked)))
        for label, ids in (("candidate",picked),("original",old)):
            line[label+"_spread"] = np.nanmean(score[day,ids]) if np.isfinite(score[day,ids]).any() else np.nan
            line[label+"_price"] = np.median(a["raw_open"][day,ids]) if len(ids) else np.nan
            line[label+"_amount20"] = np.median(a["amount20"][day,ids]) if len(ids) else np.nan
        coverage.append(line)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(OUT/"pool.csv",index=False)
    old_hash = pd.read_csv(ROOT/"liquidity-leadership-20261124/development.csv").query("candidate==0").set_index("phase")
    paths, records = {}, []
    for name, orders, fee, add_spread in [
        ("original",original,1.,False),("original",original,2.,False),
        ("candidate",route,1.,False),("candidate",route,2.,False),
        ("original_spread_cost",original,1.,True),("candidate_spread_cost",route,1.,True)]:
        for phase in range(20):
            start = lo+phase
            kwargs = {"order_half_spread":half} if add_spread else {}
            z = simulate(*(a[k] for k in KEYS),ranks,orders,np.ones(end,bool),start,end,10,20,0,4,fee,
                         100000.,True,False,**kwargs)
            trades = z[5]
            ident = digest(np.round(trades[:,:7],8).tolist())
            if name=="original" and fee==1:
                assert ident == old_hash.loc[phase,"behavior_hash"]
            d,s,side = [trades[:,i].astype(int) for i in range(3)]
            buy = side>0
            assert ((d-start)%20==0).all() and (trades[buy,3]%100==0).all()
            assert (trades[~buy,8]>=1).all() and (100000+trades[:,5].cumsum()>=-1e-7).all()
            spreads = half[d-1,s] if add_spread else np.zeros(len(trades))
            expected_quotes = a["raw_open"][d,s].astype(float)*(1+side*(.001*fee+spreads))
            np.testing.assert_allclose(trades[:,4],expected_quotes,rtol=1e-7)
            if name.startswith("candidate"):
                assert all(sid in route[day-1] for day,sid in zip(d[buy],s[buy]))
            ret = np.r_[np.zeros(phase),z[0]]
            paths[f"{name}_{fee:g}_{phase}"] = ret
            records.append(dict(name=name,cost=fee,phase=phase,closed=int(z[4][0]),orders=len(trades),
                                behavior_hash=ident,capacity_excesses=aggregate_capacity(trades,a,start,end),
                                missing_current_spreads=int(np.isnan(score[d-1,s]).sum()),
                                mean_half_spread_paid=np.mean(spreads),**stats(ret)))
        print(name,fee,"completed",flush=True)
    f = pd.DataFrame(records)
    f.to_csv(OUT/"development.csv",index=False)
    pd.DataFrame(paths,index=pd.Index(dates[lo:],name="date")).to_parquet(OUT/"returns.parquet")
    rows = []
    for (name,fee),g in f.groupby(["name","cost"],sort=False):
        risk = g.drawdown.ge(-.15)
        p = g.loc[g.phase.eq(0)].iloc[0]
        rows.append(dict(name=name,cost=fee,median_cagr=g.cagr.median(),median_dd=-g.drawdown.median(),
                         fixed_cagr=p.cagr,fixed_dd=-p.drawdown,n_dd15=int(risk.sum()),
                         n_joint30=int((g.cagr.ge(.30)&risk).sum()),n_joint27=int((g.cagr.ge(.27)&risk).sum()),
                         capacity_excesses=int(g.capacity_excesses.sum())))
    summary = pd.DataFrame(rows).set_index(["name","cost"])
    summary.to_csv(OUT/"summary.csv")
    normal = summary.loc[("candidate",1.)]
    stress = summary.loc[("candidate_spread_cost",1.)]
    passed = bool(normal.n_joint30>=16 and summary.loc[("candidate",2.),"median_cagr"]>0 and
                  f.capacity_excesses.eq(0).all())
    payload = dict(development_pass=passed,historical_end=dates[-1],post2022_evaluated=False,
                   original_trade_hash_matches=20,source_version=meta["data_version"],signal_prefix_equal=True,
                   half_spread_prefix_equal=True,scalar_checks=independent,checked_fill_count=int(f.orders.sum()),
                   code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   engine_sha256=sha256(Path("research/target_return_research.py").read_bytes()).hexdigest(),
                   registered_sha256=sha256((OUT/"frozen.json").read_bytes()).hexdigest(),
                   recorded_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/"audit.json",payload)
    display = summary.copy()
    for col in ("median_cagr","median_dd","fixed_cagr","fixed_dd"):
        display[col] = display[col].map(lambda v:f"{v:.2%}")
    report = f"""# R76 · 隐含买卖价差与费用后收益

2018—2022 年，宽价差优先的 10 万元账户在 20 个调仓起点中有 {int(normal.n_joint30)} 个同时达到 30% 净年化和 15% 最大回撤，27% 净年化与同一回撤线的联合通过数为 {int(normal.n_joint27)}。开发结论为{'通过，待后续独立验证' if passed else '淘汰'}。基准费用下年化中位数为 {normal.median_cagr:.2%}，回撤中位数为 {normal.median_dd:.2%}。另加可见估计半价差后，分别为 {stress.median_cagr:.2%} 和 {stress.median_dd:.2%}。

{display.reset_index().rename(columns=dict(name="账户",cost="成本倍数",median_cagr="年化中位",median_dd="回撤中位", fixed_cagr="起点0年化",fixed_dd="起点0回撤",n_dd15="回撤达标",n_joint30="30%联合",n_joint27="27%联合",capacity_excesses="超容量数")).to_markdown(index=False)}

candidate 表示同日原模型前 40 只中优先买入宽价差股票，original 为原排序。spread_cost 表示保留原滑点，每笔买卖另外加上成交前最近可知半价差，预算和股数随成本重新计算。每个起点在同一 1,215 个交易日上计算，开始交易前资金为现金。20 个原始账户的逐笔指纹全部吻合。全部 {int(f.orders.sum()):,} 笔模拟成交价已按方向和前日成本逐笔复核。三个历史截面的九份20日均值与独立逐日标量公式吻合。截断行情后的分数、排序、费用都与同一历史前缀相同。

{int(coverage.pool.sum()):,} 个候选股票日中有 {int(coverage.estimable.sum()):,} 个具备完整估计。新旧前十名单日均重合 {coverage.overlap.mean():.2f} 只。宽价差组与原名单的日均估计全价差分别为 {coverage.candidate_spread.mean():.2%} 和 {coverage.original_spread.mean():.2%}。两组日截面开盘价格中位数的跨日中位数分别为 {coverage.candidate_price.median():.2f} 元和 {coverage.original_price.median():.2f} 元，近20日平均成交额对应统计分别为 {coverage.candidate_amount20.median()/1e8:.2f} 亿和 {coverage.original_amount20.median()/1e8:.2f} 亿。这些差异是样本特征，无法单独识别价差的因果溢价。

价差用两个连续交易日的复权最高、最低和前收估算。第二日价格区间整体移到覆盖前收，负价差置零，20个日对必须全部可估，两边全天一价均作缺失。盘口、逐笔方向和开盘可成交量缺失，额外半价差压力代表情景成本。{DEFECTS} 历史退市全集不全。原股票引擎的复权单位在卖出时可能产生非整股，成交可执行性有近似。开发样本经多轮研究。后期数据未用于本轮。

[Corwin–Schultz 价差估算](https://doi.org/10.1111/j.1540-6261.2012.01729.x) · [Amihud–Mendelson 流动性补偿假设](https://www.sciencedirect.com/science/article/pii/0304405X86900656)
"""
    (OUT/"结论.md").write_text(report,encoding="utf-8")
    print(summary.to_string(),flush=True)


if __name__ == "__main__":
    main()
