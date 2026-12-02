"""Pre-registered trailing-price drawdown constrained weights for the frozen top ten."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from research.common import digest, read_json, write_json
from research.p0_constants import DEFECTS
from research.seasonal_and_gold_3015 import PRICE_KEYS
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, simulate, stats

ROOT = Path("reports/iter-v2")
OUT = ROOT / "target3015-20261124/R72"
CAP = .095
LIMIT = .15


def make_paths(close, volume):
    live = np.isfinite(close) & (close > 0) & (volume > 0)
    t = np.arange(len(close))[:, None]
    last = np.maximum.accumulate(np.where(live, t, -10000), axis=0)
    end_ok = live[0] & live[-1]
    eligible = end_ok & ((t-last).max(axis=0) <= 60)
    valid = close[np.maximum(0, last[:, eligible]), np.flatnonzero(eligible)]
    return eligible, valid.astype(float) / valid[0].astype(float) - 1., int(end_ok.sum()-eligible.sum())


def solve(paths, priorities):
    n = len(priorities)
    weights = np.full(n, CAP)
    constraints = [np.ones(n)]
    bounds = [.95]
    seen = set()
    while True:
        nav = 1 + paths @ weights
        peak = np.maximum.accumulate(nav)
        troughs = np.flatnonzero(.85 * peak - nav > 1.e-9)
        if not len(troughs):
            return weights, len(seen), float(1 - (nav / peak).min())
        peak_dates = np.maximum.accumulate(np.where(nav == peak, np.arange(len(nav)), 0))
        fresh = {(int(peak_dates[t]), int(t)) for t in troughs} - seen
        if not fresh:
            raise ValueError("Drawdown constraints failed numeric verification")
        for s, t in sorted(fresh):
            constraints.append(.85 * paths[s] - paths[t])
            bounds.append(.15)
        seen.update(fresh)
        lp = linprog(-priorities, A_ub=constraints, b_ub=bounds, bounds=(0., CAP),
                     method="highs", options={"primal_feasibility_tolerance":1.e-10})
        if not lp.success:
            raise ValueError(lp.message)
        weights = lp.x


def all_pairs_check(paths, priority, weights):
    peak, trough = np.triu_indices(len(paths), k=0)
    aa = np.vstack([.85*paths[peak] - paths[trough], np.ones(paths.shape[1])])
    bb = np.r_[np.full(len(peak),.15), .95]
    lp = linprog(-priority, A_ub=aa, b_ub=bb, bounds=(0., CAP), method="highs",
                 options={"primal_feasibility_tolerance":1e-10})
    assert lp.success
    np.testing.assert_allclose(-lp.fun, priority @ weights, rtol=0, atol=1e-7)
    assert (aa @ weights - bb).max() < 1e-8


def plan(t, close, volume, orders):
    ids = orders[t,:10]
    ids = ids[ids>=0]
    if not len(ids):
        return ids, ids.astype(float), 0, 0, 0., 0, 0, 0.
    valid, path, stale = make_paths(close[t-251:t+1, ids], volume[t-251:t+1, ids])
    priorities = (10 - np.flatnonzero(valid)).astype(float)
    selected = ids[valid]
    if not len(selected):
        return selected, selected.astype(float), 0, 0, 0., int(len(ids)), stale, 0.
    weights, cuts, mdd = solve(path, priorities)
    equal_nav = 1 + path.sum(axis=1)*CAP
    equal_dd = 1-(equal_nav/np.maximum.accumulate(equal_nav)).min()
    assert weights.min() >= -1e-9 and weights.max() <= CAP+1e-9 and weights.sum() <= .95+1e-9
    return selected, weights, cuts, len(priorities), mdd, int(len(ids)), stale, equal_dd


def main():
    assert read_json(OUT/"frozen.json")["direction"] == "R72"
    meta,a = load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    lo,end = dates.searchsorted(["2018-01-01", "2023-01-01"])
    dates=dates[:end]
    a={k:a[k][:end] for k in PRICE_KEYS}
    close=a["close"]
    volume=np.load(ROOT/"target-return/cache/raw_volume.npy",mmap_mode="r")[:end]
    base=ROOT/"long-horizon/h20/cache"
    old_ranks=np.load(base/"prediction-ranks.npy",mmap_mode="r")[:end]
    old_orders=np.load(base/"orders.npy",mmap_mode="r")[:end]
    ranks=np.full_like(old_ranks,32767)
    orders=np.full((end,10),-1,np.int16)
    scaled=np.zeros((end,close.shape[1]),dtype=np.float64)
    weights_log=[];daily_plans=[];n_crosschecked=0;n_causal=0
    for t in range(lo-1,end-1):
        ids,w,cuts,n,mdd,original,stale,equal_dd = plan(t,close,volume,old_orders)
        if len(ids):
            orders[t,:n]=ids
            ranks[t,ids]=old_ranks[t,ids]
            scaled[t,ids]=w/.95
            np.testing.assert_allclose(scaled[t,ids]*.95,w,rtol=0,atol=1e-16)
            for sid,weight in zip(ids,w):
                weights_log.append((dates[t],int(sid),int(ranks[t,sid]),weight))
            if cuts and n_crosschecked<3:
                val,paths,_=make_paths(close[t-251:t+1,ids],volume[t-251:t+1,ids])
                assert val.all()
                all_pairs_check(paths,11-old_ranks[t,ids],w)
                n_crosschecked+=1
            if t%97==0:
                it,wt,*_=plan(t,close[:t+1],volume[:t+1],old_orders[:t+1])
                np.testing.assert_array_equal(it,ids);np.testing.assert_array_equal(wt,w)
                n_causal+=1
        daily_plans.append((dates[t],original,n,stale,float(w.sum()),cuts,mdd,equal_dd))
    assert n_crosschecked==3 and n_causal>=10
    daily_plans=pd.DataFrame(daily_plans,columns=["signal","original","eligible","internal_stale_excluded",
                                                  "sum_target_weight","cuts","gross_window_mdd","equal_window_mdd"])
    daily_plans.to_csv(OUT/"signal-checks.csv",index=False)
    pd.DataFrame(weights_log,columns=["date","symbol","rank","weight"]).to_parquet(OUT/"weights.parquet",index=False)
    equal=np.broadcast_to(np.full(close.shape[1],CAP/.95,np.float64),scaled.shape)
    ref=pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query("category=='devphase' and trial_id==0").set_index("start")
    results=[];saved={};trs=[];yearly=[]
    for phase in range(20):
        start=lo+phase
        for name,fee,rank,order,allocation in [("original",1.,old_ranks,old_orders,None),
              ("matched_equal",1.,ranks,orders,equal),("candidate",1.,ranks,orders,scaled),
              ("candidate",2.,ranks,orders,scaled)]:
            z=simulate(*(a[k] for k in PRICE_KEYS),rank,order,np.ones(end,bool),start,end,10,20,0,
                       4 if allocation is None else 1,fee,100000.,True,False,
                       rebalance_topup=allocation is not None,stock_allocations=allocation)
            ledger=z[5];h=digest(np.round(ledger[:,:7],8).tolist())
            if name=="original":
                assert h==ref.loc[dates[start],"behavior_hash"]
            if ledger.size:
                assert (100000.+np.cumsum(ledger[:,5])>=-.001).all()
                assert (ledger[ledger[:,2]>0,3]%100==0).all() and (ledger[ledger[:,2]<0,8]>=1).all()
            cap=aggregate_capacity(ledger,a,start,end)
            ret=np.r_[np.zeros(phase),z[0]];saved[f"{name}_{fee}_{phase}"]=ret
            results.append({"direction":"R72","name":name,"cost":fee,"phase":phase,**stats(ret),
                            "capacity_excesses":cap,"closed":int(z[4][0]),"exposure":float(z[2].sum()/len(ret)),
                            "behavior_hash":h})
            for y in range(2018,2023):
                yr=ret[np.char.startswith(dates[lo:],str(y))]
                yearly.append({"name":name,"cost":fee,"phase":phase,"year":y,**stats(yr)})
            if name=="candidate" or phase==0:
                df=pd.DataFrame(ledger,columns=["day","symbol","side","shares","price","cashflow","fee","closed_return","age","complete"])
                df["phase"]=phase;df["name"]=name;df["cost"]=fee;trs.append(df)
    pd.concat(trs,ignore_index=True).to_parquet(OUT/"trades.parquet",index=False)
    pd.DataFrame(saved,index=dates[lo:]).to_parquet(OUT/"returns.parquet")
    pd.DataFrame(yearly).to_csv(OUT/"years.csv",index=False)
    trials=pd.DataFrame(results)
    trials.to_csv(OUT/"development.csv",index=False)
    summary=[]
    for (name,cost),g in trials.groupby(["name","cost"]):
        w=g[g.phase==0].iloc[0];ok=g.drawdown.ge(-.15)
        summary.append({"name":name,"cost":cost,"fixed_cagr":w.cagr,"fixed_dd":w.drawdown,"median_cagr":g.cagr.median(),
                        "median_dd":g.drawdown.median(),"n_dd15":int(ok.sum()),"joint30":int((ok&g.cagr.ge(.30)).sum()),
                        "joint27":int((ok&g.cagr.ge(.27)).sum()),"min_cagr":g.cagr.min(),"max_cagr":g.cagr.max(),
                        "max_dd":-g.drawdown.min(),"median_exposure":g.exposure.median(),"cap":int(g.capacity_excesses.sum())})
    summary=pd.DataFrame(summary);summary.to_csv(OUT/"summary.csv",index=False)
    x=summary.query("name=='candidate' and cost==1").iloc[0]
    eq=summary.query("name=='matched_equal'").iloc[0];ds=summary.query("name=='candidate' and cost==2").iloc[0]
    with_plan=daily_plans.loc[daily_plans.original.gt(0)]
    passed=bool(x.joint30>=16 and not x.cap and ds.fixed_cagr>0 and ds.median_cagr>0)
    write_json(OUT/"result.json",{"new_candidates":1,"passed_dev":passed,"last":dates[-1],
        "same_phase_joint30":int(x.joint30),"same_phase_joint27":int(x.joint27),
        "plan_count_with_candidates":len(with_plan),"all_pairs_lp_spot_checks":n_crosschecked,"future_truncation_checks":n_causal,
        "max_hypothetical_drawdown":float(with_plan.gross_window_mdd.max()),"original_hashes_matched":20,
        "violations_in_account_capacity":int(summary.cap.sum()),"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_version":meta["data_version"],"unconstrained_equal_budget_days":int(with_plan.cuts.eq(0).sum()),
        "median_cash_in_theoretical_plan":1-float(with_plan.sum_target_weight.median())})
    report=f"""# 以历史峰谷约束股票配置

2018—2022年，原起点净年化 {x.fixed_cagr:.2%}、收盘最大回撤 {abs(x.fixed_dd):.2%}。20个起点的年化中位 {x.median_cagr:.2%}、回撤中位 {abs(x.median_dd):.2%}。将15%回撤和30%年化落在同一账户，有 {int(x.joint30)}/20 个起点满足；按27%年化下沿检验，{int(x.joint27)}/20 个满足。双倍费用年化中位 {ds.median_cagr:.2%}、回撤中位 {abs(ds.median_dd):.2%}。

在相同可估股票及相同退出规则上，每股固定配置9.5%的对照组净年化中位为 {eq.median_cagr:.2%}、回撤中位 {abs(eq.median_dd):.2%}。真实账户的平均股票敞口在20起点的中位值分别为 {x.median_exposure:.2%} 和 {eq.median_exposure:.2%}。相同账户需先卖后买，按可用现金、整手、T+1与成交限制成交。组合实际风险随价格与持仓变化。

原预测前10中，截至信号收盘有 {int(with_plan.eligible.sum()):,}/{int(with_plan.original.sum()):,} 个候选股票日能计算252日峰谷路径，未补位。对可估路径计算目标权重，现金目标的中位数为 {1-with_plan.sum_target_weight.median():.2%}。在有原候选的 {len(with_plan):,} 个信号日，最差理论窗口回撤 {with_plan.gross_window_mdd.max():.4%}。理论窗口自窗口首日使用相同权重组合静态持有，不含费用。20份原股票成交指纹复现，三个实际有约束的信号日均与全峰谷枚举线性规划得到相同最优目标，历次截断检查无日期泄漏。

历史多次参与研究，20个调仓起点高度重叠。{DEFECTS} 退市全集缺失，日线开盘成交与复权数量为近似。
"""
    (OUT/"结论.md").write_text(report,encoding="utf-8")
    print(summary.to_string(index=False))


if __name__=="__main__":main()
