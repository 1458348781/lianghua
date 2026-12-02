"""Hindsight frontier over registered development NAVs. No tradable strategy is fitted."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from research.common import write_json
from research.p0_constants import DEFECTS

ROOT = Path("reports/iter-v2")
OUT = ROOT/"target3015-20261124/static-envelope"
FLOOR = .85
# name, directory, return file, column prefix, development summary selection
SOURCES = [
    ("R41_stock","comovement-3015-20261124","daily-returns.csv","control_1_","name=='control' and cost==1"),
    ("R63_liquidity","liquidity-leadership-20261124","development-daily-returns.csv","1_","candidate==1"),
    ("R64_open","opening-slices-20261124/wallet/physical","nav.parquet","open","mode=='open' and mult==1"),
    ("R64_sliced","opening-slices-20261124/wallet/physical","nav.parquet","slices","mode=='slices' and mult==1"),
    ("R65_delay","price-delay-20261124","daily-returns.csv","high_delay-1.0-","name=='high_delay' and cost==1"),
    ("R66_minute","minute-price-impact-20261124","daily-returns.csv","low_Q-1.0-","name=='low_Q' and cost==1"),
    ("R67_common","comovement-3015-20261124","daily-returns.csv","common_variance_1_","name=='common_variance' and cost==1"),
    ("R68_peer","peer-leadlag-3015-20261124","daily-returns.csv","peer_leadlag-1.0-","name=='peer_leadlag' and cost==1"),
    ("R69_season","target3015-20261124/R69","returns.parquet","candidate_1.0_","name=='candidate' and cost==1"),
    ("R69_matched","target3015-20261124/R69","returns.parquet","same_universe_control_1.0_","name=='same_universe_control' and cost==1"),
    ("R70_risk","target3015-20261124/R70","returns.parquet","candidate_1.0_","name=='candidate' and cost==1"),
    ("R70_equal","target3015-20261124/R70","returns.parquet","equal_control_1.0_","name=='equal_control' and cost==1"),
    ("R70_gold40","target3015-20261124/R70","returns.parquet","gold60_40_ref_1.0_","name=='gold60_40_ref' and cost==1"),
    ("R71_continuity","pan-continuity-3015-20261124","daily-returns.csv","continuity_1_","name=='continuity' and cost==1"),
    ("R71_momentum","pan-continuity-3015-20261124","daily-returns.csv","momentum_1_","name=='momentum' and cost==1"),
]


def load():
    calendars=json.loads((ROOT/"factor-census/input_identity.json").read_text(encoding="utf-8-sig"))["calendar"]
    dates=pd.Index([day for day in calendars if "2018-01-01"<=day<"2023-01-01"])
    assert dates.is_unique and dates.is_monotonic_increasing and dates[0]=="2018-01-02" and dates[-1]=="2022-12-30"
    legs=[np.ones((20,len(dates)+1))]
    manifest=[]
    for name,folder,file,prefix,query in SOURCES:
        path=ROOT/folder/file
        summary=ROOT/folder/"development.csv"
        reported=pd.read_csv(summary).query(query).set_index("phase").sort_index()
        assert list(reported.index)==list(range(20))
        if file=="nav.parquet":
            frame=pd.read_parquet(path,columns=["mode","mult","phase","date","equity","ret"]).query(query)
            assert not frame.duplicated(["phase","date"]).any()
            curves=np.ones((20,len(dates)+1))
            for p in range(20):
                group=frame[frame.phase.eq(p)].set_index("date")
                assert group.index.equals(dates[p:])
                curves[p,1+p:]=group.equity.to_numpy()/100000
                np.testing.assert_allclose(np.cumprod(1+group.ret),curves[p,1+p:],atol=2e-12,rtol=1e-11)
        else:
            df=pd.read_csv(path,index_col=0) if path.suffix==".csv" else pd.read_parquet(path)
            if not df.index.equals(dates):
                raise ValueError(f"Calendar mismatch: {name}")
            returns=df[[prefix+str(p) for p in range(20)]].to_numpy().T
            assert np.isfinite(returns).all() and (returns>-1).all()
            curves=np.column_stack([np.ones(20),np.cumprod(1+returns,axis=1)])
        assert all(np.all(curves[p,:p+1]==1) for p in range(20))
        cagr=curves[:,-1]**(252/len(dates))-1
        dd=(curves/np.maximum.accumulate(curves,axis=1)-1).min(axis=1)
        np.testing.assert_allclose(cagr,reported.cagr,rtol=1e-10,atol=2e-12)
        np.testing.assert_allclose(dd,reported.drawdown,rtol=1e-10,atol=2e-12)
        legs.append(curves)
        manifest.append(dict(name=name,root=folder,daily=file,phases=len(reported),first=dates[0],last=dates[-1],
                             daily_sha256=sha256(path.read_bytes()).hexdigest(),summary_sha256=sha256(summary.read_bytes()).hexdigest(),
                             maximum_CAGR_diff=np.abs(cagr-reported.cagr).max(),maximum_DD_diff=np.abs(dd-reported.drawdown).max()))
    pd.DataFrame(manifest).to_csv(OUT/"source-audit.csv",index=False)
    return np.stack(legs,axis=-1),["cash"]+[x[0] for x in SOURCES],dates


def worst_pairs(series):
    peak=np.maximum.accumulate(series)
    peak_day=np.maximum.accumulate(np.where(series==peak,np.arange(len(peak)),0))
    violations=FLOOR*peak-series
    return peak_day,violations


def solve(nav):
    """Relax by removing drawdown cuts, then add every violated worst-peak inequality."""
    phases,days,k=nav.shape
    assert np.all(nav[:,:,0]==1) and np.all(nav[:,0,:]==1)
    # min -t; t <= final_p @ w. Drawdown cuts A @ w <= 0.
    end=nav[:,-1]
    cuts=[]
    known=set()
    obj=np.r_[np.zeros(k),-1.]
    terminal=np.column_stack([-end,np.ones(phases)])
    iterations=0
    while True:
        iterations+=1
        acut=np.array([FLOOR*nav[p,s]-nav[p,t] for p,s,t in cuts]).reshape((-1,k))
        a=np.vstack([terminal,np.column_stack([acut,np.zeros(len(cuts))])])
        lp=linprog(obj,A_ub=a,b_ub=np.zeros(len(a)),A_eq=[np.r_[np.ones(k),0]],b_eq=[1.],
                   bounds=[(0,None)]*k+[(None,None)],method="highs",
                   options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
        if not lp.success:
            raise RuntimeError(lp.message)
        weight=lp.x[:-1]
        new=[]
        for p in range(phases):
            peak_day,violations=worst_pairs(nav[p]@weight)
            for t in np.flatnonzero(violations>1e-9):
                row=(p,int(peak_day[t]),int(t))
                if row not in known:
                    known.add(row)
                    new.append(row)
        if not new:
            break
        cuts.extend(new)
    # A rounded-downweight toward cash produces a feasible primal certificate at full precision.
    w=np.maximum(weight,0)
    w=w/w.sum()
    excess=max(0.,max(worst_pairs(path@w)[1].max() for path in nav))
    repair=(excess+2e-13)/(1-FLOOR+excess+2e-13)
    w=w*(1-repair)
    w[0]+=repair
    path=nav@w
    dd=1-np.min(path/np.maximum.accumulate(path,axis=1),axis=1)
    lower=float(np.min(end@w))
    # For any feasible w and z, z <= max_i(sum_p lambda_p * end_{p,i} - sum_j mu_j * A_{j,i}).
    # Clip to the sign-restricted dual and normalize lambdas to sum exactly one.
    marg=np.maximum(-lp.ineqlin.marginals,0.)
    lam=marg[:phases]/marg[:phases].sum()
    mu=marg[phases:]/marg[:phases].sum()
    coeff=lam@end-mu@acut
    upper=float(coeff.max()+1e-12)
    assert np.all(dd<=.15+2e-12) and upper>=lower-2e-12 and upper-lower<2e-7
    return dict(primal_weights=w,terminal_lambdas=lam,cut_keys=cuts,cut_multipliers=mu,
                dual_asset_coefficients=coeff,iterations=iterations,active_count=int((mu>1e-12).sum()),
                number_cuts=len(cuts),unrestricted_pairs=phases*days*(days-1)//2,lower=lower,upper=upper,
                gap=upper-lower,lp_relaxed_objective=-lp.fun,feasible_max_drawdown=dd.max(),
                max_nav_constraint_excess=max(0.,max(worst_pairs(s)[1].max() for s in path)),
                weight_sum_residual=abs(w.sum()-1),maximum_cash_repair=repair,
                phase_end=path[:,-1],phase_drawdown=dd)


def synthetic():
    a=np.array([[1.,2.,1.4,3.],[1.,1.,1.,2.]])
    nav=np.stack([np.ones_like(a),a],axis=-1)
    individual=solve(nav[:1]);joint=solve(nav)
    np.testing.assert_allclose([individual["lower"],joint["lower"]],[5/3,4/3],atol=1e-9)
    weights=np.arange(1000)/999
    combo=nav[:,:,:1]+(nav[:,:,1:]-nav[:,:,:1])*weights
    good=(combo/np.maximum.accumulate(combo,axis=1)>=FLOOR-1e-15).all(axis=(0,1))
    np.testing.assert_allclose(np.min(combo[:,-1,good],axis=0).max(),joint["lower"],atol=1e-9)
    initial=solve(np.array([[[1,1],[1,.5],[1,2],[1,2]]],dtype=float))
    np.testing.assert_allclose(initial["lower"],1.3,atol=1e-9)
    return dict(single_hand=5/3,single_LP=individual["lower"],shared_hand=4/3,shared_LP=joint["lower"],
                initial_peak_case=initial["lower"],enumeration_points=len(weights))


def main():
    assert (OUT/"diagnosis.json").is_file()
    synthetic_checks=synthetic()
    nav,labels,dates=load()
    def cagr(terminal):
        return terminal**(252/len(dates))-1
    proofs={}
    rows=[]
    for group in [*range(20),"common"]:
        data=nav if group=="common" else nav[group:group+1]
        proof=solve(data)
        proofs[str(group)]=proof
        rows.append(dict(phase=group,primal_cagr=cagr(proof["lower"]),upper_cagr=cagr(proof["upper"]),
                         terminal_cert_gap=proof["gap"],max_dd=proof["feasible_max_drawdown"],
                         all_pairs=proof["unrestricted_pairs"],used_cuts=proof["number_cuts"],
                         positive_dual_cuts=proof["active_count"],iterations=proof["iterations"],
                         max_excess=proof["max_nav_constraint_excess"],weight_sum_error=proof["weight_sum_residual"]))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/"frontier.csv",index=False)
    weights=pd.DataFrame([proofs[str(p)]["primal_weights"] for p in tab.phase],index=tab.phase,columns=labels)
    weights.to_csv(OUT/"hindsight-weights.csv")
    common=proofs["common"]
    common_frame=pd.DataFrame({"phase":range(20),"cagr":cagr(common["phase_end"]),"drawdown":common["phase_drawdown"]})
    common_frame.to_csv(OUT/"common-fixed-weight-by-phase.csv",index=False)
    write_json(OUT/"certificates.json",{"unit_cash_index":0,"labels":labels,"trading_days":len(dates),
                                      "date_labels":["initial"]+list(dates),"solutions":proofs})
    separate=tab.iloc[:20]
    j30=int((separate.upper_cagr>=.30).sum())
    j27=int((separate.upper_cagr>=.27).sum())
    result=dict(pools=len(labels),phases=20,trading_days=len(dates),earliest=dates[0],latest=dates[-1],
                separate_upper30=j30,separate_upper27=j27,median_upper_cagr=separate.upper_cagr.median(),
                best_upper_cagr=separate.upper_cagr.max(),worst_upper_cagr=separate.upper_cagr.min(),
                common_maximin_annual_upper=cagr(common["upper"]),common_maximin_annual_lower=cagr(common["lower"]),
                maximum_primal_dual_terminal_gap=tab.terminal_cert_gap.max(),synthetic_checks=synthetic_checks,
                source_code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(OUT/"result.json",result)
    (OUT/"结论.md").write_text(f"""# 已有账户固定初始配比的历史上界

对 2018—2022 年 {len(dates)} 个交易日、{len(labels)-1} 个费用后账户以及零息现金，以 15% 最大回撤为约束。即使每个调仓起点都能事后单独选择最有利的初始权重，20 个起点中，最多 {j30} 个能达到 30% 年化，最多 {j27} 个能达到 27% 年化。各自上界中位数为 {separate.upper_cagr.median():.2%}，最低 {separate.upper_cagr.min():.2%}，最高 {separate.upper_cagr.max():.2%}。

如果全部起点必须共享一份固定初始权重，并且各自最大回撤都在 15% 以内，那么 20 个起点中最低年化的最高可能值为 **{cagr(common['upper']):.2%}**。这是最大化最差起点的读数。对“至少16个起点过关”的排除须取前段逐起点上界计数。

每个起点从 1 单位资金开始，所有子账户权益均以其原 10 万元初始本金归一。现金收益为零。持有同一组初始份额后，随账户盈亏漂移。只启用基准成本；不给动态换仓、融资和做空自由度。独立优化每起点允许使用该起点的全部已实现历史，这给任何共同固定方案提供宽松上限。{len(labels)-1} 个原账户的整笔成交来自原模拟；这些净值曲线的任意连续缩放依赖可分组合假设，小账户真实交易受整手、容量、同步成交与成本影响。本诊断无新增可执行策略。

每个时点的组合权益是各子账户净值的线性组合。对任意峰日在前、谷日在后的两个时点，后者不得低于前者的 85%，包括初始净值 1。程序从放宽的约束集起步，每次加入实际路径发现的超限峰谷，最终对完整逐日路径验算。各解附原始可行权重、终值上界的非负对偶系数与所有割约束。所有线性规划中可行终值与对偶上界的最大差为 {tab.terminal_cert_gap.max():.3g} 单位初始资金。三组手算情形检验单起点、共同权重和初始峰值约束。每个源账户的日历、起点前现金、费用后年化、最大回撤均与各档案核对。

[每个起点与最坏起点的上界](frontier.csv) · [源账户哈希与复核](source-audit.csv) · [数值证明](certificates.json) · [事后权重](hindsight-weights.csv)

共同历史已反复用于研究，本结果只描述所列账户在这段历史的数学包络。{DEFECTS} 真实退市全集和成交排队尚不完整。
""",encoding="utf-8")
    print(result,flush=True)


if __name__=="__main__":
    main()
