"""A single development-period test of exposure to an aggregate liquidity proxy."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import digest, read_json, write_json
from research.factor_census import cache_data
from research.p0_constants import DEFECTS
from research.seasonal_and_gold_3015 import ORIGINAL, PRICE_KEYS
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, simulate, stats


ROOT = Path("reports/iter-v2")
OUT = ROOT / "target3015-20261124/R75"


def market_inputs(close, volume, amount, symbols):
    regular = np.array([(s.endswith(".SH") and s.startswith(("600","601","603","605","688","689"))) or
                        (s.endswith(".SZ") and s.startswith(("000","001","002","003","300","301")))
                        for s in symbols])
    returns = np.full(close.shape, np.nan)
    market = np.full(len(close), np.nan)
    level = np.full(len(close), np.nan)
    size = np.zeros((len(close), 2), int)
    for d in range(1, len(close)):
        prev, current = close[d-1], close[d]
        ok = (regular & np.isfinite(current) & np.isfinite(prev) & (current>0) & (prev>0)
              & (volume[d-1]>0) & (volume[d]>0) & (amount[d]>0) & np.isfinite(amount[d]))
        if not ok.any():
            continue
        r = current[ok].astype(float)/prev[ok]-1.
        returns[d,ok] = r
        market[d] = np.mean(r)
        ratio = np.abs(r)/amount[d,ok]
        good = np.isfinite(ratio) & (ratio>0)
        if good.any():
            level[d] = np.median(ratio[good])
        size[d] = [len(r), int(good.sum())]
    change = np.r_[np.nan,-np.diff(np.log(level))]
    return returns, market, level, change, size


def beta_for_stocks(stock, market, liquidity):
    valid = np.isfinite(stock) & np.isfinite(market[:,None]) & np.isfinite(liquidity[:,None])
    count = valid.sum(axis=0)
    denominator = np.maximum(count, 1)
    y, m, l = [np.where(valid, z, 0.) for z in (stock, market[:,None], liquidity[:,None])]
    # Center each regression on that particular stock's common observation days.
    y,m,l = [np.where(valid, z-z.sum(axis=0)/denominator, 0.) for z in (y,m,l)]
    var_m, var_l, cross = (m*m).sum(axis=0), (l*l).sum(axis=0), (m*l).sum(axis=0)
    det = var_m*var_l - cross*cross
    ok = (count>=200) & (var_m>0) & (var_l>0) & (det>1e-12*var_m*var_l)
    numer = var_m*(y*l).sum(axis=0)-cross*(y*m).sum(axis=0)
    return np.divide(numer, det, out=np.full(len(count),np.nan), where=ok), count


def orders_for(dates, stock, market, change, old, first):
    order = np.full((len(dates),10), -1, dtype=np.int16)
    rows = []
    for t in range(first,len(dates)-1):
        ids = old[t,:40]
        ids = ids[ids>=0]
        if not len(ids):
            continue
        ix=slice(t-251,t+1)
        scores, counts = beta_for_stocks(stock[ix][:,ids], market[ix], change[ix])
        chosen = ids[np.argsort(np.where(np.isfinite(scores),-scores,np.inf),kind="stable")[:10]]
        order[t,:len(chosen)] = chosen
        for sid, score, n in zip(ids,scores,counts):
            rows.append((dates[t],sid,score,n,sid in chosen))
    return order, pd.DataFrame(rows,columns=["signal","sid","liquidity_beta","common_days","selected"])


def main():
    assert read_json(OUT/"frozen.json")["round"]=="R75"
    meta,a=load_execution()
    start=meta["start"]
    dates=np.array(meta["calendar"][start:])
    lo,end=dates.searchsorted(["2018-01-01","2023-01-01"])
    dates=dates[:end]
    a={k:a[k][:end] for k in PRICE_KEYS}
    _, q=cache_data()
    stock, market, level, change, size=market_inputs(a["close"], q["vol"][start:start+end],
                                                      q["amount"][start:start+end], meta["symbols"])
    pd.DataFrame({"date":dates,"equal_market":market,"illiquidity_level":level,
                  "liquidity_improvement":change,"n_market":size[:,0],"n_illiquidity":size[:,1]}).to_csv(OUT/"market.csv",index=False)
    old=np.load(ORIGINAL/"orders.npy",mmap_mode="r")[:end]
    ranks=np.load(ORIGINAL/"prediction-ranks.npy",mmap_mode="r")[:end]
    cand, scored=orders_for(dates,stock,market,change,old,lo-1)
    scored.to_parquet(OUT/"scores.parquet",index=False)
    np.save(OUT/"orders.npy",cand)
    cut=lo+107
    sx,mx,_,cx,_=market_inputs(a["close"][:cut],q["vol"][start:start+cut],q["amount"][start:start+cut],meta["symbols"])
    sx_order,_=orders_for(dates[:cut],sx,mx,cx,old[:cut],lo-1)
    np.testing.assert_array_equal(sx_order[:-1],cand[:cut-1])
    checks=0; max_err=0.
    for ds in ["2019-06-03","2020-09-01","2022-03-01"]:
        t=int(dates.searchsorted(ds));window=slice(t-251,t+1)
        group=scored.loc[scored.signal.eq(ds)]
        for row in group.itertuples():
            y=stock[window,row.sid]
            x=np.c_[np.ones(252), market[window], change[window]]
            use=np.isfinite(y)&np.isfinite(x).all(axis=1)
            assert int(use.sum())==row.common_days
            if use.sum()>=200 and np.linalg.matrix_rank(x[use])==3:
                actual=np.linalg.lstsq(x[use],y[use],rcond=None)[0][-1]
                max_err=max(max_err,abs(actual-row.liquidity_beta))
                np.testing.assert_allclose(actual,row.liquidity_beta,rtol=0,atol=1e-12)
                checks+=1
    assert checks>0
    refs=pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query("category=='devphase' and trial_id==0").set_index("start")
    results=[];annual=[]; paths={}
    for phase in range(20):
        for name,cost,route in [("original",1.,old),("candidate",1.,cand),("candidate",2.,cand)]:
            days=lo+phase
            wallet=simulate(*(a[k] for k in PRICE_KEYS),ranks,route,np.ones(end,bool),days,end,10,20,0,4,cost,100000.,True,False)
            tr=wallet[5];bh=digest(np.round(tr[:,:7],8).tolist())
            if name=="original":
                assert bh==refs.loc[dates[days],"behavior_hash"]
            assert np.all(tr[tr[:,2]>0,3]%100==0) and np.all(tr[tr[:,2]<0,8]>=1)
            assert (100000.+tr[:,5].cumsum()>=-.001).all()
            cap=aggregate_capacity(tr,a,days,end)
            r=np.r_[np.zeros(phase),wallet[0]]
            paths[f"{name}_{cost}_{phase}"]=r
            results.append({"direction":"R75","name":name,"cost":cost,"phase":phase,**stats(r),"capacity_excesses":cap,
                            "behavior_hash":bh,"complete":int(wallet[4][0]),"exposure":float(wallet[2].sum()/len(r))})
            for y in range(2018,2023):
                yr=r[np.char.startswith(dates[lo:],str(y))]
                annual.append({"name":name,"cost":cost,"phase":phase,"year":y,**stats(yr)})
            if phase==0:
                pd.DataFrame(tr,columns=["day","symbol_index","side","shares","price","cashflow","fee","closed_return",
                                        "age","complete"]).to_csv(OUT/f"phase0-{name}-{cost}-transactions.csv",index=False)
    trials=pd.DataFrame(results)
    trials.to_csv(OUT/"development.csv",index=False)
    pd.DataFrame(annual).to_csv(OUT/"years.csv",index=False)
    pd.DataFrame(paths,index=dates[lo:]).to_parquet(OUT/"returns.parquet")
    summary=[]
    for (name,cost),g in trials.groupby(["name","cost"]):
        f=g[g.phase.eq(0)].iloc[0];ok=g.drawdown.ge(-.15)
        summary.append({"name":name,"cost":cost,"fixed_cagr":f.cagr,"fixed_dd":f.drawdown,"median_cagr":g.cagr.median(),
                        "median_dd":g.drawdown.median(),"max_cagr":g.cagr.max(),"n_dd15":int(ok.sum()),
                        "joint30":int((ok&g.cagr.ge(.30)).sum()),"joint27":int((ok&g.cagr.ge(.27)).sum()),
                        "capacity_excesses":int(g.capacity_excesses.sum())})
    s=pd.DataFrame(summary);s.to_csv(OUT/"summary.csv",index=False)
    x=s.query("name=='candidate' and cost==1").iloc[0];d=s.query("name=='candidate' and cost==2").iloc[0]
    g=scored.groupby("signal").liquidity_beta.agg(["count","size"])
    passed=bool(x.joint30>=16 and d.fixed_cagr>0 and d.median_cagr>0 and not s.capacity_excesses.sum())
    write_json(OUT/"result.json",{"round":"R75","passed":passed,"last":dates[-1],"control_reference_hashes":20,
               "future_truncation_orders_exact":True,"independent_OLS_checks":checks,"max_OLS_error":max_err,
               "estimated_stock_days":int(g["count"].sum()),"candidates_stock_days":int(g["size"].sum()),
               "new_hypotheses":1,"candidate_account_runs":40,"dev_joint30":int(x.joint30),"dev_joint27":int(x.joint27),
               "capacity_excesses":int(s.capacity_excesses.sum()),"data_version":meta["data_version"],
               "code_sha256":sha256(Path(__file__).read_bytes()).hexdigest()})
    report=f"""# 对全市场流动性变化的暴露

2018—2022 年，原起点净年化 {x.fixed_cagr:.2%}、最大回撤 {abs(x.fixed_dd):.2%}。20 个起点净年化中位为 {x.median_cagr:.2%}，回撤中位为 {abs(x.median_dd):.2%}。同时达到 30% 年化与 15% 回撤的起点有 {int(x.joint30)}/20 个，按 27% 年化下沿计算有 {int(x.joint27)}/20 个。单看最大回撤，{int(x.n_dd15)}/20 个起点守住 15%。费率和滑点翻倍后，中位净年化为 {d.median_cagr:.2%}、回撤中位为 {abs(d.median_dd):.2%}。

每个交易日，用本地可观测且有成交的沪深普通股计算全市场非流动性中位数，以负的对数日变化衡量流动性改善。控制当日等权市场收益后，买入原前40股中对流动性改善敏感度最高的10只。过去252日个股有至少200个共同观测才估计系数，缺失排在原池队尾。有 {int(g["count"].sum()):,}/{int(g["size"].sum()):,} 个候选股票日可估。这个本地指标反映市场交易摩擦的代理。原论文用成交方向及价格反转估计流动性，当前数据不足以完整复现原文检验。[Pástor 与 Stambaugh 的原始研究](https://www.nber.org/papers/w8462)

原模型20个基线成交指纹复现，截去后续行情，早期每个买单顺序均一致。三个真实日期用逐股共同样本独立计算含截距OLS，共核对 {checks} 个可估系数。下单股数、日成交容量、T+1、现金余额均已检查。20个起点高度重叠；开发历史已经用于此前研究。{DEFECTS} 退市全集不完整，日线开盘成交属于模拟。
"""
    (OUT/"结论.md").write_text(report,encoding="utf-8")
    print(s.to_string(index=False))


if __name__=="__main__":
    main()
