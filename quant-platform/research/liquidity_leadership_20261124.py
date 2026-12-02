"""Test a single scheduled stock/cash gate based on observed amount-style leadership."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import numpy as np
import pandas as pd
from research.common import digest, read_json, write_json
from research.p0_constants import DEFECTS
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, simulate, stats

ROOT = Path("reports/iter-v2")
OUT = ROOT / "liquidity-leadership-20261124"
ORIGINAL = ROOT / "long-horizon/h20/cache"


def leg_return(ids, prev, close):
    ok = (prev[ids]>0) & (close[ids]>0) & np.isfinite(prev[ids]) & np.isfinite(close[ids])
    observed = ids[ok]
    value = np.mean(close[observed].astype(float)/prev[observed]-1) if len(observed) else np.nan
    return value, len(observed)


def diagnostics(dates, close, amount20, volume):
    rows = []
    for d in range(2, len(dates)):
        cohort = d-2
        amounts = amount20[cohort]
        ids = np.flatnonzero((volume[cohort]>0) & np.isfinite(amounts) & (amounts>0))
        ranked = ids[np.argsort(amounts[ids], kind="stable")]
        size = len(ids)//5
        if not size:
            continue
        low, low_n = leg_return(ranked[:size], close[d-1], close[d])
        high, high_n = leg_return(ranked[-size:], close[d-1], close[d])
        rows.append({"date": dates[d], "cohort_date": dates[cohort], "leg_size": size,
                     "low_n":low_n, "high_n":high_n, "low":low, "high":high})
    frame = pd.DataFrame(rows).set_index("date").reindex(dates)
    for side in ["low","high"]:
        frame[f"{side}_20"] = np.expm1(np.log1p(frame[side]).rolling(20,min_periods=20).sum())
    frame["spread"] = frame.low_20-frame.high_20
    frame["stocks"] = frame.spread.gt(0)
    return frame


def main():
    frozen=read_json(OUT/"frozen.json")
    meta,arrays=load_execution()
    full_dates=np.array(meta["calendar"][meta["start"]:])
    lo=int(np.searchsorted(full_dates,"2018-01-01"))
    end=int(np.searchsorted(full_dates,"2023-01-01"))
    dates=full_dates[:end]
    cache=ROOT/"target-return/cache"
    volume=np.load(cache/"raw_volume.npy",mmap_mode="r")[:end]
    features=diagnostics(dates,arrays["close"][:end],arrays["amount20"][:end],volume)
    features.to_csv(OUT/"style-proxy.csv",index_label="date")
    # A change in future observations must not affect signals before that date.
    cut=lo+40
    cutoff=diagnostics(dates[:cut],arrays["close"][:cut],arrays["amount20"][:cut],volume[:cut])
    pd.testing.assert_frame_equal(cutoff,features.iloc[:cut],check_dtype=False)
    original_rank=np.load(ORIGINAL/"prediction-ranks.npy",mmap_mode="r")[:end]
    original_orders=np.load(ORIGINAL/"orders.npy",mmap_mode="r")[:end]
    ranks=original_rank.copy()
    orders=original_orders.copy()
    closed=~features.stocks.to_numpy()
    ranks[closed]=32767
    orders[closed]=-1
    old= pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query(
        "trial_id == 0 and category == 'devphase'").set_index("start")
    records=[]
    daily_returns={}
    trading_inputs=[arrays[key][:end] for key in ["open","close","raw_open","pre_close","amount20","volume20"]]
    for candidate,(rank,order) in enumerate([(original_rank,original_orders),(ranks,orders)]):
        for phase in range(20):
            start=lo+phase
            z=simulate(*trading_inputs,rank,order,np.ones(end,dtype=bool),start,end,
                       10,20,0,4,1.,100000.,True,False)
            r=np.r_[np.zeros(phase),z[0]]
            identity=digest(np.round(z[5][:,:7],8).tolist())
            if not candidate:
                assert old.loc[dates[start],"behavior_hash"]==identity
            if candidate:
                assert np.all((z[5][:,0]-start)%20==0)
                buys=z[5][z[5][:,2]>0]
                assert np.all(features.stocks.to_numpy()[buys[:,0].astype(int)-1])
            capacity=aggregate_capacity(z[5],arrays,start,end)
            records.append({"candidate":candidate,"phase":phase,"start":dates[start],**stats(r),
                            "stock_reviews":int(features.stocks.to_numpy()[start-1:end-1:20].sum()),
                            "total_reviews":len(features.iloc[start-1:end-1:20]),"exposure":np.r_[np.zeros(phase),z[2]].mean(),
                            "capacity_excesses":capacity,"behavior_hash":identity,"closed":int(z[4][0])})
            daily_returns[f"{candidate}_{phase}"]=r
    results=pd.DataFrame(records)
    results.to_csv(OUT/"development.csv",index=False)
    pd.DataFrame(daily_returns,index=dates[lo:]).to_csv(OUT/"development-daily-returns.csv",index_label="date")
    candidate=results[results.candidate==1]
    b=candidate.iloc[0]
    checks={"phase0_return": bool(b.cagr>=.225),"phase0_dd":bool(b.drawdown>=-.2),
            "median_return":bool(candidate.cagr.median()>=.225),"at_least_16_dd":bool((candidate.drawdown>=-.2).sum()>=16),
            "capacity":bool((results.capacity_excesses==0).all())}
    decision={"timestamp":datetime.now(timezone.utc).isoformat(),"checks":checks,"pass":all(checks.values()),
              "phase0_cagr":b.cagr,"phase0_dd":b.drawdown,"median_cagr":candidate.cagr.median(),
              "median_dd":candidate.drawdown.median(),"dd_pass_count":int((candidate.drawdown>=-.2).sum()),
              "phase0_reviews_with_stocks":int(b.stock_reviews),"phase0_reviews":int(b.total_reviews),
              "candidate_data_end":dates[-1],"source_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "frozen":frozen,"new_strategies":1,"candidate_calls":20,"matched_control_calls":20}
    write_json(OUT/"result.json",decision)
    print({k:v for k,v in decision.items() if k!="frozen"})
    base=results[results.candidate==0]
    summary=pd.DataFrame([{"方法":label,"固定起点年化%":g.iloc[0].cagr*100,
                           "固定起点回撤%":-g.iloc[0].drawdown*100,"20起点中位年化%":g.cagr.median()*100,
                           "20起点中位回撤%":-g.drawdown.median()*100,"回撤过关起点数":int((g.drawdown>=-.20).sum()),
                           "固定起点平均股票敞口%":g.iloc[0].exposure*100} for label,g in [("原股票模型",base),("成交额风格领先条件",candidate)]])
    (OUT/"结论.md").write_text(f"""# 成交额风格领先条件

2018—2022开发期判定{'通过' if decision['pass'] else '淘汰'}。固定起点的{int(b.total_reviews)}个复查日中，风格条件允许股票的有{int(b.stock_reviews)}个。20个起点中，满足20%最大回撤的有{decision['dd_pass_count']}个，预登记要求为至少16个。

{summary.to_markdown(index=False,floatfmt='.2f')}

两端各取成交额20日均值排在最低和最高五分之一的股票。成员在收益实现日的前两个交易日确定，同期可观察复权收盘收益取等权平均。过去20个交易日低端复利收益高于高端时，原策略在下次调仓日获准持股。该代理反映成交额风格，缺少历史股本，无法据此测算市值。缺失收盘行情的股票会影响代理覆盖率，各日样本数见style-proxy.csv。

每个交易日起点实际撮合，初始10万元和原费用相同。原股票模型的20份开发期成交指纹全部复现。候选每笔买入均核对前收盘信号，全部成交落在原月度长度的20交易日调仓点，原现金和成交约束适用。模型已有历史使用痕迹，开发期证据只用于检验预注册定义。

{DEFECTS} 退市全集和真实排队成交仍待核验。
""",encoding="utf-8")


if __name__=="__main__":
    main()
