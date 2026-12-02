"""Compare fixed high weekly price-delay entries with the frozen stock model."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from research.common import digest,read_json,write_json
from research.target_return_research import load_execution,simulate,stats
from research.staggered_research import aggregate_capacity
from research.p0_constants import DEFECTS

ROOT=Path("reports/iter-v2")
OUT=ROOT/"price-delay-20261124"


def delay_score(x,y):
    """OLS R-squared ratio for complete columns, with an intercept in both fits."""
    scores=np.full(y.shape[1],np.nan)
    finite=np.isfinite(y).all(axis=0)
    if not finite.any() or not np.isfinite(x).all():return scores
    # Demeaning is equivalent to the intercept. The projection spans all five slopes.
    xx=x-x.mean(axis=0)
    if np.linalg.matrix_rank(xx)!=x.shape[1]:return scores
    q,_=np.linalg.qr(xx,mode="reduced")
    yy=y[:,finite]-y[:,finite].mean(axis=0)
    total=np.sum(yy*yy,axis=0)
    full=np.sum((q.T@yy)**2,axis=0)
    restricted=(xx[:,0]@yy)**2/(xx[:,0]@xx[:,0])
    floor=np.finfo(float).eps
    valid=(total>floor)&(full>floor*total)
    score=np.full(total.shape,np.nan)
    score[valid]=np.clip(1.-restricted[valid]/full[valid],0.,1.)
    scores[finite]=score
    return scores


def weekly_inputs(dates,close,volume):
    weeks=pd.DatetimeIndex(dates).to_period("W-SUN").asi8
    _,week_index=np.unique(weeks,return_inverse=True)
    last=np.r_[np.flatnonzero(weeks[:-1]!=weeks[1:]), len(weeks)-1]
    endpoints=np.asarray(close[last],dtype=float)
    endpoints[(~np.isfinite(endpoints))|(endpoints<=0)|(volume[last]<=0)|~np.isfinite(volume[last])]=np.nan
    stock=np.full(endpoints.shape,np.nan)
    stock[1:]=endpoints[1:]/endpoints[:-1]-1
    observed=np.isfinite(stock).sum(axis=1)
    market=np.divide(np.nansum(stock,axis=1),observed,out=np.full(len(last),np.nan),where=observed>0)
    market_frame=pd.Series(market)
    x=np.column_stack([market_frame.shift(j).to_numpy() for j in range(5)])
    return week_index,last,observed,stock,x


def routed_orders(dates,close,volume,old,lo):
    week,last,count,stock,x=weekly_inputs(dates,close,volume)
    new=old[:len(dates),:10].copy()
    audits=[]
    # Signal belonging to week w excludes every observation in week w.
    for w in np.unique(week[lo:]):
        rows=np.flatnonzero((week==w)&(np.arange(len(dates))>=lo))
        score=delay_score(x[w-52:w],stock[w-52:w])
        for t in rows:
            ids=old[t,:40]
            ids=ids[ids>=0]
            if not len(ids):continue
            values=score[ids]
            order=np.argsort(np.where(np.isfinite(values),-values,np.inf),kind="stable")
            chosen=ids[order[:10]]
            new[t,:len(chosen)]=chosen
            assert dates[last[w-1]]<dates[t]
            audits.append({"signal_date":dates[t],"asof_last_week_close":dates[last[w-1]],
                           "old_top40_n":len(ids),"with_complete_score":int(np.isfinite(values).sum()),
                           "selected_score_n":int(np.isfinite(score[chosen]).sum()),
                           "overlap_with_original_top10":len(set(chosen)&set(ids[:10]))})
    coverage=pd.DataFrame({"week_end":dates[last],"weekly_market_available_stocks":count,"market_return":x[:,0]})
    return new,pd.DataFrame(audits),coverage


def check_projection():
    rng=np.random.default_rng(79)
    x=rng.standard_normal((52,5))
    y=np.column_stack([x[:,0],x[:,4],x[:,0]+x[:,2],np.zeros(52)])
    got=delay_score(x,y)
    for j in range(3):
        target=y[:,j]
        total=np.sum((target-target.mean())**2)
        def r2(design):
            design=np.column_stack([np.ones(len(x)),design])
            residual=target-design@np.linalg.lstsq(design,target,rcond=None)[0]
            return 1.-np.sum(residual**2)/total
        np.testing.assert_allclose(got[j],1-r2(x[:,:1])/r2(x),atol=1e-12)
    assert np.isnan(got[3]) and got[0]<1e-10 and got[1]>.8


def main():
    read_json(OUT/"frozen.json")
    check_projection()
    meta,a=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    lo=int(np.searchsorted(dates,"2018-01-01"))
    end=int(np.searchsorted(dates,"2023-01-01"))
    dates=dates[:end]
    close=a["close"][:end]
    volume=np.load(ROOT/"target-return/cache/raw_volume.npy",mmap_mode="r")[:end]
    cache=ROOT/"long-horizon/h20/cache"
    ranks=np.load(cache/"prediction-ranks.npy",mmap_mode="r")[:end]
    orders=np.load(cache/"orders.npy",mmap_mode="r")[:end]
    candidate,coverage,market=routed_orders(dates,close,volume,orders,lo-1)
    cut=lo+70
    truncated,_,_=routed_orders(dates[:cut],close[:cut],volume[:cut],orders[:cut],lo-1)
    np.testing.assert_array_equal(truncated[lo-1:],candidate[lo-1:cut])
    assert not (ranks[np.arange(len(dates))[:,None],np.maximum(candidate,0)][candidate>=0]>40).any()
    coverage.to_csv(OUT/"daily-coverage.csv",index=False)
    market.to_csv(OUT/"weekly-market.csv",index=False)
    reference=pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query("trial_id==0 and category=='devphase'").set_index("start")
    rows=[]
    paths={}
    for phase in range(20):
        start=lo+phase
        for name,route,cost in [("control",orders,1.),("high_delay",candidate,1.),("high_delay",candidate,2.)]:
            z=simulate(a["open"][:end],close,a["raw_open"][:end],a["pre_close"][:end],a["amount20"][:end],a["volume20"][:end],
                       ranks,route,np.ones(end,bool),start,end,10,20,0,4,cost,100000.,True,False)
            key=digest(np.round(z[5][:,:7],8).tolist())
            if name=="control":
                assert key==reference.loc[dates[start],"behavior_hash"]
            r=np.r_[np.zeros(phase),z[0]]
            paths[f"{name}-{cost}-{phase}"]=r
            rows.append({"name":name,"phase":phase,"cost":cost,"capacity_excesses":aggregate_capacity(z[5],a,start,end),
                         "behavior_hash":key,"closed":int(z[4][0]),"exposure":np.r_[np.zeros(phase),z[2]].mean(),**stats(r)})
    trials=pd.DataFrame(rows)
    trials.to_csv(OUT/"development.csv",index=False)
    pd.DataFrame(paths,index=dates[lo:]).to_csv(OUT/"daily-returns.csv",index_label="date")
    rows=[]
    for (name,cost),g in trials.groupby(["name","cost"]):
        p=g[g.phase==0].iloc[0]
        rows.append({"name":name,"cost":cost,"phase0_cagr":p.cagr,"phase0_dd":p.drawdown,"median_cagr":g.cagr.median(),
                     "median_dd":g.drawdown.median(),"n_dd20":int((g.drawdown>=-.20).sum()),"phase0_closed":int(p.closed),
                     "capacity_breaches":int(g.capacity_excesses.sum())})
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    x=summary.query("name=='high_delay' and cost==1").iloc[0]
    stress=summary.query("name=='high_delay' and cost==2").iloc[0]
    gates={"fixed_return":bool(x.phase0_cagr>=.225),"fixed_dd":bool(x.phase0_dd>=-.2),"median_return":bool(x.median_cagr>=.225),
           "16_dd20":bool(x.n_dd20>=16),"capacity_valid":bool(summary.capacity_breaches.eq(0).all()),
           "cost2_positive":bool(stress.phase0_cagr>0 and stress.median_cagr>0)}
    write_json(OUT/"result.json",{"checks":gates,"passed":all(gates.values()),"end":dates[-1],
               "timestamp":datetime.now(timezone.utc).isoformat(),"projection_test_passed":True,"signal_prefix_exact":True,
               "control_trade_hashes_matched":20,"new_candidate":1,"control_replays":20,"candidate_runs":40,
               "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    display=summary.copy()
    for col in ["phase0_cagr","phase0_dd","median_cagr","median_dd"]:display[col]*=100
    report=f"""# 价格反应迟滞与买入排序

2018—2022开发检验{'通过' if all(gates.values()) else '淘汰'}。固定起点净年化{x.phase0_cagr:.2%}、回撤{abs(x.phase0_dd):.2%}。20个起点年化中位{x.median_cagr:.2%}、回撤中位{abs(x.median_dd):.2%}，{int(x.n_dd20)}/20起点将回撤控制在20%以内。原日线账户20份成交指纹全部复现。

{display.to_markdown(index=False,floatfmt='.2f')}

历史净复合年化和回撤以百分数表示。以本地可观测沪深A股的等权周收益衡量市场共同信息。对原前40只，以已结束的52个交易周拟合当周市场收益的解释力，再计入前四周滞后市场收益，观察解释力的相对增加。该指标衡量对整体市场信息的慢反应，无从仅凭这一数值断言价格已完成对某次下跌的调整。高迟滞股票优先买入；旧持仓仍按原前40保留。参考文献：[Hou 与 Moskowitz，2005](https://doi.org/10.1093/rfs/hhi023)。

周末两端都实际交易的股票纳入相应周市场参照，停牌及退市缺口会影响样本。每个信号排除当前自然周全部数据，并验证截断行情后历史排序精确一致。可算信号日原候选平均{coverage.old_top40_n.mean():.1f}只，每天平均{coverage.with_complete_score.mean():.1f}只有完整52周指标；重排后10只与原前10的平均重合数为{coverage.overlap_with_original_top10.mean():.2f}只。指标缺失排在可估股票之后，同分按原名次。未选用其他窗口和方向。原费用与双倍费用均已核对。历史已用于多轮研究。{DEFECTS}
"""
    (OUT/"结论.md").write_text(report,encoding="utf-8")
    print(summary.to_string(index=False))
    print(gates)


if __name__=="__main__":main()
