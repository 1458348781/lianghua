"""R73: continuous uniform prior over capital mixes, updated only at completed closes."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

from research.common import digest,read_json,write_json
from research.p0_constants import DEFECTS
from research.seasonal_and_gold_3015 import BATCH, ORIGINAL, GOLD, PRICE_KEYS, simulate_leg
from research.gold_mix_20261106 import install_gold
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, stats

OUT=BATCH/"R73"


def posterior(updates,points):
    nodes, quadrature=leggauss(points)
    u=(nodes+1)/2
    wealth=np.ones(points)
    averages=[.5]
    for stocks,gold in updates:
        if not np.all(np.isfinite([stocks,gold])) or min(stocks,gold)<=0:
            raise ValueError("Incomplete return for an expert allocation period")
        wealth*=.05+.95*(u*stocks+(1-u)*gold)
        wealth/=wealth.max()
        mass=quadrature*wealth
        averages.append(float(mass@u/mass.sum()))
    return np.asarray(averages)


def inspect_periods(start,end,stock_returns,gold_close):
    reviews=np.arange(start,end,20)
    relative=[]
    for a,b in zip(reviews[:-1],reviews[1:]):
        days=stock_returns[a:b]
        if len(days)!=20 or not np.isfinite(days).all() or not np.isfinite(gold_close[a-1:b]).all():
            raise ValueError("Cannot act on an incomplete twenty-session close-to-close period")
        relative.append((np.prod(1+days),gold_close[b-1]/gold_close[a-1]))
    return reviews,relative


def main():
    read_json(OUT/"frozen.json")
    expected=(.5+.95/3)/(1+.95/2)
    np.testing.assert_allclose(posterior([(2.,1.)],64),[.5,expected],atol=2e-14,rtol=0)
    meta,full=load_execution()
    calendar=np.asarray(meta["calendar"][meta["start"]:])
    lo=int(calendar.searchsorted("2018-01-01"))
    end=int(calendar.searchsorted("2023-01-01"))
    dates=calendar[:end]
    a={k:full[k][:end] for k in PRICE_KEYS}
    rk=np.load(ORIGINAL/"prediction-ranks.npy",mmap_mode="r")[:end]
    order=np.load(ORIGINAL/"orders.npy",mmap_mode="r")[:end]
    a["ranks"],a["prediction_orders"]=rk,order
    quotes=pd.read_csv(GOLD/"data/quotes.csv")
    quotes=quotes[quotes.date.le(dates[-1])]
    _,a=install_gold(meta,a,dates,quotes)
    gold_close=quotes.set_index("date").close.reindex(dates).to_numpy()
    size=a["ranks"].shape[1]
    equal=np.broadcast_to(np.r_[np.full(size-1,.05,np.float32),np.float32(.5)],(end,size))
    ref=pd.read_csv(BATCH/"R70/development.csv").query("cost==1").set_index(["name","phase"])
    rows=[];paths={};annual=[];audit=[];fills=[]
    max_quad=0.
    for p in range(20):
        start=lo+p
        shadow=simulate_leg(a,rk,order,start,end,1.)
        assert digest(np.round(shadow[5][:,:7],8).tolist())==ref.loc[("original",p),"behavior_hash"]
        history=np.full(end,np.nan)
        history[start:]=shadow[0]
        reviews,periods=inspect_periods(start,end,history,gold_close)
        w=posterior(periods,64)
        max_quad=max(max_quad,np.abs(w-posterior(periods,128)).max())
        assert np.all((w>=0)&(w<=1)) and max_quad<5e-14
        # Alter all stock and gold data on or after a scheduled open; the decision at that open must be identical.
        pivot=reviews[6]
        ss=history.copy(); ss[pivot:]=.1
        gg=gold_close.copy(); gg[pivot:]*=3
        _,short=inspect_periods(start,pivot+1,ss,gg)
        np.testing.assert_allclose(w[:7],posterior(short,64),atol=1e-15,rtol=0)
        allocation=np.empty((end,size),np.float32)
        schedule=np.full(end,.5)
        for i,day in enumerate(reviews):
            schedule[day-1:min(end,day+19)]=w[i]
            audit.append(dict(phase=p,review=dates[day],known_close=dates[day-1],period_count=i,
                              prior_review_close=dates[reviews[i-1]-1] if i else None,
                              realized_stock_multiplier=periods[i-1][0] if i else None,
                              realized_gold_multiplier=periods[i-1][1] if i else None,stock_fraction=w[i]))
        allocation[:,:-1]=(schedule/10)[:,None]
        allocation[:,-1]=1-schedule
        for name,weights in [("equal_control",equal),("candidate",allocation)]:
            for cost in (1.,2.):
                wallet=simulate_leg(a,a["ranks"],a["mix_orders"],start,end,cost,weights)
                tr=wallet[5];ret=np.r_[np.zeros(p),wallet[0]]
                identity=digest(np.round(tr[:,:7],8).tolist())
                if name=="equal_control" and cost==1:
                    assert identity==ref.loc[("equal_control",p),"behavior_hash"]
                assert ((tr[:,0]-start)%20==0).all() and (tr[tr[:,2]<0,8]>=1).all()
                assert (tr[tr[:,2]>0,3]%100==0).all() and (100000+tr[:,5].cumsum()>=-.001).all()
                rows.append(dict(name=name,cost=cost,phase=p,behavior_hash=identity,
                                 capacity_excesses=aggregate_capacity(tr,a,start,end),
                                 exposure=wallet[2].sum()/len(ret),**stats(ret)))
                paths[f"{name}_{cost}_{p}"]=ret
                for year in range(2018,2023):
                    segment=ret[np.char.startswith(dates[lo:],str(year))]
                    annual.append(dict(name=name,cost=cost,phase=p,year=year,annual_return=np.prod(1+segment)-1))
                df=pd.DataFrame(tr,columns=["day","symbol_index","side","qty","price","cashflow","fee","closed_return","age","complete"])
                df["date"]=dates[tr[:,0].astype(int)]
                df["symbol"]=np.r_[np.asarray(meta["symbols"]),np.array(["518880.SH"])][tr[:,1].astype(int)]
                df["phase"],df["cost"],df["name"]=p,cost,name
                fills.append(df)
    records=pd.DataFrame(rows)
    records.to_csv(OUT/"development.csv",index=False)
    pd.DataFrame(paths,index=dates[lo:]).to_parquet(OUT/"returns.parquet")
    pd.DataFrame(annual).to_csv(OUT/"annual.csv",index=False)
    pd.concat(fills,ignore_index=True).to_parquet(OUT/"trades.parquet",index=False)
    series=pd.DataFrame(audit)
    series.to_csv(OUT/"expert-weights.csv",index=False)
    rows=[]
    for (name,cost),g in records.groupby(["name","cost"],sort=False):
        q=g[g.phase.eq(0)].iloc[0];dd=g.drawdown.ge(-.15)
        rows.append(dict(name=name,cost=cost,phase0_cagr=q.cagr,phase0_dd=q.drawdown,median_cagr=g.cagr.median(),
                         median_dd=g.drawdown.median(),n_joint30=int((dd&g.cagr.ge(.30)).sum()),
                         n_joint27=int((dd&g.cagr.ge(.27)).sum()),n_dd15=int(dd.sum()),all20_joint30=bool((dd&g.cagr.ge(.30)).all()),
                         capacity_excesses=int(g.capacity_excesses.sum())))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    c=summary.query("name=='candidate' and cost==1").iloc[0]
    double=summary.query("name=='candidate' and cost==2").iloc[0]
    pass_dev=bool(c.n_joint30>=16 and max(c.capacity_excesses,double.capacity_excesses)==0 and double.median_cagr>0)
    matched=records.query("name=='equal_control' and cost==1").set_index("phase")
    main=records.query("name=='candidate' and cost==1").set_index("phase")
    gain=main.cagr-matched.cagr
    dd_diff=main.drawdown.abs()-matched.drawdown.abs()
    write_json(OUT/"result.json",dict(round="R73",dev_pass=pass_dev,selection_end=dates[-1],
                 reference_hash_matches={"stock_shadow":20,"equal_allocation":20},
                 rule_candidates=1,usable_fresh_history=False,post2022_candidate_evaluated=False,
                 cross_quadrature_max_error=max_quad,analytic_one_period_verified=True,forward_quote_perturbation_phases=20,
                 target_stock_weight_range=[series.stock_fraction.min(),series.stock_fraction.max()],
                 paired_median_cagr_change=gain.median(),paired_median_dd_magnitude_change=dd_diff.median(),
                 data_version=meta["data_version"],frozen_sha256=sha256((OUT/"frozen.json").read_bytes()).hexdigest(),
                 code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),run_at=datetime.now(timezone.utc).isoformat()))
    display=summary.copy();columns=["phase0_cagr","phase0_dd","median_cagr","median_dd"];display[columns]*=100
    (OUT/"结论.md").write_text(f"""# 股票和黄金的连续配比财富加权

2018—2022 年开发期，动态配置在原费下的 20 起点净年化中位为 {c.median_cagr:.2%}、最大回撤中位为 {abs(c.median_dd):.2%}。30% 年化与 15% 回撤同时满足 {int(c.n_joint30)}/20，按 27% 年化重算为 {int(c.n_joint27)}/20。开发判定为{'通过' if pass_dev else '淘汰'}。

{display.to_markdown(index=False,floatfmt='.2f')}

股票、黄金、现金分别由同一模拟账户实际下单和记账，复查间隔为20个交易日。将可投资的95%资金的股票占比从0到1均匀分布开始。每结束一个完整期间，按该股金比例在过去各期可以积累的财富更新影响力。只在调仓的前一个收盘计算，第一期股票比例为50%。实际出现的股票目标占风险预算从 {series.stock_fraction.min():.2%} 至 {series.stock_fraction.max():.2%}。另外5%为目标现金。和固定各半逐起点配对，净年化变化中位为 {gain.median()*100:+.2f} 个百分点，回撤幅度变化中位为 {dd_diff.median()*100:+.2f} 个百分点。

参考股票收益由原股票影子账户提供，内含其原交易费用及实际空置现金。参考黄金收益使用ETF收盘价格变动。参考权重的各期财富计算忽略了假想股金之间的再平衡成本；实际组合的每次成交按原佣金、印花和滑点计费，另测双倍成本。原模型还将卖出印花税口径统一用于黄金ETF，保留既有实验口径。[Cover 的原始研究](https://doi.org/10.1111/j.1467-9965.1991.tb00002.x)

64点和128点高斯积分全程最大绝对差 {max_quad:.3g}。合成单期解析值、20个起点的调仓当天未来报价扰动、原股票影子和各半控制的40份成交指纹均已通过。本地原股票及黄金覆盖、整手与真实开盘排队仍有限。开发期已多次研究。{DEFECTS}
""",encoding="utf-8")
    print(summary.to_string(index=False))
    print(dict(weight_min=series.stock_fraction.min(),weight_max=series.stock_fraction.max(),
               paired_cagr=gain.median(),paired_dd=dd_diff.median(),integral_error=max_quad))


if __name__=="__main__":main()
