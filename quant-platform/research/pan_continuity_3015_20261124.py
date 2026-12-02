"""Fixed long-only information-continuity versus simple momentum winner portfolios."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import digest, read_json, write_json
from research.p0_constants import DEFECTS
from research.staggered_research import aggregate_capacity
from research.target_return_research import load_execution, simulate, stats

ROOT = Path("reports/iter-v2")
OUT = ROOT/"pan-continuity-3015-20261124"


def formation(close, volume, eligible, codes, first):
    quotes = np.isfinite(close) & (close > 0) & (volume > 0)
    good = quotes[1:] & quotes[:-1]
    sign = ((close[1:] < close[:-1]).astype(np.int8)
            - (close[1:] > close[:-1]).astype(np.int8)) * good
    counts = np.vstack([np.zeros(len(codes),np.int32), np.cumsum(good,axis=0,dtype=np.int32)])
    signs = np.vstack([np.zeros(len(codes),np.int32), np.cumsum(sign,axis=0,dtype=np.int32)])
    ranks = np.full((2,*close.shape),32767,dtype=np.int16)
    orders = np.full((2,len(close),10),-1,dtype=np.int16)
    rows = []
    for day in range(max(252,first),len(close)):
        left,right = day-252,day-21
        n = counts[right]-counts[left]
        available = eligible[day] & quotes[left] & quotes[right] & (n>=200)
        ids = np.flatnonzero(available)
        momentum = close[right,ids].astype(float)/close[left,ids]-1
        continuous = (signs[right,ids]-signs[left,ids])/n[ids]  # All final winners have positive interval return.
        by_return = np.lexsort((codes[ids],-momentum))
        winner = by_return[:len(ids)//5]
        winner = winner[momentum[winner]>0]
        by_id = winner[np.lexsort((codes[ids[winner]],-momentum[winner],continuous[winner]))]
        for variant, selection in enumerate([winner,by_id]):
            sequence=ids[selection]
            ranks[variant,day,sequence]=np.arange(1,len(sequence)+1)
            orders[variant,day,:min(10,len(sequence))]=sequence[:10]
        rows.append(dict(day=day,lo=left,hi=right,eligible=int(eligible[day].sum()),complete=len(ids),
                         winners=len(winner),top10_overlap=len(set(winner[:10]) & set(by_id[:10]))))
    return ranks,orders,pd.DataFrame(rows)


def independent_day(day,close,volume,eligible,symbols):
    left,right=day-252,day-21
    quotes=close[left:right+1]
    valid=np.isfinite(quotes)&(quotes>0)&(volume[left:right+1]>0)
    pair=valid[:-1]&valid[1:]
    n=pair.sum(axis=0)
    candidates=np.flatnonzero(eligible[day]&valid[0]&valid[-1]&(n>=200))
    rows=[]
    for stock in candidates:
        prices=quotes[:,stock].astype(float)
        changes=prices[1:][pair[:,stock]]-prices[:-1][pair[:,stock]]
        score=(np.sum(changes<0)-np.sum(changes>0))/len(changes)
        rows.append((stock,symbols[stock],prices[-1]/prices[0]-1,score))
    winner=sorted(rows,key=lambda item:(-item[2],item[1]))[:len(rows)//5]
    winner=[item for item in winner if item[2]>0]
    pan=sorted(winner,key=lambda item:(item[3],-item[2],item[1]))
    return [[item[0] for item in x[:10]] for x in (winner,pan)]


def main():
    read_json(OUT/"frozen.json")
    meta,a=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    end=int(dates.searchsorted("2023-01-01"))
    lo=int(dates.searchsorted("2018-01-01"))
    dates=dates[:end]
    arrays=[a[k][:end] for k in ("open","close","raw_open","pre_close","amount20","volume20")]
    volume=np.load(ROOT/"target-return/cache/raw_volume.npy",mmap_mode="r")[:end]
    age=np.load(ROOT/"factor-census/cache/age.npy",mmap_mode="r")[meta["start"]:meta["start"]+end]
    codes=np.array(meta["symbols"])
    allowed=np.array([not c.startswith(("688","689")) and not c.endswith(".BJ") for c in codes])
    eligible=(allowed[None,:]&(volume>0)&(age>=250)&(arrays[2]>=3)&(arrays[2]<=500)&(arrays[4]>=2e7))
    ranks,orders,coverage=formation(arrays[1],volume,eligible,codes,lo-1)
    for key in ["day","lo","hi"]:
        coverage[f"{key}_date"]=dates[coverage[key]]
    coverage.to_csv(OUT/"coverage.csv",index=False)
    check_days=[lo-1,lo+230,end-10]
    for day in check_days:
        want=independent_day(day,arrays[1],volume,eligible,codes)
        for variant in range(2):
            np.testing.assert_array_equal(orders[variant,day,:len(want[variant])],want[variant])
    cut=lo+65
    earlier=formation(arrays[1][:cut],volume[:cut],eligible[:cut],codes,lo-1)
    for before,all_dates in zip(earlier[:2],(ranks,orders)):
        np.testing.assert_array_equal(before,all_dates[:,:cut])
    np.savez_compressed(OUT/"orders.npz",orders=orders[:,lo-1:],dates=dates[lo-1:],symbols=codes)
    old=ROOT/"long-horizon/h20/cache"
    base_rank=np.load(old/"prediction-ranks.npy",mmap_mode="r")[:end]
    base_order=np.load(old/"orders.npy",mmap_mode="r")[:end]
    reference=pd.read_csv(ROOT/"liquidity-leadership-20261124/development.csv").query("candidate==0").set_index("phase")
    rows=[]; paths={}; annual=[]; fills=[]
    schedules=[("original",1.,base_rank,base_order)]
    for i,arm in enumerate(["momentum","continuity"]):
        for cost in [1.,2.]:
            schedules.append((arm,cost,ranks[i],orders[i]))
    for name,cost,rank,queue in schedules:
        for phase in range(20):
            start=lo+phase
            z=simulate(*arrays,rank,queue,np.ones(end,dtype=bool),start,end,10,20,0,4,
                       cost,100000.,True,False)
            tr=z[5]
            ret=np.r_[np.zeros(phase),z[0]]
            ident=digest(np.round(tr[:,:7],8).tolist())
            if name=="original":
                assert ident==reference.loc[phase,"behavior_hash"]
            elif len(tr):
                buy=tr[tr[:,2]>0]
                assert (rank[buy[:,0].astype(int)-1,buy[:,1].astype(int)]<=10).all()
                assert ((tr[:,0]-start)%20==0).all() and (buy[:,3]%100==0).all()
                assert (tr[tr[:,2]<0,8]>=1).all() and (100000+tr[:,5].cumsum()>=-1e-7).all()
                tt=pd.DataFrame(tr,columns=["day","symbol_index","side","quantity","price","cashflow","fee","closed_return","age","complete"])
                tt["date"]=dates[tr[:,0].astype(int)]
                tt["symbol"]=codes[tr[:,1].astype(int)]
                tt["name"],tt["cost"],tt["phase"]=name,cost,phase
                fills.append(tt)
            rows.append(dict(name=name,phase=phase,cost=cost,behavior_hash=ident,closed=int(z[4][0]),
                             exposure=z[2].sum()/len(ret),capacity_excesses=aggregate_capacity(tr,a,start,end),
                             **stats(ret)))
            paths[f"{name}_{cost:g}_{phase}"]=ret
            for year in range(2018,2023):
                sample=ret[np.char.startswith(dates[lo:],str(year))]
                annual.append(dict(name=name,cost=cost,phase=phase,year=year,annual_return=np.prod(1+sample)-1))
    phases=pd.DataFrame(rows)
    phases.to_csv(OUT/"development.csv",index=False)
    pd.DataFrame(paths,index=dates[lo:]).to_csv(OUT/"daily-returns.csv",index_label="date")
    pd.DataFrame(annual).to_csv(OUT/"annual.csv",index=False)
    pd.concat(fills,ignore_index=True).to_parquet(OUT/"trades.parquet",index=False)
    rows=[]
    for (name,cost),g in phases.groupby(["name","cost"],sort=False):
        one=g.loc[g.phase.eq(0)].iloc[0]
        risk=g.drawdown.ge(-.15)
        rows.append(dict(name=name,cost=cost,phase0_cagr=one.cagr,phase0_dd=one.drawdown,
                         median_cagr=g.cagr.median(),median_dd=g.drawdown.median(),n_dd15=int(risk.sum()),
                         n_joint30=int((risk&g.cagr.ge(.30)).sum()),n_joint27=int((risk&g.cagr.ge(.27)).sum()),
                         all20_joint30=bool((risk&g.cagr.ge(.30)).all()),capacity_excesses=int(g.capacity_excesses.sum())))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    normal=summary.query("name=='continuity' and cost==1").iloc[0]
    double=summary.query("name=='continuity' and cost==2").iloc[0]
    plain=phases.query("name=='momentum' and cost==1").set_index("phase")
    joint=phases.query("name=='continuity' and cost==1").set_index("phase")
    gain=joint.cagr-plain.cagr
    risk_change=joint.drawdown.abs()-plain.drawdown.abs()
    passed=bool(normal.n_joint30>=16 and double.median_cagr>0 and normal.capacity_excesses==0 and double.capacity_excesses==0)
    result=dict(round="R71",dev_pass=passed,candidate="continuity",candidate_runs=40,matched_momentum_runs=40,
                baseline_replays=20,source_through=dates[-1],post2022_evaluated=False,
                independent_day_checks=dates[check_days].tolist(),prefix_exact=True,original_trade_hash_matches=20,
                paired_cagr_change_median=gain.median(),paired_dd_magnitude_change_median=risk_change.median(),
                higher_cagr_phases=int((gain>0).sum()),lower_dd_phases=int((risk_change<0).sum()),
                code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),frozen_sha256=sha256((OUT/"frozen.json").read_bytes()).hexdigest(),
                data_version=meta["data_version"],recorded_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/"result.json",result)
    display=summary.copy()
    cols=["phase0_cagr","phase0_dd","median_cagr","median_dd"]
    display[cols]*=100
    (OUT/"结论.md").write_text(f"""# 赢家股票的上涨持续性

开发期从2018年1月到2022年12月。持续性选股在{int(normal.n_joint30)}/20个调仓起点同时实现30%净年化与15%最大回撤。年化门槛取27%时联合达标{int(normal.n_joint27)}/20。开发期判定为{'通过' if passed else '淘汰'}。

{display.to_markdown(index=False,floatfmt='.2f')}

收益与回撤列单位为百分数。对照组按过去约11个月累计收益排名，持续性组在同一赢家池按涨跌日比例排序。每个交易日两个前10名单平均重合{coverage.top10_overlap.mean():.2f}只。20组同起点配对显示，持续性组净年化较单纯动量的变化中位为{gain.median()*100:+.2f}个百分点，回撤幅度变化中位为{risk_change.median()*100:+.2f}个百分点。

每个日期T从T−252收盘至T−21收盘计算231个相邻交易日收益，至少有200个可比观察。先取所有可估股票累计收益最高的五分之一，保留正收益赢家，再按下跌日和上涨日数量之差除以可比日数升序排列。缺少非交易日的股票不填造收益。相同ID以区间累计收益和股票代码打破平手。日终信号在下一调仓日开盘交易。模拟沿用原现金、整手、T+1、成本和成交容量口径。文献中的跨市场结果不作本地表现依据。[Da、Gurun 与 Warachka 原文](https://doi.org/10.1093/rfs/hhu003)

20个原股票账户的逐笔指纹已复现，三日独立逐股复算排名，截断后前缀排名保持一致。开发期历史已多轮使用。{DEFECTS} 退市全集与真实开盘容量仍待核实。全部起点与成本对照详见同目录development.csv。
""",encoding="utf-8")
    print(summary.to_string(index=False))
    print(result)


if __name__=="__main__":
    main()
