"""Fixed T-close ranking using official minute amount and share volume."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from research.common import read_json,write_json,digest
from research.target_return_research import load_execution,simulate,stats
from research.staggered_research import aggregate_capacity
from research.p0_constants import DEFECTS

ROOT=Path("reports/iter-v2")
OUT=ROOT/"minute-price-impact-20261124"
DATA=Path("D:/BaiduNetdiskDownload/lianghua")


def price_ratio(clock,opening,closing,vol,amount):
    importance=np.abs(np.log(closing/opening))/np.sqrt(vol)
    selected=np.lexsort((clock,-importance))
    volumes=vol[selected]
    target=.20*volumes.sum()
    running=np.cumsum(volumes)
    previous=np.r_[0.,running[:-1]]
    used=np.maximum(0.,np.minimum(volumes,target-previous))
    selected_amount=(amount[selected]*(used/volumes)).sum()
    return (selected_amount/target)/(amount.sum()/volumes.sum())


def check_fractions():
    # Equal magnitudes resolve by clock. 20% of 100 shares = 10 of the
    # first bar, then one third of the second bar, even in shuffled input.
    clock=np.array([2,1,3])
    op=np.array([10.,20.,15.])
    vol=np.array([30.,10.,60.])
    amt=np.array([300.,200.,900.])
    got=price_ratio(clock,op,op,vol,amt)
    expected=((200.+100.)/20)/(1400./100)
    np.testing.assert_allclose(got,expected,rtol=1e-13)
    np.testing.assert_allclose(price_ratio(clock,op,op,vol*100.,amt*100.),got)


def score_day(d,date,sids,symbols):
    source=DATA/date[:4]/(date.replace("-","")+".parquet")
    wanted=symbols[sids]
    if not len(wanted):return d,None,None,None
    if not source.exists():raise FileNotFoundError(source)
    df=pq.read_table(source,columns=["code","trade_time","open","close","vol","amount","high","low"],
                     filters=[("code","in",wanted.tolist())],use_threads=False).to_pandas(use_threads=False)
    n_raw=len(df)
    duplicate=df.duplicated(["code","trade_time"])
    if duplicate.any():
        df=df.drop_duplicates()
        if df.duplicated(["code","trade_time"]).any():raise ValueError(f"Conflicting bars {date}")
    times=df.trade_time.str.slice(-8).to_numpy()
    use=((times>="09:31:00")&(times<="11:30:00"))|((times>="13:00:00")&(times<="14:59:00"))
    vals=df[["open","close","vol","amount"]].to_numpy(dtype=float)
    mask=use&np.all((vals>0)&np.isfinite(vals),axis=1)
    valid=df.loc[mask].copy()
    valid["clock"]=times[mask]
    vwap=valid.amount.to_numpy(float)/valid.vol.to_numpy(float)
    has_range=(valid.high>0)&(valid.low>0)&(valid.low<=valid.high)
    outside=has_range&((vwap<valid.low-.011)|(vwap>valid.high+.011))
    summary={"signal_date":date,"candidates":len(wanted),"raw_rows":n_raw,"included_rows":len(valid),
             "rows_with_price_range":int(has_range.sum()),"vwap_outside_minute_range":int(outside.sum()),
             "duplicates":int(duplicate.sum()),"source_bytes":source.stat().st_size,"source_mtime_ns":source.stat().st_mtime_ns}
    codes,pooled=[],[]
    for name,g in valid.groupby("code",sort=False):
        if len(g)<200:continue
        value=price_ratio(g.clock.to_numpy(),g.open.to_numpy(float),g.close.to_numpy(float),
                          g.vol.to_numpy(float),g.amount.to_numpy(float))
        codes.append(name)
        pooled.append(value)
    values=pd.Series(pooled,index=codes,dtype=float).reindex(wanted).to_numpy()
    summary["score_observed"]=int(np.isfinite(values).sum())
    return d,sids,values,summary


def prepare(dates,orders,symbols,start):
    out=orders[:len(dates),:10].copy()
    scores=[]
    coverage=[]
    def worker(d):
        ids=orders[d,:40]
        return score_day(d,dates[d],ids[ids>=0],symbols)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(d,sids,values,info) in enumerate(pool.map(worker,range(start,len(dates)-1))):
            if info is None:continue
            sorted_ids=np.argsort(np.where(np.isfinite(values),values,np.inf),kind="stable")
            top=sids[sorted_ids[:10]]
            out[d,:len(top)]=top
            info["top10_overlap"]=len(set(top)&set(sids[:10]))
            coverage.append(info)
            scores.extend(zip(np.repeat(dates[d],len(sids)),symbols[sids],range(1,len(sids)+1),values))
            if i%250==0:print("score day",i,flush=True)
    pd.DataFrame(scores,columns=["signal_date","symbol","original_rank","Q"]).to_parquet(OUT/"scores.parquet",index=False)
    coverage=pd.DataFrame(coverage)
    coverage.to_csv(OUT/"coverage.csv",index=False)
    np.save(OUT/"candidate-orders.npy",out)
    return out,coverage


def main():
    read_json(OUT/"frozen.json")
    check_fractions()
    meta,a=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    lo=int(np.searchsorted(dates,"2018-01-01"))
    end=int(np.searchsorted(dates,"2023-01-01"))
    dates=dates[:end]
    cache=ROOT/"long-horizon/h20/cache"
    ranks=np.load(cache/"prediction-ranks.npy",mmap_mode="r")[:end]
    orders=np.load(cache/"orders.npy",mmap_mode="r")[:end]
    route,coverage=prepare(dates,orders,np.asarray(meta["symbols"]),lo-1)
    outside=int(coverage.vwap_outside_minute_range.sum())
    available=int(coverage.rows_with_price_range.sum())
    np.testing.assert_array_equal((ranks[np.arange(end)[:,None],np.maximum(route,0)]<=40)[route>=0],True)
    old=pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query("trial_id==0 and category=='devphase'").set_index("start")
    records=[]
    paths={}
    for phase in range(20):
        start=lo+phase
        for label,queue,fee in [("original",orders,1.),("low_Q",route,1.),("low_Q",route,2.)]:
            z=simulate(a["open"][:end],a["close"][:end],a["raw_open"][:end],a["pre_close"][:end],a["amount20"][:end],
                       a["volume20"][:end],ranks,queue,np.ones(end,bool),start,end,10,20,0,4,fee,100000.,True,False)
            identity=digest(np.round(z[5][:,:7],8).tolist())
            if label=="original":assert identity==old.loc[dates[start],"behavior_hash"]
            daily=np.r_[np.zeros(phase),z[0]]
            paths[f"{label}-{fee}-{phase}"]=daily
            records.append({"name":label,"cost":fee,"phase":phase,"closed":int(z[4][0]),"behavior_hash":identity,
                            "capacity_excesses":aggregate_capacity(z[5],a,start,end),**stats(daily)})
    f=pd.DataFrame(records)
    f.to_csv(OUT/"development.csv",index=False)
    pd.DataFrame(paths,index=dates[lo:]).to_csv(OUT/"daily-returns.csv",index_label="date")
    rows=[]
    for (name,cost),g in f.groupby(["name","cost"]):
        p=g[g.phase.eq(0)].iloc[0]
        rows.append({"name":name,"cost":cost,"phase0_cagr":p.cagr,"phase0_dd":p.drawdown,"median_cagr":g.cagr.median(),
                     "median_dd":g.drawdown.median(),"n_dd20":int((g.drawdown>=-.20).sum()),
                     "joint_n":int(((g.drawdown>=-.2)&(g.cagr>=.225)).sum()),"capacity_excesses":int(g.capacity_excesses.sum())})
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    x=summary.query("name=='low_Q' and cost==1").iloc[0]
    stress=summary.query("name=='low_Q' and cost==2").iloc[0]
    gates={"fixed_return":bool(x.phase0_cagr>=.225),"fixed_dd":bool(x.phase0_dd>=-.2),"median_return":bool(x.median_cagr>=.225),
           "16_dd20":bool(x.n_dd20>=16),"capacity_all":bool(summary.capacity_excesses.eq(0).all()),
           "cost2_positive":bool(stress.phase0_cagr>0 and stress.median_cagr>0)}
    payload={"timestamp":datetime.now(timezone.utc).isoformat(),"gates":gates,"dev_pass":all(gates.values()),
             "control_replays":20,"fixed_candidate_runs":40,"new_candidate":1,"dev_end":dates[-1],
             "raw_amount_column_used":True,"included_pair_rows":available,"outside_range":outside,
             "score_observed_stock_days":int(coverage.score_observed.sum()),"requested_stock_days":int(coverage.candidates.sum()),
             "files_read":len(coverage),"observed_valid_minute_rows":int(coverage.included_rows.sum()),
             "source_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(OUT/"result.json",payload)
    display=summary.copy()
    for k in ["phase0_cagr","phase0_dd","median_cagr","median_dd"]:display[k]*=100
    note=f"""# 大幅价格变化分钟的成交均价与选股

2018—2022开发检验{'通过' if all(gates.values()) else '淘汰'}。低Q优先的固定起点年化{x.phase0_cagr:.2%}、回撤{abs(x.phase0_dd):.2%}，20起点年化中位{x.median_cagr:.2%}、回撤中位{abs(x.median_dd):.2%}，{int(x.n_dd20)}个起点回撤在20%以内，同时满足22.5%年化和20%回撤的有{int(x.joint_n)}个。

{display.to_markdown(index=False,floatfmt='.2f')}

表中收益与回撤按百分数显示，cost为成本倍数。以信号日实际分钟成交额和股数计算均价，比较高价格变化相对成交量分钟的成交均价与同日全部有效分钟均价。选中20%股数的最后一根分钟按所需比例分摊成交额。信号在T日收盘后已知，次日开盘按原10万元账户交易。指标无法识别交易者身份。

实际读取{len(coverage):,}份日分钟文件，候选股票日{int(coverage.candidates.sum()):,}个，其中{int(coverage.score_observed.sum()):,}个有至少200根合格分钟。原始单位检查用同一分钟成交额除以成交股数，与实际高低价比较。在可比的{available:,}根记录中，{outside:,}根（{outside/available:.3%}）超出高低价加减0.011元的容差，保留于数据质量统计。Q的比率对同一股票日内一致的单位倍率不敏感。原买入队列与重排后队列平均重合{coverage.top10_overlap.mean():.2f}/10只。对照20起点成交指纹一致。{DEFECTS} 退市股票全集不全，日线开盘成交仍是模拟。
"""
    (OUT/"结论.md").write_text(note,encoding="utf-8")
    print(summary.to_string(index=False))
    print(payload)


if __name__=="__main__":main()
