"""Replay a frozen cohort's buy budgets with single-clock versus 30-clock execution."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from research.common import read_json,write_json,digest
from research.target_return_research import load_execution,simulate
from research.p0_constants import DEFECTS

ROOT=Path("reports/iter-v2")
OUT=ROOT/"opening-slices-20261124"
DATA=Path("D:/BaiduNetdiskDownload/lianghua")
CLOCKS=[f"09:{m}:00" for m in range(30,60)]
ORIG=ROOT/"long-horizon/h20/cache"


def read_bars(day, date, names):
    path=DATA/date[:4]/(date.replace("-","")+".parquet")
    if not path.is_file():
        raise FileNotFoundError(path)
    symbols=sorted(names)
    frame=pq.read_table(path,columns=["code","trade_time","open","vol"],
                        filters=[("code","in",symbols),("trade_time","in",[date+" "+c for c in CLOCKS])],
                        use_threads=False).to_pandas(use_threads=False)
    if frame.duplicated(["code","trade_time"]).any():
        raise ValueError(f"Duplicate source bars on {date}")
    clock=frame.trade_time.str.slice(-5,-3).astype(int).to_numpy()-30
    ids=pd.Index(symbols).get_indexer(frame.code)
    price=np.full((len(symbols),30),np.nan)
    volume=np.zeros_like(price)
    price[ids,clock]=frame.open.to_numpy(float)
    v=frame.vol.to_numpy(float)
    volume[ids,clock]=np.where(np.isfinite(v)&(v>0),v,0.)
    source={"date":date,"queried_symbols":len(symbols),"bars":len(frame),
            "source_size":path.stat().st_size,"mtime_ns":path.stat().st_mtime_ns}
    return day, symbols, price, volume, source


def fill(parent, prices, volume, historical_lots, per_minute):
    wanted=parent["target_lots"]
    eligible=(np.isfinite(prices)&(prices>0)&(volume>0))
    matched=bool(np.isfinite(prices[0]) and abs(prices[0]-parent["daily_open"])<=max(.011,.001*parent["daily_open"]))
    band=(prices>=.96*parent["pre_close"])&(prices<=1.04*parent["pre_close"])
    due=np.diff((wanted*np.arange(31,dtype=np.int64))//30) if per_minute else np.r_[wanted,np.zeros(29,dtype=np.int64)]
    assert due.sum()==wanted
    if not matched:
        eligible[:]=False
    active=(eligible&band)
    fills=np.where(active,np.minimum(due,historical_lots),0)
    no_quote=int(due[~eligible].sum())
    outside_band=int(due[eligible&~band].sum())
    cap_loss=int((due[active]-fills[active]).sum())
    assert int(fills.sum())+no_quote+outside_band+cap_loss==wanted
    q=fills*100
    slipped_price=np.where(fills>0,prices*1.001,0.)
    values=q*slipped_price
    commission=values*.0003
    assert float((values+commission).sum())<=parent["reserved_cash"]+1e-7
    info={"shares":int(q.sum()),"cash":float((values+commission).sum()),"fee":float(commission.sum()),
          "notional":float(values.sum()),"missing_quote_lots":no_quote,"band_lots":outside_band,
          "capacity_lots":cap_loss,"matched_open":matched,"children_filled":int(np.count_nonzero(fills))}
    return info, due, fills


def prime():
    meta,a=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    lo=int(np.searchsorted(dates,"2018-01-01"))
    end=int(np.searchsorted(dates,"2023-01-01"))
    ranks=np.load(ORIG/"prediction-ranks.npy",mmap_mode="r")
    orders=np.load(ORIG/"orders.npy",mmap_mode="r")
    z=simulate(a["open"],a["close"],a["raw_open"],a["pre_close"],a["amount20"],a["volume20"],
               ranks,orders,np.ones(len(dates),bool),lo,end,10,20,0,4,1.,100000.,True,False)
    ref=pd.read_csv(ROOT/"asset-momentum-20261106/ledger.csv").query("trial_id == 0 and category == 'devphase'").iloc[0]
    identity=digest(np.round(z[5][:,:7],8).tolist())
    assert identity==ref.behavior_hash
    by_day=defaultdict(dict)
    requests=defaultdict(set)
    for row in z[5][z[5][:,2]>0]:
        day,sid=int(row[0]),int(row[1])
        symbol=meta["symbols"][sid]
        assert symbol not in by_day[day]
        opening=float(a["raw_open"][day,sid])
        pre=float(a["pre_close"][day,sid])
        reserve=float(-row[5])
        worst=pre*1.04*1.001
        quantity=int(row[3])
        max_lots=int(min(quantity//100,np.floor(reserve/(worst*1.0003*100)),
                         np.floor(float(a["volume20"][day-1,sid])*.005/100),
                         np.floor(float(a["amount20"][day-1,sid])*.005/(worst*100))))
        by_day[day][symbol]={"date":dates[day],"symbol":symbol,"daily_open":opening,"pre_close":pre,
                             "daily_shares":quantity,"reserved_cash":reserve,"target_lots":max_lots,
                             "target_open_value":max_lots*100*opening}
        for t in range(day-20,day+1):
            requests[t].add(symbol)
    return dates,by_day,requests,identity


def main():
    read_json(OUT/"frozen.json")
    dates, parents, requests, identity=prime()
    jobs=sorted(requests)
    source=[]
    results=[]
    children=[]
    volume_history={}
    def work(day):
        return read_bars(day,dates[day],requests[day])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for tick,(day,names,price,volume,metadata) in enumerate(pool.map(work,jobs)):
            source.append(metadata)
            index={name:i for i,name in enumerate(names)}
            for symbol,parent in parents.get(day,{}).items():
                # Every required preceding market day was requested for this symbol,
                # including those on which it had no prints (stored as zero).
                previous=np.stack([volume_history[d][symbol] for d in range(day-20,day)])
                caps=np.floor(previous.sum(axis=0)*(.05/(20*100))).astype(int)
                i=index[symbol]
                record=dict(parent)
                for mode in ["open","slices"]:
                    outcome,due,filled=fill(parent,price[i],volume[i],caps,mode=="slices")
                    record.update({mode+"_"+k:v for k,v in outcome.items()})
                    for minute in np.flatnonzero(due):
                        children.append({"mode":mode,"date":parent["date"],"symbol":symbol,"minute":CLOCKS[minute],
                                         "due_lots":int(due[minute]),"filled_lots":int(filled[minute]),
                                         "historic_cap_lots":int(caps[minute]),"raw_open":price[i,minute],
                                         "positive_print":bool(volume[i,minute]>0)})
                results.append(record)
            volume_history[day]={name:volume[j] for j,name in enumerate(names)}
            for expired in [d for d in volume_history if d<=day-20]:
                del volume_history[expired]
            if tick%200==0:
                print("loaded",tick+1,"/",len(jobs),"days",flush=True)
    frame=pd.DataFrame(results)
    frame.to_csv(OUT/"parent-orders.csv",index=False)
    pd.DataFrame(children).to_csv(OUT/"child-orders.csv",index=False)
    pd.DataFrame(source).to_csv(OUT/"data-coverage.csv",index=False)
    for mode in ["slices","open"]:
        frame[mode+"_open_value"]=frame[mode+"_shares"]*frame.daily_open
    rows=[]
    for year,g in [*frame.groupby(frame.date.str[:4]),("全部",frame)]:
        target=int(g.target_lots.sum()*100)
        for mode in ["open","slices"]:
            done=int(g[mode+"_shares"].sum())
            marked=g[mode+"_open_value"].sum()
            rows.append({"year":year,"mode":mode,"parents":len(g),"target_shares":target,"filled_shares":done,
                         "fill_rate":done/target,"fill_rate_open_value":marked/g.target_open_value.sum(),
                         "missing_quote_shares":100*int(g[mode+"_missing_quote_lots"].sum()),"band_shares":100*int(g[mode+"_band_lots"].sum()),
                         "capacity_shares":100*int(g[mode+"_capacity_lots"].sum()),
                         "weighted_price_vs_slipped_open":g[mode+"_notional"].sum()/(1.001*marked)-1 if marked else None,
                         "fees_yuan":float(g[mode+"_fee"].sum())})
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"comparison.csv",index=False)
    import json
    final=summary[summary.year=="全部"].set_index("mode")
    delta=float(final.loc["slices","fill_rate"]-final.loc["open","fill_rate"])
    report={"reference_hash":identity,"new_wallet_returns_computed":False,"new_alpha_candidates":0,
            "num_parents":len(frame),"original_bought_shares":int(frame.daily_shares.sum()),"source_days":len(source),
            "parents_zero_after_budget":int(frame.target_lots.eq(0).sum()),
            "earliest":frame.date.min(),"latest":frame.date.max(),"prediction_passed":delta>=.10,
            "absolute_improvement":delta,"details":json.loads(final.to_json(orient="index")),
            "source_code_version":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(OUT/"result.json",report)
    f=final.loc["open"]
    k=final.loc["slices"]
    report_md=f"""# 首30分钟固定分单成交审计

2018—2022原模型固定起点的{len(frame)}笔买入父单在相同预算下，09:30一次下单成交计划股数的{f.fill_rate:.2%}，固定30分钟分单成交{k.fill_rate:.2%}，差额为{delta*100:+.2f}个百分点。预登记要求至少提高10个百分点，检验{'通过' if delta>=.10 else '未通过'}。按各父单日开盘金额加权，两个口径的覆盖率分别为{f.fill_rate_open_value:.2%}和{k.fill_rate_open_value:.2%}。

同一批原买单合计{frame.daily_shares.sum():,}股，按开盘即可确定的父单资金和参照昨收上浮4%的最坏成本保守折算为{int(f.target_shares):,}股。缩量中含整手约束，{int(frame.target_lots.eq(0).sum())}笔预算不足一手。09:30单点因历史同分钟容量少买{int(f.capacity_shares):,}股，分单因容量少买{int(k.capacity_shares):,}股。分单未成交另含缺报价或09:30价格源未对齐{int(k.missing_quote_shares):,}股、报价超出原带宽{int(k.band_shares):,}股。分单成交部分按股数与原开盘价加权，实际报价相对同标的原开盘报价变化{k.weighted_price_vs_slipped_open:.3%}。成交两侧股票与数量可能不同，单纯对比总成交均价会混入样本结构差异。

原账户交易规则决定哪些股票有资金和仓位可以买入。我们对这些已经准入的买单逐单固定预留预算，两个口径不向其他子单调拨未成交的余额。该方法回答已计划买单能买到多少。后续真实持仓、卖出与新订单会随实际成交而变，未计算该方案收益、风险或年化。市场参与率取前20个市场日同一分钟历史股数均值5%，当分钟开盘成交记录只用作成交存在性的依据；历史参与率和开盘打印并不证明排队可成交。每份按0.03%计买入佣金，买价包含0.1%滑点。全部年度、股数、拟成交价格和费用在comparison.csv和子单明细。

{DEFECTS} 退市全集不完整。研究截止2022年，历史已用于其他研究。
"""
    (OUT/"结论.md").write_text(report_md,encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
