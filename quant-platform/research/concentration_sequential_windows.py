"""After the sell window closes, allocate settled cash to the next 30 minutes."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from research.common import write_json
from research.concentration_opening_capacity import DATA, DEST, build_quotes
from research.concentration_opening_children import Position, candidate_data
from research.concentration_two_side_children import quotes, execute, audit
from research.replay_concentration_2026 import RANK_ARCHIVE
from research.target_return_research import load_execution, stats


def plan_buyer(a,orders,prints,matched,price,volume,limits):
    def run(d,previous,cash,positions,used_daily,fills,parents):
        s=d-1
        available_cash=cash
        available_slots=3-len(positions)
        schedule=[]
        for j,id_stock in enumerate(orders[s,:3]):
            sid=int(id_stock)
            if sid<0:continue
            existing=sid in positions
            if not existing and available_slots==0:continue
            raw=float(a["raw_open"][d,sid]);pre=float(a["pre_close"][d,sid]);adj=float(a["open"][d,sid])
            if not matched[d,sid] or prints[d,sid]<=0 or not np.isfinite(raw+pre+adj) or min(raw,pre,adj)<=0:continue
            if not -.04<=raw/pre-1<=.04:continue
            target=previous*float(np.float32(.95))/3.-(positions[sid].units*adj if existing else 0.)
            used_sh,used_amount=used_daily.get(sid,(0.,0.))
            remaining=float(a["volume20"][s,sid])*.005-used_sh
            budget=float(a["amount20"][s,sid])*.005-used_amount
            if not np.isfinite(remaining+budget) or min(remaining,budget,target,available_cash)<=0:continue
            worst=pre*1.04*1.001
            lots=int(min(np.floor(min(target,budget,available_cash/1.0003)/worst/100),np.floor(remaining/100)))
            if lots==0:continue
            reserve=lots*100*worst*1.0003
            available_cash-=reserve
            if not existing:available_slots-=1
            schedule.append((sid,j,lots,reserve,pre,adj/raw))
        assert available_cash>=-1e-6
        breakdown=np.zeros((len(schedule),6)); spent=np.zeros(len(schedule))
        for k in range(30):
            for i,(sid,j,lots,reserve,pre,factor) in enumerate(schedule):
                due=(lots*(k+1)//30-lots*k//30)*100
                if not due:continue
                px=price[d,j,k]
                if not np.isfinite(px) or px<=0 or volume[d,j,k]<=0:
                    breakdown[i,1]+=due
                    continue
                if not .96*pre<=px<=1.04*pre:
                    breakdown[i,2]+=due
                    continue
                slipped=px*1.001
                sofar_sh,sofar_amount=used_daily.get(sid,(0.,0.))
                cap=min(limits[d,j,k],float(a["volume20"][s,sid])*.005-sofar_sh,
                        (float(a["amount20"][s,sid])*.005-sofar_amount)/slipped)
                filled=100*int(np.floor(max(0.,min(cap,due))/100))
                breakdown[i,4]+=due-filled
                if not filled:continue
                amount=filled*slipped
                flow=-amount*1.0003
                old_cash=cash
                spent[i]-=flow
                cash+=flow
                assert spent[i]<=reserve+1e-5 and cash>=-1e-5
                used_daily[sid]=(sofar_sh+filled,sofar_amount+amount)
                if sid not in positions:positions[sid]=Position(0.,px*factor,d)
                p=positions[sid]
                p.units+=filled/factor
                p.mark,p.bought,p.missing=px*factor,d,0
                fills.append((d,30+k,sid,1,filled,slipped,flow,old_cash,cash,len(positions),0.,0.))
                breakdown[i,0]+=filled
        for i,(sid,j,lots,reserve,pre,factor) in enumerate(schedule):
            assert abs(lots*100-sum(breakdown[i]))<.001
            parents.append((d,sid,1,False,lots*100,*breakdown[i]))
        return cash
    return run


def check_coverage(dates,start,orders,prices,vol):
    calendar=dates[start:]
    complete=np.isfinite(prices[start:])&(vol[start:]>0)
    selected=orders[start-1:-1,:3]>=0
    rows=[]
    for n,day in enumerate(calendar):
        available=complete[n].any(axis=0)
        # If top-three candidates cannot confirm every minute, check all A
        # shares' source timestamps, to distinguish a missing file/market bar.
        if not available.all():
            path=DATA/day[:4]/(day.replace("-","")+".parquet")
            file=pq.ParquetFile(path,read_dictionary=["trade_time"])
            expected={day+f" 10:{k:02}:00" for k in range(30)}
            found=set()
            for r in range(file.num_row_groups):
                for batch in file.read_row_group(r,columns=["trade_time"],use_threads=False).to_batches():
                    stamp=batch["trade_time"]
                    unique=stamp.indices.unique().to_numpy(zero_copy_only=False)
                    dictionary=stamp.dictionary.to_pylist()
                    found.update(dictionary[i] for i in unique)
            missing=len(expected-found)
        else:missing=0
        rows.append((day,int(selected[n].sum()*30),int((complete[n]&selected[n,:,None]).sum()),missing))
    return pd.DataFrame(rows,columns=["date","candidate_minutes","candidate_positive_prints","missing_market_stamps"])


def main():
    assert (DEST/"先卖后买预登记.md").exists()
    meta,a=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    assert dates[-1]=="2025-12-31"
    symbols=np.array(meta["symbols"])
    start=int(np.searchsorted(dates,"2018-01-01"))
    ranks=np.load(RANK_ARCHIVE/"prediction-ranks.npy",mmap_mode="r")
    orders=np.load(RANK_ARCHIVE/"orders.npy",mmap_mode="r")
    opening,matched=build_quotes(dates,symbols,a["raw_open"],start)
    route,prices,caps=quotes(dates,symbols,orders,start)
    late_price,historical,vol=candidate_data(dates,symbols,orders,start,second=True)
    late_cap=.05*np.minimum(historical,vol)
    coverage=check_coverage(dates,start,orders,late_price,vol)
    coverage.to_csv(DEST/"先卖后买分钟覆盖.csv",index=False)
    callback=plan_buyer(a,orders,opening,matched,late_price,vol,late_cap)
    baseline=pd.read_parquet(DEST/"买卖分单逐日净值.parquet")
    old_trades=pd.read_parquet(DEST/"买卖分单逐笔.parquet")
    rows,navs,trades,parents=[],[],[],[]
    for phase in range(20):
        reference,ref_fills,_=execute(a,ranks,orders,(route,prices,caps),opening,matched,start,phase)
        z=old_trades[old_trades.phase.eq(phase)]
        np.testing.assert_array_equal(ref_fills[["day","minute","sid","side"]],z[["day","minute","sid","side"]])
        np.testing.assert_allclose(ref_fills[["cashflow","quantity"]],z[["cashflow","quantity"]],atol=1e-6,rtol=0)
        np.testing.assert_allclose(reference.nav,baseline.loc[baseline.phase.eq(phase),"nav"],atol=1e-6,rtol=0)
        nav,t,p=execute(a,ranks,orders,(route,prices,caps),opening,matched,start,phase,after_sales=callback)
        assert t.loc[t.side.eq(-1),"minute"].lt(30).all() and t.loc[t.side.eq(1),"minute"].ge(30).all()
        audit(a,route,caps,start,nav,t,(late_cap,orders))
        nv=np.r_[100000.,np.full(phase,100000.),nav.nav.to_numpy()]
        ret=np.diff(nv)/nv[:-1]
        for f in (nav,t,p):
            f["mode"],f["phase"],f["date"]="先卖后买",phase,dates[f.day]
            if "sid" in f:f["code"]=symbols[f.sid]
        for label,lo,hi in [("2018-2025","2018","2026"),("2018-2022","2018","2023"),("2018-2024","2018","2025"),
                             ("2023-2025","2023","2026"),("2025","2025","2026")]:
            act=(dates[start:]>=lo)&(dates[start:]<hi)
            r=dict(phase=phase,period=label,mode="先卖后买",exposure=np.r_[np.zeros(phase),nav.exposure][act].mean(),**stats(ret[act]))
            for side,tag in [(1,"buy"),(-1,"sell")]:
                g=p[p.side.eq(side)&p.date.ge(lo)&p.date.lt(hi)]
                for c in ["planned","filled","outside_band","quantity_limit","missing","slot_limit","cash_limit"]:
                    r[tag+"_"+c]=g[c].sum()
            rows.append(r)
        navs.append(nav);trades.append(t);parents.append(p)
        print("sequential audit",phase,flush=True)
    raw=pd.DataFrame(rows)
    raw.to_csv(DEST/"先卖后买逐起点.csv",index=False,encoding="utf-8-sig")
    pd.concat(navs).to_parquet(DEST/"先卖后买逐日净值.parquet",index=False)
    executed=pd.concat(trades)
    executed.to_parquet(DEST/"先卖后买逐笔.parquet",index=False)
    dust=executed[executed.writeoff_raw.gt(0)]
    dust.to_csv(DEST/"先卖后买零股尾差.csv",index=False,encoding="utf-8-sig")
    pd.concat(parents).to_parquet(DEST/"先卖后买父单.parquet",index=False)
    c=pd.read_csv(DEST/"买卖分单逐起点.csv")
    b=pd.read_csv(DEST/"三股分单逐起点.csv").query("mode=='30分钟分单'")
    if "2018-2024" not in set(b.period):
        b_nav=pd.read_parquet(DEST/"三股分单净值.parquet").query("mode=='30分钟分单'")
        older=[]
        for phase,g in b_nav.groupby("phase"):
            nav=g.set_index("date").nav.reindex(dates[start:]).ffill().fillna(100000.)
            ret=nav.pct_change().fillna(nav.iloc[0]/100000.-1.)
            older.append(dict(phase=phase,period="2018-2024",**stats(ret[ret.index<"2025"])))
        b=pd.concat([b,pd.DataFrame(older)])
    summary=[]
    for period,g in raw.groupby("period"):
        g=g.set_index("phase")
        row=dict(period=period,median_cagr=g.cagr.median(),median_drawdown=g.drawdown.median(),median_total=g.total_return.median(),
                 median_exposure=g.exposure.median(),max_cagr=g.cagr.max(),minimum_drawdown=g.drawdown.max(),
                 phases_dd15=g.drawdown.ge(-.15).sum(),joint=(g.drawdown.ge(-.15)&g.cagr.ge(.30)).sum(),
                 phase15_cagr=g.loc[15,"cagr"],phase15_dd=g.loc[15,"drawdown"],phase15_total=g.loc[15,"total_return"])
        for control,name in [(b,"B"),(c,"C")]:
            other=control[control.period.eq(period)].set_index("phase")
            row[name+"_higher_cagr"]=int((g.cagr>other.cagr).sum())
            row[name+"_lower_dd"]=int((g.drawdown>other.drawdown).sum())
        summary.append(row)
    out=pd.DataFrame(summary)
    out.to_csv(DEST/"先卖后买汇总.csv",index=False,encoding="utf-8-sig")
    write_json(DEST/"先卖后买核验.json",dict(phases=20,ref_C_trades_and_nav_exact=True,
        daily_nav_rebuilt=True,ordered_sell_then_buy_cash_and_inventory_checked=True,buy_and_sell_limits_verified=True,
        entire_market_missing_stamps=int(coverage.missing_market_stamps.sum()),observed=int(coverage.candidate_positive_prints.sum()),
        requested=int(coverage.candidate_minutes.sum()),sub_share_residuals_written_off_no_cash=len(dust),
        dust_value=float(dust.writeoff_value.sum()),latest=dates[-1]))
    print(out.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
