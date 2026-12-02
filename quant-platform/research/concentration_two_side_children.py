"""Fixed 30-minute sells and buys, releasing cash and slots as sells fill."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from research.common import write_json
from research.concentration_opening_capacity import DEST, build_quotes, minute_ceiling
from research.concentration_opening_children import Position, read_minutes
from research.replay_concentration_2026 import RANK_ARCHIVE
from research.target_return_research import load_execution, stats


def quotes(dates, symbols, orders, start):
    ids = np.unique(orders[start-1:, :3])
    ids = ids[ids >= 0]
    route = np.full(len(symbols), -1, dtype=int)
    route[ids] = np.arange(len(ids))
    folder=DEST/"two-side-minute-cache"
    folder.mkdir(exist_ok=True)
    prices=folder/"price.npy"
    caps=folder/"cap.npy"
    signature=folder/"ids.npy"
    if signature.is_file():
        np.testing.assert_array_equal(np.load(signature),ids)
        return route,np.load(prices,mmap_mode="r"),np.load(caps,mmap_mode="r")
    dims = (len(dates)-start,len(ids),30)
    px = np.lib.format.open_memmap(prices,mode="w+",dtype=float,shape=dims)
    cap = np.lib.format.open_memmap(caps,mode="w+",dtype=float,shape=dims)
    history=deque()
    total=np.zeros((len(ids),30))
    days=range(start-20,len(dates))
    names=list(symbols[ids])
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Do not materialize all dates from the feed in RAM.
        for b in range(days.start,days.stop,40):
            block=range(b,min(b+40,days.stop))
            for d,(_,price,vol) in zip(block,pool.map(read_minutes,[(dates[t],names) for t in block])):
                if d>=start:
                    px[d-start]=price
                    cap[d-start]=.05*np.minimum(total/20,vol)
                    total-=history.popleft()
                total+=vol
                history.append(vol)
            if (b-days.start)%240==0:
                print("sell prints",dates[b],flush=True)
    px.flush()
    cap.flush()
    np.save(signature,ids)
    return route,px,cap


def execute(a, ranks, orders, quotes_data, opening_prints, matched, start, phase, after_sales=None):
    route,prices,caps=quotes_data
    weight=float(np.float32(.95))/3
    positions={}
    cash=previous=100000.
    floor=False
    navs, fills, parents=[],[],[]
    for d in range(start+phase,len(orders)):
        s=d-1
        review=(d-start-phase)%20==0
        floor|=previous<50000
        plans=[]
        # Each plan has a signed side, frozen quantity and an optional exact
        # sell-all residual. Holdings and cash change only after a child fill.
        if review or floor:
            for sid,p in positions.items():
                op=float(a["raw_open"][d,sid]);adj=float(a["open"][d,sid]);pre=float(a["pre_close"][d,sid])
                if not np.isfinite(op+adj+pre) or min(op,adj,pre)<=0 or op<=.952*pre or not matched[d,sid] or opening_prints[d,sid]<=0:
                    continue
                full=floor or ranks[s,sid]>12
                units=p.units if full else max(0.,p.units-previous*weight/adj)
                raw=units*adj/op
                if raw<=0:
                    continue
                # Treat sub-cent-share numerical dust next to a board lot as
                # a single lot; the final full exit uses exact adjusted units.
                lots=int(np.floor((raw+.001)/100))
                tail=raw-lots*100 if full else 0.
                if lots>0 or tail>0:
                    plans.append((sid,-1,lots,tail,full,adj/op,pre))
            if review and not floor and after_sales is None:
                for raw_sid in orders[s,:3]:
                    sid=int(raw_sid)
                    if sid<0:continue
                    op=float(a["raw_open"][d,sid]);adj=float(a["open"][d,sid]);pre=float(a["pre_close"][d,sid])
                    if not np.isfinite(op+pre+adj) or min(op,pre,adj)<=0 or not -.04<=op/pre-1<=.04:
                        continue
                    if not matched[d,sid] or opening_prints[d,sid]<=0:continue
                    budget=previous*weight-(positions[sid].units*adj if sid in positions else 0.)
                    amount=float(a["amount20"][s,sid])*.005
                    vol=float(a["volume20"][s,sid])*.005
                    if not np.isfinite(amount+vol) or min(budget,amount,vol)<=0:continue
                    lots=int(min(np.floor(min(budget,amount)/(pre*1.04*1.001)/100),np.floor(vol/100)))
                    if lots:
                        plans.append((sid,1,lots,0.,False,adj/op,pre))
        used_daily={}
        accounting=np.zeros((len(plans),7))
        for k in range(30) if plans else ():
            used_clock={}
            for i,(sid,side,lots,tail,full,factor,pre) in enumerate(plans):
                planned=(lots*(k+1)//30-lots*k//30)*100+(tail if k==29 else 0.)
                if planned<=0:continue
                px=prices[d-start,route[sid],k]
                lim=caps[d-start,route[sid],k]-used_clock.get(sid,0.)
                if not np.isfinite(px) or px<=0:
                    accounting[i,1]+=planned
                    continue
                if (side<0 and px<=.952*pre) or (side>0 and not .96*pre<=px<=1.04*pre):
                    accounting[i,2]+=planned
                    continue
                if side>0 and sid not in positions and len(positions)>=3:
                    accounting[i,3]+=planned
                    continue
                used_sh,used_amt=used_daily.get(sid,(0.,0.))
                daily_sh=float(a["volume20"][s,sid])*.005-used_sh
                daily_amt=float(a["amount20"][s,sid])*.005-used_amt
                if not np.isfinite(daily_sh+daily_amt) or min(daily_sh,daily_amt)<=0:
                    accounting[i,4]+=planned
                    continue
                slipped=px*(1+.001*side)
                avail=min(daily_sh,daily_amt/slipped,lim)
                if side<0:
                    if sid not in positions:
                        # A prior tranche may have exhausted the last physical share.
                        accounting[i,4]+=planned
                        continue
                    p=positions[sid]
                    assert p.bought<d
                    current=p.units*factor
                    qty=min(current,planned,max(0.,avail))
                    # Small accounting residuals from share-adjustment ratios
                    # close exactly. Positive odd lots may only be sold in full.
                    if full and k==29 and planned+.001>=current and avail+1e-7>=current:
                        qty=current
                    else:
                        qty=100*np.floor((qty+1e-8)/100)
                    qty=max(0.,qty)
                else:
                    before_cash=100*np.floor(max(0.,min(planned,avail))/100)
                    qty=min(before_cash,100*np.floor(max(0.,cash)/(slipped*1.0003)/100))
                    accounting[i,5]+=before_cash-qty
                accounting[i,4]+=max(0.,planned-qty-(before_cash-qty if side>0 else 0.))
                if qty<=0:continue
                amount=qty*slipped
                fee=amount*(.0003+(.001 if side<0 else 0.))
                old_cash=cash
                cash-=side*amount+fee
                writeoff_raw=0.
                if side<0:
                    cashflow=amount-fee
                    p.units-=qty/factor
                    raw_remaining=p.units*factor
                    if 0 < raw_remaining < 1.:
                        # Adjusted units can imply a fractional physical share.
                        # No cash or capacity is assigned to clearing this dust.
                        writeoff_raw=raw_remaining
                        del positions[sid]
                    elif abs(p.units)<1e-8:
                        del positions[sid]
                    else:
                        assert p.units>0
                else:
                    cashflow=-amount-fee
                    if sid not in positions:positions[sid]=Position(0.,px*factor,d)
                    p=positions[sid]
                    p.units+=qty/factor
                    p.mark,p.bought,p.missing=px*factor,d,0
                used_clock[sid]=used_clock.get(sid,0.)+qty
                used_daily[sid]=(used_sh+qty,used_amt+amount)
                fills.append((d,k,sid,side,qty,slipped,cashflow,old_cash,cash,len(positions),writeoff_raw,writeoff_raw*px))
                accounting[i,0]+=qty
                assert cash>=-1e-6 and len(positions)<=3
        for i,(sid,side,lots,tail,full,factor,pre) in enumerate(plans):
            intended=lots*100+tail
            assert abs(intended-accounting[i,:6].sum())<.005
            parents.append((d,sid,side,full,intended,*accounting[i,:6]))
        if review and not floor and after_sales is not None:
            cash = after_sales(d, previous, cash, positions, used_daily, fills, parents)
        invested=0.
        for sid,p in positions.items():
            close=float(a["close"][d,sid])
            if close>0 and np.isfinite(close):
                p.mark,p.missing=close,0
            else:
                p.missing+=1
                if p.missing>60:p.mark=0.
            invested+=p.units*p.mark
        previous=cash+invested
        navs.append((d,previous,cash,invested/previous,len(positions)))
    return (pd.DataFrame(navs,columns=["day","nav","cash","exposure","holdings"]),
            pd.DataFrame(fills,columns=["day","minute","sid","side","quantity","price","cashflow","before_cash",
                                        "after_cash","holdings","writeoff_raw","writeoff_value"]),
            pd.DataFrame(parents,columns=["day","sid","side","full_exit","planned","filled","missing","outside_band","slot_limit","quantity_limit","cash_limit"]))


def audit(a,route,caps,start,nav,fills,late=None):
    by_clock=fills.groupby(["day","minute","sid"]).quantity.sum()
    day,k,sid=[by_clock.index.get_level_values(i).to_numpy(int) for i in range(3)]
    first=k<30
    assert (by_clock.to_numpy()[first] <= caps[day[first]-start,route[sid[first]],k[first]]+.001).all()
    if not first.all():
        late_caps,orders=late
        for (d,clock,s),qty in by_clock.iloc[np.flatnonzero(~first)].items():
            j=int(np.flatnonzero(orders[d-1,:3]==s)[0])
            assert qty<=late_caps[d,j,clock-30]+.001
    g=fills.assign(amt=fills.price*fills.quantity).groupby(["day","sid"])[["quantity","amt"]].sum()
    day,sid=[g.index.get_level_values(i).to_numpy(int) for i in range(2)]
    assert (g.quantity <= a["volume20"][day-1,sid].astype(float)*.005+.001).all()
    assert (g.amt <= a["amount20"][day-1,sid].astype(float)*.005+.001).all()
    groups={d:f for d,f in fills.groupby("day",sort=False)}
    units,marks,missing,bought={},{},{},{}
    cash=100000.
    for n in nav.itertuples(index=False):
        d=n.day
        if d in groups:
            for r in groups[d].itertuples(index=False):
                sid=r.sid
                factor=float(a["open"][d,sid])/float(a["raw_open"][d,sid])
                assert abs(cash-r.before_cash)<1e-5
                cash+=r.cashflow
                assert abs(cash-r.after_cash)<1e-5 and cash>=-1e-5
                if r.side<0:
                    assert bought[sid]<d and units[sid]*factor >=r.quantity-.001
                else:
                    assert r.quantity%100==0
                    bought[sid],marks[sid],missing[sid]=d,r.price/1.001*factor,0
                units[sid]=units.get(sid,0.)+r.side*r.quantity/factor
                if r.writeoff_raw>0:
                    assert r.side<0 and r.writeoff_raw<1
                    assert abs(units[sid]*factor-r.writeoff_raw)<1e-6
                    assert abs(r.writeoff_value-r.writeoff_raw*r.price/.999)<1e-7
                    units[sid]=0.
                if abs(units[sid])<1e-8:del units[sid]
                if r.side<0 and sid in units:assert units[sid]*factor>=1.-1e-6
                assert len(units)==r.holdings and len(units)<=3
        invested=0
        for sid,q in units.items():
            close=float(a["close"][d,sid])
            if np.isfinite(close) and close>0:marks[sid],missing[sid]=close,0
            else:
                missing[sid]+=1
                if missing[sid]>60:marks[sid]=0
            invested+=q*marks[sid]
        assert abs(cash+invested-n.nav)<2e-5


def main():
    assert (DEST/"三股买卖分单预登记.md").is_file()
    meta,a=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    assert dates[-1]=="2025-12-31"
    start=int(np.searchsorted(dates,"2018-01-01"))
    symbols=np.array(meta["symbols"])
    orders=np.load(RANK_ARCHIVE/"orders.npy",mmap_mode="r")
    ranks=np.load(RANK_ARCHIVE/"prediction-ranks.npy",mmap_mode="r")
    opening,matched=build_quotes(dates,symbols,a["raw_open"],start)
    opening_cap,_=minute_ceiling(opening,matched,start)
    route,prices,caps=quotes(dates,symbols,orders,start)
    eligible=np.flatnonzero(route>=0)
    sample=np.where(matched[start:,eligible],caps[:,route[eligible],0],0.)
    np.testing.assert_allclose(sample,opening_cap[start:,eligible],atol=1e-7)
    navs,trades,parents,rr=[],[],[],[]
    base=pd.read_parquet(DEST/"三股分单净值.parquet").query("mode=='30分钟分单'")
    base_trades=pd.read_parquet(DEST/"三股分单逐笔.parquet").query("mode=='30分钟分单'")
    for phase in range(20):
        bn=base[base.phase.eq(phase)]
        bt=base_trades[base_trades.phase.eq(phase)]
        audit_baseline_cash=100000+bt.groupby("day").cashflow.sum().reindex(bn.day,fill_value=0).cumsum()
        np.testing.assert_allclose(bn.cash,audit_baseline_cash,atol=1e-5,rtol=0)
        nav,t,parent=execute(a,ranks,orders,(route,prices,caps),opening,matched,start,phase)
        audit(a,route,caps,start,nav,t)
        for f in (nav,t,parent):
            f["date"],f["phase"]=dates[f.day],phase
            if "sid" in f:f["code"]=symbols[f.sid]
        navs.append(nav);trades.append(t);parents.append(parent)
        cash0=np.full(phase,100000.)
        nv=np.r_[100000.,cash0,nav.nav]
        ret=np.diff(nv)/nv[:-1]
        for label,lo,hi in [("2018-2025","2018","2026"),("2018-2022","2018","2023"),("2018-2024","2018","2025"),
                             ("2023-2025","2023","2026"),("2025","2025","2026")]:
            mask=(dates[start:]>=lo)&(dates[start:]<hi)
            record=dict(phase=phase,mode="买卖均分30分钟",period=label,exposure=float(np.r_[np.zeros(phase),nav.exposure][mask].mean()),**stats(ret[mask]))
            for side,key in [(1,"buy"),(-1,"sell")]:
                p=parent[parent.date.ge(lo)&parent.date.lt(hi)&parent.side.eq(side)]
                for c in ["planned","filled","missing","outside_band","slot_limit","quantity_limit","cash_limit"]:
                    record[key+"_"+c]=p[c].sum()
            rr.append(record)
        print("two-side audit",phase,flush=True)
    out=pd.DataFrame(rr)
    out.to_csv(DEST/"买卖分单逐起点.csv",index=False,encoding="utf-8-sig")
    summary=[]
    for period,g in out.groupby("period"):
        lo,hi={"2018-2025":("2018","2026"),"2018-2022":("2018","2023"),"2018-2024":("2018","2025"),
               "2023-2025":("2023","2026"),"2025":("2025","2026")}[period]
        control=[]
        for phase,z in base.groupby("phase"):
            nav=z.set_index("date").nav.reindex(dates[start:]).ffill().fillna(100000.)
            ret=nav.pct_change().fillna(nav.iloc[0]/100000.-1.)
            control.append(dict(phase=phase,**stats(ret[(ret.index>=lo)&(ret.index<hi)])))
        ref=pd.DataFrame(control).set_index("phase")
        g=g.set_index("phase")
        r=g.loc[15]
        row=dict(period=period,m_cagr=g.cagr.median(),m_dd=g.drawdown.median(),m_ret=g.total_return.median(),m_exp=g.exposure.median(),
                 both=(g.cagr.ge(.30)&g.drawdown.ge(-.15)).sum(),dd15=g.drawdown.ge(-.15).sum(),
                 better_ret=(g.cagr>ref.cagr).sum(),better_dd=(g.drawdown>ref.drawdown).sum(),
                 max_return=g.cagr.max(),least_dd=g.drawdown.max(),phase15_cagr=r.cagr,phase15_dd=r.drawdown,phase15_ret=r.total_return)
        row.update(g.filter(regex="^buy_|^sell_").sum().to_dict())
        summary.append(row)
    pd.DataFrame(summary).to_csv(DEST/"买卖分单汇总.csv",index=False,encoding="utf-8-sig")
    pd.concat(navs).to_parquet(DEST/"买卖分单逐日净值.parquet",index=False)
    executed=pd.concat(trades)
    executed.to_parquet(DEST/"买卖分单逐笔.parquet",index=False)
    dust=executed[executed.writeoff_raw.gt(0)]
    dust.to_csv(DEST/"买卖分单零股尾差.csv",index=False,encoding="utf-8-sig")
    pd.concat(parents).to_parquet(DEST/"买卖分单父单.parquet",index=False)
    write_json(DEST/"买卖分单核验.json",dict(phases=20,initial_cash=100000,buy_sell_match_sequentially=True,
        baseline_original_child_cash_verified=True,daily_nav_rebuilt=True,stocks_max_3=True,daily_and_clock_cap_checked=True,
        no_oversold_holdings=True,sub_share_residuals_written_off_no_cash=len(dust),
        dust_value=float(dust.writeoff_value.sum()),last=dates[-1],orders_and_markets_exclude_2026=True))
    print(out.groupby("period")[["cagr","drawdown","exposure"]].median(),flush=True)


if __name__=="__main__":
    main()
