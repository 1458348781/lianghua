"""Fixed parent orders and 30 opening-minute slices for archived R28 #184."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from research.common import write_json
from research.concentration_opening_capacity import DATA, DEST, build_quotes, minute_ceiling
from research.replay_concentration_2026 import RANK_ARCHIVE
from research.target_return_research import load_execution, stats


def read_minutes(job):
    date, names, *offset = job
    if not names:
        return names, np.empty((0, 30)), np.empty((0, 30))
    second = bool(offset and offset[0] == 30)
    minutes = ([date + f" 10:{k:02d}:00" for k in range(30)] if second
               else [date + f" 09:{k:02d}:00" for k in range(30, 60)])
    source = pq.ParquetFile(DATA / date[:4] / (date.replace("-", "") + ".parquet"),
                            read_dictionary=["code", "trade_time"])
    rows = []
    for rid in range(source.num_row_groups):
        table = source.read_row_group(rid, columns=["code", "trade_time", "open", "vol"], use_threads=False)
        for b in table.to_batches():
            time, stock = b["trade_time"], b["code"]
            valid_times = pc.is_in(time.dictionary, value_set=pa.array(minutes))
            valid_stock = pc.is_in(stock.dictionary, value_set=pa.array(names))
            use = pc.and_(pc.take(valid_times, time.indices), pc.take(valid_stock, stock.indices))
            rows.append(b.filter(use))
    f = pa.Table.from_batches(rows).to_pandas().drop_duplicates()
    if f.duplicated(["code", "trade_time"]).any():
        raise ValueError("Conflicting market prints " + date)
    i = pd.Index(names).get_indexer(f.code)
    k = f.trade_time.astype(str).str[-5:-3].astype(int).to_numpy() - (0 if second else 30)
    price = np.full((len(names), 30), np.nan)
    vol = np.zeros_like(price)
    price[i, k] = f.open.to_numpy(float)
    v = f.vol.to_numpy(float)
    vol[i, k] = np.where((v > 0) & np.isfinite(v), v, 0.)
    return names, price, vol


def candidate_data(dates, symbols, orders, start, second=False):
    path = DEST / ("second-children-market.npz" if second else "opening-children-market.npz")
    if path.exists():
        with np.load(path) as a:
            np.testing.assert_array_equal(a["orders"], orders[:, :3])
            return a["price"], a["hist"], a["actual"]
    price = np.full((len(dates), 3, 30), np.nan)
    hist = np.zeros_like(price)
    actual = np.zeros_like(price)
    requests = [set() for _ in dates]
    for d in range(start, len(dates)):
        wanted = [symbols[s] for s in orders[d - 1, :3] if s >= 0]
        for t in range(d - 20, d + 1):
            requests[t].update(wanted)
    days = range(start-20, len(dates))
    history = deque(maxlen=20)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for d, (names, px, vol) in zip(days, pool.map(read_minutes, [(dates[i], sorted(requests[i]), 30 if second else 0) for i in days])):
            lookup = {s: i for i, s in enumerate(names)}
            if d >= start:
                for j, sid in enumerate(orders[d - 1, :3]):
                    if sid < 0:
                        continue
                    symbol = symbols[sid]
                    i = lookup[symbol]
                    price[d, j] = px[i]
                    actual[d, j] = vol[i]
                    hist[d, j] = np.mean([day_volume[symbol] for day_volume in history], axis=0)
            history.append({s: vol[i] for i, s in enumerate(names)})
            if (d - start + 20) % 250 == 0:
                print("children", dates[d], flush=True)
    np.savez_compressed(path, price=price, hist=hist, actual=actual, orders=orders[:, :3])
    return price, hist, actual


@dataclass
class Position:
    units: float
    mark: float
    bought: int
    missing: int = 0


def run_wallet(a, ranks, orders, opening_cap, opening_prints, opening_matched, children, lo, end, sliced,
               cost_multiplier=1.):
    child_px, child_hist, child_actual = children
    commission = .0003 * cost_multiplier
    stamp = slip = .001 * cost_multiplier
    weight = float(np.float32(.95)) / 3.
    cash = prior_nav = 100000.
    positions = {}
    floor = False
    daily, trades, parents = [], [], []
    for d in range(lo, end):
        signal = d - 1
        review = (d-lo) % 20 == 0
        floor |= prior_nav < 50000
        share_used, amount_used = {}, {}
        # Original engine iterates the three occupied slots. Track them explicitly.
        for slot, (sid, p) in sorted(list(positions.items())):
            if not review and not floor:
                continue
            adj, raw, pre, dvol, amount = (float(a[key][idx, sid]) for key, idx in
                         [("open",d), ("raw_open",d), ("pre_close",d), ("volume20",signal), ("amount20",signal)])
            if not np.isfinite(adj+raw+pre+dvol+amount) or min(adj,raw,pre,dvol,amount) <= 0 or raw <= pre*.952:
                continue
            sell_all = floor or (review and ranks[signal, sid] > 12)
            requested = p.units if sell_all else max(0., p.units-prior_nav*weight/adj)
            if requested <= 0:
                continue
            assert p.bought < d
            # Match legacy engine's evaluation order for whole-lot boundaries.
            remaining = min(.005*dvol, opening_cap[d, sid], .005*amount/(raw*(1-slip)))
            qty = min(requested, .005*amount/adj, max(0., remaining)*raw/adj)
            if qty < p.units*.999999:
                qty = np.floor(qty*adj/raw/100)*100*raw/adj
            if qty <= 0:
                continue
            shares = qty*adj/raw
            value = qty*adj*(1-slip)
            fee = value*commission + value*stamp
            cash += value-fee
            trades.append((d, sid, -1, 0, shares, raw*(1-slip), value-fee, fee, p.bought))
            share_used[sid], amount_used[sid] = shares, value
            p.units -= qty
            if p.units <= 1e-9:
                del positions[slot]
        if review and not floor:
            plans = []
            reserved_slots = set()
            available = cash
            for j, sid in enumerate(orders[signal, :3]):
                sid = int(sid)
                if sid < 0:
                    continue
                existing = next((slot for slot,(stock,_) in positions.items() if stock == sid), None)
                slot = existing
                if slot is None:
                    slot = next((k for k in range(3) if k not in positions and k not in reserved_slots), None)
                if slot is None:
                    continue
                adj = float(a["open"][d,sid])
                raw = float(a["raw_open"][d,sid])
                pre = float(a["pre_close"][d,sid])
                if not np.isfinite(raw+adj+pre) or min(raw,adj,pre)<=0 or raw/pre-1 < -.04 or raw/pre-1 > .04:
                    continue
                pos_units = 0. if existing is None else positions[slot][1].units
                alloc = max(0., prior_nav*weight-pos_units*adj)
                amount = float(a["amount20"][signal,sid])*.005 - amount_used.get(sid,0.)
                limit = float(a["volume20"][signal,sid])*.005 - share_used.get(sid,0.)
                if not np.isfinite(amount+limit) or min(amount,limit)<=0:
                    continue
                if sliced and (not opening_matched[d,sid] or opening_prints[d,sid]<=0):
                    continue
                maximum = (pre*1.04 if sliced else raw)*(1+slip)
                budget = min(alloc, available/(1+commission), amount)
                if not sliced:
                    limit = min(limit, opening_cap[d,sid]-share_used.get(sid,0.))
                lots = int(min(np.floor(budget/maximum/100), np.floor(limit/100)))
                if lots <= 0:
                    continue
                reserve = lots*100*maximum*(1+commission)
                available -= reserve
                reserved_slots.add(slot)
                plans.append((slot,sid,j,lots,raw,adj,pre,reserve))
            count = np.zeros(len(plans), dtype=int)
            spent = np.zeros(len(plans))
            rejected = np.zeros((len(plans),3), dtype=int)
            for k in range(30 if sliced else 1):
                for i,(slot,sid,j,lots,raw,adj,pre,reserve) in enumerate(plans):
                    due = lots*(k+1)//30 - lots*k//30 if sliced else lots
                    if not due:
                        continue
                    px = child_px[d,j,k] if sliced else raw
                    quantity = due*100
                    if sliced:
                        if not np.isfinite(px) or px<=0 or child_actual[d,j,k]<=0:
                            rejected[i,0] += due
                            continue
                        if not .96*pre <= px <= 1.04*pre:
                            rejected[i,1] += due
                            continue
                        limited = .05*min(child_hist[d,j,k],child_actual[d,j,k])
                        if k==0:
                            limited -= share_used.get(sid,0.)
                        fill_lots = min(due, max(0, int(limited//100)))
                        rejected[i,2] += due-fill_lots
                        quantity = fill_lots*100
                    if quantity <= 0:
                        continue
                    value = quantity*px*(1+slip)
                    fee = value*commission
                    cash -= value+fee
                    spent[i] += value+fee
                    count[i] += quantity
                    units = quantity*raw/adj
                    if slot not in positions:
                        positions[slot] = (sid, Position(0., adj, d))
                    p = positions[slot][1]
                    p.units += units
                    p.mark, p.bought, p.missing = px*adj/raw, d, 0
                    trades.append((d,sid,1,k,quantity,px*(1+slip),-value-fee,fee,d))
                    assert cash >= -1e-6 and spent[i] <= reserve + 1e-5
            for i,(slot,sid,j,lots,raw,adj,pre,reserve) in enumerate(plans):
                assert count[i] + 100*sum(rejected[i]) == lots*100
                parents.append((d,sid,lots*100,count[i],*list(100*rejected[i]),reserve,spent[i]))
        invested = 0.
        assert len(positions) <= 3
        for sid,p in positions.values():
            close = float(a["close"][d,sid])
            if np.isfinite(close) and close > 0:
                p.mark, p.missing = close, 0
            else:
                p.missing += 1
                if p.missing > 60:
                    p.mark = 0.
            invested += p.units*p.mark
        nav = cash+invested
        daily.append((d, nav, cash, invested/nav, len(positions)))
        prior_nav = nav
    return (pd.DataFrame(daily,columns=["day","nav","cash","exposure","holdings"]),
            pd.DataFrame(trades,columns=["day","sid","side","minute","quantity","price","cashflow","fee","bought"]),
            pd.DataFrame(parents,columns=["day","sid","planned","filled","missing","outside_band","quantity_cap","reserve","spend"]))


def audit(a, trades, nav, children, cap, orders, cost_multiplier=1.):
    slip = .001 * cost_multiplier
    cash = 100000. + trades.groupby("day").cashflow.sum().reindex(nav.day,fill_value=0.).cumsum()
    np.testing.assert_allclose(cash, nav.cash, rtol=0, atol=1e-6)
    assert (trades[trades.side.eq(1)].quantity%100).eq(0).all()
    assert trades.loc[trades.side.eq(-1),"bought"].lt(trades.loc[trades.side.eq(-1),"day"]).all()
    g = trades.assign(amount=trades.quantity*trades.price).groupby(["day","sid"])[["quantity","amount"]].sum()
    d,s = (t.to_numpy(int) for t in (g.index.get_level_values(0),g.index.get_level_values(1)))
    assert (g.quantity <= a["volume20"][d-1,s].astype(float)*.005+.01).all()
    assert (g.amount <= a["amount20"][d-1,s].astype(float)*.005+.01).all()
    by_clock = trades.groupby(["day","sid","minute"]).quantity.sum()
    _, history, actual = children
    for (d,s,k),qty in by_clock.items():
        if k==0:
            limit = cap[d,s]
        else:
            j = int(np.flatnonzero(orders[d-1,:3]==s)[0])
            limit = .05*min(history[d,j,k],actual[d,j,k])
        assert qty <= limit+.001
    units,marks,missing = {},{},{}
    trades_by_day = {d:g for d,g in trades.groupby("day")}
    for row in nav.itertuples(index=False):
        d=row.day
        if d in trades_by_day:
            for tr in trades_by_day[d].itertuples(index=False):
                sid=tr.sid
                factor=float(a["open"][d,sid])/float(a["raw_open"][d,sid])
                units[sid]=units.get(sid,0.)+tr.side*tr.quantity/factor
                if tr.side==1:
                    marks[sid]=tr.price/(1+slip)*factor
                    missing[sid]=0
                if abs(units[sid])<1e-8:
                    del units[sid]
        for sid in units:
            close=float(a["close"][d,sid])
            if np.isfinite(close) and close>0:
                marks[sid],missing[sid]=close,0
            else:
                missing[sid]+=1
                if missing[sid]>60:
                    marks[sid]=0.
        independent=float(cash.loc[d])+sum(q*marks[sid] for sid,q in units.items())
        np.testing.assert_allclose(independent,row.nav,rtol=0,atol=2e-5)


def main():
    assert (DEST/"三股分单预登记.md").is_file()
    meta,a = load_execution()
    dates=np.asarray(meta["calendar"][meta["start"]:])
    symbols=np.asarray(meta["symbols"])
    start = int(np.searchsorted(dates,"2018-01-01"))
    assert dates[-1]=="2025-12-31"
    ranks=np.load(RANK_ARCHIVE/"prediction-ranks.npy",mmap_mode="r")
    orders=np.load(RANK_ARCHIVE/"orders.npy",mmap_mode="r")
    vols,matched=build_quotes(dates,symbols,a["raw_open"],start)
    cap,_=minute_ceiling(vols,matched,start)
    children=candidate_data(dates,symbols,orders,start)
    rawpx,hist,actual=children
    d,j=np.where(orders[start-1:-1,:3]>=0)
    ids=orders[d+start-1,j]
    np.testing.assert_array_equal(actual[d+start,j,0],vols[d+start,ids])
    expected=np.where(matched[d+start,ids], .05*np.minimum(hist[d+start,j,0],actual[d+start,j,0]), 0.)
    np.testing.assert_allclose(expected,cap[d+start,ids],atol=1e-8)
    old=pd.read_parquet(DEST/"开盘执行逐日净值.parquet").query("mode == '开盘容量'")
    old_trades=pd.read_parquet(DEST/"开盘执行成交.parquet").query("mode == '开盘容量'")
    records,trades_out,parents_out,navs=[],[],[],[]
    for phase in range(20):
        for name,sliced in [("开盘单点",False),("30分钟分单",True)]:
            nav,trades,parents=run_wallet(a,ranks,orders,cap,vols,matched,children,start+phase,len(dates),sliced)
            if not sliced:
                ref=old[old.phase.eq(phase)].tail(len(nav))
                np.testing.assert_allclose(nav.nav,ref.nav,rtol=1e-10,atol=1e-4,err_msg=f"phase {phase}")
                reftr=old_trades[old_trades.phase.eq(phase)]
                np.testing.assert_array_equal(trades[["day","sid","side"]].to_numpy(),reftr[["day_index","symbol_index","side"]].to_numpy())
                np.testing.assert_allclose(trades[["quantity","cashflow"]].to_numpy(),reftr[["quantity","cashflow"]].to_numpy(),atol=1e-4,rtol=1e-10)
            audit(a,trades,nav,children,cap,orders)
            for f in (nav,trades,parents):
                f["date"]=dates[f.day]
                f["phase"],f["mode"]=phase,name
                if "sid" in f:
                    f["code"]=symbols[f.sid]
            navs.append(nav)
            trades_out.append(trades)
            parents_out.append(parents)
            ret=np.r_[np.zeros(phase),np.diff(np.r_[100000.,nav.nav])/np.r_[100000.,nav.nav.to_numpy()[:-1]]]
            for label,lo,hi in [("2018-2025","2018","2026"),("2018-2022","2018","2023"),
                                ("2023-2025","2023","2026"),("2025","2025","2026")]:
                mask=(dates[start:]>=lo)&(dates[start:]<hi)
                p=parents[parents.date.ge(lo)&parents.date.lt(hi)]
                records.append(dict(period=label,mode=name,phase=phase,
                    exposure=float(np.r_[np.zeros(phase),nav.exposure][mask].mean()),
                    parent_orders=len(p),requested=int(p.planned.sum()),filled=int(p.filled.sum()),
                    missing=int(p.missing.sum()),outside_band=int(p.outside_band.sum()),quantity_capped=int(p.quantity_cap.sum()),
                    **stats(ret[mask])))
        print("verified phase",phase,flush=True)
    rows=pd.DataFrame(records)
    rows.to_csv(DEST/"三股分单逐起点.csv",index=False,encoding="utf-8-sig")
    pd.concat(navs,ignore_index=True).to_parquet(DEST/"三股分单净值.parquet",index=False)
    alltr=pd.concat(trades_out,ignore_index=True)
    alltr.to_parquet(DEST/"三股分单逐笔.parquet",index=False)
    pd.concat(parents_out,ignore_index=True).to_parquet(DEST/"三股分单父单.parquet",index=False)
    summary=[]
    for (period,mode),g in rows.groupby(["period","mode"],sort=False):
        r=g[g.phase.eq(15)].iloc[0]
        summary.append(dict(period=period,mode=mode,median_cagr=g.cagr.median(),median_drawdown=g.drawdown.median(),
                median_exposure=g.exposure.median(),phases_dd15=int(g.drawdown.ge(-.15).sum()),
                phases_joint=int((g.drawdown.ge(-.15)&g.cagr.ge(.30)).sum()),aggregate_fill=g.filled.sum()/g.requested.sum(),
                phase15_cagr=r.cagr,phase15_total=r.total_return,phase15_dd=r.drawdown))
    result=pd.DataFrame(summary)
    result.to_csv(DEST/"三股分单汇总.csv",index=False,encoding="utf-8-sig")
    write_json(DEST/"三股分单核验.json",dict(phases=20,baseline_daily_nav_and_fills_reproduced=20,
      underlying_source_days=len(dates)-start+20,price_windows=30,positive_cash=True,daily_and_minute_capacity_pass=True,
      daily_equity_rebuilt_independently_from_fills=True,holding_limit=3,latest=dates[-1],regime2026_opened=False))
    print(result.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
