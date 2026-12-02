"""R79 candidate execution with open-only fills and daily order diagnostics."""
import numpy as np
from numba import njit


@njit(cache=True)
def order(op, raw, pre, am, vol, t, sid, side, wanted, full, age,
          cash, used_qty, used_value, commission, tax, slip, row):
    # Diagnostics columns: quote missing, gap/limit, T+1, capacity, cash.
    if wanted <= 0:
        return 0., 0., 0., 0.
    p, r, pc = op[t,sid], raw[t,sid], pre[t,sid]
    if not (np.isfinite(p) and p > 0 and np.isfinite(r) and r > 0 and np.isfinite(pc) and pc > 0):
        row[7] += 1
        return 0., 0., 0., 0.
    if (side < 0 and r <= pc*.952) or (side > 0 and not (-.04 <= r/pc-1 <= .04)):
        row[8] += 1
        return 0., 0., 0., 0.
    if side < 0 and age < 1:
        row[9] += 1
        return 0., 0., 0., 0.
    execution = r*(1+side*slip)
    available_qty = vol[t-1,sid]*.005-used_qty[sid]
    available_value = am[t-1,sid]*.005-used_value[sid]
    cap = min(available_qty, available_value/execution)
    cap = max(0., cap) if np.isfinite(available_qty) and np.isfinite(available_value) else 0.
    quantity = wanted if full and cap >= wanted else min(wanted, np.floor(cap/100)*100)
    if quantity < wanted:
        row[10] += 1
    if side > 0:
        affordable = np.floor(max(0.,cash)/(execution*(1+commission))/100)*100
        if quantity > affordable:
            row[11] += 1
            quantity = affordable
    if quantity <= 0:
        return 0., 0., 0., 0.
    value = quantity*execution
    fee = value*(commission+(tax if side < 0 else 0.))
    used_qty[sid] += quantity
    used_value[sid] += value
    return quantity, quantity*r/p, execution, fee


@njit(cache=True)
def run_candidate(op, cl, raw, pre, am, vol, ranks, orders, defense, lo, hi, mult,
                  fixed_stock=-1., fixed_gold=0.):
    gold = op.shape[1]-1
    held = np.full(13,-1,np.int32)
    held[12] = gold
    units = np.zeros(13)
    mark = np.zeros(13)
    bought = np.full(13,-1,np.int32)
    missing = np.zeros(13,np.int32)
    ledger = np.zeros(((hi-lo)*32,10))
    diagnostics = np.zeros((hi-lo,15))
    returns = np.zeros(hi-lo)
    cash = 100000.
    nav = cash
    nt = 0
    commission, tax, slip = .0003*mult, .001*mult, .001*mult
    for t in range(lo,hi):
        s = t-1
        row = diagnostics[t-lo]
        stock, metal = (.40,.55) if defense[t] else (.85,.10)
        if fixed_stock >= 0.:
            stock, metal = fixed_stock, fixed_gold
        k = int(np.floor(12*stock/.85))
        slot = stock*nav/k
        due = (t-lo)%20
        number = np.count_nonzero(held[:12] >= 0)
        in_band = abs(np.sum(units[:12]*mark[:12])/nav-stock) <= .02
        metal_band = abs(units[12]*mark[12]/nav-metal) <= .02
        down = (defense[t] and not defense[s]) or number > k
        row[0], row[1], row[2], row[13] = stock, metal, .05, k
        used_qty = np.zeros(op.shape[1])
        used_value = np.zeros(op.shape[1])
        exiting = np.zeros(12,np.bool_)
        snapshot = held[:12].copy()
        for j in range(13):
            sid = held[j]
            if sid < 0 or units[j] <= 0:
                continue
            p, r = op[t,sid], raw[t,sid]
            quote = np.isfinite(p) and p > 0 and np.isfinite(r) and r > 0
            reference = p if quote else mark[j]
            if j < 12:
                if down:
                    better = 0
                    for other in snapshot:
                        if other >= 0 and (ranks[s,other] < ranks[s,sid] or
                                              (ranks[s,other] == ranks[s,sid] and other < sid)):
                            better += 1
                    # Use a snapshot of the day's ordering before subtracting sales.
                    exiting[j] = better >= k
                exiting[j] = exiting[j] or (due == (j%4)*5 and ranks[s,sid] > 48)
                budget = slot
                trim = down and not in_band
            else:
                budget = metal*nav
                trim = not metal_band
            full = j < 12 and exiting[j]
            if not full and (not trim or units[j]*reference <= budget):
                continue
            if not quote:
                row[7] += 1
                continue
            raw_held = units[j]*p/r
            target = np.floor(budget/(r*100))*100
            wanted = raw_held if full else max(0.,raw_held-target)
            if target == 0:
                full = True
            elif not full:
                wanted = np.floor((wanted+1e-8)/100)*100
            q, u, price, fee = order(op,raw,pre,am,vol,t,sid,-1,wanted,full,t-bought[j],
                                      cash,used_qty,used_value,commission,tax,slip,row)
            if q <= 0:
                continue
            flow = q*price-fee
            cash += flow
            units[j] -= u
            complete = units[j] <= 1e-8
            if complete:
                units[j] = 0.
                if j < 12:
                    held[j] = -1
                    number -= 1
            ledger[nt] = np.array([t,sid,-1,q,price,flow,fee,0,t-bought[j],complete])
            nt += 1
        # Gold first, then scheduled empty stock slots, then retained-slot top-ups.
        cursor = 0
        selected = np.zeros(op.shape[1],np.bool_)
        for ix in range(25):
            j = 12 if ix == 0 else (ix-1)%12
            existing = held[j]
            if j == 12:
                if metal_band or units[j]*mark[j] >= metal*nav:
                    continue
                sid, budget = gold, metal*nav
            else:
                if due != (j%4)*5 or (ix <= 12 and existing >= 0) or (ix > 12 and existing < 0):
                    continue
                if existing >= 0:
                    if in_band or exiting[j] or ranks[s,existing] > 48:
                        continue
                    sid = existing
                else:
                    if number >= k:
                        continue
                    sid = -1
                    while cursor < min(12,orders.shape[1]):
                        candidate = orders[s,cursor]
                        cursor += 1
                        if candidate >= 0 and not selected[candidate] and not np.any(held[:12] == candidate):
                            sid = candidate
                            selected[sid] = True
                            break
                    if sid < 0:
                        continue
                budget = slot
            p, r = op[t,sid], raw[t,sid]
            if not (np.isfinite(p) and p > 0 and np.isfinite(r) and r > 0):
                if budget > units[j]*mark[j]:
                    row[7] += 1
                continue
            allocation = max(0.,budget-units[j]*p)
            if allocation <= 0:
                continue
            lot_cost = 100*r*(1+slip)
            wanted = np.floor(allocation/lot_cost)*100
            row[6] += allocation-wanted/100*lot_cost
            if wanted < 100:
                row[12] += 1
                continue
            q, u, price, fee = order(op,raw,pre,am,vol,t,sid,1,wanted,False,0,
                                      cash-.05*nav,used_qty,used_value,commission,tax,slip,row)
            if q <= 0:
                continue
            flow = -q*price-fee
            cash += flow
            if existing < 0:
                number += 1
            held[j], bought[j], mark[j], missing[j] = sid, t, p, 0
            units[j] += u
            ledger[nt] = np.array([t,sid,1,q,price,flow,fee,0,0,0])
            nt += 1
        for j in range(13):
            sid = held[j]
            if sid < 0:
                continue
            p = cl[t,sid]
            if np.isfinite(p) and p > 0:
                mark[j], missing[j] = p, 0
            else:
                missing[j] += 1
                if missing[j] > 60:
                    mark[j] = 0.
        stocks = np.sum(units[:12]*mark[:12])
        metal_value = units[12]*mark[12]
        equity = cash+stocks+metal_value
        returns[t-lo] = equity/nav-1
        row[3], row[4], row[5], row[14] = stocks/equity, metal_value/equity, cash/equity, number
        nav = equity
    return returns, ledger[:nt], diagnostics


