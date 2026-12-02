"""R83 quintile ordering, quota execution, and independent ledger reconstruction."""
import numpy as np
from numba import njit

from research.target_return_research import sell_quote_blocked


def quintiles(valid, liquidity, ranks):
    groups = np.full(valid.shape, -1, dtype=np.int8)
    within = np.full(valid.shape, 32767, dtype=np.int16)
    candidates = np.full((len(valid), 5, (valid.shape[1]+4)//5), -1, dtype=np.int16)
    for t in range(len(valid)):
        ids = np.flatnonzero(valid[t])
        if not np.isfinite(liquidity[t, ids]).all():
            raise RuntimeError(f'Nonfinite log_amount_20 in eligible pool at session {t}')
        split = np.array_split(ids[np.argsort(liquidity[t, ids], kind='stable')], 5)
        for g, group in enumerate(split):
            groups[t, group] = g
            scored = group[ranks[t, group] < 32767]
            scored = scored[np.argsort(ranks[t, scored], kind='stable')]
            within[t, scored] = np.arange(1, len(scored)+1)
            candidates[t, g, :len(scored)] = scored
    return groups, within, candidates


@njit(cache=True, nogil=True)
def quota(op, cl, raw, pre, amount, volume, groups, within, candidates, lo, hi, mult,
          allow_final_open=False):
    """The R82 stock-only settings with three explicitly assigned review slots."""
    n = hi-lo
    returns, nav, exposure, turnover = (np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
    held = np.full(12, -1, np.int32)
    bought = np.full(12, -1, np.int32)
    missing = np.zeros(12, np.int32)
    units, marks = np.zeros(12), np.zeros(12)
    entrycost, proceeds = np.zeros(12), np.zeros(12)
    used_shares, used_amount = np.zeros(op.shape[1]), np.zeros(op.shape[1])
    trades = np.zeros((n*6, 10))
    objectives = np.full((n, 3), -1, np.int8)
    trade_slot = np.full(n*6, -1, np.int8)
    nt = 0
    commission, tax, slip = .0003*mult, .001*mult, .001*mult
    cash = previous = 100000.
    floor = False
    for k in range(n):
        t, s = lo+k, lo+k-1
        if previous < 50000.:
            floor = True
        due = k % 5 == 0
        batch = k//5
        if due:
            for i in range(3):
                objectives[k, i] = (3*batch+i)%5
        used_shares[:] = 0.
        used_amount[:] = 0.
        for j in range(12):
            sid = held[j]
            if sid < 0 or bought[j] >= t:
                continue
            review = due and j%4 == batch%4
            if not floor and (not review or
                              (groups[s, sid] == objectives[k, j//4] and within[s, sid] <= 10)):
                continue
            p, rp, pc = op[t, sid], raw[t, sid], pre[t, sid]
            if not np.isfinite(p) or p <= 0 or not np.isfinite(pc) or pc <= 0 or sell_quote_blocked(rp, pc):
                continue
            available = amount[s, sid]*.005
            remaining = volume[s, sid]*.005-used_shares[sid]
            if not np.isfinite(available) or available <= 0 or not np.isfinite(remaining) or remaining <= 0:
                continue
            q = min(units[j], available/p,
                    max(0., min(remaining, (available-used_amount[sid])/(rp*(1-slip))))*rp/p)
            if q < units[j]*.999999:
                q = np.floor(q*p/rp/100)*100*rp/p
            if q <= 0:
                continue
            value = q*p*(1-slip)
            fee = max(value*commission, 0.)+value*tax
            used_shares[sid] += q*p/rp
            used_amount[sid] += value
            cash += value-fee
            proceeds[j] += value-fee
            units[j] -= q
            turnover[k] += q*p/max(previous, 1.)/2
            complete = units[j] <= 1e-9
            age = t-bought[j]
            closed_return = 0.
            if complete:
                closed_return = proceeds[j]/entrycost[j]-1
                held[j], units[j] = -1, 0.
            trades[nt] = np.array([t, sid, -1., q*p/rp, rp*(1-slip), value-fee, fee,
                                   closed_return, age, 1. if complete else 0.])
            trade_slot[nt] = j
            nt += 1
        opening_equity = cash
        for j in range(12):
            if held[j] >= 0:
                p = op[t, held[j]]
                opening_equity += units[j]*(p if np.isfinite(p) and p > 0 else marks[j])
        if due and not floor and (t < hi-1 or allow_final_open):
            for i in range(3):
                j = batch%4+4*i
                if held[j] >= 0:
                    continue
                for sid in candidates[s, objectives[k, i]]:
                    if sid < 0:
                        break
                    if np.any(held == sid):
                        continue
                    p, rp, pc = op[t, sid], raw[t, sid], pre[t, sid]
                    if not (np.isfinite(p) and np.isfinite(rp) and np.isfinite(pc) and min(p, rp, pc) > 0):
                        continue
                    gap = rp/pc-1
                    if gap < -.04 or gap > .04:
                        continue
                    budget = min(opening_equity*.95*(1./12), cash/(1+commission),
                                 amount[s, sid]*.005-used_amount[sid])
                    share_limit = volume[s, sid]*.005-used_shares[sid]
                    if not np.isfinite(budget) or budget <= 0 or not np.isfinite(share_limit):
                        continue
                    qty = min(np.floor(budget/(rp*(1+slip))/100)*100, np.floor(share_limit/100)*100)
                    if qty < 100:
                        continue
                    value = qty*rp*(1+slip)
                    fee = max(value*commission, 0.)
                    if value+fee > cash+1e-5:
                        continue
                    cash -= value+fee
                    used_shares[sid] += qty
                    used_amount[sid] += value
                    turnover[k] += value/max(previous, 1.)/2
                    held[j], bought[j], missing[j] = sid, t, 0
                    units[j], marks[j] = qty*rp/p, p
                    entrycost[j], proceeds[j] = value+fee, 0.
                    trades[nt] = np.array([t, sid, 1., qty, rp*(1+slip), -(value+fee), fee, 0., 0., 0.])
                    trade_slot[nt] = j
                    nt += 1
                    break
        invested = 0.
        for j in range(12):
            sid = held[j]
            if sid < 0:
                continue
            price = cl[t, sid]
            if np.isfinite(price) and price > 0:
                marks[j], missing[j] = price, 0
            else:
                missing[j] += 1
                if missing[j] > 60:
                    marks[j] = 0.
            invested += units[j]*marks[j]
        equity = cash+invested
        returns[k] = equity/previous-1 if previous > 0 else 0.
        nav[k], exposure[k], previous = equity, invested/max(equity, 1.), equity
    metrics = np.zeros(10)
    metrics[9] = cash
    return returns, nav, exposure, turnover, metrics, trades[:nt], objectives, trade_slot[:nt]


@njit(cache=True, nogil=True)
def reconcile(op, close, raw, groups, ledger, nav, lo):
    """Attribute each opening sell and close mark to the previous close's quintile."""
    cash = 100000.
    positions = np.full(12, -1, np.int32)
    units, marks, new_qty = np.zeros(12), np.zeros(12), np.zeros(12)
    missing = np.zeros(12, np.int32)
    weights = np.zeros((len(nav), 7))
    pnl = np.zeros((len(nav), 4, 6))
    books = np.zeros((len(nav), 5))
    j = 0
    previous_nav = cash
    for i in range(len(nav)):
        t = lo+i
        cash_before = cash
        new_qty[:] = 0.
        while j < len(ledger) and int(ledger[j, 0]) == t:
            _, sid_raw, side, qty, _, cashflow, fee, _, _, complete = ledger[j]
            sid = int(sid_raw)
            group = int(groups[t-1, sid]) % 6
            raw_notional = qty*raw[t, sid]
            adjusted = raw_notional/op[t, sid]
            pnl[i, 2, group] += -side*raw_notional-cashflow-fee
            pnl[i, 3, group] += fee
            cash += cashflow
            slot = -1
            for k in range(12):
                if positions[k] == sid:
                    slot = k
                    break
            if side < 0:
                if slot < 0:
                    raise ValueError('Sell ledger has no matching opening position')
                if complete:
                    adjusted = units[slot]
                pnl[i, 0, group] += adjusted*(op[t, sid]-marks[slot])
                units[slot] -= adjusted
                if complete:
                    positions[slot], units[slot] = -1, 0.
            else:
                if slot >= 0:
                    raise ValueError('Duplicate opening position')
                for k in range(12):
                    if positions[k] < 0:
                        slot = k
                        break
                if slot < 0:
                    raise ValueError('Ledger exceeds 12 slots')
                positions[slot], marks[slot], missing[slot] = sid, op[t, sid], 0
                units[slot], new_qty[slot] = adjusted, adjusted
            j += 1
        invested = 0.
        for slot in range(12):
            sid = positions[slot]
            if sid < 0:
                continue
            prior_mark = marks[slot]
            price = close[t, sid]
            if np.isfinite(price) and price > 0:
                marks[slot], missing[slot] = price, 0
            else:
                missing[slot] += 1
                if missing[slot] > 60:
                    marks[slot] = 0.
            group = int(groups[t-1, sid]) % 6
            pnl[i, 0, group] += (units[slot]-new_qty[slot])*(marks[slot]-prior_mark)
            pnl[i, 1, group] += new_qty[slot]*(marks[slot]-prior_mark)
            value = units[slot]*marks[slot]
            weights[i, int(groups[t, sid]) % 6] += value/nav[i]
            invested += value
        weights[i, 6] = cash/nav[i]
        explained = pnl[i, 0].sum()+pnl[i, 1].sum()-pnl[i, 2].sum()-pnl[i, 3].sum()
        books[i] = np.array([cash_before, cash, nav[i]-previous_nav,
                             nav[i]-previous_nav-explained, nav[i]-(cash+invested)])
        previous_nav = nav[i]
    return weights, pnl, books
