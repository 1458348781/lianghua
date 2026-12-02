"""Frozen R85 stock/gold execution and causal close-to-open defense signals."""
from pathlib import Path

import numpy as np
from numba import njit

from research.opt_20261202_r79_engine import order
from research.opt_20261202_r85_checks import d1_defense, d2_defense, defense_at_open, register, weights_from_defense

OUT = Path('reports/iter-v2/opt-20261202-r85')
STATE_COLUMNS = 79
ORDER_TRACE_SHAPE = (50, 5)


@njit(inline='always')
def _record_order(row, sid, slot, wanted, full, stage):
    row[0], row[1], row[2], row[3], row[4] = sid, slot, wanted, full, stage

@njit(cache=True)
def _sell(op, raw, pre, am, vol, t, sid, wanted, full, age, cash,
          used_qty, used_value, commission, tax, slip, row, allow_limit):
    p, r, pc = op[t, sid], raw[t, sid], pre[t, sid]
    limit = wanted > 0 and np.isfinite(pc) and pc > 0 and r <= pc * .952
    if not (allow_limit and limit):
        before = row[8]
        fill = order(op, raw, pre, am, vol, t, sid, -1, wanted, full, age, cash,
                     used_qty, used_value, commission, tax, slip, row)
        row[15] += row[8] - before
        return fill
    # The caller already checked the open quotes. Continue below R79's price gate.
    if age < 1:
        row[9] += 1
        return 0., 0., 0., 0.
    execution = r * (1 - slip)
    available_qty = vol[t-1, sid] * .005 - used_qty[sid]
    available_value = am[t-1, sid] * .005 - used_value[sid]
    cap = min(available_qty, available_value / execution)
    cap = max(0., cap) if np.isfinite(available_qty) and np.isfinite(available_value) else 0.
    quantity = wanted if full and cap >= wanted else min(wanted, np.floor(cap / 100) * 100)
    if quantity < wanted:
        row[10] += 1
    if quantity <= 0:
        return 0., 0., 0., 0.
    value = quantity * execution
    used_qty[sid] += quantity
    used_value[sid] += value
    return quantity, quantity * r / p, execution, value * (commission + tax)

@njit(cache=True)
def run_r85_engine(op, cl, raw, pre, am, vol, ranks, orders, weights, slots, lo, hi, mult,
                   allow_sell_limit_lo=-1, allow_sell_limit_hi=-1, state_trace=None, order_trace=None):
    # The optional order trace follows the execution loop order, sells before buys.
    # Stages: 0 no attempt, 1 missing quote, 2 below one lot, 3 submitted to the order gate.
    if order_trace is None:
        order_trace = np.empty((0, *ORDER_TRACE_SHAPE))
    held = np.full(13, -1, np.int32)
    gold = held[12] = op.shape[1] - 1
    units, mark = np.zeros(13), np.zeros(13)
    bought, missing = np.full(13, -1, np.int32), np.zeros(13, np.int32)
    pending = np.zeros(12, np.bool_)
    days = hi - lo
    returns, ledger, daily = np.zeros(days), np.zeros((days * 32, 10)), np.zeros((days, 16))
    used_qty, used_value = np.zeros(op.shape[1]), np.zeros(op.shape[1])
    selected = np.zeros(op.shape[1], np.bool_)
    cash, nav, nt = 100000., 100000., 0
    commission, tax, slip = .0003 * mult, .001 * mult, .001 * mult
    for t in range(lo, hi):
        s, i = t - 1, t - lo
        row = daily[i]
        trace_orders = i < len(order_trace)
        allow_sell_limit = allow_sell_limit_lo != -1 and allow_sell_limit_lo <= t < allow_sell_limit_hi
        stock, metal = weights[i]
        k, due = slots[i], i % 20
        slot = stock * nav / k
        number = np.count_nonzero(held[:12] >= 0)
        stock_actual = np.sum(units[:12] * mark[:12]) / nav
        metal_actual = units[12] * mark[12] / nav
        stock_low = stock_actual < stock - .02
        metal_band = abs(metal_actual - metal) <= .02
        trim_stock = (stock_actual > stock + .02 or
                      (i > 0 and stock < weights[i - 1, 0] and stock_actual > stock))
        trim_metal = not metal_band or (i > 0 and metal < weights[i - 1, 1])
        row[0], row[1], row[2], row[13] = stock, metal, .05, k
        used_qty[:], used_value[:] = 0., 0.
        selected[:], cursor = False, 0
        for j in range(k, 12):
            if held[j] >= 0:
                pending[j] = True
        for ix in range(25):
            j = 11 - ix if ix < 12 else ix - 12
            sid = held[j]
            if sid < 0 or units[j] <= 0:
                continue
            if ix < 12:
                if not pending[j]:
                    continue
                full, trim, budget = True, False, 0.
            elif j == 12:
                full, trim, budget = False, trim_metal, metal * nav
            else:
                if j >= k or pending[j]:
                    continue
                full = due == (j % 4) * 5 and ranks[s, sid] > 48
                trim, budget = trim_stock, slot
            p, r = op[t, sid], raw[t, sid]
            quote = np.isfinite(p) and p > 0 and np.isfinite(r) and r > 0
            reference = p if quote else mark[j]
            if not full and (not trim or units[j] * reference <= budget):
                continue
            if not quote:
                row[7] += 1
                if trace_orders:
                    _record_order(order_trace[i, ix], sid, j, 0., full, 1.)
                continue
            raw_held = units[j] * p / r
            target = np.floor(budget / (r * 100)) * 100
            full = full or target == 0
            wanted = raw_held if full else np.floor((raw_held - target + 1e-8) / 100) * 100
            age = t - bought[j]
            if trace_orders:
                _record_order(order_trace[i, ix], sid, j, wanted, full, 3.)
            q, u, price, fee = _sell(op, raw, pre, am, vol, t, sid, wanted, full, age, cash,
                                     used_qty, used_value, commission, tax, slip, row, allow_sell_limit)
            if q <= 0:
                continue
            flow = q * price - fee
            cash += flow
            units[j] -= u
            complete = units[j] <= 1e-8
            if complete:
                units[j] = 0.
                if j < 12:
                    held[j], pending[j] = -1, False
                    number -= 1
            ledger[nt] = np.array([t, sid, -1, q, price, flow, fee, j, age, complete])
            nt += 1
        for ix in range(1 + 2 * k):
            j = 12 if ix == 0 else (ix - 1) % k
            existing = held[j]
            if j == 12:
                metal_up = i > 0 and metal > weights[i - 1, 1]
                if (metal_band and not metal_up) or units[j] * mark[j] >= metal * nav:
                    continue
                sid, budget = gold, metal * nav
            else:
                if due != (j % 4) * 5 or (ix <= k and existing >= 0) or (ix > k and existing < 0):
                    continue
                if existing >= 0:
                    if not stock_low or pending[j] or ranks[s, existing] > 48:
                        continue
                    sid = existing
                else:
                    if number >= k:
                        continue
                    sid = -1
                    while cursor < min(12, orders.shape[1]):
                        candidate = orders[s, cursor]
                        cursor += 1
                        if candidate >= 0 and not selected[candidate] and not np.any(held[:12] == candidate):
                            sid = candidate
                            selected[sid] = True
                            break
                    if sid < 0:
                        continue
                budget = slot
            p, r = op[t, sid], raw[t, sid]
            if not (np.isfinite(p) and p > 0 and np.isfinite(r) and r > 0):
                if budget > units[j] * mark[j]:
                    row[7] += 1
                    if trace_orders:
                        _record_order(order_trace[i, 25 + ix], sid, j, 0., False, 1.)
                continue
            allocation = max(0., budget - units[j] * p)
            if allocation <= 0:
                continue
            lot_cost = 100 * r * (1 + slip)
            wanted = np.floor(allocation / lot_cost) * 100
            row[6] += allocation - wanted / 100 * lot_cost
            if wanted < 100:
                row[12] += 1
                if trace_orders:
                    _record_order(order_trace[i, 25 + ix], sid, j, wanted, False, 2.)
                continue
            if trace_orders:
                _record_order(order_trace[i, 25 + ix], sid, j, wanted, False, 3.)
            q, u, price, fee = order(op, raw, pre, am, vol, t, sid, 1, wanted, False, 0,
                                     cash - .05 * nav, used_qty, used_value, commission, tax, slip, row)
            if q <= 0:
                continue
            flow = -q * price - fee
            cash += flow
            if existing < 0:
                number += 1
            held[j], bought[j], mark[j], missing[j] = sid, t, p, 0
            units[j] += u
            ledger[nt] = np.array([t, sid, 1, q, price, flow, fee, j, 0, 0])
            nt += 1
        for j in range(13):
            sid = held[j]
            if sid < 0:
                continue
            p = cl[t, sid]
            if np.isfinite(p) and p > 0:
                mark[j], missing[j] = p, 0
            else:
                missing[j] += 1
                if missing[j] > 60:
                    mark[j] = 0.
        stocks = np.sum(units[:12] * mark[:12])
        metal_value = units[12] * mark[12]
        equity = cash + stocks + metal_value
        returns[i] = equity / nav - 1
        row[3], row[4], row[5], row[14] = stocks / equity, metal_value / equity, cash / equity, number
        if state_trace is not None:
            state_trace[i, 0], state_trace[i, 1] = equity, cash
            state_trace[i, 2:15] = held
            state_trace[i, 15:28] = units
            state_trace[i, 28:41] = mark
            state_trace[i, 41:54] = bought
            state_trace[i, 54:67] = missing
            state_trace[i, 67:79] = pending
        nav = equity
    return returns, ledger[:nt], daily, cash

def freeze():
    return register(OUT)

if __name__ == '__main__':
    from research.opt_20261202_r85_checks import main
    main(run_r85_engine, freeze)
