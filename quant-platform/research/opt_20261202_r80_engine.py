"""Single-wallet R80 execution for all factorial arms and the gross shadow."""
import numpy as np
from numba import njit

from research.opt_20261202_r79_engine import order


@njit(cache=True)
def run_r80_engine(op, cl, raw, pre, am, vol, ranks, orders, weights, slots, lo, hi, mult):
    gold = op.shape[1] - 1
    held = np.full(13, -1, np.int32)
    held[12] = gold
    units = np.zeros(13)
    mark = np.zeros(13)
    bought = np.full(13, -1, np.int32)
    missing = np.zeros(13, np.int32)
    pending = np.zeros(12, np.bool_)
    ledger = np.zeros(((hi - lo) * 32, 10))
    returns = np.zeros(hi - lo)
    daily = np.zeros((hi - lo, 15))
    used_qty = np.zeros(op.shape[1])
    used_value = np.zeros(op.shape[1])
    selected = np.zeros(op.shape[1], np.bool_)
    cash = 100000.
    nav = cash
    nt = 0
    commission, tax, slip = .0003 * mult, .001 * mult, .001 * mult
    for t in range(lo, hi):
        s = t - 1
        i = t - lo
        row = daily[i]
        stock, metal = weights[i]
        k = slots[i]
        slot = stock * nav / k
        due = i % 20
        number = np.count_nonzero(held[:12] >= 0)
        stock_actual = np.sum(units[:12] * mark[:12]) / nav
        metal_actual = units[12] * mark[12] / nav
        stock_low = stock_actual < stock - .02
        metal_band = abs(metal_actual - metal) <= .02
        trim_stock = (stock_actual > stock + .02 or
                      (i > 0 and stock < weights[i - 1, 0] and stock_actual > stock))
        trim_metal = not metal_band or (i > 0 and metal < weights[i - 1, 1])
        row[0], row[1], row[2], row[13] = stock, metal, .05, k
        used_qty[:] = 0.
        used_value[:] = 0.
        selected[:] = False
        for j in range(k, 12):
            if held[j] >= 0:
                pending[j] = True
        # Outstanding forced exits first, then active slots in regular order, then gold.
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
                continue
            raw_held = units[j] * p / r
            target = np.floor(budget / (r * 100)) * 100
            full = full or target == 0
            wanted = raw_held if full else np.floor((raw_held - target + 1e-8) / 100) * 100
            age = t - bought[j]
            q, u, price, fee = order(op, raw, pre, am, vol, t, sid, -1, wanted, full, age,
                                     cash, used_qty, used_value, commission, tax, slip, row)
            if q <= 0:
                continue
            flow = q * price - fee
            cash += flow
            units[j] -= u
            complete = units[j] <= 1e-8
            if complete:
                units[j] = 0.
                if j < 12:
                    held[j] = -1
                    pending[j] = False
                    number -= 1
            ledger[nt] = np.array([t, sid, -1, q, price, flow, fee, j, age, complete])
            nt += 1
        # Gold first, then scheduled empty stock slots, then retained-slot top-ups.
        cursor = 0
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
                continue
            allocation = max(0., budget - units[j] * p)
            if allocation <= 0:
                continue
            lot_cost = 100 * r * (1 + slip)
            wanted = np.floor(allocation / lot_cost) * 100
            row[6] += allocation - wanted / 100 * lot_cost
            if wanted < 100:
                row[12] += 1
                continue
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
        nav = equity
    return returns, ledger[:nt], daily, cash


def shadow_signal(arrays, ranks, orders, start, end):
    days = end - start
    weights = np.tile([.95, 0.], (days, 1))
    slots = np.full(days, 12, dtype=np.int64)
    shadow = run_r80_engine(*arrays, ranks, orders, weights, slots, start, end, 0.)
    sigma = np.full(days, np.nan)
    weights = np.tile([.475, .475], (days, 1))
    stock = .475
    for i in range(60, days, 20):
        sigma[i] = np.std(shadow[0][i-60:i], ddof=1) * np.sqrt(252.)
        if np.isfinite(sigma[i]):
            proposed = np.clip(.12 / max(sigma[i], .0001), .30, .85)
            if abs(proposed - stock) >= .05:
                stock = proposed
        weights[i:i+20] = stock, .95-stock
    return shadow, sigma, weights


def targets(arm, variable):
    weights = variable if arm.startswith('VT12') else np.tile([.475, .475], (len(variable), 1))
    slots = (np.floor(12 * weights[:, 0] / .85).astype(np.int64) if arm.endswith('Kdyn')
             else np.full(len(weights), 12, dtype=np.int64))
    return weights, slots
