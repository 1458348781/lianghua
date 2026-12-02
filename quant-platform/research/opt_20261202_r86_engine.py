"""R86 concentration engines and frozen-input regression tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit

from research.opt_20261202_r79_engine import order
from research.opt_20261202_r85_engine import (
    ORDER_TRACE_SHAPE, STATE_COLUMNS, _record_order, _sell, run_r85_engine,
)
from research.target_return_research import load_execution, sell_quote_blocked, simulate


OUT = Path('reports/iter-v2/opt-20261202-r86')
CUTOFF = '2021-06-30'
INITIAL_CASH = 100_000.
ARMS = {
    'S12_B48': dict(slots=12, buffer=4, invvol_mode=False),
    'S8_B32': dict(slots=8, buffer=4, invvol_mode=False),
    'S8_B16': dict(slots=8, buffer=2, invvol_mode=False),
    'G12_C0': dict(slots=12, scan_limit=12, retention_rank=48, invvol_mode=False),
    'G12_SCAN': dict(slots=12, scan_limit=60, retention_rank=48, invvol_mode=False),
    'G8_B32': dict(slots=8, scan_limit=60, retention_rank=32, invvol_mode=False),
    'S8_INVVOL': dict(slots=8, buffer=4, invvol_mode=True),
    'G8_INVVOL': dict(slots=8, scan_limit=60, retention_rank=32, invvol_mode=True),
}
REJECTIONS = ('missing_quote', 'gap_or_sell_limit', 't_plus_1', 'capacity',
              'cash_or_lot', 'stock_budget')


@dataclass
class R86Result:
    returns: np.ndarray
    nav: np.ndarray
    ledger: np.ndarray
    held: np.ndarray
    units: np.ndarray
    marks: np.ndarray
    cash: np.ndarray
    diagnostics: pd.DataFrame
    orders: np.ndarray | None = None
    upstream_daily: np.ndarray | None = None
    upstream_state: np.ndarray | None = None
    upstream_turns: np.ndarray | None = None


def _inverse_row(std):
    positive = np.isfinite(std) & (std > 0.)
    if not positive.any():
        return np.ones(len(std))
    p10, median, p90 = np.percentile(std[positive], [10, 50, 90])
    sigma = np.full(len(std), median)
    sigma[positive] = np.clip(std[positive], p10, p90)
    # Median after clipping can differ for very small pools.
    sigma[~positive] = np.median(sigma[positive])
    return 1. / sigma


def compute_invvol(close, valid, start=None):
    """Return signal-day inverse volatility on the evaluation calendar."""
    close, valid = np.asarray(close), np.asarray(valid, dtype=bool)
    start = len(close) - len(valid) if start is None else start
    if (close.ndim != 2 or valid.ndim != 2 or close.shape[1] != valid.shape[1]
            or start < 0 or start + len(valid) > len(close)):
        raise ValueError('invalid close, valid or start alignment')
    first = max(0, start - 20)
    prices = close[first:start + len(valid)]
    returns = np.full(prices.shape, np.nan)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        returns[1:] = prices[1:] / prices[:-1] - 1.
    returns[1:][(prices[1:] <= 0.) | (prices[:-1] <= 0.)] = np.nan
    returns[~np.isfinite(returns)] = np.nan
    std = pd.DataFrame(returns).rolling(20, min_periods=20).std(ddof=1).to_numpy()
    result = np.zeros(valid.shape)
    for t, pool in enumerate(valid):
        result[t, pool] = _inverse_row(std[start - first + t, pool])
    return result


def _diagnostics(lo, nav, cash, held, ledger, slots, rejects, exposure=None):
    daily = pd.DataFrame(rejects, columns=REJECTIONS, index=pd.RangeIndex(lo, lo + len(nav)))
    daily.index.name = 'day'
    daily['stock_weight'] = exposure
    daily['cash_weight'] = cash / nav
    daily['open_slots'] = (held[:, :slots] < 0).sum(axis=1)
    day = ledger[:, 0].astype(np.intp) - lo
    buying = ledger[:, 2] == 1
    value = ledger[:, 3] * ledger[:, 4]
    daily['buy_value'] = np.bincount(day[buying], value[buying], minlength=len(nav))
    daily['sell_value'] = np.bincount(day[~buying], value[~buying], minlength=len(nav))
    daily['fees'] = np.bincount(day, ledger[:, 6], minlength=len(nav))
    daily['two_way_value'] = daily['buy_value'] + daily['sell_value']
    return daily


def _stock_reference(args, lo, hi, slots, buffer, mult, cash_start, *, final_open=False):
    return simulate(*args, lo, hi, slots, 20, 0, buffer, mult, cash_start, True, False, 0.,
                    staggered_slot_groups=4, enforce_daily_capacity=True,
                    allow_final_open=final_open)


@njit(cache=True)
def _stock_ledger(op, cl, raw, pre, am, vol, ranks, orders, lo, hi, slots, buffer,
                  mult, cash_start, allow_final_open, nav, ledger):
    """Restore slot state from fills and recover the legacy engine's order attempts."""
    days = hi - lo
    daily_held = np.empty((days, slots), np.int32)
    daily_units, daily_marks, daily_cash = np.empty((days, slots)), np.empty((days, slots)), np.empty(days)
    rejects = np.zeros((days, 6), np.int32)
    trace = np.full((days, *ORDER_TRACE_SHAPE), -1.)
    held, bought = np.full(slots, -1, np.int32), np.full(slots, -1, np.int32)
    units, marks, missing = np.zeros(slots), np.zeros(slots), np.zeros(slots, np.int32)
    used_shares, used_amount = np.zeros(op.shape[1]), np.zeros(op.shape[1])
    capacity_day = np.full(op.shape[1], -1, np.int32)
    commission, slip = .0003 * mult, .001 * mult
    cash, previous, cursor, floor = cash_start, cash_start, 0, False
    for i in range(days):
        t, s, due = lo + i, lo + i - 1, i % 20
        floor = floor or previous < cash_start * .5
        for j in range(slots):
            sid = held[j]
            if sid < 0 or not (floor or (due == j % 4 * 5 and ranks[s, sid] > slots * buffer)):
                continue
            p, r, pc = op[t, sid], raw[t, sid], pre[t, sid]
            stage = 3.
            if bought[j] >= t:
                rejects[i, 2] += 1
                stage = 4.
            elif not (np.isfinite(p) and p > 0 and np.isfinite(pc) and pc > 0):
                rejects[i, 0] += 1
                stage = 1.
            elif sell_quote_blocked(r, pc):
                rejects[i, 1] += 1
                stage = 5.
            wanted = units[j] * p / r if stage == 3. else 0.
            _record_order(trace[i, j], sid, j, wanted, True, stage)
            if stage != 3.:
                continue
            available = am[s, sid] * .005
            if not np.isfinite(available) or available <= 0:
                rejects[i, 3] += 1
                continue
            capacity_day[sid] = t
            used_shares[sid], used_amount[sid] = 0., 0.
            remaining_shares = vol[s, sid] * .005
            if not np.isfinite(remaining_shares) or remaining_shares <= 0:
                rejects[i, 3] += 1
                continue
            # The sell ledger stores raw shares, which cannot always be inverted
            # exactly. Recover the original adjusted quantity with the same lot math.
            quantity_limit = min(remaining_shares, available / (r * (1 - slip)))
            qty = min(units[j], available / p, max(0., quantity_limit) * r / p)
            if qty < units[j] * .999999:
                rejects[i, 3] += 1
                qty = np.floor(qty * p / r / 100) * 100 * r / p
            if qty <= 0:
                continue
            assert cursor < len(ledger)
            trade = ledger[cursor]
            assert trade[0] == t and trade[1] == sid and trade[2] == -1 and trade[3] == qty * p / r
            cash += trade[5]
            used_shares[sid] += trade[3]
            used_amount[sid] += qty * p * (1 - slip)
            units[j] -= qty
            if trade[9]:
                held[j], units[j] = -1, 0.
            cursor += 1

        if due % 5 == 0 and not floor and (t < hi - 1 or allow_final_open):
            equityopen = cash
            for j in range(slots):
                sid = held[j]
                if sid >= 0:
                    p = op[t, sid]
                    equityopen += units[j] * (p if np.isfinite(p) and p > 0 else marks[j])
            allocation = equityopen * .95 * (1. / slots)
            for rank in range(slots):
                sid = int(orders[s, rank])
                if sid < 0 or np.any(held == sid):
                    continue
                j = due // 5
                while j < slots and held[j] >= 0:
                    j += 4
                if j >= slots:
                    continue
                row = trace[i, 25 + rank]
                p, r, pc = op[t, sid], raw[t, sid], pre[t, sid]
                if not (np.isfinite(p) and p > 0 and np.isfinite(r) and r > 0 and np.isfinite(pc) and pc > 0):
                    rejects[i, 0] += 1
                    _record_order(row, sid, j, 0., False, 1.)
                    continue
                gap = r / pc - 1
                if gap < -.04 or gap > .04:
                    rejects[i, 1] += 1
                    _record_order(row, sid, j, 0., False, 5.)
                    continue
                affordable = min(allocation, cash / (1 + commission))
                available = am[s, sid] * .005
                share_limit = vol[s, sid] * .005
                if capacity_day[sid] == t:
                    available -= used_amount[sid]
                    share_limit -= used_shares[sid]
                budget = min(affordable, available)
                wanted = np.floor(affordable / (r * (1 + slip)) / 100) * 100
                _record_order(row, sid, j, wanted, False, 3. if wanted >= 100 else 2.)
                if not np.isfinite(share_limit) or not np.isfinite(budget) or budget <= 0:
                    rejects[i, 3 if not np.isfinite(share_limit) or available <= 0 else 4] += 1
                    continue
                shares = min(np.floor(budget / (r * (1 + slip)) / 100) * 100,
                             np.floor(share_limit / 100) * 100)
                if shares < 100:
                    rejects[i, 3 if wanted >= 100 else 4] += 1
                    continue
                value = shares * r * (1 + slip)
                if value + value * commission > cash + 1e-5:
                    rejects[i, 4] += 1
                    continue
                assert cursor < len(ledger)
                trade = ledger[cursor]
                assert trade[0] == t and trade[1] == sid and trade[2] == 1 and trade[3] == shares
                cash += trade[5]
                held[j], units[j], marks[j], bought[j], missing[j] = sid, shares * r / p, p, t, 0
                if capacity_day[sid] != t:
                    capacity_day[sid] = t
                    used_shares[sid], used_amount[sid] = 0., 0.
                used_shares[sid] += shares
                used_amount[sid] += value
                cursor += 1

        for j in range(slots):
            sid = held[j]
            if sid < 0:
                continue
            p = cl[t, sid]
            if np.isfinite(p) and p > 0:
                marks[j], missing[j] = p, 0
            else:
                missing[j] += 1
                if missing[j] > 60:
                    marks[j] = 0.
        daily_held[i], daily_units[i], daily_marks[i], daily_cash[i] = held, units, marks, cash
        previous = nav[i]
    assert cursor == len(ledger)
    return daily_held, daily_units, daily_marks, daily_cash, rejects, trace


def _stock_equal(args, lo, hi, slots, buffer, mult, cash_start, allow_final_open):
    ref = _stock_reference(args, lo, hi, slots, buffer, mult, cash_start, final_open=allow_final_open)
    returns, nav, exposure, turns, metrics, ledger, final_held, final_units, final_marks = ref[:9]
    held, units, marks, cash, rejects, trace = _stock_ledger(
        *args[:8], lo, hi, slots, buffer, mult, cash_start, allow_final_open, nav, ledger,
    )
    np.testing.assert_array_equal(held[-1], final_held)
    for actual, expected in ((units[-1], final_units), (marks[-1], final_marks), (cash[-1], metrics[9])):
        assert np.max(np.abs(actual - expected)) < 1e-9
    assert np.max(np.abs(cash + (units * marks).sum(axis=1) - nav)) < 1e-6
    daily = _diagnostics(lo, nav, cash, held, ledger, slots, rejects, exposure)
    return R86Result(returns, nav, ledger, held, units, marks, cash, daily, trace, upstream_turns=turns)


def _gold_reference(args, lo, hi, mult):
    weights = np.tile([.475, .475], (len(args[0]), 1))
    state = np.zeros((hi - lo, STATE_COLUMNS))
    orders = np.full((hi - lo, *ORDER_TRACE_SHAPE), -1.)
    returns, ledger, daily, cash = run_r85_engine(
        *args, weights, np.full(len(weights), 12), lo, hi, mult,
        state_trace=state, order_trace=orders,
    )
    return returns, ledger, daily, cash, state, orders


@njit(cache=True)
def _gold_inverse_entries(op, raw, pre, am, vol, orders, inv_sigma, t, s, slots, due, scan,
                          slot, slip, held, used_qty, used_value, names, targets, row):
    openings = np.flatnonzero(held[due // 5:slots:4] < 0) * 4 + due // 5
    if len(openings) == 0:
        return
    count, total = 0, 0.
    for sid in orders[s, :scan]:
        if sid < 0 or sid >= op.shape[1] - 1 or np.any(held == sid) or np.any(names == sid):
            continue
        p, r, ref = op[t, sid], raw[t, sid], pre[t, sid]
        if not (np.isfinite(p) and p > 0. and np.isfinite(r) and r > 0.
                and np.isfinite(ref) and ref > 0.):
            row[7] += 1
            continue
        if not (-.04 <= r / ref - 1 <= .04):
            row[8] += 1
            continue
        available_qty = vol[s, sid] * .005 - used_qty[sid]
        available_value = am[s, sid] * .005 - used_value[sid]
        if (not np.isfinite(available_qty) or not np.isfinite(available_value)
                or min(available_qty, available_value / (r * (1 + slip))) < 100.):
            row[10] += 1
            continue
        weight = inv_sigma[s, sid]
        assert np.isfinite(weight) and weight > 0.
        j = openings[count]
        names[j], targets[j] = sid, weight
        total += weight
        count += 1
        if count == len(openings):
            break
    for j in openings[:count]:
        targets[j] = min(len(openings) * slot * (targets[j] / total), 2. * slot)


@njit(cache=True)
def run_gold_param(op, cl, raw, pre, am, vol, ranks, orders, weights, slots, lo, hi, mult,
                   scan_limit=12, retention_rank=48, state_trace=None, order_trace=None,
                   inv_sigma=None, inverse_budget_blocks=None):
    """R85 fixed-slot execution, with scan depth and retention rank as parameters."""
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
    inverse_targets = np.zeros(slots)
    inverse_names = np.empty(slots, np.int32)
    cash, nav, nt = 100000., 100000., 0
    commission, tax, slip = .0003 * mult, .001 * mult, .001 * mult
    for t in range(lo, hi):
        s, i = t - 1, t - lo
        row = daily[i]
        trace_orders = i < len(order_trace)
        stock, metal = weights[i]
        k, due = slots, i % 20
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
                full = due == (j % 4) * 5 and ranks[s, sid] > retention_rank
                trim, budget = trim_stock and inv_sigma is None, slot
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
                                     used_qty, used_value, commission, tax, slip, row, False)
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
            if inv_sigma is not None and ix == 1 and due % 5 == 0:
                inverse_names[:], inverse_targets[:] = -1, 0.
                _gold_inverse_entries(op, raw, pre, am, vol, orders, inv_sigma, t, s, k,
                                      due, scan_limit, slot, slip, held, used_qty, used_value,
                                      inverse_names, inverse_targets, row)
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
                    if inv_sigma is not None or not stock_low or pending[j] or ranks[s, existing] > retention_rank:
                        continue
                    sid = existing
                elif inv_sigma is not None:
                    sid = inverse_names[j]
                    if sid < 0:
                        continue
                else:
                    if number >= k:
                        continue
                    sid = -1
                    while cursor < min(scan_limit, orders.shape[1]):
                        candidate = orders[s, cursor]
                        cursor += 1
                        if candidate >= 0 and not selected[candidate] and not np.any(held[:12] == candidate):
                            sid = candidate
                            selected[sid] = True
                            break
                    if sid < 0:
                        continue
                budget = slot
                if inv_sigma is not None:
                    stock_open = 0.
                    for slot_id in range(k):
                        name = held[slot_id]
                        if name >= 0:
                            opening = op[t, name]
                            stock_open += units[slot_id] * (opening if np.isfinite(opening) and opening > 0
                                                            else mark[slot_id])
                    stock_budget = max(0., stock * nav - stock_open)
                    if stock_budget <= 0.:
                        if inverse_budget_blocks is not None:
                            inverse_budget_blocks[i] += 1
                        continue
                    budget = min(inverse_targets[j], stock_budget)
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


def _gold_book(args, lo, hi, mult, slots, scan, retention, inv_sigma=None):
    days = hi - lo
    weights = np.tile([.475, .475], (days, 1))
    state = np.zeros((days, STATE_COLUMNS))
    orders = np.full((days, *ORDER_TRACE_SHAPE), -1.)
    budget_blocks = np.zeros(days, np.int32)
    returns, ledger, legacy, final_cash = run_gold_param(
        *args, weights, slots, lo, hi, mult, scan, retention, state, orders, inv_sigma, budget_blocks,
    )
    nav, cash = state[:, 0], state[:, 1]
    assert cash[-1] == final_cash
    ids = np.r_[0:slots, 12]
    held, units, marks = state[:, 2 + ids].astype(np.int32), state[:, 15 + ids], state[:, 28 + ids]
    rejects = np.column_stack((legacy[:, 7:11], legacy[:, 11] + legacy[:, 12], budget_blocks))
    daily = _diagnostics(lo, nav, cash, held, ledger, slots, rejects, legacy[:, 3])
    daily['sell_limit'] = legacy[:, 15]
    daily['cash_limited'], daily['below_one_lot'] = legacy[:, 11], legacy[:, 12]
    daily['gold_weight'] = legacy[:, 4]
    return R86Result(returns, nav, ledger, held, units, marks, cash, daily, orders, legacy, state)


def _lot(shares):
    return max(0., np.floor(shares / 100.) * 100.)


class _Account:
    def __init__(self, args, slots, mult, cash_start):
        self.op, self.cl, self.raw, self.pre, self.am, self.vol = args[:6]
        self.held = np.full(slots, -1, np.int32)
        self.units, self.marks, self.cost = np.zeros(slots), np.zeros(slots), np.zeros(slots)
        self.bought = np.full(slots, -1, np.int32)
        self.missing = np.zeros(slots, np.int32)
        self.proceeds = np.zeros(slots)
        self.cash = cash_start
        self.comm, self.tax, self.slip = .0003 * mult, .001 * mult, .001 * mult
        self.ledger = []

    def start_day(self, t, rejects, orders):
        self.t, self.s, self.rejects, self.orders = t, t - 1, rejects, orders
        self.used = {}
        self.sell_index, self.buy_index = 0, 25

    def trace(self, side, sid, j, qty, full, stage):
        i = self.sell_index if side == -1 else self.buy_index
        if i < (25 if side == -1 else 50):
            self.orders[i] = sid, j, qty, full, stage
            if side == -1:
                self.sell_index += 1
            else:
                self.buy_index += 1

    def value_at_open(self, j):
        sid = self.held[j]
        if sid < 0:
            return 0.
        opening = self.op[self.t, sid]
        return self.units[j] * (opening if np.isfinite(opening) and opening > 0. else self.marks[j])

    def quote(self, sid, buying):
        adj, raw, ref = (float(x[self.t, sid]) for x in (self.op, self.raw, self.pre))
        if not (np.isfinite(adj) and np.isfinite(raw) and np.isfinite(ref) and min(adj, raw, ref) > 0.):
            return adj, raw, 0.
        return adj, raw, raw * (1. + self.slip if buying else 1. - self.slip)

    def capacity(self, sid, price):
        amount, volume = float(self.am[self.s, sid]), float(self.vol[self.s, sid])
        if not (np.isfinite(amount) and np.isfinite(volume) and min(amount, volume) > 0.):
            return 0.
        qty, value = self.used.get(sid, (0., 0.))
        return max(0., min(.005 * volume - qty, (.005 * amount - value) / price))

    def buy_gate(self, sid, check_capacity=False):
        _, raw, price = self.quote(sid, True)
        if price == 0.:
            return 0
        ref = float(self.pre[self.t, sid])
        if raw < .96 * ref or raw > 1.04 * ref:
            return 1
        if check_capacity and self.capacity(sid, price) < 100.:
            return 3
        return -1

    def buy(self, j, sid, target, budget):
        adj, raw, price = self.quote(sid, True)
        if price == 0.:
            self.trace(1, sid, j, 0., False, 1)
            self.rejects[0] += 1
            return
        if budget <= 0.:
            self.rejects[5] += 1
            return
        gross = min(target, self.cash / (1. + self.comm), budget)
        wanted = _lot(gross / price)
        self.trace(1, sid, j, wanted, False, 3 if wanted >= 100. else 2)
        if wanted < 100.:
            self.rejects[4] += 1
            return
        reason = self.buy_gate(sid)
        if reason >= 0:
            self.rejects[reason] += 1
            return
        qty = min(wanted, _lot(self.capacity(sid, price)), _lot(self.cash / (price * (1. + self.comm))))
        if qty < wanted:
            self.rejects[3 if qty == _lot(self.capacity(sid, price)) else 4] += 1
        if qty < 100.:
            return
        value = qty * price
        fee = value * self.comm
        flow = -(value + fee)
        self.fill(j, sid, 1, qty, price, flow, fee, 0., 0.)
        self.marks[j], self.bought[j], self.missing[j] = adj, self.t, 0
        self.units[j] += qty * raw / adj
        self.cost[j] -= flow

    def sell(self, j):
        sid = self.held[j]
        adj, raw, price = self.quote(sid, False)
        if price == 0.:
            self.trace(-1, sid, j, 0., True, 1)
            self.rejects[0] += 1
            return
        position = self.units[j] * adj / raw
        if position <= 0.:
            return
        self.trace(-1, sid, j, position, True, 3)
        if self.t <= self.bought[j]:
            self.rejects[2] += 1
            return
        ref = float(self.pre[self.t, sid])
        if sell_quote_blocked(raw, ref):
            self.rejects[1] += 1
            return
        cap = self.capacity(sid, price)
        qty = position if cap >= position else _lot(cap)
        if cap < position:
            self.rejects[3] += 1
        if qty <= 0.:
            return
        value = qty * price
        fee = value * (self.comm + self.tax)
        flow = value - fee
        closed = qty >= position
        self.proceeds[j] += flow
        closed_return = self.proceeds[j] / self.cost[j] - 1. if closed and self.cost[j] else 0.
        self.fill(j, sid, -1, qty, price, flow, fee, closed_return, self.t - self.bought[j], closed)
        self.units[j] -= qty * raw / adj
        if closed:
            self.held[j] = -1
            self.units[j] = self.marks[j] = self.cost[j] = self.proceeds[j] = 0.
            self.bought[j], self.missing[j] = -1, 0

    def fill(self, j, sid, side, qty, price, flow, fee, closed_return, age, closed=False):
        qty_used, value_used = self.used.get(sid, (0., 0.))
        self.used[sid] = qty_used + qty, value_used + qty * price
        self.cash += flow
        self.held[j] = sid
        self.ledger.append((self.t, sid, side, qty, price, flow, fee, closed_return, age, float(closed)))

    def close(self):
        for j, sid in enumerate(self.held):
            if sid < 0 or self.units[j] <= 0.:
                continue
            price = self.cl[self.t, sid]
            if np.isfinite(price) and price > 0.:
                self.marks[j], self.missing[j] = price, 0
            else:
                self.missing[j] += 1
                if self.missing[j] > 60:
                    self.marks[j] = 0.
                    self.held[j], self.bought[j], self.missing[j] = -1, -1, 0
                    self.units[j] = self.cost[j] = self.proceeds[j] = 0.
        return self.units * self.marks


def _new_candidates(account, order, k_open, symbol_count):
    candidates = []
    unavailable = set(account.held)
    for sid in order:
        if len(candidates) == k_open:
            break
        if sid < 0 or sid >= symbol_count or sid in unavailable:
            continue
        reason = account.buy_gate(sid, check_capacity=True)
        if reason >= 0:
            account.rejects[reason] += 1
            continue
        candidates.append(sid)
        unavailable.add(sid)
    return candidates


def _inverse_targets(inv_sigma, s, candidates, k_open, slot):
    weights = np.asarray(inv_sigma[s, candidates], dtype=float)
    if not np.all(np.isfinite(weights) & (weights > 0.)):
        raise ValueError('a selected candidate has no positive signal-day inverse weight')
    return np.minimum((k_open * slot) * (weights / weights.sum()), 2. * slot)


def _concentration(args, lo, hi, mult, slots, retention, scan, inv_sigma, *, gold, cash_start,
                   allow_final_open=False):
    if gold:
        return _gold_book(args, lo, hi, mult, slots, scan, retention, inv_sigma)
    op, _, _, _, _, _, ranks, orders = args
    w = .95
    acc = _Account(args, slots, mult, cash_start)
    days, nslots = hi - lo, len(acc.held)
    held = np.empty((days, nslots), np.int32)
    units, marks = np.empty((days, nslots)), np.empty((days, nslots))
    nav, cash, returns = np.empty(days), np.empty(days), np.empty(days)
    stock_weight = np.empty(days)
    rejects = np.zeros((days, len(REJECTIONS)), np.int32)
    trace = np.full((days, *ORDER_TRACE_SHAPE), -1.)
    previous = cash_start
    for i, t in enumerate(range(lo, hi)):
        s = t - 1
        acc.start_day(t, rejects[i], trace[i])
        due = range(i % 20 // 5, slots, 4) if i % 5 == 0 else ()
        slot = w * previous / slots
        for j in due:
            sid = acc.held[j]
            if sid >= 0 and ranks[s, sid] > retention:
                acc.sell(j)

        if due and (t < hi - 1 or allow_final_open):
            openings = [j for j in due if acc.held[j] < 0]
            candidates = _new_candidates(acc, orders[s, :scan], len(openings), op.shape[1])
            if candidates:
                targets = _inverse_targets(inv_sigma, s, candidates, len(openings), slot)
                for j, sid, target in zip(openings, candidates, targets):
                    stock_open = sum(acc.value_at_open(k) for k in range(slots))
                    acc.buy(j, sid, target, max(0., w * previous - stock_open))
        value = acc.close()
        cash[i] = acc.cash
        nav[i] = cash[i] + value.sum()
        returns[i] = nav[i] / previous - 1.
        stock_weight[i] = value[:slots].sum() / nav[i]
        previous = nav[i]
        held[i], units[i], marks[i] = acc.held, acc.units, acc.marks

    ledger = np.asarray(acc.ledger, dtype=float).reshape(-1, 10)
    daily = _diagnostics(lo, nav, cash, held, ledger, slots, rejects, stock_weight)
    return R86Result(returns, nav, ledger, held, units, marks, cash, daily, trace)


def _check_inputs(ranks, lo, hi, invvol_mode, inv_sigma):
    if not 1 <= lo < hi <= len(ranks):
        raise ValueError('execution needs at least one preceding signal row and one trading day')
    if invvol_mode and (inv_sigma is None or np.shape(inv_sigma) != ranks.shape):
        raise ValueError('inv_sigma must align with the stock ranks')
    return np.asarray(inv_sigma) if invvol_mode else None


def run_stock_r86(op, cl, rawop, pre, amount20, volume20, ranks, orders, riskon, lo, hi,
                  cost_mult=1., *, slots=12, buffer=4, invvol_mode=False, inv_sigma=None,
                  cash_start=INITIAL_CASH, allow_final_open=False):
    if slots not in (12, 8) or buffer not in (4, 2):
        raise ValueError('unsupported stock slots or buffer')
    inv_sigma = _check_inputs(ranks, lo, hi, invvol_mode, inv_sigma)
    args = (op, cl, rawop, pre, amount20, volume20, ranks, orders)
    if not invvol_mode:
        return _stock_equal((*args, riskon), lo, hi, slots, buffer, cost_mult, cash_start, allow_final_open)
    return _concentration(args, lo, hi, cost_mult, slots, slots * buffer, orders.shape[1],
                          inv_sigma, gold=False, cash_start=cash_start, allow_final_open=allow_final_open)


def run_gold_r86(op, cl, raw, pre, am, vol, ranks, orders, lo, hi, mult=1., *,
                 slots=12, scan_limit=12, retention_rank=48, invvol_mode=False, inv_sigma=None):
    if slots not in (12, 8) or scan_limit not in (12, 60) or retention_rank not in (48, 32):
        raise ValueError('unsupported gold slots, scan or retention')
    inv_sigma = _check_inputs(ranks, lo, hi, invvol_mode, inv_sigma)
    args = (op, cl, raw, pre, am, vol, ranks, orders)
    if not invvol_mode:
        return _gold_book(args, lo, hi, mult, slots, scan_limit, retention_rank)
    return _concentration(args, lo, hi, mult, slots, retention_rank, scan_limit, inv_sigma,
                          gold=True, cash_start=INITIAL_CASH)


def _sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def freeze():
    paths = [OUT.parent / f'opt-20261202-{name.lower()}' / 'frozen.json' for name in ('R82', 'R85')]
    r82, r85 = (json.loads(p.read_text(encoding='utf-8')) for p in paths)
    if [r82['round'], r85['round']] != ['R82', 'R85']:
        raise ValueError('wrong upstream rounds')
    expected = dict(r82['sha256'])
    for name, digest in r85['sha256'].items():
        if name in expected and expected[name] != digest:
            raise ValueError(f'conflicting frozen identities: {name}')
        expected[name] = digest
    for name, digest in expected.items():
        if _sha256(name) != digest:
            raise ValueError(f'frozen input SHA-256 mismatch: {name}')

    gate = {
        'interval': r85['promotion']['interval'], 'cost_mult': 2., 'starts': 20,
        'audit': r85['promotion']['audit'], 'exact_prefix_cutoff': CUTOFF,
        'paired_baselines': {'stock': 'S12_B48', 'gold': 'G12_C0'},
        'sleeve_thresholds': {
            'stock': {'cagr_delta_median_min': .01, 'mdd_deepening_median_max': .02},
            'gold': {'cagr_delta_median_min': .005, 'mdd_deepening_median_max': .01},
        },
        'sharpe_delta_median_min': 0., 'cagr_win_starts_min': 14,
        'carried_cagr_delta_median_strictly_gt': 0.,
        'direct_predecessors': {'S8_B16': 'S8_B32', 'G8_B32': 'G12_SCAN'},
        'predecessor_cagr_delta_median_strictly_gt': 0.,
        'diagnostic_arms': ['S8_INVVOL', 'G8_INVVOL'],
    }
    registration = {
        'round': 'R86', 'signal': 'R77_A3_full', 'upstream_inputs': len(expected),
        'sha256': {p.as_posix(): _sha256(p) for p in [*paths, Path(__file__).resolve().relative_to(Path.cwd())]},
        'start_days': r82['start_days'], 'fees': r85['fees'], 'intervals': r85['intervals'],
        'stock_execution': r82['stock_execution'],
        'gold_execution': {**r85['execution'], 'engine': 'run_gold_param',
                           'stock_gold_cash': [.475, .475, .05],
                           'reviews': 'sell due ranks above retention_rank; keep due ranks at or below it; '
                                      'only due low-weight slots top up by lot; empty due slots assigned from '
                                      'top scan_limit excluding held/assigned names; failed buys do not retry the slot'},
        'arms': {name: {**settings, 'sleeve': 'stock' if name.startswith('S') else 'gold',
                       'role': 'diagnostic' if settings['invvol_mode'] else 'primary',
                       'retention_rank': settings.get('retention_rank', settings['slots'] * settings.get('buffer', 0))}
                 for name, settings in ARMS.items()},
        'invvol': {'window': 20, 'min_periods': 20, 'ddof': 1, 'winsor_percentiles': [10, 90],
                   'missing': 'winsorized positive median, or 1.0 when none', 'outside_pool': 0.,
                   'signal_row': 's = t - 1', 'per_slot_cap_multiple': 2.,
                   'allocation': 'k_open * w * previous NAV over eligible new names only',
                   'stock_budget': 'max(0, w * previous NAV - current stock open value)',
                   'stock_cash': 'cash / (1 + commission)', 'gold_cash': 'max(0, cash - .05 * previous NAV)',
                   'retained_slots': 'no top-up or trim', 'unused_allocation': 'cash'},
        'promotion': gate,
        'final_acceptance': r85['final_acceptance'],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'frozen.json').write_text(json.dumps(registration, indent=2) + '\n', encoding='utf-8')
    return registration


def _real_inputs():
    from research.opt_20261202_r80 import GOLD, install_gold

    meta, data = load_execution()
    start = meta['start']
    dates = np.asarray(meta['calendar'][start:])
    ranks = np.full(data['open'].shape, np.iinfo(np.int16).max, dtype=np.int16)
    orders = np.full((len(dates), 120), -1, dtype=np.int16)
    cache = OUT.parent / 'opt-20261202-r81/cache/R77_A3_full'
    for year in range(2018, 2026):
        with np.load(cache / f'prediction-{year}.npz') as pred:
            i = int(pred['boundary'])
            end = i + len(pred['ranks'])
            assert dates[i] == pred['first_prediction_date'].item()
            ranks[i:end], orders[i:end] = pred['ranks'], pred['orders']
    keys = ('open', 'close', 'raw_open', 'pre_close', 'amount20', 'volume20')
    stock = (*[data[key] for key in keys], ranks, orders, data['risk_on'])
    quotes = pd.read_csv(GOLD, float_precision='round_trip')
    _, gold_data = install_gold(meta, {**data, 'ranks': ranks, 'prediction_orders': orders},
                                dates, quotes[quotes.date <= dates[-1]])
    gold = (*[gold_data[key] for key in keys], ranks, orders)
    valid = np.load(OUT.parent / 'regularized-factor/cache/valid.npy', mmap_mode='r')
    close = np.load(OUT.parent / 'factor-census/cache/close.npy', mmap_mode='r')
    return stock, gold, close, valid, dates, start


def _audit(result, args, lo, w, slots, mult, initial_cash=INITIAL_CASH):
    op, cl, raw, pre, am, vol, _, _ = args[:8]
    gold = result.held.shape[1] > slots
    balances = initial_cash
    last_buy = {}
    used = {}
    previous = np.r_[initial_cash, result.nav[:-1]]
    for day, sid, side, qty, price, flow, fee, *_ in result.ledger:
        t, sid, i = int(day), int(sid), int(day) - lo
        assert qty > 0. and price > 0. and fee >= 0.
        q, value = used.get((t, sid), (0., 0.))
        q, value = q + qty, value + price * qty
        assert q <= .005 * float(vol[t - 1, sid]) + 1e-7
        assert value <= .005 * float(am[t - 1, sid]) + 1e-7
        used[t, sid] = q, value
        if side == 1:
            assert qty % 100. == 0.
            assert .96 * float(pre[t, sid]) <= float(raw[t, sid]) <= 1.04 * float(pre[t, sid])
            last_buy[sid] = t
            if not gold or sid != op.shape[1] - 1:
                assert qty * price <= 2. * w * previous[i] / slots + 1e-7
        else:
            assert last_buy[sid] < t
        assert abs(fee - qty * price * (.0003 * mult + (.001 * mult if side == -1 else 0.))) < 1e-8
        balances += flow
        assert balances >= -1e-8
    assert result.cash.min() >= 0.
    np.testing.assert_allclose(balances, result.cash[-1], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(result.cash + (result.units * result.marks).sum(axis=1), result.nav,
                               atol=1e-8, rtol=0.)


def _same(actual, expected):
    np.testing.assert_array_equal(actual, expected)


def _test():
    started = perf_counter()
    record = freeze()
    assert len(record['arms']) == 8
    print(f"frozen.json: 6 primary + 2 diagnostic arms, {record['upstream_inputs']} upstream hashes verified", flush=True)

    np.testing.assert_allclose(_inverse_row(np.array([1., 2., 3., 4., 100., np.nan, 0., -1.])),
                               1. / np.array([1.4, 2., 3., 4., 61.6, 3., 3., 3.]), rtol=0., atol=1e-15)
    _same(_inverse_row(np.array([np.nan, 0., -1.])), np.ones(3))
    simple = np.tile(np.arange(1., 23.)[:, None], (1, 3))
    simple[:, 1], simple[:, 2] = 10., np.nan
    pool = np.array([[True, True, False], [False, True, True]])
    synthetic = compute_invvol(simple, pool, start=20)
    assert synthetic[0, 0] == synthetic[0, 1] > 0. and synthetic[0, 2] == 0.
    _same(synthetic[1], [0., 1., 1.])
    print('inverse-vol winsorization, median fallback, equal fallback and pool mask: passed', flush=True)

    stock, gold, close, valid, dates, start = _real_inputs()
    cutoff = int(np.searchsorted(dates, CUTOFF, side='right'))
    sigma = compute_invvol(close, valid, start)
    short_sigma = compute_invvol(close[:start + cutoff], valid[:cutoff], start)
    _same(short_sigma, sigma[:cutoff])
    print(f'inverse-vol prefix through {CUTOFF}: max error 0.0', flush=True)

    lo, hi, fee = int(np.searchsorted(dates, '2018-01-02')), len(dates), 2.
    stock_ref = simulate(*stock, lo, hi, 12, 20, 0, 4, fee, INITIAL_CASH, True, False, 0.,
                         staggered_slot_groups=4, enforce_daily_capacity=True)
    s = run_stock_r86(*stock, lo, hi, fee, **ARMS['S12_B48'])
    for actual, expected in zip((s.returns, s.nav, s.ledger, s.held[-1], s.units[-1], s.marks[-1], s.cash[-1]),
                                (*stock_ref[:2], *stock_ref[5:9], stock_ref[4][9])):
        _same(actual, expected)
    daily_nav_error = float(np.max(np.abs(s.cash + (s.units * s.marks).sum(axis=1) - s.nav)))
    print('S12_B48 (k=0, fee=2.0): returns, NAV, ledger, final held/units/marks/cash max error 0.0, '
          f'daily NAV identity max error {daily_nav_error:.3g}', flush=True)

    g = run_gold_r86(*gold, lo, hi, fee, **ARMS['G12_C0'])
    gr, trades, daily, final_cash, state, orders = _gold_reference(gold, lo, hi, fee)
    for actual, expected in zip((g.returns, g.nav, g.ledger, g.orders, g.upstream_state, g.upstream_daily, g.cash[-1]),
                                (gr, state[:, 0], trades, orders, state, daily, final_cash)):
        _same(actual, expected)
    assert len(g.ledger) and (g.ledger[:, 1] == gold[0].shape[1] - 1).any()
    print('run_gold_param(12, 12, 48) vs run_r85_engine (k=0, fee=2.0): '
          'returns, ledger, daily, cash, state, orders max error 0.0', flush=True)

    for name, settings in ARMS.items():
        is_gold = name.startswith('G')
        engine, inputs = (run_gold_r86, gold) if is_gold else (run_stock_r86, stock)
        result = {'S12_B48': s, 'G12_C0': g}.get(name)
        if result is None:
            result = engine(*inputs, lo, hi, fee, **settings, inv_sigma=sigma)
        assert len(result.ledger)
        if settings['invvol_mode']:
            _audit(result, inputs, lo, .475 if is_gold else .95, settings['slots'], fee)
        prefix_flags = {} if is_gold else {'allow_final_open': True}
        short = engine(*(a[:cutoff] for a in inputs), lo, cutoff, fee, **settings,
                       inv_sigma=short_sigma, **prefix_flags)
        for field in ('returns', 'orders', 'held', 'units', 'marks', 'cash', 'nav'):
            _same(getattr(result, field)[:cutoff - lo], getattr(short, field))
        _same(result.ledger[result.ledger[:, 0] < cutoff], short.ledger)
    print(f'8 arms (k=0, fee=2.0), prefix through {CUTOFF}: '
          f'orders, fills, holdings, cash, NAV max error 0.0; {perf_counter() - started:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true')
    if parser.parse_args().test:
        _test()
    else:
        freeze()
