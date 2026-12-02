"""R91 causal allocation replay, specialized from the R88 execution loop."""

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / 'reports/iter-v2/opt-20261202-r91/cache'
CUTOFF = '2021-06-30'
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO))
os.environ.setdefault('NUMBA_CACHE_DIR', str(CACHE / 'numba'))

import numpy as np
from numba import njit

from research import opt_20261202_r87_engine as r87


@njit
def _simulate_dynamic(stock, etf, ranks, orders, splits, dividends, pay_days,
                      lo, hi, mult, targets_2d, reserve):
    days, stocks = hi - lo, stock[0].shape[1]
    held = np.full(15, -1, dtype=np.int32)
    for asset in range(3):
        held[12 + asset] = stocks + asset
    units, marks = np.zeros(15), np.zeros(15)
    bought = np.full(15, -1, dtype=np.int32)
    missing = np.zeros(12, dtype=np.int32)
    rotate = np.zeros(12, dtype=np.bool_)
    selected = np.zeros(stocks, dtype=np.bool_)
    used_qty, used_value = np.zeros(stocks + 3), np.zeros(stocks + 3)
    holdings = np.empty((days, 15), dtype=np.int32)
    unit_trace, mark_trace = np.empty((days, 15)), np.empty((days, 15))
    state, weights = np.empty((days, 4)), np.empty((days, 4))
    rebalances = np.zeros(days, dtype=np.bool_)
    due, actions = np.zeros((hi, 3)), np.empty((days * 9, 5))
    order_trace = np.empty((days * 30, len(r87.ORDER_COLUMNS)))
    ledger = np.empty((days * 30, 10))
    cash, nav, receivable = r87.INITIAL, r87.INITIAL, 0.
    commission, tax, slip = .0003 * mult, .001 * mult, .001 * mult
    fill_count, order_count, action_count = 0, 0, 0
    stock_actual = 0.

    for day in range(lo, hi):
        idx, prior = day - lo, day - 1
        phase = idx % 20
        target = targets_2d[day]
        rebalance = idx == 0 or np.any(np.abs(weights[idx - 1] - target) > .02)
        cash, receivable, action_count = r87._apply_actions(
            day, units, marks, splits, dividends, pay_days, due, cash, receivable, actions, action_count)
        used_qty[:], used_value[:], selected[:] = 0., 0., False
        cursor = 0
        rebalances[idx] = rebalance
        stock_budget, cash_reserve = target[0] * nav / 12., reserve * nav
        stock_low = stock_actual < target[0] - .02
        trim_stock = rebalance and stock_actual > target[0]
        for slot in range(12):
            sid = held[slot]
            rotate[slot] = sid >= 0 and phase == (slot % 4) * 5 and ranks[prior, sid] > 48

        for step in range(15):
            slot = 12 + step if step < 3 else step - 3
            sid = held[slot]
            if sid < 0 or units[slot] <= 0.:
                continue
            is_stock = slot < 12
            budget = stock_budget if is_stock else target[slot - 11] * nav
            full = rotate[slot] if is_stock else budget == 0.
            if not (full or (trim_stock if is_stock else rebalance)):
                continue
            op, raw, pre, amount, volume = r87._quote(stock, etf, day, sid, slot)
            valid = np.isfinite(op) and op > 0. and np.isfinite(raw) and raw > 0.
            reference = op if valid else marks[slot]
            allocation = max(0., units[slot] * reference - (0. if full else budget))
            if allocation <= 0. and not full:
                continue
            sell_qty = 0.
            if valid:
                raw_held = units[slot] * (op / raw) if is_stock else units[slot]
                target_qty = r87._lots(budget / raw)
                full = full or target_qty == 0.
                sell_qty = raw_held if full else max(0., raw_held - target_qty)
            age = day - bought[slot]
            fill, price, fee, _ = r87._submit(
                day, sid, -1, slot, op, raw, pre, amount * .005 - used_value[sid],
                volume * .005 - used_qty[sid], allocation, sell_qty, full, age, cash, cash_reserve,
                commission, tax, slip, order_trace[order_count])
            order_count += 1
            if fill > 0.:
                used_qty[sid] += fill
                used_value[sid] += fill * price
                flow = fill * price - fee
                cash += flow
                units[slot] -= fill * (raw / op) if is_stock else fill
                complete = (full and fill == sell_qty) or units[slot] <= 1e-8
                if complete:
                    units[slot], marks[slot] = 0., 0.
                    if is_stock:
                        held[slot], rotate[slot] = -1, False
                ledger[fill_count] = (float(day), float(sid), -1., fill, price, flow, fee,
                                      float(slot), float(age), 1. if complete else 0.)
                fill_count += 1

        for step in range(27):
            slot = step + 12 if step < 3 else (step - 3) % 12
            existing = held[slot]
            if slot >= 12:
                if not rebalance or target[slot - 11] == 0.:
                    continue
                sid, budget = existing, target[slot - 11] * nav
            else:
                if (existing < 0) != (step < 15) or rotate[slot] or phase != (slot % 4) * 5:
                    continue
                budget = stock_budget
                if existing >= 0:
                    if bought[slot] == day or ranks[prior, existing] > 48 or not (
                            stock_low or (rebalance and stock_actual < target[0])):
                        continue
                    sid = existing
                else:
                    sid = -1
                    while cursor < min(12, orders.shape[1]):
                        candidate = orders[prior, cursor]
                        cursor += 1
                        if candidate >= 0 and not selected[candidate] and not np.any(held[:12] == candidate):
                            sid = candidate
                            break
                    if sid < 0:
                        continue
                    selected[sid] = True
            op, raw, pre, amount, volume = r87._quote(stock, etf, day, sid, slot)
            reference = op if np.isfinite(op) and op > 0. else marks[slot]
            allocation = budget - units[slot] * reference
            if allocation <= 0.:
                continue
            fill, price, fee, _ = r87._submit(
                day, sid, 1, slot, op, raw, pre, amount * .005 - used_value[sid],
                volume * .005 - used_qty[sid], allocation, 0., False, 0, cash, cash_reserve,
                commission, tax, slip, order_trace[order_count])
            order_count += 1
            if fill > 0.:
                used_qty[sid] += fill
                used_value[sid] += fill * price
                flow = -fill * price - fee
                cash += flow
                units[slot] += fill * (raw / op) if slot < 12 else fill
                held[slot], bought[slot], marks[slot] = sid, day, op
                if slot < 12:
                    missing[slot] = 0
                ledger[fill_count] = (float(day), float(sid), 1., fill, price, flow, fee, float(slot), 0., 0.)
                fill_count += 1

        values = np.zeros(4)
        for slot in range(15):
            sid = held[slot]
            if sid < 0 or units[slot] <= 0.:
                continue
            close = stock[1][day, sid] if slot < 12 else etf[1][day, slot - 12]
            if np.isfinite(close) and close > 0.:
                marks[slot] = close
                if slot < 12:
                    missing[slot] = 0
            elif slot < 12:
                missing[slot] += 1
                if missing[slot] > 60:
                    marks[slot] = 0.
            values[0 if slot < 12 else slot - 11] += units[slot] * marks[slot]
        equity = cash + receivable + np.sum(values)
        state[idx] = (equity / nav - 1., equity, cash, receivable)
        holdings[idx], unit_trace[idx], mark_trace[idx] = held, units, marks
        weights[idx] = values / equity
        stock_actual, nav = weights[idx, 0], equity
    return (state, ledger[:fill_count], holdings, unit_trace, mark_trace, order_trace[:order_count],
            actions[:action_count], weights, rebalances)


def run_volscale(universe, targets_2d, lo, hi, mult, reserve=.05):
    r87._validate_window(universe, lo, hi)
    targets = np.asarray(targets_2d)
    if (targets.shape != (len(universe.dates), 4) or targets.dtype != np.float64
            or not np.isfinite(targets).all() or (targets < 0.).any()
            or not np.isfinite(mult) or mult <= 0. or not 0. <= reserve < 1.):
        raise ValueError('Invalid VOLSCALE targets, fee multiplier or cash reserve')
    state, ledger, holdings, units, marks, orders, actions, weights, rebalance = _simulate_dynamic(
        universe.stock, universe.etf, universe.ranks, universe.orders, universe.splits,
        universe.dividends, universe.pay_days, lo, hi, float(mult), targets, reserve)
    returns, nav, cash, receivables = state.T
    return r87.Replay(returns, ledger, holdings, units, marks, cash, nav, receivables, orders, actions,
                      targets[lo:hi], weights, rebalance, r87._diagnostics(orders, lo, cash, nav, receivables))


def audit_dynamic(universe, result, lo, mult, reserve=.05):
    cash_error = r87._audit(universe, 'VOLSCALE', result, lo, mult)
    assert result.rebalance[0]
    np.testing.assert_array_equal(result.rebalance[1:], (np.abs(result.weights[:-1] - result.targets[1:]) > .02).any(1))
    if reserve != .05:
        buys = result.ledger[:, 2] == 1.
        fills = result.orders[result.orders[:, 5] > 0.]
        prior_nav = np.r_[r87.INITIAL, result.nav[:-1]]
        days = result.ledger[buys, 0].astype(int) - lo
        assert np.all(fills[buys, 12] + result.ledger[buys, 5] >= prior_nav[days] * reserve - 1e-8)
    return cash_error


def volscale_diagnostics(result, dates, rv20, lo):
    days = len(result.nav)
    window = slice(lo, lo + days)
    cash_ratio = result.cash / result.nav
    traded = np.sum(result.ledger[:, 3] * result.ledger[:, 4])
    daily = [(str(date), float(rv), *map(float, target[:3]), *map(float, actual[:3]), float(cash), float(nav))
             for date, rv, target, actual, cash, nav in zip(
                 dates[window], rv20[window], result.targets, result.weights, cash_ratio, result.nav)
             if str(date).startswith('2024-')]
    return dict(mean_cash_ratio=float(cash_ratio.mean()), annual_turnover=float(traded / 2 / result.nav.mean() * 252 / days),
                total_trade_fees=float(result.ledger[:, 6].sum()), daily_2024=daily)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', required=True)
    parser.parse_args()
    universe = r87.load_r87_universe()
    lo, hi = map(int, universe.dates.searchsorted(['2018-01-01', '2026-01-01']))
    static = np.tile([.95 / 3, .95 / 3, .95 / 3, 0.], (len(universe.dates), 1))
    baseline = r87.run_r87_arm(universe, 'E_EQ3', lo, hi, 2.)
    r87._test_prefix(baseline, run_volscale(universe, static, lo, hi, 2.), hi, 'E_EQ3')
    print('E_EQ3 static reproduction: all replay fields max error=0.0', flush=True)
    targets = np.load(CACHE / 'volscale_targets.npy', allow_pickle=False)
    rv20 = np.load(CACHE / 'volscale_rv20.npy', allow_pickle=False)
    result = run_volscale(universe, targets, lo, hi, 2.)
    cash_error = audit_dynamic(universe, result, lo, 2.)
    print(f'BASE + VOLSCALE 2x: audit violations=0; cash reconciliation error={cash_error:.3g}', flush=True)
    short = r87.load_r87_universe(cutoff=CUTOFF)
    cut = len(short.dates)
    assert short.dates[-1] == CUTOFF
    np.testing.assert_array_equal(short.dates, universe.dates[:cut])
    with np.load(CACHE / 'prefix-inputs/volscale_prefix.npz', allow_pickle=False) as prefix:
        assert prefix['cutoff'].item() == CUTOFF and prefix['cutoff_idx'].item() == cut
        np.testing.assert_array_equal(rv20[:cut], prefix['rv20'])
        truncated = run_volscale(short, prefix['targets'], lo, cut, 2.)
    r87._test_prefix(result, truncated, cut, 'VOLSCALE')
    diagnostics = volscale_diagnostics(result, universe.dates, rv20, lo)
    assert len(diagnostics['daily_2024']) == np.sum(np.char.startswith(universe.dates[lo:hi], '2024-'))
    print(f'VOLSCALE {CUTOFF} prefix: all replay fields max error=0.0', flush=True)
