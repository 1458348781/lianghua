"""R88 frozen static allocations and pre-open stock substitutions."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from numba import njit

from . import opt_20261202_r87_engine as r87


OUT = Path('reports/iter-v2/opt-20261202-r88')
R87_OUT = OUT.with_name('opt-20261202-r87')
FROZEN_HASHES = {
    'frozen.json': '9eeafacb8b77e910057ba6246a94562c035f1e5a9447ab4fe7518634f6ac8118',
    'data/513100/quotes.csv': 'e175aa95b5951026f89b84371cc1bd1d51f8ca5557eef67e29c67135ecce63c4',
    'data/corporate-actions.json': 'f51ad651d953034fedecc0e57aa704134c789cbf93257af7f50850216708956c',
}
ARMS = {
    'E_EQ3': (('95/300', '95/300', '95/300', '0/1'), '5/100', False),
    'E_EQ3_AFFORD': (('95/300', '95/300', '95/300', '0/1'), '5/100', True),
    'E_EQ3_FULL': (('98/300', '98/300', '98/300', '0/1'), '2/100', True),
    'E_TILT_40': (('40/100', '29/100', '29/100', '0/1'), '2/100', True),
}
PERIOD = ('2018-01-01', '2025-12-31')
PREFIX_END = '2021-06-30'
SKIPPED_COLUMNS = ('day', 'slot', 'skipped_sid', 'skipped_rank', 'pre_close')
SUBSTITUTION_COLUMNS = ('day', 'slot', 'first_sid', 'first_rank', 'first_pre_close',
                        'chosen_sid', 'chosen_rank', 'chosen_pre_close', 'filled_flag')


@dataclass(kw_only=True)
class Replay(r87.Replay):
    skipped: np.ndarray
    substitutions: np.ndarray


def freeze():
    """Verify the pinned R87 manifest and input bytes before registering R88."""
    inputs = {}
    for name, expected in FROZEN_HASHES.items():
        path = R87_OUT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen SHA-256 mismatch: {path}')
        inputs[path.as_posix()] = expected

    upstream = json.loads((R87_OUT / 'frozen.json').read_text(encoding='utf-8'))
    record = {
        'round': 'R88',
        'upstream_sha256': inputs,
        'asset_order': ['stock', '518880.SH', '513100.SH', '511010.SH'],
        'arms': {
            name: {'weights': dict(zip(('stock', 'gold', 'nasdaq', 'bond'), weights)),
                   'cash_reserve': reserve, 'affordability_substitution': afford}
            for name, (weights, reserve, afford) in ARMS.items()
        },
        'execution': upstream['execution'],
        'rebalance': {**upstream['static_rebalance'], 'arms': list(ARMS)},
        'fitted_parameters': 0,
        'affordability': {
            'rank_limit': 60,
            'ranking': 'previous session orders in frozen order, shared daily cursor',
            'timing': 'choose once before the open for empty slots and scheduled exits; '
                      'submit only if the slot is empty after sells',
            'duplicates': 'exclude positions held before the open and candidates already chosen',
            'first_choice': '100 * pre_close * (1 + slip) * (1 + commission) <= slot_budget',
            'replacement': 'same affordable cost; 0.005 * prior amount20 >= 100 * pre_close '
                           'and 0.005 * prior volume20 >= 100',
            'missing_inputs': 'a valid previous close is required; replacements also require finite capacities',
            'opening_rejection': 'leave slot empty, with no new selection at the open',
            'skipped_columns': list(SKIPPED_COLUMNS),
            'substitution_columns': list(SUBSTITUTION_COLUMNS),
        },
        'etf_sell_tax_exempt': {'default': False, 'scope': 'ETF stamp tax on sells only'},
        'promotion': {
            'period': list(PERIOD), 'start_offsets': list(range(20)), 'fee_multiplier': 2.0,
            'unrounded_median_cagr_gte': 0.1812, 'median_cagr_gt': 'E_EQ3',
            'mdd_depth_lte': 0.15, 'required_start_count': 20,
            'median_sharpe_gte': 'E_EQ3', 'violations': 0,
            'independent_prefix': {'end': PREFIX_END, 'absolute_tolerance': 0, 'relative_tolerance': 0},
            'tie_break': 'fewest changes from E_EQ3',
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'frozen.json'
    if not path.exists():
        path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    if json.loads(path.read_text(encoding='utf-8')) != record:
        raise ValueError(f'Frozen parameters mismatch: {path}')
    return path


@njit
def _plan_entries(day, phase, held, rotate, orders, pre_close, amount20, volume20,
                  selected, budget, commission, slip, planned, plan_rows,
                  skipped, skip_count, substitutions, sub_count):
    """Only previous-close observations reach this selector."""
    cursor = 0
    for slot in range(12):
        if phase != (slot % 4) * 5 or (held[slot] >= 0 and not rotate[slot]):
            continue
        first_sid, first_rank, first_pre = -1, 0, 0.
        while cursor < min(60, orders.size):
            sid = orders[cursor]
            cursor += 1
            if sid < 0 or selected[sid] or np.any(held[:12] == sid):
                continue
            pre = np.float64(pre_close[sid])
            affordable = (np.isfinite(pre) and pre > 0. and
                          100. * pre * (1. + slip) * (1. + commission) <= budget)
            liquid = True
            if first_sid >= 0:
                amount, volume = float(amount20[sid]), float(volume20[sid])
                liquid = (np.isfinite(amount) and np.isfinite(volume) and
                          amount * .005 >= 100. * pre and volume * .005 >= 100.)
            if affordable and liquid:
                selected[sid], planned[slot] = True, sid
                if first_sid >= 0:
                    substitutions[sub_count] = (float(day), float(slot), float(first_sid), float(first_rank),
                                                first_pre, float(sid), float(cursor), pre, 0.)
                    plan_rows[slot] = sub_count
                    sub_count += 1
                break
            skipped[skip_count] = (float(day), float(slot), float(sid), float(cursor), pre)
            skip_count += 1
            if first_sid < 0:
                first_sid, first_rank, first_pre = sid, cursor, pre
    return skip_count, sub_count


@njit
def _simulate(stock, etf, ranks, orders, splits, dividends, pay_days,
              lo, hi, mult, target, reserve_fraction, afford, etf_sell_tax_exempt):
    days, stocks = hi - lo, stock[0].shape[1]
    held = np.full(15, -1, dtype=np.int32)
    for asset in range(3):
        held[12 + asset] = stocks + asset
    units, marks = np.zeros(15), np.zeros(15)
    bought = np.full(15, -1, dtype=np.int32)
    missing = np.zeros(12, dtype=np.int32)
    rotate = np.zeros(12, dtype=np.bool_)
    selected = np.zeros(stocks, dtype=np.bool_)
    planned, plan_rows = np.empty(12, dtype=np.int32), np.empty(12, dtype=np.int32)
    used_qty, used_value = np.zeros(stocks + 3), np.zeros(stocks + 3)
    holdings = np.empty((days, 15), dtype=np.int32)
    unit_trace, mark_trace = np.empty((days, 15)), np.empty((days, 15))
    state, weights = np.empty((days, 4)), np.empty((days, 4))
    rebalances = np.zeros(days, dtype=np.bool_)
    due, actions = np.zeros((hi, 3)), np.empty((days * 9, 5))
    order_trace = np.empty((days * 30, len(r87.ORDER_COLUMNS)))
    ledger = np.empty((days * 30, 10))
    rotation_days = (days + 4) // 5 if afford else 0
    skipped = np.empty((rotation_days * 60, len(SKIPPED_COLUMNS)))
    substitutions = np.empty((rotation_days * 3, len(SUBSTITUTION_COLUMNS)))
    cash, nav, receivable = r87.INITIAL, r87.INITIAL, 0.
    commission, tax, slip = .0003 * mult, .001 * mult, .001 * mult
    fill_count, order_count, action_count, skip_count, sub_count = 0, 0, 0, 0, 0
    rebalance, stock_actual = True, 0.

    for day in range(lo, hi):
        idx, prior = day - lo, day - 1
        phase = idx % 20
        cash, receivable, action_count = r87._apply_actions(
            day, units, marks, splits, dividends, pay_days, due, cash, receivable, actions, action_count)
        used_qty[:], used_value[:], selected[:] = 0., 0., False
        cursor = 0
        rebalances[idx] = rebalance
        stock_budget, reserve = target[0] * nav / 12., reserve_fraction * nav
        stock_low = stock_actual < target[0] - .02
        trim_stock = rebalance and stock_actual > target[0]
        for slot in range(12):
            sid = held[slot]
            rotate[slot] = sid >= 0 and phase == (slot % 4) * 5 and ranks[prior, sid] > 48
        if afford and phase % 5 == 0:
            planned[:], plan_rows[:] = -1, -1
            skip_count, sub_count = _plan_entries(
                day, phase, held, rotate, orders[prior], stock[3][day], stock[4][prior], stock[5][prior],
                selected, stock_budget, commission, slip, planned, plan_rows,
                skipped, skip_count, substitutions, sub_count)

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
            sell_tax = 0. if etf_sell_tax_exempt and not is_stock else tax
            fill, price, fee, _ = r87._submit(
                day, sid, -1, slot, op, raw, pre, amount * .005 - used_value[sid],
                volume * .005 - used_qty[sid], allocation, sell_qty, full, age, cash, reserve,
                commission, sell_tax, slip, order_trace[order_count])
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
                elif afford:
                    sid = planned[slot]
                    if sid < 0:
                        continue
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
                volume * .005 - used_qty[sid], allocation, 0., False, 0, cash, reserve,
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
                    if afford and existing < 0 and plan_rows[slot] >= 0:
                        substitutions[plan_rows[slot], 8] = 1.
                ledger[fill_count] = (float(day), float(sid), 1., fill, price, flow, fee,
                                      float(slot), 0., 0.)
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
        stock_actual = weights[idx, 0]
        rebalance = np.any(np.abs(weights[idx] - target) > .02)
        nav = equity
    return (state, ledger[:fill_count], holdings, unit_trace, mark_trace, order_trace[:order_count],
            actions[:action_count], weights, rebalances, skipped[:skip_count], substitutions[:sub_count])


def run_r88_arm(universe, arm, lo, hi, mult, *, etf_sell_tax_exempt=False):
    """Replay [lo, hi) with absolute event days and one-based frozen ranks."""
    r87._validate_window(universe, lo, hi)
    if arm not in ARMS or not np.isfinite(mult) or mult <= 0.:
        raise ValueError('Unknown arm or invalid fee multiplier')
    fractions, reserve, afford = ARMS[arm]
    target = np.array([float(Fraction(value)) for value in fractions])
    state, ledger, holdings, units, marks, orders, actions, weights, rebalance, skipped, substitutions = _simulate(
        universe.stock, universe.etf, universe.ranks, universe.orders, universe.splits, universe.dividends,
        universe.pay_days, lo, hi, float(mult), target, float(Fraction(reserve)), afford, etf_sell_tax_exempt)
    returns, nav, cash, receivables = state.T
    diagnostics = r87._diagnostics(orders, lo, cash, nav, receivables)
    return Replay(returns, ledger, holdings, units, marks, cash, nav, receivables, orders, actions,
                  np.tile(target, (hi - lo, 1)), weights, rebalance, diagnostics,
                  skipped=skipped, substitutions=substitutions)


DAILY_FIELDS = ('returns', 'nav', 'cash', 'holdings', 'units', 'marks', 'receivables',
                'targets', 'weights', 'rebalance')
EVENT_FIELDS = ('ledger', 'orders', 'actions')


def _assert_equal(full, replay, lo, hi, label, *, r88=False):
    for field in DAILY_FIELDS:
        np.testing.assert_array_equal(getattr(full, field)[:hi - lo], getattr(replay, field),
                                      err_msg=f'{label}: {field}')
    fields = EVENT_FIELDS + ('skipped', 'substitutions') if r88 else EVENT_FIELDS
    for field in fields:
        values = getattr(full, field)
        np.testing.assert_array_equal(values[values[:, 0] < hi], getattr(replay, field),
                                      err_msg=f'{label}: {field}')
    for field, values in full.diagnostics.items():
        np.testing.assert_array_equal(values[:hi - lo], replay.diagnostics[field], err_msg=f'{label}: {field}')


def _audit_execution(universe, arm, result, lo, mult, *, etf_sell_tax_exempt=False):
    fills = result.orders[result.orders[:, 5] > 0.]
    ledger = result.ledger
    np.testing.assert_array_equal(fills[:, [0, 1, 2, 5, 10, 3]], ledger[:, [0, 1, 2, 3, 4, 7]])
    order_cash = result.orders[:, 12]
    order_flows = np.zeros(len(order_cash))
    order_flows[result.orders[:, 5] > 0.] = ledger[:, 5]
    post_cash = order_cash + order_flows
    if (not np.all(result.cash >= 0.) or not np.all(order_cash >= 0.) or
            not np.all(post_cash >= 0.) or not np.all(result.units >= 0.)):
        raise AssertionError('Negative cash or position')
    order_days = result.orders[:, 0].astype(np.intp)
    same_day = order_days[1:] == order_days[:-1]
    np.testing.assert_array_equal(post_cash[:-1][same_day], order_cash[1:][same_day])
    if len(order_days):
        last_order = np.r_[~same_day, True]
        np.testing.assert_array_equal(post_cash[last_order], result.cash[order_days[last_order] - lo])

    day, sid, slot = ledger[:, [0, 1, 7]].astype(np.intp).T
    side, qty, price, fee = ledger[:, [2, 3, 4, 6]].T
    buy, stock = side == 1., slot < 12
    prior_nav = np.r_[r87.INITIAL, result.nav[:-1]]
    reserves = prior_nav * float(Fraction(ARMS[arm][1]))
    if not np.all(fills[buy, 12] + ledger[buy, 5] >= reserves[day[buy] - lo] - 1e-8):
        raise AssertionError('Buy breached cash reserve')
    taxed = ~buy & (stock | (not etf_sell_tax_exempt))
    np.testing.assert_array_equal(fee, qty * price * (.0003 * mult + taxed * (.001 * mult)))
    np.testing.assert_array_equal(ledger[:, 5], -side * qty * price - fee)

    raw, pre, amount, volume = np.empty((4, len(day)))
    etf = ~stock
    for dest, stock_col, etf_col, lag in ((raw, 2, 0, 0), (pre, 3, 2, 0),
                                        (amount, 4, 3, 1), (volume, 5, 4, 1)):
        dest[stock] = universe.stock[stock_col][day[stock] - lag, sid[stock]]
        dest[etf] = universe.etf[etf_col][day[etf] - lag, slot[etf] - 12]
    np.testing.assert_array_equal(price, raw * (1. + side * (.001 * mult)))
    if (not np.all(raw[buy] >= pre[buy] * .96) or not np.all(raw[buy] <= pre[buy] * 1.04) or
            not np.all(raw[~buy] > pre[~buy] * .952) or not np.all(ledger[~buy, 8] >= 1.)):
        raise AssertionError('Gap or T+1 violation')
    if not np.all(qty[buy | (fills[:, 13] == 0.)] % 100. == 0.):
        raise AssertionError('Invalid lot size')
    _, groups = np.unique(ledger[:, :2], axis=0, return_inverse=True)
    if (not np.all(np.bincount(groups, weights=qty)[groups] <= .005 * volume + 1e-8) or
            not np.all(np.bincount(groups, weights=qty * price)[groups] <= .005 * amount + 1e-8)):
        raise AssertionError('Daily capacity exceeded')


def _test():
    print(f'FREEZE OK {freeze().as_posix()}', flush=True)
    universe = r87.load_r87_universe()
    truncated = r87.load_r87_universe(cutoff=PREFIX_END)
    dates = np.asarray(universe.dates, dtype='datetime64[D]')
    prefix_dates = np.asarray(truncated.dates, dtype='datetime64[D]')
    lo = int(dates.searchsorted(np.datetime64(PERIOD[0])))
    hi = int(dates.searchsorted(np.datetime64(PERIOD[1]), side='right'))
    end = int(dates.searchsorted(np.datetime64(PREFIX_END), side='right'))
    np.testing.assert_array_equal(dates[:end], prefix_dates)
    if dates[end - 1] != np.datetime64(PREFIX_END):
        raise AssertionError('Prefix session is missing')
    mult = 2.
    baseline = r87.run_r87_arm(universe, 'E_EQ3', lo, hi, mult)
    for arm in ARMS:
        result = run_r88_arm(universe, arm, lo, hi, mult)
        if arm == 'E_EQ3':
            _assert_equal(baseline, result, lo, hi, 'R87 reproduction')
            print('R87 E_EQ3 exact reproduction=0.0', flush=True)
        if ARMS[arm][1] == '5/100':
            r87._audit(universe, arm, result, lo, mult)
        _audit_execution(universe, arm, result, lo, mult)
        prefix = run_r88_arm(truncated, arm, lo, end, mult)
        _assert_equal(result, prefix, lo, end, arm, r88=True)
        cagr, mdd, sharpe = r87._metrics(result)
        print(f'{arm} k=0 fee=2.0 CAGR={cagr:.4%} MDD={mdd:.4%} Sharpe={sharpe:.6f} '
              f'stock={result.weights[:, 0].mean():.4%} cash={(result.cash / result.nav).mean():.4%} '
              f'substitutions={len(result.substitutions)} filled={int(result.substitutions[:, 8].sum())} '
              f'skipped={len(result.skipped)} violations=0 min_cash={result.cash.min():.6f} '
              f'prefix={PREFIX_END}:0.0', flush=True)

    exempt = run_r88_arm(universe, 'E_EQ3', lo, hi, mult, etf_sell_tax_exempt=True)
    _audit_execution(universe, 'E_EQ3', exempt, lo, mult, etf_sell_tax_exempt=True)
    print('ETF stamp tax sensitivity OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', required=True)
    parser.parse_args()
    _test()
