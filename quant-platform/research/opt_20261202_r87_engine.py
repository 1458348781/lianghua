"""R87 frozen single-wallet replay and causal execution audit."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from research.opt_20261202_r80 import execution as legacy_execution
from research.opt_20261202_r85_engine import ORDER_TRACE_SHAPE, STATE_COLUMNS, run_r85_engine


ROOT = Path('reports/iter-v2')
DATA = ROOT / 'opt-20261202-r87/data'
GOLD = ROOT / 'gold-diversification-20261106/data/quotes.csv'
ETF_CODES = ('518880', '513100', '511010')
ARMS = ('C0', 'E_EQ3', 'E_4ASSET', 'E_MOM2')
INITIAL = 100000.
EQ3 = (0.95 / 3, 0.95 / 3, 0.95 / 3, 0.)
FOUR = (0.85 / 3, 0.85 / 3, 0.85 / 3, 0.10)
ORDER_COLUMNS = ('day', 'sid', 'side', 'slot', 'requested_qty', 'filled_qty',
                 'requested_yuan', 'reason', 'capacity_unfilled_yuan', 'odd_lot_yuan',
                 'execution_price', 'age', 'cash_before', 'full_exit')
REASONS = ('filled', 'no_quote', 'lot', 'buy_gap', 'sell_limit', 't_plus_one',
           'capacity', 'cash_reserve')
ACTION_COLUMNS = ('day', 'slot', 'kind', 'pay_day', 'amount_or_ratio')


@dataclass
class ETFQuotes:
    raw_open: np.ndarray
    raw_close: np.ndarray
    pre_close_comparable: np.ndarray
    amount_yuan: np.ndarray
    volume_shares: np.ndarray
    adj_close: np.ndarray
    split_ratio: np.ndarray
    div_cash: np.ndarray
    div_pay_date: np.ndarray


@dataclass
class Universe:
    dates: np.ndarray
    symbols: tuple
    stock: tuple
    ranks: np.ndarray
    orders: np.ndarray
    etfs: dict
    etf: tuple
    adj_close: np.ndarray
    splits: np.ndarray
    dividends: np.ndarray
    pay_days: np.ndarray
    legacy_meta: dict
    legacy_arrays: dict
    legacy_gold: pd.DataFrame
    _legacy: tuple | None = None

    def legacy_inputs(self):
        if self._legacy is None:
            self._legacy = legacy_execution(self.legacy_meta.copy(), self.legacy_arrays.copy(),
                                            self.dates, self.ranks, self.orders, self.legacy_gold)
        return self._legacy

    def run_stock_shadow(self, lo, hi):
        return run_stock_shadow(lo, hi, self)


@dataclass
class Replay:
    returns: np.ndarray
    ledger: np.ndarray
    holdings: np.ndarray
    units: np.ndarray
    marks: np.ndarray
    cash: np.ndarray
    nav: np.ndarray
    receivables: np.ndarray
    orders: np.ndarray
    actions: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    rebalance: np.ndarray
    diagnostics: dict
    legacy_state: np.ndarray | None = None


def _read_quotes(path, end):
    rows = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['date'] > end:
                break
            rows.append(row)
    return rows


def _align_etf(dates, rows, actions):
    quotes = {row['date']: row for row in rows}
    split_events, cash_events = {}, {}
    for event in actions.get('confirmed_events', ()):
        if event['kind'] == 'split':
            split_events[event['date']] = float(event['new_shares_per_old_share'])
        elif event['kind'] == 'cash_dividend':
            cash_events[event['date']] = (float(event['cash_yuan_per_share']), event['payment_date'])
        else:
            raise ValueError(f"Unsupported ETF action: {event['kind']}")
    suspended = set(actions.get('confirmed_full_day_suspensions', ()))
    raw_open, raw_close, comparable, signal = np.full((4, len(dates)), np.nan)
    amount, volume, dividends = np.zeros((3, len(dates)))
    splits = np.ones(len(dates))
    pay_date = np.full(len(dates), np.datetime64('NaT'), dtype='datetime64[D]')
    index = {day: idx for idx, day in enumerate(dates)}
    known_days = set(index) | {day for day in quotes if day <= dates[-1]}
    known_days.update(day for day in split_events.keys() | cash_events.keys() if day <= dates[-1])
    last, factor, pending_div = np.nan, 1., 0.
    for day in sorted(known_days):
        idx = index.get(day)
        split = split_events.get(day, 1.)
        dividend, payment = cash_events.get(day, (0., None))
        if split != 1. or dividend:
            last = (last - dividend) / split
            pending_div += factor * dividend
            factor *= split
        if idx is not None:
            splits[idx], dividends[idx] = split, dividend
            if payment:
                pay_date[idx] = np.datetime64(payment)
            comparable[idx] = np.floor(last * 1000 + .5 + 1e-9) / 1000
        row = quotes.get(day)
        if row is not None and day not in suspended:
            open_, close = float(row['open']), float(row['close'])
            day_amount, day_volume = float(row['amount_yuan']), float(row['volume_shares'])
            if close > 0.:
                if pending_div:
                    factor += pending_div / close
                    pending_div = 0.
                last = close
            if idx is not None:
                raw_open[idx], raw_close[idx] = open_, close
                amount[idx], volume[idx] = day_amount, day_volume
                if not np.isfinite(comparable[idx]):
                    comparable[idx] = float(row['pre_close'])
        if idx is not None:
            signal[idx] = last * factor + pending_div
    return ETFQuotes(raw_open, raw_close, comparable, amount, volume, signal,
                     splits, dividends, pay_date)


def load_r87_universe(cutoff=None):
    """Load the frozen 2016–2025 calendar and slice all observations at cutoff."""
    census = ROOT / 'factor-census'
    meta = json.loads((census / 'input_identity.json').read_text(encoding='utf-8'))
    first = meta['start']
    calendar = np.asarray(meta['calendar'][first:], dtype='U10')
    calendar = calendar[:calendar.searchsorted('2025-12-31', side='right')]
    if len(calendar) != 2430 or calendar[0] < '2016-01-01':
        raise ValueError('Unexpected frozen stock calendar')
    end = min(str(np.datetime64(cutoff, 'D')), calendar[-1]) if cutoff is not None else calendar[-1]
    dates = calendar[:calendar.searchsorted(end, side='right')]
    if not len(dates):
        raise ValueError('Cutoff precedes the frozen stock calendar')
    count = len(dates)
    target = ROOT / 'target-return/cache'
    census_cache = census / 'cache'
    legacy = {key: np.load(census_cache / f'{key}.npy', mmap_mode='r')[first:first + count]
              for key in ('open', 'close')}
    legacy.update({key: np.load(target / f'{key}.npy', mmap_mode='r')[:count]
                   for key in ('raw_open', 'pre_close', 'amount20', 'volume20')})
    stock = tuple(legacy[key] for key in ('open', 'close', 'raw_open', 'pre_close', 'amount20', 'volume20'))
    symbols = tuple(meta['symbols'])
    ranks = np.full((count, len(symbols)), 32767, dtype=np.int16)
    orders = np.full((count, 120), -1, dtype=np.int16)
    for year in range(2018, int(dates[-1][:4]) + 1):
        path = ROOT / f'opt-20261202-r81/cache/R77_A3_full/prediction-{year}.npz'
        with np.load(path) as prediction:
            start = int(prediction['boundary'])
            if start < count:
                pred_ranks, pred_orders = prediction['ranks'][:count - start], prediction['orders'][:count - start]
                stop = start + len(pred_ranks)
                ranks[start:stop], orders[start:stop] = pred_ranks, pred_orders

    actions = json.loads((DATA / 'corporate-actions.json').read_text(encoding='utf-8'))['assets']
    gold_rows = _read_quotes(GOLD, end)
    etfs = {code: _align_etf(dates, gold_rows if code == '518880' else
                             _read_quotes(DATA / code / 'quotes.csv', end), actions.get(code, {}))
             for code in ETF_CODES}
    fields = ('raw_open', 'raw_close', 'pre_close_comparable', 'amount_yuan', 'volume_shares')
    etf = tuple(np.column_stack([getattr(etfs[code], field) for code in ETF_CODES]) for field in fields)
    signal, splits, dividends = (np.column_stack([getattr(etfs[code], field) for code in ETF_CODES])
                                  for field in ('adj_close', 'split_ratio', 'div_cash'))
    pay_dates = np.column_stack([etfs[code].div_pay_date for code in ETF_CODES])
    pay_days = np.full(pay_dates.shape, -1, dtype=np.int32)
    present = ~np.isnat(pay_dates)
    pay_days[present] = np.searchsorted(calendar.astype('datetime64[D]'), pay_dates[present])
    for ex_day, asset in np.argwhere(present):
        pay_day = pay_days[ex_day, asset]
        if pay_day < ex_day or (pay_day < len(calendar) and np.datetime64(calendar[pay_day]) != pay_dates[ex_day, asset]):
            raise ValueError('ETF payment date is not a valid subsequent session')

    gold = pd.DataFrame(gold_rows)
    for name in ('open', 'close', 'pre_close', 'amount_yuan', 'volume_shares'):
        gold[name] = gold[name].astype(float)
    return Universe(dates, symbols, stock, ranks, orders, etfs, etf, signal, splits,
                    dividends, pay_days, meta, legacy, gold)


@njit
def _apply_actions(day, units, marks, splits, dividends, pay_days, due, cash, receivable, actions, cursor):
    for asset in range(3):
        slot = 12 + asset
        split = splits[day, asset]
        if split != 1.:
            units[slot] *= split
            marks[slot] /= split
            actions[cursor] = (float(day), float(slot), 0., -1., split)
            cursor += 1
        dividend = dividends[day, asset]
        if dividend > 0. and units[slot] > 0.:
            pay_day = pay_days[day, asset]
            amount = units[slot] * dividend
            marks[slot] -= dividend
            receivable += amount
            if pay_day < len(due):
                due[pay_day, asset] += amount
            actions[cursor] = (float(day), float(slot), 1., float(pay_day), amount)
            cursor += 1
    for asset in range(3):
        amount = due[day, asset]
        if amount > 0.:
            receivable -= amount
            cash += amount
            actions[cursor] = (float(day), float(12 + asset), 2., float(day), amount)
            cursor += 1
    return cash, receivable, cursor


@njit(inline='always')
def _lots(quantity):
    return max(0., np.floor((quantity + 1e-8) / 100.) * 100.)


@njit
def _submit(day, sid, side, slot, op, raw, pre, amount, volume, allocation, sell_qty, full, age,
            cash, reserve, commission, tax, slip, order_row):
    quote = np.isfinite(op) and op > 0. and np.isfinite(raw) and raw > 0. and np.isfinite(pre) and pre > 0.
    full_exit = side == -1 and full
    price = raw * (1. + side * slip) if quote else 0.
    cost = price * (1. + commission) if side == 1 else price
    requested = 0.
    wanted_value = allocation
    if quote:
        requested = sell_qty if full_exit else _lots(allocation / cost if side == 1 else sell_qty)
        if side == -1:
            wanted_value = sell_qty * price
    lot_value = max(0., wanted_value - requested * cost) if quote and not full_exit else 0.
    capacity_loss, fill, reason = 0., 0., 0
    if not quote:
        reason = 1
    elif requested <= 0. or (not full_exit and requested < 100.):
        reason = 2
    elif side == 1 and (raw < pre * .96 or raw > pre * 1.04):
        reason = 3
    elif side == -1 and raw <= pre * .952:
        reason = 4
    elif side == -1 and age < 1:
        reason = 5
    else:
        cap = max(0., min(volume, amount / price)) if np.isfinite(volume) and np.isfinite(amount) else 0.
        fill = requested if full_exit and cap >= requested else min(requested, np.floor(cap / 100.) * 100.)
        if fill < requested:
            reason, capacity_loss = 6, (requested - fill) * price
        if side == 1:
            afforded = min(fill, _lots(max(0., cash - reserve) / cost))
            if afforded < fill and reason == 0:
                reason = 7
            fill = afforded
    order_row[:] = (float(day), float(sid), float(side), float(slot), requested, fill, wanted_value,
                    float(reason), capacity_loss, lot_value, price, float(age), cash, 1. if full_exit else 0.)
    fee = fill * price * (commission + (tax if side == -1 else 0.))
    return fill, price, fee, reason


@njit(inline='always')
def _quote(stock, etf, day, sid, slot):
    if slot < 12:
        return (float(stock[0][day, sid]), float(stock[2][day, sid]), float(stock[3][day, sid]),
                float(stock[4][day - 1, sid]), float(stock[5][day - 1, sid]))
    asset = slot - 12
    raw = etf[0][day, asset]
    return raw, raw, etf[2][day, asset], etf[3][day - 1, asset], etf[4][day - 1, asset]


@njit
def _momentum(target, idx, day, shadow_nav, adj_close):
    target[:] = EQ3
    if idx < 61:
        return
    signals = np.empty(3)
    signals[0] = shadow_nav[idx - 1] / shadow_nav[idx - 61] - 1.
    for asset in range(2):
        latest, prior = adj_close[day - 1, asset], adj_close[day - 61, asset]
        signals[asset + 1] = latest / prior - 1. if np.isfinite(latest) and prior > 0. else -np.inf
    target[:] = 0.
    available = np.ones(3, dtype=np.bool_)
    for pick in range(2):
        best = -1
        for asset in range(3):
            if available[asset] and (best < 0 or signals[asset] > signals[best]):
                best = asset
        available[best] = False
        target[best if signals[best] > 0. else 3] += .475


@njit
def _simulate(stock, etf, ranks, orders, adj_close, splits, dividends, pay_days,
              lo, hi, mult, mode, shadow_nav, shadow_held):
    """Mode 0 is stock shadow; 1/2 are static; 3 is momentum."""
    days, stocks = hi - lo, stock[0].shape[1]
    held = np.full(15, -1, dtype=np.int32)
    if mode != 0:
        for asset in range(3):
            held[12 + asset] = stocks + asset
    units, marks = np.zeros(15), np.zeros(15)
    bought = np.full(15, -1, dtype=np.int32)
    missing = np.zeros(12, dtype=np.int32)
    rotate = np.zeros(12, dtype=np.bool_)
    retry_sell = np.zeros(15, dtype=np.bool_)
    retry_buy = np.full(15, -1, dtype=np.int32)
    entry = np.full(12, -1, dtype=np.int32)
    used_qty, used_value = np.zeros(stocks + 3), np.zeros(stocks + 3)
    selected = np.zeros(stocks, dtype=np.bool_)
    target = np.array(EQ3)
    if mode == 0:
        target[:] = (0.95, 0., 0., 0.)
    elif mode == 2:
        target[:] = FOUR
    holdings = np.empty((days, 15), dtype=np.int32)
    unit_trace, mark_trace = np.empty((days, 15)), np.empty((days, 15))
    state, weights, targets = np.empty((days, 4)), np.empty((days, 4)), np.empty((days, 4))
    rebalances = np.zeros(days, dtype=np.bool_)
    due = np.zeros((hi, 3))
    actions = np.empty((days * 9, 5))
    order_trace, ledger = np.empty((days * 30, len(ORDER_COLUMNS))), np.empty((days * 30, 10))
    cash, nav, receivable = INITIAL, INITIAL, 0.
    commission, tax, slip = .0003 * mult, .001 * mult, .001 * mult
    fill_count, order_count, action_count = 0, 0, 0
    rebalance, stock_actual = True, 0.
    entry_count = 0
    for day in range(lo, hi):
        idx, prior = day - lo, day - 1
        phase = idx % 20
        if mode != 0:
            cash, receivable, action_count = _apply_actions(
                day, units, marks, splits, dividends, pay_days, due, cash, receivable, actions, action_count)
        used_qty[:] = 0.
        used_value[:] = 0.
        selected[:] = False
        cursor = 0
        if mode == 3:
            rebalance = phase == 0
            if rebalance:
                old_targets = target.copy()
                _momentum(target, idx, day, shadow_nav, adj_close)
                for slot in range(15):
                    asset = 0 if slot < 12 else slot - 11
                    if old_targets[asset] != target[asset]:
                        retry_sell[slot], retry_buy[slot] = False, -1
                if target[0] == 0.:
                    rotate[:] = False
                    entry[:] = -1
                    entry_count = 0
                elif old_targets[0] == 0. and idx > 0:
                    entry_count = 0
                    for slot in range(12):
                        sid = shadow_held[idx - 1, slot]
                        entry[slot] = -1
                        if sid >= 0 and ranks[prior, sid] < 32767:
                            entry[slot] = sid
                            entry_count += 1
                        rotate[slot] = held[slot] >= 0 and held[slot] != entry[slot]
            for slot in range(12):
                sid = entry[slot]
                if sid >= 0 and ranks[prior, sid] >= 32767:
                    entry[slot], retry_buy[slot] = -1, -1
                    entry_count -= 1
        rebalances[idx] = rebalance
        targets[idx] = target
        stock_budget = target[0] * nav / 12.
        reserve = .05 * nav
        stock_low = stock_actual < target[0] - .02
        trim_stock = ((rebalance and stock_actual > target[0]) or
                      (mode == 0 and stock_actual > target[0] + .02))
        for step in range(15):
            slot = 12 + step if step < 3 else step - 3
            sid = held[slot]
            if sid < 0 or units[slot] <= 0.:
                retry_sell[slot] = False
                continue
            budget = target[slot - 11] * nav if slot >= 12 else stock_budget
            if slot < 12:
                if mode != 3:
                    rotate[slot] = False
                if target[0] > 0. and entry[slot] < 0 and phase == (slot % 4) * 5 and ranks[prior, sid] > 48:
                    rotate[slot] = True
                if entry[slot] >= 0:
                    budget = target[0] * nav / entry_count
                full = target[0] == 0. or rotate[slot] or (entry[slot] >= 0 and entry[slot] != sid)
                trim = trim_stock
            else:
                full = budget == 0.
                trim = rebalance
            if not (full or trim or retry_sell[slot]):
                continue
            op, raw, pre, amount, volume = _quote(stock, etf, day, sid, slot)
            valid = np.isfinite(op) and op > 0. and np.isfinite(raw) and raw > 0.
            reference = op if valid else marks[slot]
            allocation = max(0., units[slot] * reference - (0. if full else budget))
            if allocation <= 0. and not full:
                retry_sell[slot] = False
                continue
            sell_qty = 0.
            if valid:
                raw_held = units[slot] * (op / raw) if slot < 12 else units[slot]
                target_qty = _lots(budget / raw)
                full = full or target_qty == 0.
                sell_qty = raw_held if full else max(0., raw_held - target_qty)
            age = day - bought[slot]
            fill, price, fee, reason = _submit(
                day, sid, -1, slot, op, raw, pre, amount * .005 - used_value[sid],
                volume * .005 - used_qty[sid], allocation, sell_qty, full, age, cash, reserve,
                commission, tax, slip, order_trace[order_count])
            order_count += 1
            retry_sell[slot] = mode == 3 and reason in (1, 4, 5, 6)
            if fill > 0.:
                used_qty[sid] += fill
                used_value[sid] += fill * price
                flow = fill * price - fee
                cash += flow
                units[slot] -= fill * (raw / op) if slot < 12 else fill
                complete = (full and fill == sell_qty) or units[slot] <= 1e-8
                if complete:
                    units[slot], marks[slot] = 0., 0.
                    if slot < 12:
                        held[slot], rotate[slot] = -1, False
                ledger[fill_count] = (float(day), float(sid), -1., fill, price, flow, fee,
                                      float(slot), float(age), 1. if complete else 0.)
                fill_count += 1
        for step in range(27):
            slot = step + 12 if step < 3 else (step - 3) % 12
            existing = held[slot]
            if slot >= 12:
                if mode == 0 or not (rebalance or retry_buy[slot] >= 0) or target[slot - 11] == 0.:
                    continue
                sid, budget = existing, target[slot - 11] * nav
            else:
                was_empty = step < 15
                if ((existing < 0) != was_empty or target[0] == 0. or rotate[slot]
                        or (entry[slot] >= 0 and existing >= 0 and entry[slot] != existing)):
                    continue
                if not (entry[slot] >= 0 or retry_buy[slot] >= 0 or phase == (slot % 4) * 5):
                    continue
                budget = stock_budget if entry[slot] < 0 else target[0] * nav / entry_count
                if existing >= 0:
                    if bought[slot] == day:
                        continue
                    if entry[slot] < 0 and ranks[prior, existing] > 48:
                        retry_buy[slot] = -1
                        continue
                    if (entry[slot] < 0 and retry_buy[slot] < 0 and not
                            (stock_low or (rebalance and stock_actual < target[0]))):
                        continue
                    sid = existing
                else:
                    sid = entry[slot] if entry[slot] >= 0 else retry_buy[slot]
                    if sid >= 0 and (selected[sid] or np.any(held[:12] == sid) or
                                     (entry[slot] < 0 and ranks[prior, sid] > 48)):
                        if entry[slot] >= 0:
                            continue
                        sid, retry_buy[slot] = -1, -1
                    if sid < 0:
                        if phase != (slot % 4) * 5:
                            continue
                        while cursor < min(12, orders.shape[1]):
                            candidate = orders[prior, cursor]
                            cursor += 1
                            if (candidate >= 0 and not selected[candidate]
                                    and not np.any(held[:12] == candidate) and not np.any(entry == candidate)):
                                sid = candidate
                                break
                    if sid < 0:
                        continue
                    selected[sid] = True
            op, raw, pre, amount, volume = _quote(stock, etf, day, sid, slot)
            reference = op if np.isfinite(op) and op > 0. else marks[slot]
            allocation = budget - units[slot] * reference
            if allocation <= 0.:
                retry_buy[slot] = -1
                if slot < 12:
                    entry[slot] = -1
                continue
            fill, price, fee, reason = _submit(
                day, sid, 1, slot, op, raw, pre, amount * .005 - used_value[sid],
                volume * .005 - used_qty[sid], allocation, 0., False, 0, cash, reserve,
                commission, tax, slip, order_trace[order_count])
            order_count += 1
            blocked = reason in (1, 3, 6, 7)
            retry_buy[slot] = sid if mode == 3 and blocked else -1
            if slot < 12 and not blocked:
                entry[slot] = -1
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
        stock_actual = weights[idx, 0]
        if mode in (1, 2):
            rebalance = np.any(np.abs(weights[idx] - target) > .02)
        elif mode == 0:
            rebalance = False
        nav = equity
    return (state, ledger[:fill_count], holdings, unit_trace, mark_trace, order_trace[:order_count],
            actions[:action_count], targets, weights, rebalances)


def _validate_window(universe, lo, hi):
    if not 0 < lo < hi <= len(universe.dates):
        raise ValueError('Expected 0 < lo < hi <= len(universe.dates)')


def _replay(universe, lo, hi, mult, mode, shadow_nav, shadow_held):
    return _simulate(universe.stock, universe.etf, universe.ranks, universe.orders,
                     universe.adj_close, universe.splits, universe.dividends, universe.pay_days,
                     lo, hi, float(mult), mode, shadow_nav, shadow_held)


def _stock_shadow_replay(universe, lo, hi):
    return _replay(universe, lo, hi, 2., 0, np.empty(0), np.empty((0, 12), dtype=np.int32))


def run_stock_shadow(lo, hi, universe=None):
    """Return independent 2× stock NAV and stock IDs for [lo, hi)."""
    if universe is None:
        universe = load_r87_universe()
    _validate_window(universe, lo, hi)
    data = _stock_shadow_replay(universe, lo, hi)
    return data[0][:, 1].copy(), data[2][:, :12].copy()


def _legacy_arguments(universe, lo, hi, mult):
    days = hi - lo
    return (*universe.legacy_inputs(), universe.ranks, universe.orders,
            np.tile((.475, .475), (days, 1)), np.full(days, 12, dtype=np.int64), lo, hi, float(mult))


def _diagnostics(orders, lo, cash, nav, receivables):
    days = len(nav)
    dates = orders[:, 0].astype(np.int64) - lo
    slots, reason = orders[:, 3], orders[:, 7]
    ndx_gap = (slots == 13) & (reason == 3)
    bond_cap = (slots == 14) & (orders[:, 8] > 0.)
    lot = reason == 2

    def count(mask):
        return np.bincount(dates[mask], minlength=days)

    def amount(mask, column):
        return np.bincount(dates[mask], weights=orders[mask, column], minlength=days)

    return {'ndx_gap_count': count(ndx_gap), 'ndx_gap_yuan': amount(ndx_gap, 6),
            'bond_cap_count': count(bond_cap), 'bond_cap_yuan': amount(bond_cap, 8),
            'lot_reject_count': count(lot), 'lot_reject_yuan': amount(lot, 6),
            'lot_rounding_yuan': amount(orders[:, 9] > 0., 9), 'idle_cash': cash,
            'cash_weight': cash / nav, 'receivable_weight': receivables / nav}


def run_r87_arm(universe, arm, lo, hi, mult, shadow=None):
    """Replay [lo, hi); ledger and event days are absolute calendar indices.

    C0 retains the unmodified R85 slot layout and dense order trace. R87 arms
    use 15 slots and sparse order and action traces with the declared columns.
    """
    _validate_window(universe, lo, hi)
    if arm not in ARMS or not np.isfinite(mult) or mult <= 0.:
        raise ValueError('Unknown arm or invalid fee multiplier')
    days = hi - lo
    if arm == 'C0':
        state = np.zeros((days, STATE_COLUMNS))
        orders = np.zeros((days, *ORDER_TRACE_SHAPE))
        returns, ledger, daily, _ = run_r85_engine(*_legacy_arguments(universe, lo, hi, mult),
                                                    state_trace=state, order_trace=orders)
        nav, cash = state[:, 0], state[:, 1]
        zeros = np.zeros(days)
        targets = np.tile((.475, .475, 0., 0.), (days, 1))
        weights = np.column_stack((daily[:, 3:5], zeros, zeros))
        return Replay(returns, ledger, state[:, 2:15].astype(np.int32), state[:, 15:28],
                      state[:, 28:41], cash, nav, zeros, orders, np.empty((0, 5)),
                      targets, weights, np.zeros(days, dtype=bool),
                      {'legacy_daily': daily, 'idle_cash': cash, 'cash_weight': cash / nav}, state)
    mode = ARMS.index(arm)
    if mode == 3:
        shadow_nav, shadow_held = universe.run_stock_shadow(lo, hi) if shadow is None else shadow
        if shadow_nav.shape != (days,) or shadow_held.shape != (days, 12):
            raise ValueError('Shadow must start and end with the momentum account')
    else:
        shadow_nav, shadow_held = np.empty(0), np.empty((0, 12), dtype=np.int32)
    state, ledger, holdings, units, marks, orders, actions, targets, weights, rebalance = _replay(
        universe, lo, hi, mult, mode, shadow_nav, shadow_held)
    returns, nav, cash, receivables = state.T
    return Replay(returns, ledger, holdings, units, marks, cash, nav, receivables, orders,
                  actions, targets, weights, rebalance, _diagnostics(orders, lo, cash, nav, receivables))


def run_r87_engine(universe, arm='C0', k=0, mult=2., *, lo=None, hi=None, shadow=None):
    """Replay an inception offset k relative to lo, defaulting to 2018."""
    start = int(universe.dates.searchsorted('2018-01-01')) if lo is None else lo
    return run_r87_arm(universe, arm, start + k, len(universe.dates) if hi is None else hi,
                       mult, shadow)


def _same(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def _test_actions():
    units, marks = np.zeros(15), np.zeros(15)
    units[13:15], marks[13:15] = (100., 100.), (5., 100.)
    splits, dividends = np.ones((4, 3)), np.zeros((4, 3))
    pay_days, due = np.full((4, 3), -1), np.zeros((4, 3))
    actions = np.empty((4, 5))
    splits[0, 1], dividends[1, 2], pay_days[1, 2] = 5., 1.25, 3
    cash, receivable, cursor = 500., 0., 0
    nav = cash + units @ marks
    for day in range(4):
        cash, receivable, cursor = _apply_actions(
            day, units, marks, splits, dividends, pay_days, due, cash, receivable, actions, cursor)
        assert cash + receivable + units @ marks == nav
        assert units[13] == 500. and marks[13] == 1.
        assert marks[14] == (100. if day == 0 else 98.75)
        assert cash == (625. if day == 3 else 500.)
        assert receivable == (125. if day in (1, 2) else 0.)
    _same(actions[:cursor], [[0, 13, 0, -1, 5], [1, 14, 1, 3, 125], [3, 14, 2, 3, 125]], 'actions')
    print('Synthetic split 1:5 / ex-date / pay-date: NAV error 0.0', flush=True)


def _test_full_exit():
    row = np.empty(len(ORDER_COLUMNS))
    held = 399.9999999
    for wanted, cap, full, expected, rejection in (
        (held, held, True, held, 0),
        (held, held - 1e-7, True, 300., 6),
        (held - 300., 100., True, held - 300., 0),
        (held - 300., 90., True, 0., 6),
        (held - 300., 100., False, 0., 2),
    ):
        fill, _, _, reason = _submit(1, 0, -1, 0, 10., 10., 10., 10000., cap,
                                     wanted * 10., wanted, full, 1, INITIAL, 5000.,
                                     .0006, .002, .002, row)
        assert fill == expected and reason == rejection, (wanted, cap, fill, reason)
        if full:
            assert row[4] == wanted
    print('Full-exit odd lots: exact fill, capacity partial, and residual liquidation passed', flush=True)


def _test_c0(universe, result, lo, hi, mult):
    state = np.zeros((hi - lo, STATE_COLUMNS))
    orders = np.zeros((hi - lo, *ORDER_TRACE_SHAPE))
    returns, ledger, daily, cash = run_r85_engine(*_legacy_arguments(universe, lo, hi, mult),
                                                   state_trace=state, order_trace=orders)
    for label, actual, expected in (
        ('returns', result.returns, returns), ('ledger', result.ledger, ledger),
        ('nav', result.nav, state[:, 0]), ('cash', result.cash, state[:, 1]),
        ('final cash', result.cash[-1], cash), ('holdings', result.holdings, state[:, 2:15]),
        ('state', result.legacy_state, state), ('orders', result.orders, orders),
        ('daily', result.diagnostics['legacy_daily'], daily),
    ):
        _same(actual, expected, f'C0 vs R85: {label}')
    print('C0 vs R85: returns, NAV, cash, holdings, ledger and orders error 0.0', flush=True)


def _audit(universe, arm, result, lo, mult):
    ledger, orders = result.ledger, result.orders
    day, sid, side, qty, price, flow, fee, slot, age, _ = ledger.T
    day, sid, slot = day.astype(int), sid.astype(int), slot.astype(int)
    buys, sells = side == 1, side == -1
    assert np.all(result.cash >= 0.) and np.all(result.units >= 0.)
    assert np.all(np.isfinite(result.nav)) and np.all(result.nav > 0.)
    assert np.all(result.receivables >= -1e-8)
    payment = result.actions[result.actions[:, 2] == 2]
    bookings = result.actions[result.actions[:, 2] == 1]
    payments = np.bincount(payment[:, 0].astype(int) - lo, weights=payment[:, 4], minlength=len(result.nav))
    booked = np.bincount(bookings[:, 0].astype(int) - lo, weights=bookings[:, 4], minlength=len(result.nav))
    flows = np.bincount(day - lo, weights=flow, minlength=len(result.nav))
    cash_error = float(np.max(np.abs(result.cash - INITIAL - np.cumsum(flows + payments))))
    assert cash_error < 1e-4, (arm, cash_error)
    np.testing.assert_allclose(result.receivables, np.cumsum(booked - payments), atol=1e-8, rtol=0.)
    np.testing.assert_allclose(result.nav, result.cash + result.receivables + (result.units * result.marks).sum(1),
                               atol=1e-8, rtol=0.)
    if arm == 'C0':
        return cash_error
    fill_orders = orders[orders[:, 5] > 0.]
    _same(fill_orders[:, [0, 1, 2, 3, 5]], ledger[:, [0, 1, 2, 7, 3]], f'{arm}: fill order trace')
    full_exits = sells & (fill_orders[:, 13] == 1.) & (fill_orders[:, 4] == qty)
    ordinary = ~full_exits
    assert np.all(qty[ordinary] >= 100.) and np.all(qty[ordinary] % 100 == 0.)
    assert np.all(ledger[full_exits, 9] == 1.) and np.all(age[sells] >= 1.)
    np.testing.assert_allclose(fee, qty * price * (.0003 + np.where(sells, .001, 0.)) * mult,
                               atol=1e-8, rtol=0.)
    np.testing.assert_allclose(flow, -side * qty * price - fee, atol=1e-8, rtol=0.)
    stock = slot < 12
    raw, pre, volume, amount = np.empty((4, len(ledger)))
    for mask, cols, data, raw_idx, pre_idx, amount_idx, volume_idx in (
        (stock, sid, universe.stock, 2, 3, 4, 5), (~stock, slot - 12, universe.etf, 0, 2, 3, 4),
    ):
        raw[mask], pre[mask] = data[raw_idx][day[mask], cols[mask]], data[pre_idx][day[mask], cols[mask]]
        amount[mask], volume[mask] = (data[amount_idx][day[mask] - 1, cols[mask]],
                                      data[volume_idx][day[mask] - 1, cols[mask]])
    assert np.all(raw[buys] >= pre[buys] * .96) and np.all(raw[buys] <= pre[buys] * 1.04)
    assert np.all(raw[sells] > pre[sells] * .952)
    np.testing.assert_allclose(price, raw * (1. + side * .001 * mult), atol=1e-8, rtol=0.)
    keys = day * (len(universe.symbols) + 3) + sid
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    assert np.all(np.bincount(inverse, weights=qty) <= volume[first] * .005 + 1e-7)
    assert np.all(np.bincount(inverse, weights=qty * price) <= amount[first] * .005 + 1e-7)
    reserves = np.r_[INITIAL, result.nav[:-1]] * .05
    assert np.all(fill_orders[buys, 12] + flow[buys] >= reserves[day[buys] - lo] - 1e-8)
    assert not np.any(buys[:-1] & sells[1:] & (day[:-1] == day[1:]))
    if arm in ('E_EQ3', 'E_4ASSET'):
        _same(result.rebalance[1:], (np.abs(result.weights[:-1] - result.targets[:-1]) > .02).any(1),
              f'{arm}: rebalance trigger')
    split_day = int(universe.dates.searchsorted('2022-01-13'))
    split_idx = split_day - lo
    assert not np.any((day == split_day) & (slot == 13))
    assert result.units[split_idx, 13] == result.units[split_idx - 1, 13] * 5.
    assert result.marks[split_idx, 13] == result.marks[split_idx - 1, 13] / 5.
    for ex, pay, dividend in [('2025-09-23', '2025-09-26', 1.45), ('2025-12-26', '2025-12-31', .6542)]:
        ex_day, pay_day = map(int, universe.dates.searchsorted([ex, pay]))
        entitled = result.units[ex_day - lo - 1, 14] * dividend
        assert entitled == booked[ex_day - lo] == payments[pay_day - lo]
    return cash_error


def _metrics(result):
    nav = np.r_[INITIAL, result.nav]
    cagr = (nav[-1] / INITIAL) ** (252. / len(result.returns)) - 1.
    mdd = np.max(1. - nav / np.maximum.accumulate(nav))
    sharpe = result.returns.mean() / result.returns.std(ddof=1) * np.sqrt(252.)
    return cagr, mdd, sharpe


def _test_prefix(full, prefix, end, arm):
    days = len(prefix.nav)
    sparse = {'ledger', 'actions'} | ({'orders'} if arm != 'C0' else set())
    for name, actual in vars(prefix).items():
        ref = getattr(full, name)
        if name in sparse:
            _same(actual, ref[ref[:, 0] < end], f'{arm} prefix {name}')
        elif name == 'diagnostics':
            for diagnostic, values in actual.items():
                _same(values, ref[diagnostic][:days], f'{arm} prefix {diagnostic}')
        elif actual is not None:
            _same(actual, ref[:days], f'{arm} prefix {name}')


def _test():
    _test_actions()
    _test_full_exit()
    full, prefix = load_r87_universe(), load_r87_universe('2021-06-30')
    lo, hi, end, mult = int(full.dates.searchsorted('2018-01-01')), len(full.dates), len(prefix.dates), 2.
    assert full.dates[-1] == '2025-12-31' and prefix.dates[-1] == '2021-06-30'
    _same(prefix.dates, full.dates[:end], 'cutoff calendar')
    split_day = int(full.dates.searchsorted('2022-01-13'))
    ndx = full.etfs['513100']
    assert ndx.split_ratio[split_day] == 5. and np.isnan(ndx.raw_open[split_day])
    assert ndx.pre_close_comparable[split_day + 1] == 1.038
    events = json.loads((DATA / 'corporate-actions.json').read_text(encoding='utf-8'))['assets']['511010']
    references = {event['date']: event['quote_reference_audit']['pre_close_comparable']
                  for event in events['confirmed_events']}
    for ex, pay, cash in [('2025-09-23', '2025-09-26', 1.45), ('2025-12-26', '2025-12-31', .6542)]:
        day = int(full.dates.searchsorted(ex))
        bond = full.etfs['511010']
        assert bond.div_cash[day] == cash and bond.div_pay_date[day] == np.datetime64(pay)
        assert bond.pre_close_comparable[day] == references[ex]
    shadow, short_shadow = full.run_stock_shadow(lo, hi), prefix.run_stock_shadow(lo, end)
    for series, short in zip(shadow, short_shadow):
        _same(short, series[:end - lo], 'stock shadow prefix')
    shadow_nav, _ = shadow
    shadow_cagr = (shadow_nav[-1] / INITIAL) ** (252. / len(shadow_nav)) - 1.
    shadow_fills = len(_stock_shadow_replay(full, lo, hi)[1])
    assert shadow_cagr > .12 and shadow_fills > 1000, (shadow_cagr, shadow_fills)
    print(f'Stock shadow 2x: CAGR={shadow_cagr:.4%}; fills={shadow_fills}; '
          f'prefix through {prefix.dates[-1]}: NAV and holdings error 0.0', flush=True)
    real_dividend_arms = np.zeros(2, dtype=bool)
    for arm in ARMS:
        result = run_r87_arm(full, arm, lo, hi, mult, shadow=shadow)
        if arm == 'C0':
            _test_c0(full, result, lo, hi, mult)
        short = run_r87_arm(prefix, arm, lo, end, mult, shadow=short_shadow)
        _test_prefix(result, short, end, arm)
        error = _audit(full, arm, result, lo, mult)
        mean_weights = result.weights.mean(axis=0)
        mean_cash = np.mean(result.cash / result.nav)
        if arm == 'E_EQ3':
            assert mean_weights[0] > .25 and mean_cash < .15, (mean_weights[0], mean_cash)
        if arm != 'C0':
            for idx, ex in enumerate(('2025-09-23', '2025-12-26')):
                ex_day = full.dates.searchsorted(ex)
                real_dividend_arms[idx] |= np.any((result.actions[:, 0] == ex_day) & (result.actions[:, 2] == 1))
        cagr, mdd, sharpe = _metrics(result)
        detail = ''
        if arm != 'C0':
            diag = result.diagnostics
            detail = (f"; ndx gap={diag['ndx_gap_count'].sum()}/{diag['ndx_gap_yuan'].sum():.2f} yuan"
                      f"; bond cap={diag['bond_cap_yuan'].sum():.2f} yuan")
        scope = 'R85 baseline' if arm == 'C0' else 'violations=0'
        print(f'{arm} k=0 fee=2.0 {hi - lo} sessions: CAGR={cagr:.4%} MDD={mdd:.4%} '
              f'Sharpe={sharpe:.4f}; fills={len(result.ledger)}; {scope}; cash error={error:.3g}; '
              f'prefix error=0.0{detail}', flush=True)
        weights_text = '/'.join(f'{weight:.4%}' for weight in (*mean_weights, mean_cash))
        print(f'  Mean stock/gold/ndx/bond/cash: {weights_text}', flush=True)
    assert real_dividend_arms.all(), 'Both real ex-dates must book a positive receivable in at least one arm'
    print('All R87 tests passed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', required=True)
    parser.parse_args()
    _test()
