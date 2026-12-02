from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from quant_platform.metrics import calculate_metrics
from quant_platform.execution import board_lot_size
from research.common import config, digest
import hashlib


def select_events(events, params, diagnostic=False):
    mask = ~events['corporate_action']
    if not diagnostic:
        mask &= events['eligible_strict']
    gap = events['open_gap']
    mask &= gap.between(params.get('entry_min_open_gap_pct_chg', 1.55), params.get('entry_max_open_gap_pct_chg', 4.1))
    mask &= events['pct_chg_t1'].between(params.get('day2_min_pct_chg', -100), params.get('day2_max_pct_chg', 6))
    mask &= events['amount_pct60'] >= params.get('amount_pct60_min', 0)
    mask &= events['close_t1'] >= events['close'] * params.get('day2_min_close_vs_day1_close', 0)
    # The event pool retains every event; these are research hypotheses, not new live defaults.
    for factor, bounds in params.get('factor_bounds', {}).items():
        if factor not in events:
            raise ValueError(f'事件表缺少已批准因子: {factor}')
        mask &= events[factor].between(*bounds)
    return events.loc[mask].copy()


def event_outcomes(events, params, cost=None, diagnostic=False):
    cost = cost or config()['cost']
    selected = select_events(events, params, diagnostic)
    atr = selected['atr20_pct'].to_numpy(float)
    selected = selected.loc[np.isfinite(atr) & (atr > 0)].copy()
    trigger = np.maximum(selected['high_t1'].to_numpy(float), selected['open_t2'].to_numpy(float) * (1 + params.get('entry_min_high_from_open_pct_chg', 2.4) / 100))
    filled = (selected['observed_high_t2'].to_numpy() >= trigger) & (selected['observed_high_t2'].to_numpy() > selected['high_t1'].to_numpy())
    selected = selected.loc[filled].copy()
    trigger = trigger[filled]
    entry = trigger * (1 + cost['slippage_rate'])
    stop_fraction = np.minimum(.95, np.maximum(.001, selected['atr20_pct'].to_numpy(float) * params.get('stop_atr_k', 1)))
    stop = entry * (1 - stop_fraction)
    hold = int(params.get('hold_days', 5))
    if not 1 <= hold <= 10:
        raise ValueError('事件路径支持hold_days为1至10')
    exit_price = selected[f'path_close_d{hold}'].to_numpy(float).copy()
    exit_dates = selected[f'path_date_d{hold}'].to_numpy().copy()
    pending = np.ones(len(selected), dtype=bool)
    for day in range(1, hold + 1):
        hit = pending & (selected[f'path_low_d{day}'].to_numpy(float) <= stop) & (selected[f'path_volume_d{day}'].to_numpy(float) > 0)
        exit_price[hit] = np.minimum(selected[f'path_open_d{day}'].to_numpy(float)[hit], stop[hit])
        exit_dates[hit] = selected[f'path_date_d{day}'].to_numpy()[hit]
        pending[hit] = False
    selected['proxy_entry_price'] = entry
    selected['proxy_exit_price'] = exit_price * (1 - cost['slippage_rate'])
    selected['proxy_exit_date'] = exit_dates
    selected['net_return'] = selected['proxy_exit_price'] * (1 - cost['commission_rate'] - cost['stamp_tax_rate']) / (entry * (1 + cost['commission_rate'])) - 1
    return selected.dropna(subset=['net_return', 'proxy_exit_date'])


def evaluate(events, params, calendar, cost=None, initial_cash=None, diagnostic=False):
    """Daily path proxy. Ignores intraminute ordering, partial exits and capacity."""
    settings = config()
    cost = cost or settings['cost']
    initial_cash = float(initial_cash or settings['initial_cash'])
    outcomes = event_outcomes(events, params, cost, diagnostic=True) if diagnostic else event_outcomes(events, params, cost)
    by_date = {day: rows.to_dict('records') for day, rows in outcomes.groupby('t2_date')}
    cash, positions, trades, curve = initial_cash, {}, [], []
    previous = initial_cash
    for day in calendar:
        for symbol, item in list(positions.items()):
            if item['row']['proxy_exit_date'] == day:
                price = float(item['row']['proxy_exit_price'])
                gross = price * item['quantity']
                fees, tax = gross * cost['commission_rate'], gross * cost['stamp_tax_rate']
                cash += gross - fees - tax
                pnl = gross - fees - tax - item['basis']
                trades.append(dict(symbol=symbol, trade_date=day, side='sell', quantity=item['quantity'], price=price, amount=gross, commission=fees, tax=tax, pnl=pnl, pnl_pct=pnl / item['basis']))
                del positions[symbol]
        tied = sorted(by_date.get(day, []), key=lambda r: r['symbol'])
        seed = int(hashlib.sha256(f'{day}|{digest(params)}'.encode()).hexdigest()[:8], 16)
        for index in np.random.default_rng(seed).permutation(len(tied)):
            row = tied[index]
            slots = int(params.get('max_positions', 1)) - len(positions)
            if slots <= 0 or row['symbol'] in positions:
                continue
            price = float(row['proxy_entry_price'])
            lot = board_lot_size(row['symbol'])
            qty = int(cash / slots / (price * (1 + cost['commission_rate'])) / lot) * lot
            if qty <= 0:
                continue
            gross = qty * price
            fee = gross * cost['commission_rate']
            basis = gross + fee
            cash -= basis
            prices = {row['t2_date']: row['observed_close_t2'], **{row.get(f'path_date_d{d}'): row.get(f'path_close_d{d}') for d in range(1, 11)}}
            positions[row['symbol']] = {'row': row, 'quantity': qty, 'basis': basis, 'prices': prices, 'last_price': row['observed_close_t2']}
            trades.append(dict(symbol=row['symbol'], trade_date=day, side='buy', quantity=qty, price=price, amount=gross, commission=fee, tax=0))
        market_value = 0.0
        for item in positions.values():
            value = item['prices'].get(day)
            if value is not None and np.isfinite(value):
                item['last_price'] = float(value)
            market_value += item['quantity'] * item['last_price']
        total = cash + market_value
        curve.append(dict(trade_date=day, cash=cash, market_value=market_value, total_value=total, daily_return=total / previous - 1))
        previous = total
    return {'engine': 'event_proxy', 'metrics': calculate_metrics(curve, trades, initial_cash), 'equity_curve': curve, 'trades': trades, 'approximation': '日线事件代理；不含分钟先后、分批退出、容量；未校准前只可粗排'}
