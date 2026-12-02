from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Any
from .strategy import DivergenceStrategy
from .price_limits import locked_bar, limit_ratio, limit_price
import math

EXECUTION_VERSION = "minute-v4-research"

@dataclass
class Position:
    symbol: str
    entry_date: str
    entry_time: str
    entry_price: float
    amount: float
    quantity: float
    high_watermark: float = 0.0
    partial_taken: bool = False
    partial2_taken: bool = False
    stop_fraction: float | None = None
    atr20_pct: float = 0.0


def account_equity(cash: float, positions: dict[str, Position], prices: dict[str, float]) -> float:
    return cash + sum(position.quantity * float(prices.get(symbol) or position.entry_price) for symbol, position in positions.items())


def force_exit_positions(
    *,
    positions: dict[str, Position],
    trades: list[dict[str, Any]],
    trade_date: str,
    current_time: str,
    prices: dict[str, float],
    cash: float,
    commission_rate: float,
    stamp_tax_rate: float,
    slippage_rate: float,
    reason: str,
    blocked_symbols: set[str] | None = None,
    ) -> float:
    for symbol, position in list(positions.items()):
        if trade_date == position.entry_date or symbol in (blocked_symbols or set()):
            continue
        raw_price = float(prices.get(symbol) or position.entry_price)
        if raw_price <= 0:
            continue
        exit_price = raw_price * (1 - slippage_rate)
        gross = position.quantity * exit_price
        commission = gross * commission_rate
        tax = gross * stamp_tax_rate
        proceeds = gross - commission - tax
        pnl = proceeds - position.amount
        trades.append(
            {
                "trade_date": trade_date,
                "trade_time": current_time,
                "symbol": symbol,
                "side": "sell",
                "quantity": position.quantity,
                "price": round(exit_price, 4),
                "amount": gross,
                "commission": commission,
                "tax": tax,
                "reason": reason,
                "pnl": pnl,
                "pnl_pct": pnl / position.amount if position.amount else 0.0,
                "price_return": exit_price / position.entry_price - 1 if position.entry_price else 0.0,
            }
        )
        cash += proceeds
        positions.pop(symbol, None)
    return cash


def process_intraday_events(
    minute_rows: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    positions: dict[str, Position],
    trades: list[dict[str, Any]],
    trade_date: str,
    daily_rows: dict[str, dict[str, dict[str, Any]]],
    strategy: DivergenceStrategy,
    params: dict[str, Any],
    calendar_index: dict[str, int],
    trade_index: int,
    account_state: dict[str, Any],
    hold_days: int,
    max_positions: int,
    cash: float,
    commission_rate: float,
    stamp_tax_rate: float,
    slippage_rate: float,
) -> float:
    exit_state: dict[str, dict[str, float]] = {}
    entry_state: dict[str, dict[str, float]] = {}
    triggered_symbols: set[str] = set()
    account_stop_drawdown = float(params.get("account_stop_drawdown") or 0.0)
    account_stop_cooldown_days = int(float(params.get("account_stop_cooldown_days") or 0))
    large_loss_cooldown_pct = float(params.get("large_loss_cooldown_pct") or 0.0)
    large_loss_cooldown_days = int(float(params.get("large_loss_cooldown_days") or 0))
    account_stop_triggered = False
    last_prices = account_state.setdefault("last_prices", {})
    ordered = sorted(minute_rows, key=lambda row: (str(row["trade_time"]), str(row["symbol"])))
    for _, group in groupby(ordered, key=lambda row: str(row["trade_time"])):
        batch = list(group)
        for row in batch:
            price = float(row.get("close") or row.get("open") or 0)
            if price > 0:
                last_prices[str(row["symbol"])] = price
        for phase in ("exit", "entry"):
            for row in batch:
                symbol = str(row["symbol"])
                current_time = str(row["trade_time"])
                if 'volume' in row and float(row['volume'] or 0) <= 0:
                    continue
                previous_close = float(daily_rows.get(symbol, {}).get(trade_date, {}).get('pre_close') or 0)
                if locked_bar(row, previous_close, 'sell' if phase == 'exit' else 'buy'):
                    continue
                position = positions.get(symbol) if phase == "exit" else None
                if position is not None:
                    row_high = float(row["high"] or 0)
                    item = exit_state.setdefault(
                        symbol,
                        {
                            "high": row_high,
                            "low": float(row["low"] or 0),
                            "first_open": float(row["open"] or 0),
                            "first_seen": 1.0,
                        },
                    )
                    prior_peak = max(float(position.high_watermark or 0), position.entry_price)
                    item["high"] = max(float(item["high"]), row_high)
                    row_low = float(row["low"] or 0)
                    item["low"] = min(float(item["low"]), row_low) if item["low"] else row_low
                    exit_price = 0.0
                    reason = ""
                    if trade_date == position.entry_date:
                        item["first_seen"] = 0.0
                    else:
                        stop_price, stop_reason, open_reason = dynamic_stop_price(position, params, prior_peak)
                        if item.get("first_seen") == 1.0 and float(item.get("first_open") or 0) > 0 and float(item["first_open"]) <= stop_price:
                            exit_price = float(item["first_open"])
                            reason = open_reason
                        elif row_low <= stop_price:
                            exit_price = stop_price
                            reason = stop_reason
                        elif current_time[-8:] < "14:55:00":
                            partial_levels = [
                                (
                                    "partial_take_profit",
                                    "partial_taken",
                                    position.atr20_pct * float(params['partial_atr_k']) if params.get('partial_atr_k') else float(params.get("partial_take_profit_trigger") or 0.0),
                                    1 / 3 if params.get('partial_atr_k') else max(0.0, min(0.95, float(params.get("partial_take_profit_ratio") or 0.0))),
                                ),
                                (
                                    "partial_take_profit2",
                                    "partial2_taken",
                                    position.atr20_pct * float(params['partial_atr_k']) * 2 if params.get('partial_atr_k') else float(params.get("partial_take_profit2_trigger") or 0.0),
                                    .5 if params.get('partial_atr_k') else max(0.0, min(0.95, float(params.get("partial_take_profit2_ratio") or 0.0))),
                                ),
                            ]
                            for partial_reason, partial_flag, partial_trigger, partial_ratio in partial_levels:
                                if not (math.isfinite(partial_trigger) and math.isfinite(partial_ratio) and 0 < partial_trigger < .5 and 0 < partial_ratio < 1):
                                    continue
                                partial_price = position.entry_price * (1 + partial_trigger)
                                if (
                                    bool(getattr(position, partial_flag))
                                    or partial_trigger <= 0
                                    or partial_ratio <= 0
                                    or row_high < partial_price
                                ):
                                    continue
                                lot_size = board_lot_size(symbol)
                                sell_quantity = int(position.quantity * partial_ratio / lot_size) * lot_size
                                if sell_quantity >= position.quantity:
                                    sell_quantity = int((position.quantity - lot_size) / lot_size) * lot_size
                                if sell_quantity > 0:
                                    part_exit_price = partial_price * (1 - slippage_rate)
                                    gross = sell_quantity * part_exit_price
                                    commission = gross * commission_rate
                                    tax = gross * stamp_tax_rate
                                    basis_ratio = sell_quantity / position.quantity if position.quantity else 0.0
                                    cost_basis = position.amount * basis_ratio
                                    proceeds = gross - commission - tax
                                    pnl = proceeds - cost_basis
                                    trades.append(
                                        {
                                            "trade_date": trade_date,
                                            "trade_time": current_time,
                                            "symbol": symbol,
                                            "side": "sell",
                                            "quantity": sell_quantity,
                                            "price": round(part_exit_price, 4),
                                            "amount": gross,
                                            "commission": commission,
                                            "tax": tax,
                                            "reason": partial_reason,
                                            "pnl": pnl,
                                            "pnl_pct": pnl / cost_basis if cost_basis else 0.0,
                                            "price_return": part_exit_price / position.entry_price - 1 if position.entry_price else 0.0,
                                        }
                                    )
                                    cash += proceeds
                                    position.amount -= cost_basis
                                    position.quantity -= sell_quantity
                                    setattr(position, partial_flag, True)
                        elif current_time[-8:] >= "14:55:00":
                            daily_row = daily_rows.get(symbol, {}).get(trade_date, {})
                            pre_close = float(daily_row.get("pre_close") or daily_row.get("open") or 0)
                            minute_day = {
                                "trade_date": trade_date,
                                "open": 0,
                                "high": item["high"],
                                "low": item["low"],
                                "close": float(row["close"] or 0),
                                "pre_close": pre_close,
                                "pct_chg": float(row["close"] or 0) / pre_close * 100 - 100 if pre_close else 0.0,
                            }
                            fixed_research_exit = bool(params.get('research_fixed_hold_exit'))
                            if not fixed_research_exit and strategy._is_limit_up(symbol, minute_day):  # type: ignore[attr-defined]
                                item["first_seen"] = 0.0
                                position.high_watermark = max(prior_peak, float(item["high"]), row_high)
                                continue
                            if not fixed_research_exit and strategy._hit_limit_up(symbol, minute_day):  # type: ignore[attr-defined]
                                exit_price = float(row["close"] or 0)
                                reason = "limit_failed"
                            elif hold_days > 0 and held_days_after_entry(calendar_index, position.entry_date, trade_date) >= hold_days and (not fixed_research_exit or current_time[-8:] >= '15:00:00'):
                                exit_price = float(row["close"] or 0)
                                reason = "expiry"
                        item["first_seen"] = 0.0
                    if exit_price > 0:
                        exit_price *= 1 - slippage_rate
                        gross = position.quantity * exit_price
                        commission = gross * commission_rate
                        tax = gross * stamp_tax_rate
                        proceeds = gross - commission - tax
                        pnl = proceeds - position.amount
                        trades.append(
                            {
                                "trade_date": trade_date,
                                "trade_time": current_time,
                                "symbol": symbol,
                                "side": "sell",
                                "quantity": position.quantity,
                                "price": round(exit_price, 4),
                                "amount": gross,
                                "commission": commission,
                                "tax": tax,
                                "reason": reason,
                                "pnl": pnl,
                                "pnl_pct": pnl / position.amount if position.amount else 0.0,
                                "price_return": exit_price / position.entry_price - 1 if position.entry_price else 0.0,
                            }
                        )
                        cash += proceeds
                        positions.pop(symbol, None)
                        pnl_pct = pnl / position.amount if position.amount else 0.0
                        if large_loss_cooldown_pct > 0 and large_loss_cooldown_days > 0 and pnl_pct <= -large_loss_cooldown_pct:
                            account_state["cooldown_until_index"] = max(
                                int(account_state.get("cooldown_until_index", -1)),
                                trade_index + large_loss_cooldown_days,
                            )
                    if symbol in positions:
                        position.high_watermark = max(prior_peak, float(item["high"]), row_high)

                    if (
                        account_stop_drawdown > 0
                        and not account_stop_triggered
                        and positions
                    ):
                        peak_equity = max(float(account_state.get("peak_equity") or 0.0), cash)
                        current_equity = account_equity(cash, positions, last_prices)
                        if peak_equity > 0 and current_equity / peak_equity - 1 <= -account_stop_drawdown:
                            cash = force_exit_positions(
                                positions=positions,
                                trades=trades,
                                trade_date=trade_date,
                                current_time=current_time,
                                prices=last_prices,
                                cash=cash,
                                commission_rate=commission_rate,
                                stamp_tax_rate=stamp_tax_rate,
                                slippage_rate=slippage_rate,
                                reason="account_stop",
                                blocked_symbols={s for s in positions if not any(str(r['symbol']) == s and float(r.get('volume', 1) or 0) > 0 and not locked_bar(r, float(daily_rows.get(s, {}).get(trade_date, {}).get('pre_close') or 0), 'sell') for r in batch)},
                            )
                            account_state["cooldown_until_index"] = max(
                                int(account_state.get("cooldown_until_index", -1)),
                                trade_index + max(0, account_stop_cooldown_days),
                            )
                            account_stop_triggered = True

                if phase == "exit":
                    continue
                if symbol not in candidates or symbol in triggered_symbols:
                    continue
                if account_stop_triggered or int(account_state.get("cooldown_until_index", -1)) >= trade_index:
                    continue
                previous = candidates[symbol]["previous_row"]
                item = entry_state.setdefault(
                    symbol,
                    {
                        "open": float(candidates[symbol].get('entry_open') or row["open"] or 0),
                        "high": float(row["high"] or 0),
                        "low": float(row["low"] or 0),
                        "volume": 0.0,
                        "amount": 0.0,
                        "opening_amount": 0.0,
                        "triggered": 0.0,
                        "trigger_price": 0.0,
                        "confirm_count": 0.0,
                    },
                )
                item["high"] = max(float(item["high"]), float(row["high"] or 0))
                row_low = float(row["low"] or 0)
                item["low"] = min(float(item["low"]), row_low) if item["low"] else row_low
                item["volume"] += float(row.get("volume") or 0)
                item["amount"] += float(row.get("amount") or 0)
                if current_time[-8:] < '10:00:00':
                    item['opening_amount'] += float(row.get('amount') or 0)
                pre_close = float(previous.get("close") or 0)
                close = float(row["close"] or 0)
                entry_row = {
                    "symbol": symbol,
                    "trade_date": trade_date,
                    "open": item["open"],
                    "high": item["high"],
                    "low": item["low"],
                    "close": close,
                    "pre_close": pre_close,
                    "volume": item["volume"],
                    "amount": item["amount"],
                    "turnover": 0.0,
                    "pct_chg": close / pre_close * 100 - 100 if pre_close else 0.0,
                    "is_st": 0,
                }
                entry_mode = params.get('research_entry_mode','breakout')
                if entry_mode == 'breakout':
                    if not strategy._entry_day_ok(previous, entry_row):  # type: ignore[attr-defined]
                        continue
                    raw_entry_price = max(float(row['open'] or 0), strategy._entry_price(previous, entry_row))
                elif entry_mode in ('open','close'):
                    if entry_mode == 'close' and current_time[-8:] != '15:00:00':
                        continue
                    raw_entry_price = float(row['open'] if entry_mode == 'open' else row['close'])
                else:
                    raise ValueError(f'未知研究入场模式: {entry_mode}')
                if float(row["high"] or 0) < raw_entry_price:
                    continue
                if params.get('research_collect_frequency'):
                    account_state.setdefault('triggered_opportunities',set()).add((trade_date,symbol))
                confirm_bars = int(float(params.get("entry_confirm_bars") or 0))
                confirm_pullback = max(0.0, float(params.get("entry_confirm_pullback") or 0.0))
                if confirm_bars > 0:
                    if item.get("triggered") != 1.0:
                        item["triggered"] = 1.0
                        item["trigger_price"] = raw_entry_price
                        item["confirm_count"] = 0.0
                    raw_entry_price = float(item.get("trigger_price") or raw_entry_price)
                    if row_low <= raw_entry_price * (1 - confirm_pullback):
                        item["confirm_count"] = 0.0
                        continue
                    if close < raw_entry_price:
                        continue
                    item["confirm_count"] = float(item.get("confirm_count") or 0.0) + 1.0
                    if item["confirm_count"] < confirm_bars:
                        continue
                    raw_entry_price = max(raw_entry_price, close)
                if symbol in positions or len(positions) >= max_positions:
                    if symbol not in positions and params.get('research_collect_frequency'):
                        account_state.setdefault('capacity_blocked',set()).add((trade_date,symbol))
                    continue
                remaining_slots = max(1, max_positions - len(positions))
                budget = cash / remaining_slots
                nominal = float(params.get('research_nominal_capital') or 0)
                if nominal > 0:
                    budget = nominal / max_positions
                atr = float(candidates[symbol].get('atr20_pct') or 0)
                participation = float(params.get('participation_rate') or 0)
                if (params.get('stop_atr_k') or params.get('partial_atr_k') or participation) and (not math.isfinite(atr) or atr <= 0):
                    account_state['skipped_bad_atr'] = account_state.get('skipped_bad_atr', 0) + 1
                    triggered_symbols.add(symbol)
                    continue
                impact = 0.0
                if participation:
                    observed_amount = float(item['opening_amount'])
                    previous_amount = float(candidates[symbol].get('prior_amount5') or 0)
                    if observed_amount <= 0:
                        continue
                    if previous_amount <= 0 or atr <= 0:
                        raise ValueError('容量模式需要截至当前分钟的成交额、历史日均成交额和ATR')
                    budget = min(budget, observed_amount * participation, previous_amount * float(params.get('prior_amount_rate', .1)))
                    impact = float(params.get('impact_coefficient', .35)) * math.sqrt(budget / observed_amount) * atr
                entry_price = raw_entry_price * (1 + slippage_rate)
                entry_price *= 1 + impact
                if participation and entry_price > limit_price(pre_close, limit_ratio(symbol, trade_date)):
                    continue
                lot_size = board_lot_size(symbol)
                quantity = int(budget / entry_price / lot_size) * lot_size if entry_price > 0 else 0
                if quantity <= 0:
                    continue
                gross = quantity * entry_price
                commission = gross * commission_rate
                if nominal <= 0 and gross + commission > cash and entry_price > 0:
                    quantity = int(cash / (entry_price * (1 + commission_rate)) / lot_size) * lot_size
                    gross = quantity * entry_price
                    commission = gross * commission_rate
                if quantity <= 0:
                    continue
                triggered_symbols.add(symbol)
                cash -= gross + commission
                if params.get('research_collect_frequency'):
                    account_state.setdefault('capacity_blocked',set()).discard((trade_date,symbol))
                positions[symbol] = Position(symbol, trade_date, current_time, entry_price, gross + commission, quantity, stop_fraction=min(.95, atr * float(params['stop_atr_k'])) if params.get('stop_atr_k') else None, atr20_pct=atr)
                trades.append(
                    {
                        "trade_date": trade_date,
                        "trade_time": current_time,
                        "symbol": symbol,
                        "side": "buy",
                        "quantity": quantity,
                        "price": round(entry_price, 4),
                        "amount": gross,
                        "commission": commission,
                        "tax": 0.0,
                        "reason": "minute breakout entry",
                        "participation": gross / float(item['amount']) if item['amount'] else 0.0,
                        "impact_rate": impact,
                    }
                )
    return cash


def held_days_after_entry(calendar_index: dict[str, int], entry_date: str, trade_date: str) -> int:
    return max(0, int(calendar_index.get(trade_date, 0)) - int(calendar_index.get(entry_date, 0)))


def dynamic_stop_price(position: Position, params: dict[str, Any], peak_price: float) -> tuple[float, str, str]:
    fraction = position.stop_fraction
    base_stop = position.entry_price * (1 - fraction) if fraction is not None and math.isfinite(fraction) and fraction > 0 else position.entry_price * (1 + float(params["stop_loss"]))
    if params.get('research_disable_stop'):
        base_stop = -float('inf')
    stop_price = base_stop
    stop_reason = "stop"
    open_reason = "stop_open"
    if position.entry_price <= 0:
        return stop_price, stop_reason, open_reason

    peak_return = peak_price / position.entry_price - 1 if peak_price > 0 else 0.0
    protect_trigger = float(params.get("profit_protect_trigger") or 0.0)
    protect_floor = float(params.get("profit_protect_floor") or 0.0)
    if protect_trigger > 0 and peak_return >= protect_trigger:
        protect_stop = position.entry_price * (1 + protect_floor)
        if protect_stop > stop_price:
            stop_price = protect_stop
            stop_reason = "profit_protect"
            open_reason = "profit_protect_open"

    trailing_trigger = float(params.get("trailing_stop_trigger") or 0.0)
    trailing_drawdown = float(params.get("trailing_stop_drawdown") or 0.0)
    if trailing_trigger > 0 and trailing_drawdown > 0 and peak_return >= trailing_trigger:
        trailing_stop = peak_price * (1 - trailing_drawdown)
        if trailing_stop > stop_price:
            stop_price = trailing_stop
            stop_reason = "trailing_stop"
            open_reason = "trailing_stop_open"
    return stop_price, stop_reason, open_reason


def board_lot_size(symbol: str) -> int:
    normalized = str(symbol).upper()
    if "." in normalized:
        code, exchange = normalized.split(".", 1)
    else:
        code, exchange = normalized[:6], ""
    return 200 if exchange == "SZ" and code.startswith(("300", "301")) else 100
