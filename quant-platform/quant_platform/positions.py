from __future__ import annotations
from pathlib import Path
from datetime import datetime
from typing import Any
from .data_sources import normalize_symbol
from .strategy import DIVERGENCE_2024_2026_PARAMS as DEFAULT_PARAMS
from .execution import board_lot_size
from .position_store import load as load_position_payload, save as save_position_payload, transactional
INITIAL_CAPITAL = 1_000_000.0

@transactional(lambda position_file, *args, **kwargs: position_file)
def auto_track_positions(position_file: Path, rows: list[dict[str, Any]], initial_capital: float = INITIAL_CAPITAL) -> int:
    payload = load_position_payload(position_file)
    positions = payload.setdefault("positions", [])
    max_positions = max(1, int(DEFAULT_PARAMS.get("max_positions", 4)))
    existing = {
        normalize_symbol(str(item.get("symbol") or ""))
        for item in positions
        if item.get("active", True) and item.get("symbol")
    }
    slots = max(0, max_positions - len(existing))
    if slots <= 0:
        return 0
    added = 0
    sorted_rows = sorted(
        rows,
        key=lambda item: (
            str(item.get("trigger_time") or item.get("quote_time") or ""),
            normalize_symbol(str(item.get("symbol") or "")),
        ),
    )
    for row in sorted_rows:
        if added >= slots:
            break
        if cooldown_active(payload, str(row.get("entry_date") or datetime.now().date().isoformat())):
            continue
        symbol = normalize_symbol(str(row.get("symbol") or ""))
        entry_price = float(row.get("entry_price") or 0) * (1 + float(row.get("slippage_rate", 0.001)))
        if not symbol or symbol in existing or entry_price <= 0:
            continue
        amount = next_position_amount(payload, max_positions, initial_capital)
        lot_size = board_lot_size(symbol)
        quantity = int(amount / (entry_price * 1.0003) / lot_size) * lot_size
        if amount <= 0 or quantity <= 0:
            continue
        amount = quantity * entry_price * 1.0003
        positions.append(
            {
                "symbol": symbol,
                "name": row.get("name") or "",
                "entry_date": row.get("entry_date") or datetime.now().date().isoformat(),
                "entry_price": round(entry_price, 4),
                "quantity": quantity,
                "lot_size": lot_size,
                "amount": round(amount, 2),
                "entry_amount": round(amount, 2),
                "hold_days": int(row.get("hold_days") or DEFAULT_PARAMS.get("hold_days", 5)),
                "partial_taken": False,
                "partial2_taken": False,
                "active": True,
                "source": row.get("source") or "realtime_triggered",
                "trigger_time": row.get("trigger_time") or "",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        existing.add(symbol)
        added += 1
    if added:
        save_position_payload(position_file, payload)
    return added


def cooldown_active(payload, entry_date):
    since = payload.get("cooldown_from_date")
    days = int(DEFAULT_PARAMS.get("large_loss_cooldown_days") or 0)
    if not since or days <= 0:
        return False
    if entry_date <= since:
        return True
    from .storage import MarketDatabase
    with MarketDatabase().connect() as conn:
        elapsed = conn.execute("select count(distinct trade_date) from stock_daily where trade_date > ? and trade_date < ?", (since, entry_date)).fetchone()[0] + 1
    return elapsed <= days


def next_position_amount(payload: dict[str, Any], max_positions: int, initial_capital: float) -> float:
    positions = payload.get("positions", [])
    active_positions = [
        item
        for item in positions
        if item.get("active", True) and item.get("symbol")
    ]
    active_count = len(active_positions)
    remaining_slots = max(1, max_positions - active_count)
    used_amount = sum(position_entry_amount(item) for item in active_positions)
    realized_pnl = sum(closed_realized_pnl(item) for item in payload.get("closed_positions", []))
    available_cash = max(0.0, float(initial_capital or INITIAL_CAPITAL) + realized_pnl - used_amount)
    return available_cash / remaining_slots


def position_entry_amount(position: dict[str, Any]) -> float:
    amount = safe_float(position.get("entry_amount")) or safe_float(position.get("amount"))
    if amount > 0:
        return amount
    quantity = safe_float(position.get("quantity"))
    entry_price = safe_float(position.get("entry_price"))
    return max(0.0, quantity * entry_price)


def closed_realized_pnl(position: dict[str, Any]) -> float:
    pnl = safe_float(position.get("realized_pnl"))
    if pnl:
        return pnl
    exit_amount = safe_float(position.get("exit_amount"))
    entry_amount = position_entry_amount(position)
    return exit_amount - entry_amount if exit_amount > 0 and entry_amount > 0 else 0.0


def safe_float(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
