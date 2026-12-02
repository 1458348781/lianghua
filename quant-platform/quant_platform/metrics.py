from __future__ import annotations

import math
from statistics import mean, pstdev
from typing import Any


METRICS_VERSION = "net-round-trip-v3"


def initial_value(curve: list[dict[str, Any]], initial_cash: float | None = None) -> float:
    if initial_cash is not None:
        return float(initial_cash)
    return float(curve[0]["total_value"]) / (1 + float(curve[0].get("daily_return", 0)))


def closed_positions(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate partial exits into flat-to-flat positions, including costs."""
    active: dict[str, dict[str, float]] = {}
    closed = []
    for trade in trades:
        symbol = trade["symbol"]
        quantity = float(trade["quantity"])
        if trade['side'] == 'corporate_action':
            if symbol not in active:
                raise ValueError(f'公司行为没有对应持仓: {symbol}')
            active[symbol]['quantity'] += quantity
            continue
        gross = float(trade.get("amount", float(trade["price"]) * quantity))
        fees = float(trade.get("commission", 0)) + float(trade.get("tax", 0))
        if trade["side"] == "buy":
            item = active.setdefault(symbol, {"quantity": 0.0, "cost": 0.0, "proceeds": 0.0})
            item["quantity"] += quantity
            item["cost"] += gross + fees
        else:
            item = active.get(symbol)
            if item is None or quantity > item["quantity"] + 1e-6:
                raise ValueError(f"卖出数量没有对应买入记录: {symbol}")
            item["quantity"] -= quantity
            item["proceeds"] += gross - fees
            if item["quantity"] <= 1e-6:
                pnl = item["proceeds"] - item["cost"]
                closed.append({"pnl": pnl, "pnl_pct": pnl / item["cost"] if item["cost"] else 0.0, "exit_date": trade.get("trade_date", "")})
                del active[symbol]
    return closed


def calculate_metrics(equity_curve: list[dict[str, Any]], trades: list[dict[str, Any]], initial_cash: float | None = None) -> dict[str, Any]:
    if not equity_curve:
        return {}
    values = [float(row["total_value"]) for row in equity_curve]
    returns = [float(row.get("daily_return", 0)) for row in equity_curve]
    start = initial_value(equity_curve, initial_cash)
    end = values[-1]
    cumulative_return = end / start - 1 if start else 0.0
    periods = max(1, len(values))
    annual_return = (end / start) ** (252 / periods) - 1 if start and end > 0 else 0.0
    volatility = pstdev(returns) * math.sqrt(252) if len(returns) > 1 else 0.0
    sharpe = mean(returns) * 252 / volatility if volatility else 0.0
    max_drawdown = _max_drawdown([start, *values])
    wins = _estimate_wins(trades)
    closed_trades = wins["wins"] + wins["losses"]
    win_rate = wins["wins"] / closed_trades if closed_trades else 0.0
    sells = [trade for trade in trades if trade.get("side") == "sell"]
    net_trade_returns = [trade["pnl_pct"] for trade in closed_positions(trades)]
    price_returns = [float(trade.get("price_return") or trade.get("pnl_pct") or 0) for trade in sells]
    return {
        "metrics_version": METRICS_VERSION,
        "cumulative_return": round(cumulative_return, 6),
        "annual_return": round(annual_return, 6) if periods >= 120 else None,
        "annualization_valid": periods >= 120,
        "trading_days": periods,
        "max_drawdown": round(max_drawdown, 6),
        "sharpe": round(sharpe, 4),
        "volatility": round(volatility, 6),
        "win_rate": round(win_rate, 6),
        "trade_count": closed_trades,
        "closed_position_count": closed_trades,
        "winning_position_count": wins["wins"],
        "order_count": len(trades),
        "buy_count": sum(trade.get("side") == "buy" for trade in trades),
        "sell_count": len(sells),
        "final_value": round(end, 2),
        "avg_trade_return": round(mean(net_trade_returns), 6) if net_trade_returns else 0.0,
        "best_trade_return": round(max(net_trade_returns), 6) if net_trade_returns else 0.0,
        "worst_trade_return": round(min(net_trade_returns), 6) if net_trade_returns else 0.0,
        "best_price_return": round(max(price_returns), 6) if price_returns else 0.0,
    }


def _max_drawdown(values: list[float]) -> float:
    peak = values[0]
    drawdown = 0.0
    for value in values:
        peak = max(peak, value)
        if peak:
            drawdown = min(drawdown, value / peak - 1)
    return drawdown


def _estimate_wins(trades: list[dict[str, Any]]) -> dict[str, int]:
    closed = closed_positions(trades)
    wins = sum(item["pnl"] > 0 for item in closed)
    return {"wins": wins, "losses": len(closed) - wins}


def equity_with_drawdown(equity_curve: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not equity_curve:
        return []
    start = initial_value(equity_curve)
    peak = start
    result = []
    for row in equity_curve:
        value = float(row["total_value"])
        peak = value if peak is None else max(peak, value)
        drawdown = value / peak - 1 if peak else 0.0
        item = dict(row)
        item["net_value"] = value / start if start else 0.0
        item["drawdown"] = drawdown
        result.append(item)
    return result


def monthly_returns(equity_curve: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not equity_curve:
        return []
    grouped: dict[str, float] = {}
    for row in equity_curve:
        grouped[row["trade_date"][:7]] = float(row["total_value"])
    output = []
    previous = initial_value(equity_curve)
    for month, value in sorted(grouped.items()):
        output.append({"month": month, "return": value / previous - 1 if previous else 0.0})
        previous = value
    return output
