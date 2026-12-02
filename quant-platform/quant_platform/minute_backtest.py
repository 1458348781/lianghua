from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except Exception:  # pragma: no cover - optional parquet support
    pd = None  # type: ignore[assignment]

from .data_sources import normalize_symbol
from .metrics import calculate_metrics
from .minute_data import complete_symbols, require_coverage
from .storage import MarketDatabase
from .strategy import DivergenceStrategy
from .execution import Position as MinutePosition, process_intraday_events, dynamic_stop_price, board_lot_size, EXECUTION_VERSION
from .candidate_features import build_setup_features_by_date, setup_feature_ok
from types import SimpleNamespace
from .config import MINUTE_PARQUET_ROOT as DEFAULT_MINUTE_PARQUET_ROOT


class DivergenceMinuteBacktestEngine:
    def __init__(self, db: MarketDatabase, config: dict[str, Any]) -> None:
        self.db = db
        self.config = self._normalize_config(config)
        self.strategy = DivergenceStrategy(**self.config.get("params", {}))
        self.symbol_names: dict[str, str] = {}
        self.positions_history: list[dict[str, Any]] = []
        self.minute_days_loaded = 0
        self.minute_days_missing = 0

    def run(self) -> dict[str, Any]:
        symbols = self.config["symbols"]
        start_date = self.config["start_date"]
        end_date = self.config["end_date"]
        data_start_date = self.config.get("data_start_date", start_date)
        history = self.db.query_many(symbols, data_start_date, end_date)
        symbols = [symbol for symbol in symbols if symbol in history]
        calendar = self.db.get_calendar(symbols, start_date, end_date)
        if len(calendar) < 2:
            raise ValueError("可用行情数据不足，请先下载更长时间范围的数据")

        self.config["symbols"] = symbols
        self.config["calendar"] = calendar
        self.config["calendar_index"] = {trade_date: index for index, trade_date in enumerate(calendar)}
        self.config["execution_mode"] = "minute"
        self.config["execution_version"] = EXECUTION_VERSION
        profiles = self.db.symbol_profiles(symbols)
        self.symbol_names = {symbol: profiles.get(symbol, {}).get("name", "") for symbol in symbols}

        candidates_by_date = self._build_candidates_by_date(history, start_date, end_date)
        cash = float(self.config["initial_cash"])
        commission_rate = float(self.config["commission_rate"])
        slippage_rate = float(self.config["slippage_rate"])
        stamp_tax_rate = float(self.config["stamp_tax_rate"])
        max_positions = max(1, int(self.strategy.params.get("max_positions") or 1))
        hold_days = int(self.strategy.params.get("hold_days") or 0)
        positions: dict[str, MinutePosition] = {}
        trades: list[dict[str, Any]] = []
        equity_curve: list[dict[str, Any]] = []
        daily_rows = {symbol: {row["trade_date"]: row for row in rows} for symbol, rows in history.items()}
        risk_state: dict[str, Any] = {"cooldown_until_index": -1, "peak_equity": cash, "last_prices": {}}

        for trade_index, trade_date in enumerate(calendar):
            if int(risk_state.get("cooldown_until_index", -1)) >= trade_index:
                day_candidates = {}
            else:
                day_candidates = candidates_by_date.get(trade_date, {})
            minute_symbols = sorted(set(day_candidates) | set(positions))
            minute_rows = self._query_minutes(trade_date, minute_symbols)
            required = [symbol for symbol in minute_symbols if float(daily_rows.get(symbol, {}).get(trade_date, {}).get("volume", 1)) > 0]
            require_coverage(minute_rows, required, trade_date)
            if minute_symbols:
                if minute_rows:
                    self.minute_days_loaded += 1
                else:
                    self.minute_days_missing += 1

            cash = self._process_intraday_events(
                minute_rows=minute_rows,
                candidates=day_candidates,
                positions=positions,
                trades=trades,
                trade_date=trade_date,
                trade_index=trade_index,
                risk_state=risk_state,
                daily_rows=daily_rows,
                hold_days=hold_days,
                max_positions=max_positions,
                cash=cash,
                commission_rate=commission_rate,
                stamp_tax_rate=stamp_tax_rate,
                slippage_rate=slippage_rate,
            )

            close_prices = self._close_prices_for_date(daily_rows, trade_date, positions)
            market_value = sum(pos.quantity * close_prices.get(symbol, pos.entry_price) for symbol, pos in positions.items())
            total_value = cash + market_value
            risk_state["peak_equity"] = max(float(risk_state["peak_equity"]), total_value)
            previous = equity_curve[-1]["total_value"] if equity_curve else float(self.config["initial_cash"])
            equity_curve.append(
                {
                    "trade_date": trade_date,
                    "cash": round(cash, 2),
                    "market_value": round(market_value, 2),
                    "total_value": round(total_value, 2),
                    "daily_return": total_value / previous - 1 if previous else 0.0,
                }
            )
            self._snapshot_positions(trade_date, positions, close_prices)

        metrics = calculate_metrics(equity_curve, trades, float(self.config["initial_cash"]))
        metrics["buy_count"] = sum(1 for trade in trades if trade.get("side") == "buy")
        metrics["sell_count"] = sum(1 for trade in trades if trade.get("side") == "sell")
        return {
            "id": str(uuid.uuid4())[:8],
            "config": self.config,
            "metrics": metrics,
            "equity_curve": equity_curve,
            "positions_history": self.positions_history,
            "trades": trades,
            "assumptions": [
                "分歧2页面回算使用分钟级触发：日线筛选 T/T+1 候选，分钟线盘中突破后买入。",
                "买入金额按剩余现金 / 剩余可开仓数量动态分配，普通 A 股按 100 股、创业板按 200 股向下取整。",
                "分钟线按时间顺序先处理已有持仓卖出，再处理当前分钟新买入；买入当天不卖，卖出释放的现金和仓位可用于后续触发。",
                "分钟数据优先读本地 SQLite stock_minute，不足时读取 D:\\BaiduNetdiskDownload\\1m_price 年度 parquet。",
                f"分钟数据命中交易日 {self.minute_days_loaded} 个，缺失交易日 {self.minute_days_missing} 个。命中不代表盘中分钟完整，正式验证需检查逐股票覆盖。",
            ],
        }

    def _normalize_config(self, config: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(config)
        normalized["symbols"] = [normalize_symbol(symbol) for symbol in config.get("symbols", [])]
        normalized.setdefault("initial_cash", 1_000_000)
        normalized.setdefault("commission_rate", 0.0003)
        normalized.setdefault("slippage_rate", 0.001)
        normalized.setdefault("stamp_tax_rate", 0.001)
        normalized.setdefault("params", {})
        normalized.setdefault("minute_parquet_root", str(DEFAULT_MINUTE_PARQUET_ROOT))
        if not normalized["symbols"]:
            raise ValueError("股票池不能为空")
        return normalized

    def _build_candidates_by_date(self, history, start_date, end_date):
        features = build_setup_features_by_date(SimpleNamespace(history=history, start_date=start_date, end_date=end_date))
        return {day: {symbol: {"previous_row": feature["previous_row"]} for symbol, feature in items.items() if setup_feature_ok(feature, self.strategy.params)} for day, items in features.items()}

    def _query_minutes(self, trade_date: str, symbols: list[str]) -> list[dict[str, Any]]:
        if not symbols:
            return []
        rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        sqlite_rows = self._query_minutes_sqlite(trade_date, symbols)
        for row in sqlite_rows:
            rows_by_key[(str(row["symbol"]), str(row["trade_time"]))] = row
        complete = complete_symbols(sqlite_rows)
        missing = [symbol for symbol in symbols if symbol not in complete]
        for row in self._query_minutes_parquet(trade_date, missing) if missing else []:
            rows_by_key.setdefault((str(row["symbol"]), str(row["trade_time"])), row)
        return sorted(rows_by_key.values(), key=lambda item: (str(item["trade_time"]), str(item["symbol"])))

    def _query_minutes_sqlite(self, trade_date: str, symbols: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        normalized = sorted({normalize_symbol(symbol) for symbol in symbols})
        with self.db.connect() as conn:
            for chunk in chunks(normalized, 700):
                marks = ",".join("?" for _ in chunk)
                sql = f"""
                    select symbol, trade_time, trade_date, open, high, low, close, volume, amount
                    from stock_minute
                    where trade_date = ? and symbol in ({marks})
                    order by trade_time, symbol
                """
                rows.extend(dict(row) for row in conn.execute(sql, [trade_date, *chunk]))
        return rows

    def _query_minutes_parquet(self, trade_date: str, symbols: list[str]) -> list[dict[str, Any]]:
        if pd is None:
            return []
        root = Path(str(self.config.get("minute_parquet_root") or DEFAULT_MINUTE_PARQUET_ROOT))
        path = root / trade_date[:4] / f"{trade_date.replace('-', '')}.parquet"
        if not path.exists():
            return []
        wanted = sorted({normalize_symbol(symbol) for symbol in symbols})
        columns = ["code", "trade_time", "date", "open", "high", "low", "close", "vol", "amount"]
        try:
            frame = pd.read_parquet(path, columns=columns, filters=[("code", "in", wanted)])
        except Exception:
            frame = pd.read_parquet(path, columns=columns)
            frame = frame[frame["code"].isin(wanted)]
        if frame.empty:
            return []
        frame = frame.rename(columns={"code": "symbol", "vol": "volume"})
        frame["trade_date"] = (
            frame["date"].astype(str).str.slice(0, 4)
            + "-"
            + frame["date"].astype(str).str.slice(4, 6)
            + "-"
            + frame["date"].astype(str).str.slice(6, 8)
        )
        frame = frame[["symbol", "trade_time", "trade_date", "open", "high", "low", "close", "volume", "amount"]]
        frame = frame.sort_values(["trade_time", "symbol"])
        return frame.to_dict("records")

    def _calendar_distance(self, entry_date: str, trade_date: str) -> int:
        calendar_index = self.config.get("calendar_index", {})
        return int(calendar_index.get(trade_date, 0)) - int(calendar_index.get(entry_date, 0)) + 1

    def _held_days_after_entry(self, entry_date: str, trade_date: str) -> int:
        calendar_index = self.config.get("calendar_index", {})
        return max(0, int(calendar_index.get(trade_date, 0)) - int(calendar_index.get(entry_date, 0)))

    def _dynamic_stop_price(self, position, peak_price):
        return dynamic_stop_price(position, self.strategy.params, peak_price)

    def _process_intraday_events(self, minute_rows, candidates, positions, trades, trade_date, trade_index, risk_state, daily_rows, hold_days, max_positions, cash, commission_rate, stamp_tax_rate, slippage_rate):
        cash = process_intraday_events(minute_rows, candidates, positions, trades, trade_date, daily_rows, self.strategy, self.strategy.params, self.config["calendar_index"], trade_index, risk_state, hold_days, max_positions, cash, commission_rate, stamp_tax_rate, slippage_rate)
        for trade in trades:
            trade.setdefault("name", self.symbol_names.get(trade["symbol"], ""))
        return cash

    def _close_prices_for_date(
        self,
        daily_rows: dict[str, dict[str, dict[str, Any]]],
        trade_date: str,
        positions: dict[str, MinutePosition],
    ) -> dict[str, float]:
        prices: dict[str, float] = {}
        for symbol, position in positions.items():
            row = daily_rows.get(symbol, {}).get(trade_date)
            prices[symbol] = float(row["close"]) if row else position.entry_price
        return prices

    def _snapshot_positions(
        self,
        trade_date: str,
        positions: dict[str, MinutePosition],
        prices: dict[str, float],
    ) -> None:
        for symbol, position in positions.items():
            price = prices.get(symbol, position.entry_price)
            self.positions_history.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "quantity": round(position.quantity, 4),
                    "price": price,
                    "market_value": round(position.quantity * price, 2),
                }
            )


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


