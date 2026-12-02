from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import replace
from datetime import date
from functools import lru_cache
from statistics import mean, stdev
from types import FunctionType
from uuid import uuid4

from .config import PROJECT_ROOT, WEB_DIR
from .metrics import monthly_returns

DEFAULT_STRATEGY_NAME = "three_asset_champion"
SOURCE_ARM = "BAG5_ADVMIN"
RESEARCH_ROOT = PROJECT_ROOT / "reports/iter-v2"
R91_DIR = RESEARCH_ROOT / "opt-20261202-r91"
R87_DATA = RESEARCH_ROOT / "opt-20261202-r87/data"
GOLD_QUOTES = RESEARCH_ROOT / "gold-diversification-20261106/data/quotes.csv"
SNAPSHOT_PATH = WEB_DIR / "champion-snapshot.json"
SNAPSHOT_FEES = (1.0, 2.0)
EQUAL_WEIGHT = 0.95 / 3
WEIGHTS = ("stock_weight", "gold_weight", "nasdaq_weight", "cash_reserve")
DEFAULT_PARAMS = {
    "allocation_mode": "equal_95", "allocation_label": "95% 三等分",
    "stock_weight": EQUAL_WEIGHT, "gold_weight": EQUAL_WEIGHT, "nasdaq_weight": EQUAL_WEIGHT,
    "cash_reserve": 0.05, "gold_symbol": "518880.SH", "nasdaq_symbol": "513100.SH",
    "rebalance_band": 0.02, "initial_cash": 100000.0,
    "start_date": "2018-01-01", "end_date": "2025-12-31", "cost_multiplier": 1.0, "phase_offset": 0,
    "commission_rate": 0.0003, "stamp_tax_rate": 0.001, "slippage_rate": 0.001,
    "slots": 12, "staggered_slot_groups": 4, "holding_sessions": 20, "rank_buffer": 48,
    "t_plus_1": True, "round_lot": 100, "capacity_fraction": 0.005,
    "open_gap_abs_max": 0.04, "sell_limit_down_floor": 0.952,
    "stock_feature_count": 46, "bagging_seeds": [0, 1, 2, 3, 4],
}
EDITABLE = {*WEIGHTS, "allocation_mode", "rebalance_band", "initial_cash", "start_date",
            "end_date", "cost_multiplier", "phase_offset"}
YEARS = range(2018, 2026)
OFFLINE_LABEL = "离线快照 · 原账户区间表现（起点 0，未重新建仓）"


def read_snapshot():
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def prediction_path(arm, year):
    return R91_DIR / "cache" / arm / f"prediction-{year}.npz"


def live_engine_available():
    required = [
        R87_DATA / "corporate-actions.json", R87_DATA / "513100/quotes.csv", R87_DATA / "511010/quotes.csv",
        GOLD_QUOTES, RESEARCH_ROOT / "factor-census/input_identity.json",
        *(RESEARCH_ROOT / f"factor-census/cache/{name}.npy" for name in ("open", "close")),
        *(RESEARCH_ROOT / f"target-return/cache/{name}.npy" for name in ("raw_open", "pre_close", "amount20", "volume20")),
        *(RESEARCH_ROOT / f"opt-20261202-r81/cache/R77_A3_full/prediction-{year}.npz" for year in YEARS),
        *(prediction_path(SOURCE_ARM, year) for year in YEARS),
    ]
    return all(path.is_file() for path in required)


def validate_params(body):
    nested = body.get("params", {})
    if not isinstance(nested, dict):
        raise ValueError("params 必须是对象")
    supplied = dict(nested)
    for key in DEFAULT_PARAMS.keys() & body.keys():
        if key in supplied and supplied[key] != body[key]:
            raise ValueError(f"参数 {key} 在请求体与 params 中不一致")
        supplied[key] = body[key]
    for key, value in supplied.items():
        if key not in DEFAULT_PARAMS:
            raise ValueError(f"不支持的冠军参数：{key}")
        if key not in EDITABLE and value != DEFAULT_PARAMS[key]:
            raise ValueError(f"参数 {key} 为冻结配置，不可修改")
    params = {**DEFAULT_PARAMS, **{key: supplied[key] for key in EDITABLE & supplied.keys()}}
    for key in (*WEIGHTS, "initial_cash", "cost_multiplier", "rebalance_band"):
        value = params[key]
        if type(value) not in (int, float) or abs(value) > 1e308 or not math.isfinite(value):
            raise ValueError(f"参数 {key} 必须是有限数字")
        params[key] = float(value)
    if params["initial_cash"] <= 0 or params["cost_multiplier"] <= 0:
        raise ValueError("初始资金和成本倍数必须大于 0")
    if type(params["phase_offset"]) is not int or not 0 <= params["phase_offset"] <= 19:
        raise ValueError("起点偏移必须是 0 到 19 的整数")
    if not 0 <= params["rebalance_band"] <= 0.5:
        raise ValueError("再平衡阈值必须在 0 到 0.5 之间")
    for key in ("start_date", "end_date"):
        try:
            if date.fromisoformat(params[key]).isoformat() != params[key]:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(f"参数 {key} 必须是有效的 YYYY-MM-DD 日期") from None
    if not DEFAULT_PARAMS["start_date"] <= params["start_date"] <= params["end_date"] <= DEFAULT_PARAMS["end_date"]:
        raise ValueError("起止日期须按顺序且在 2018-01-01 至 2025-12-31 内")
    if params["allocation_mode"] == "equal_95":
        if any(params[key] != DEFAULT_PARAMS[key] for key in WEIGHTS):
            raise ValueError("修改权重或现金底仓须选择 custom 并使用本地行情与预测缓存")
    elif params["allocation_mode"] == "custom":
        if any(key not in supplied for key in WEIGHTS):
            raise ValueError("自定义模式必须明确提供三项资产权重和现金底仓")
        values = [params[key] for key in WEIGHTS]
        if not all(0 <= value <= 1 for value in values) or values[-1] == 1 or not 0.999 <= math.fsum(values) <= 1.001:
            raise ValueError("权重须非负，合计须在 0.999 至 1.001 之间，现金底仓须小于 1")
        params["allocation_label"] = "自定义权重"
    else:
        raise ValueError("配置模式仅支持 equal_95（95% 三等分）或 custom（自定义）")
    return params


def load_universe():
    from research import opt_20261202_r87_engine as r87

    r87.ROOT, r87.DATA, r87.GOLD = RESEARCH_ROOT, R87_DATA, GOLD_QUOTES
    return r87.load_r87_universe()


def with_predictions(universe, path_for):
    import numpy as np

    ranks = np.full_like(universe.ranks, 32767)
    orders = np.full_like(universe.orders, -1)
    for year in YEARS:
        first, stop = universe.dates.searchsorted([f"{year}-01-01", f"{year + 1}-01-01"])
        with np.load(path_for(year), allow_pickle=False) as saved:
            if int(saved["boundary"]) != first:
                raise RuntimeError(f"{year} 年冻结预测的交易日索引不匹配")
            ranks[first:stop], orders[first:stop] = saved["ranks"], saved["orders"]
    return replace(universe, ranks=ranks, orders=orders, _legacy=None)


@lru_cache(maxsize=4)
def _custom_band_engine(band):
    """Specialize the two R88 band comparisons without changing the frozen dispatcher."""
    from numba import njit
    from research.opt_20261202_r88_engine import _simulate

    frozen_band = DEFAULT_PARAMS["rebalance_band"]
    if band == frozen_band:
        return _simulate
    function = _simulate.py_func
    code = function.__code__
    if frozen_band not in code.co_consts:
        raise RuntimeError("R88 再平衡阈值口径已变化，不能回放自定义阈值")
    constants = tuple(band if value == frozen_band else value for value in code.co_consts)
    return njit(FunctionType(code.replace(co_consts=constants), function.__globals__, function.__name__))


def performance(values, opening):
    prior = peak = opening
    returns, drawdowns = [], []
    for value in values:
        returns.append(value / prior - 1)
        prior = value
        peak = max(peak, value)
        drawdowns.append(value / peak - 1)
    cumulative = values[-1] / opening - 1
    cagr = (1 + cumulative) ** (252 / len(values)) - 1
    volatility = stdev(returns) if len(returns) > 1 else 0.0
    return dict(cagr=cagr, annual_return=cagr, cumulative_return=cumulative,
                max_drawdown=min(drawdowns), sharpe=mean(returns) / volatility * math.sqrt(252) if volatility else 0.0,
                final_value=round(values[-1], 2)), returns, drawdowns


def _live(params):
    import numpy as np
    from research import opt_20261202_r87_engine as r87

    universe = with_predictions(load_universe(), lambda year: prediction_path(SOURCE_ARM, year))
    start = int(universe.dates.searchsorted(params["start_date"]))
    stop = int(universe.dates.searchsorted(params["end_date"], side="right"))
    phase, fee, opening = (params[key] for key in ("phase_offset", "cost_multiplier", "initial_cash"))
    first = start + phase
    if first >= stop:
        raise ValueError("日期区间内没有足够的交易日支持所选起点偏移")
    if params["allocation_mode"] == "equal_95" and params["rebalance_band"] == DEFAULT_PARAMS["rebalance_band"]:
        replay = r87.run_r87_arm(universe, "E_EQ3", first, stop, fee)
        nav, ledger = replay.nav, replay.ledger
    else:
        target = np.array([params[key] for key in WEIGHTS[:3]] + [0.0])
        state, ledger, *_ = _custom_band_engine(params["rebalance_band"])(
            universe.stock, universe.etf, universe.ranks, universe.orders, universe.splits,
            universe.dividends, universe.pay_days, first, stop, fee, target, params["cash_reserve"], False, False)
        nav = state[:, 1]
    dates = universe.dates[start:stop].tolist()
    trades = [dict(trade_date=str(universe.dates[int(day)]),
                   symbol=universe.symbols[int(sid)] if slot < 12 else r87.ETF_CODES[int(slot) - 12] + ".SH",
                   side="buy" if side > 0 else "sell",
                   quantity=int(round(qty)) if abs(qty - round(qty)) < 1e-4 else round(float(qty), 2),
                   price=round(float(price), 4), fees=round(float(fees), 4),
                   amount=round(float(qty * price), 2), cash_flow=round(float(flow), 2),
                   reason="组合再平衡" if slot >= 12 else "A股轮动")
              for day, sid, side, qty, price, flow, fees, slot, *_ in ledger]
    return dates, [opening] * phase + nav.tolist(), opening, trades, len(trades), dates[phase]


def _offline(params, snapshot):
    curves = snapshot["curves"]
    dates = curves["dates"]
    start = bisect_left(dates, params["start_date"])
    stop = bisect_right(dates, params["end_date"])
    if start >= stop:
        raise ValueError("日期区间内没有交易日")
    series = curves[str(params["cost_multiplier"])][DEFAULT_STRATEGY_NAME]
    capital = DEFAULT_PARAMS["initial_cash"]
    opening = series["nav"][start - 1] * capital if start else capital
    trades = [dict(zip(curves["trade_columns"], row)) for row in series["recent_trades"]
              if dates[start] <= row[0] <= dates[stop - 1]]
    return (dates[start:stop], [value * capital for value in series["nav"][start:stop]], opening,
            trades, sum(series["daily_trade_count"][start:stop]), dates[0])


def run_backtest(body):
    params = validate_params(body)
    mode = body.get("source_mode")
    if mode not in (None, "auto", "live_engine", "offline_snapshot", "snapshot"):
        raise ValueError("未知回放来源模式")
    forced = body.get("force_snapshot", False)
    if type(forced) is not bool or (forced and mode == "live_engine"):
        raise ValueError("force_snapshot 必须是布尔值且不能与实时引擎模式冲突")
    live = not forced and mode not in ("snapshot", "offline_snapshot") and live_engine_available()
    if not live and mode == "live_engine":
        raise ValueError("真实整手回放需要本地行情与 R91 预测缓存")
    if abs(params["initial_cash"] - DEFAULT_PARAMS["initial_cash"]) >= 1e-6:
        if live:
            raise ValueError("真实整手引擎已锁定 100,000 元标准实测口径，避免线性缩放失真")
        raise ValueError("离线快照仅支持 100,000 元标准账户；其他本金需要支持该本金的本地整手引擎和数据")
    params["initial_cash"] = DEFAULT_PARAMS["initial_cash"]
    if not live and (params["cost_multiplier"] not in SNAPSHOT_FEES or params["phase_offset"] != 0
                     or params["allocation_mode"] != "equal_95" or params["rebalance_band"] != DEFAULT_PARAMS["rebalance_band"]):
        raise ValueError("离线仅支持 95% 三等分、±2 个百分点、1×/2× 和起点 0；其他设置需要本地行情与预测缓存")
    snapshot = read_snapshot() if not live or SNAPSHOT_PATH.is_file() else None
    dates, values, opening, trades, count, first_trade_session = _live(params) if live else _offline(params, snapshot)
    metrics, returns, drawdowns = performance(values, opening)
    metrics.update(trade_count=count, order_count=count, trade_count_basis="filled_orders", trading_days=len(dates))
    equity = [dict(trade_date=day, total_value=value, net_value=value / params["initial_cash"], daily_return=ret, drawdown=dd)
              for day, value, ret, dd in zip(dates, values, returns, drawdowns)]
    yearly = []
    for year in range(int(dates[0][:4]), int(dates[-1][:4]) + 1):
        first, stop = bisect_left(dates, str(year)), bisect_left(dates, str(year + 1))
        annual, *_ = performance(values[first:stop], values[first - 1] if first else opening)
        yearly.append(dict(year=year, annual_return=annual["cumulative_return"], cagr=annual["cagr"],
                           max_drawdown=annual["max_drawdown"]))
    full = all(params[key] == DEFAULT_PARAMS[key] for key in ("start_date", "end_date", "allocation_mode", "rebalance_band"))
    fee = str(params["cost_multiplier"])
    audit = bool(snapshot and snapshot["disclosure"]["verified"])
    return dict(id=uuid4().hex, strategy_name=DEFAULT_STRATEGY_NAME, config=params,
                equity_curve=equity, monthly_returns=monthly_returns(equity), trades=trades, metrics=metrics,
                yearly_returns=yearly, first_trade_session=first_trade_session, trades_complete=len(trades) == count,
                phase_summary=snapshot["phases"].get(fee, {}).get(DEFAULT_STRATEGY_NAME) if snapshot and full else None,
                source_mode="live_engine" if live else "offline_snapshot",
                source_label="实时引擎 · 冻结预测整手回放" if live else OFFLINE_LABEL,
                is_verified_default=audit and full and params["phase_offset"] == 0 and params["cost_multiplier"] == 1.0)
