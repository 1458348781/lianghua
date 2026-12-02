from __future__ import annotations
from typing import Any
from statistics import median
from .strategy import DivergenceStrategy

def build_setup_features_by_date(data: Any) -> dict[str, dict[str, dict[str, Any]]]:
    features: dict[str, dict[str, dict[str, Any]]] = {}
    strategy = DivergenceStrategy()
    market_features = build_market_features_by_date(data, strategy)
    for symbol, rows in data.history.items():
        if len(rows) < 35:
            continue
        for index in range(34, len(rows)):
            t = rows[index - 2]
            t1 = rows[index - 1]
            t2 = rows[index]
            trade_date = str(t2["trade_date"])
            if trade_date < data.start_date or trade_date > data.end_date:
                continue
            if int(safe_float(t.get("is_st", 0))) == 1 or int(safe_float(t1.get("is_st", 0))) == 1:
                continue
            if not strategy._is_limit_up(symbol, t):  # type: ignore[attr-defined]
                continue
            if strategy._is_one_price_board(t):  # type: ignore[attr-defined]
                continue

            pre_five = rows[index - 7 : index - 2]
            last_30 = rows[index - 32 : index - 2]
            last_20 = rows[index - 22 : index - 2]
            if len(pre_five) < 5 or len(last_30) < 30 or len(last_20) < 20:
                continue
            avg_vol_5 = sum(safe_float(row["volume"]) for row in pre_five) / 5
            high_30 = max(safe_float(row["high"]) for row in last_30)
            low_30 = min(safe_float(row["low"]) for row in last_30)
            if low_30 <= 0:
                continue
            ret_20_base = safe_float(last_20[0]["close"])
            close = safe_float(t["close"])
            t_volume = safe_float(t["volume"])
            t1_volume = safe_float(t1["volume"])
            features.setdefault(trade_date, {})[symbol] = {
                "previous_row": t1,
                "close": close,
                "turnover": safe_float(t.get("turnover", 0)),
                "day1_volume_ratio": t_volume / avg_vol_5 if avg_vol_5 else 0.0,
                "range_amplitude_30": high_30 / low_30 - 1,
                "range_return_20": close / ret_20_base - 1 if ret_20_base else 0.0,
                "day2_pct_chg": pct_chg(t1),
                "day1_volume": t_volume,
                "day2_volume": t1_volume,
                "day2_close_position": close_position(t1),
                "day2_upper_shadow": upper_shadow(t1),
                "day2_close": safe_float(t1["close"]),
                **market_features.get(str(t1["trade_date"]), {}),
            }
    return features


def build_market_features_by_date(data: Any, strategy: DivergenceStrategy) -> dict[str, dict[str, float]]:
    by_date: dict[str, dict[str, list[float]]] = {}
    limitup_by_date: dict[str, int] = {}
    for symbol, rows in data.history.items():
        if len(rows) < 21:
            continue
        for index in range(20, len(rows)):
            row = rows[index]
            trade_date = str(row["trade_date"])
            close = safe_float(row.get("close"))
            if close <= 0:
                continue
            prior_close = safe_float(rows[index - 20].get("close"))
            ma20 = sum(safe_float(item.get("close")) for item in rows[index - 19 : index + 1]) / 20
            bucket = by_date.setdefault(trade_date, {"ret20": [], "above20": []})
            if prior_close > 0:
                bucket["ret20"].append(close / prior_close - 1)
            bucket["above20"].append(1.0 if close >= ma20 else 0.0)
            if strategy._is_limit_up(symbol, row):  # type: ignore[attr-defined]
                limitup_by_date[trade_date] = limitup_by_date.get(trade_date, 0) + 1

    dates = sorted(by_date)
    features: dict[str, dict[str, float]] = {}
    for offset, trade_date in enumerate(dates):
        bucket = by_date[trade_date]
        ret_values = bucket.get("ret20") or [0.0]
        breadth_values = bucket.get("above20") or [0.0]
        recent_dates = dates[max(0, offset - 4) : offset + 1]
        limitup_avg5 = sum(limitup_by_date.get(day, 0) for day in recent_dates) / max(1, len(recent_dates))
        features[trade_date] = {
            "market_ret20": float(median(ret_values)),
            "market_breadth20": sum(breadth_values) / max(1, len(breadth_values)),
            "market_limitup_avg5": float(limitup_avg5),
        }
    return features


def setup_feature_ok(feature: dict[str, Any], params: dict[str, Any]) -> bool:
    close = float(feature["close"])
    if float(params.get("market_min_ret20", -1.0)) > -0.99:
        if float(feature.get("market_ret20", 0.0)) < float(params.get("market_min_ret20", -1.0)):
            return False
    if float(params.get("market_min_breadth20", 0.0)) > 0:
        if float(feature.get("market_breadth20", 0.0)) < float(params.get("market_min_breadth20", 0.0)):
            return False
    if float(params.get("market_min_limitup_avg5", 0.0)) > 0:
        if float(feature.get("market_limitup_avg5", 0.0)) < float(params.get("market_min_limitup_avg5", 0.0)):
            return False
    if not (float(params["min_price"]) <= close <= float(params["max_price"])):
        return False
    if not (
        float(params["day1_min_volume_ratio"])
        <= float(feature["day1_volume_ratio"])
        <= float(params["day1_max_volume_ratio"])
    ):
        return False
    if float(feature["range_amplitude_30"]) < float(params["range_min_amplitude_30"]):
        return False
    if float(feature["range_return_20"]) < float(params["range_min_return_20"]):
        return False
    return (
        float(params["day2_min_pct_chg"])
        <= float(feature["day2_pct_chg"])
        <= float(params["day2_max_pct_chg"])
        and float(feature["day2_volume"]) <= float(feature["day1_volume"]) * float(params["day2_max_volume_ratio"])
        and float(feature["day2_close_position"]) >= float(params["day2_min_close_position"])
        and float(feature["day2_upper_shadow"]) <= float(params["day2_max_upper_shadow"])
        and float(feature["day2_close"]) >= close * float(params["day2_min_close_vs_day1_close"])
    )


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def pct_chg(row: dict[str, Any]) -> float:
    pct = safe_float(row.get("pct_chg", 0))
    if pct:
        return pct
    pre_close = safe_float(row.get("pre_close", 0))
    close = safe_float(row.get("close", 0))
    return close / pre_close * 100 - 100 if pre_close else 0.0


def close_position(row: dict[str, Any]) -> float:
    high = safe_float(row.get("high", 0))
    low = safe_float(row.get("low", 0))
    close = safe_float(row.get("close", 0))
    return (close - low) / (high - low) if high > low else 0.0


def upper_shadow(row: dict[str, Any]) -> float:
    close = safe_float(row.get("close", 0))
    return (safe_float(row.get("high", 0)) - close) / close if close else 1.0
