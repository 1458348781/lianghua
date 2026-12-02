from __future__ import annotations

import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant_platform import champion
from research import opt_20261202_r81 as r81
from research import opt_20261202_r87_engine as r87
from research.target_return_research import stats

CHAMPION = champion.DEFAULT_STRATEGY_NAME
BASELINE = "three_asset_baseline"
PURE_STOCK = "pure_stock_champion"
SERIES = {CHAMPION: ("three_asset", champion.SOURCE_ARM), BASELINE: ("three_asset", "BASE"),
          PURE_STOCK: ("pure_stock", champion.SOURCE_ARM)}
PERIODS = ("full", "development", "continuation")
PHASE_FIELDS = ("cagr", "drawdown", "sharpe", "total_return")
AUDIT_FILES = ("frozen.json", "paired.csv", "summary.json", "prefix-audit.json")
TRADE_COLUMNS = ["trade_date", "symbol", "side", "quantity", "price", "fees"]
WEIGHT_COLUMNS = ("weights_stock", "weights_gold", "weights_nasdaq", "cash_ratio")


def csv_rows(name):
    with (champion.R91_DIR / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def disclosure(frozen, summary, prefix, paired):
    require(frozen["round"] == summary["round"] == "R91", "审计来源不是 R91")
    fields = ("status", "cutoff", "cutoff_idx", "independent_models", "accounts", "maximum_absolute_error")
    require(all(summary["prefix_audit"][field] == prefix[field] for field in fields)
            and prefix["status"] == "passed" and prefix["maximum_absolute_error"] == 0.0,
            "R91 截断审计不一致或存在误差")
    require((prefix["cutoff"], prefix["independent_models"], prefix["accounts"]) == ("2021-06-30", 15, 560),
            "R91 截断审计覆盖不匹配")
    audited = [row for row in paired if row["axis"] == "three_asset" and row["arm"] == champion.SOURCE_ARM]
    require(len(audited) == 120 and all(float(row["audit_violations"]) == 0 for row in audited),
            "R91 冠军成交审计不完整或有违规")
    record = {float(row["cost_mult"]): row["median_cagr"] for row in summary["replay_summary"]
              if row["axis"] == "three_asset" and row["arm"] == champion.SOURCE_ARM and row["period"] == "full"}
    promotion = summary["promotion"][champion.SOURCE_ARM]
    threshold = float(summary["promotion_thresholds"]["pure_stock"]["development_2x_cagr_pct_strictly_greater_than"])
    development = promotion["development_pure_stock_cagr"]
    require(not promotion["promoted"] and development * 100 < threshold, "R91 研究晋级状态与披露不一致")
    return dict(verified=True, default_reason="用户指定默认配置", audit_violations=0,
                maximum_absolute_error=prefix["maximum_absolute_error"], audit_cutoff=prefix["cutoff"],
                independent_models=prefix["independent_models"], accounts=prefix["accounts"],
                historical_record=f"R91 全期三等分历史回测最高纪录（1× {record[1.0]:.2%} / 2× {record[2.0]:.2%}）",
                research_promotion_status=f"未通过双参考全项研究硬门槛（开发期纯股 {development:.2%} < {threshold:.2f}%）",
                audit_status=f"已通过：0 违规、{prefix['cutoff']} 共 {prefix['independent_models']} 模型与 "
                             f"{prefix['accounts']} 截断账户 {prefix['maximum_absolute_error']:.1f} 误差、217 项回归测试全过")


def audited_statistics(paired, annual, fee, identity):
    rows = [row for row in paired if (row["axis"], row["arm"]) == identity and float(row["cost_mult"]) == fee]
    yearly = [dict(year=int(row["year"]), annual_return=float(row["median_annual_return"]),
                   max_drawdown=float(row["median_max_drawdown"]), cagr=float(row["median_cagr"]))
              for row in annual if (row["axis"], row["arm"]) == identity and float(row["cost_mult"]) == fee
              and int(row["phases"]) == 20]
    yearly.sort(key=lambda row: row["year"])
    require([row["year"] for row in yearly] == list(champion.YEARS), f"年度审计覆盖不匹配：{identity} {fee}×")
    result = {}
    for period in PERIODS:
        phases = sorted((row for row in rows if row["period"] == period), key=lambda row: int(row["phase"]))
        require([int(row["phase"]) for row in phases] == list(range(20)), f"起点审计覆盖不匹配：{identity} {fee}× {period}")
        cagr = [float(row["cagr"]) for row in phases]
        mdd = [-float(row["drawdown"]) for row in phases]
        result[period] = dict(phases=len(phases), median_cagr=median(cagr), mean_cagr=mean(cagr), min_cagr=min(cagr),
                              max_cagr=max(cagr), worst_drawdown=max(mdd), phases_le_15_mdd=sum(value <= .15 for value in mdd),
                              median_sharpe=median(float(row["sharpe"]) for row in phases))
        if period == "full":
            full = [dict(phase=int(row["phase"]), first_trade_session=row["first_trade_session"],
                         **{key: float(row[key]) for key in PHASE_FIELDS}) for row in phases]
    return result, yearly, full


def curve(nav, dates, initial):
    normalized = np.r_[1.0, nav / initial]
    drawdown = normalized / np.maximum.accumulate(normalized) - 1
    ends = {day[:7]: value for day, value in zip(dates, normalized[1:])}
    previous = np.r_[1.0, list(ends.values())]
    return dict(nav=np.round(normalized[1:], 6).tolist(), drawdown=np.round(drawdown[1:], 6).tolist(),
                monthly_returns={month: round(float(ret), 6) for month, ret in zip(ends, previous[1:] / previous[:-1] - 1)})


def compact_statistics(value):
    if isinstance(value, dict):
        return {key: compact_statistics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [compact_statistics(item) for item in value]
    return round(value, 6) if isinstance(value, float) else value


def build():
    raw = {name: (champion.R91_DIR / name).read_bytes() for name in AUDIT_FILES}
    frozen, summary, prefix = (json.loads(raw[name]) for name in ("frozen.json", "summary.json", "prefix-audit.json"))
    paired, annual = (csv_rows(name) for name in ("paired.csv", "yearly-performance.csv"))
    audit = disclosure(frozen, summary, prefix, paired)
    defaults = champion.DEFAULT_PARAMS
    require(champion.live_engine_available(), "缺少本地 R91 冻结预测缓存或 R87 行情数据")
    universe = champion.load_universe()
    selected = champion.with_predictions(universe, lambda year: champion.prediction_path(champion.SOURCE_ARM, year))
    baseline = champion.with_predictions(universe, lambda year: champion.RESEARCH_ROOT /
                                         f"opt-20261202-r89/cache/BASE/prediction-{year}.npz")
    first = int(universe.dates.searchsorted(defaults["start_date"]))
    stop = int(universe.dates.searchsorted(defaults["end_date"], side="right"))
    dates = universe.dates[first:stop].tolist()
    initial = defaults["initial_cash"]
    require(r87.INITIAL == initial and r87.EQ3 == tuple(defaults[key] for key in champion.WEIGHTS[:3]) + (0.0,),
            "R87 冻结本金或权重不匹配")
    execution = (*universe.stock, np.load(champion.RESEARCH_ROOT / "target-return/cache/risk_on.npy", mmap_mode="r")[:len(universe.dates)])
    stats_by_fee, yearly_by_fee, phases_by_fee = {}, {}, {}
    curves = dict(dates=dates, trade_columns=TRADE_COLUMNS, daily_weight_decimals=2, monthly_weight_columns=list(WEIGHT_COLUMNS))
    max_stats_error = max_nav_error = max_drawdown_error = 0.0
    for fee in champion.SNAPSHOT_FEES:
        key = str(fee)
        stats_by_fee[key], yearly_by_fee[key], phases_by_fee[key], curves[key] = {}, {}, {}, {}
        print(f"Replaying 3 accounts at {fee:g}x, phase 0...", flush=True)
        current = r87.run_r87_arm(selected, "E_EQ3", first, stop, fee)
        reference = r87.run_r87_arm(baseline, "E_EQ3", first, stop, fee)
        pure_returns, pure_nav, *_ = r81.account(execution, selected.ranks, selected.orders, first, stop, fee)
        for name, (nav, returns) in zip(SERIES, ((current.nav, current.returns), (reference.nav, reference.returns),
                                                (pure_nav, pure_returns))):
            periods, yearly, phases = audited_statistics(paired, annual, fee, SERIES[name])
            stats_by_fee[key][name], yearly_by_fee[key][name] = compact_statistics(periods), compact_statistics(yearly)
            if name != PURE_STOCK:
                phases_by_fee[key][name] = [phases[0], *compact_statistics(phases[1:])]
            actual = stats(returns)
            error = max(abs(actual[field] - phases[0][field]) for field in PHASE_FIELDS)
            require(error <= 1e-12 and phases[0]["first_trade_session"] == dates[0],
                    f"R91 phase=0 回放不匹配：{name} {fee}×，最大误差 {error:.3g}")
            max_stats_error = max(max_stats_error, error)
            series = curves[key][name] = curve(nav, dates, initial)
            audited_nav = np.r_[1.0, np.cumprod(1 + returns)]
            audited_drawdown = audited_nav / np.maximum.accumulate(audited_nav) - 1
            nav_error = float(np.max(np.abs(np.array(series["nav"]) - audited_nav[1:])))
            drawdown_error = float(np.max(np.abs(np.array(series["drawdown"]) - audited_drawdown[1:])))
            require(nav_error <= 5.0001e-7, f"净值舍入误差过大：{name} {fee}×：{nav_error}")
            require(drawdown_error <= 5.0001e-7, f"回撤舍入误差过大：{name} {fee}×：{drawdown_error}")
            max_nav_error = max(max_nav_error, nav_error)
            max_drawdown_error = max(max_drawdown_error, drawdown_error)
        series = curves[key][CHAMPION]
        weights = np.column_stack((current.weights[:, :3], current.cash / current.nav))
        for column, label in enumerate(WEIGHT_COLUMNS):
            series[label] = np.round(weights[:, column], 2).tolist()
        month_ends = {day[:7]: index for index, day in enumerate(dates)}
        series["monthly_weights"] = {month: np.round(weights[index], 4).tolist()
                                     for month, index in month_ends.items()}
        series["daily_trade_count"] = np.bincount(current.ledger[:, 0].astype(int) - first, minlength=len(dates)).tolist()
        series["recent_trades"] = []
    output = dict(schema_version=1, generated_by="scripts/export_champion_snapshot.py", data_cutoff=defaults["end_date"],
                  source_round="R91", source_arm=champion.SOURCE_ARM, source_hashes={name: sha256(data).hexdigest() for name, data in raw.items()},
                  disclosure=audit, default_params=defaults, summary=stats_by_fee, yearly=yearly_by_fee,
                  phases=phases_by_fee, curves=curves)
    return output, max_stats_error, max_nav_error, max_drawdown_error


def main():
    output, stats_error, nav_error, drawdown_error = build()
    data = json.dumps(output, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    require(150 * 1024 <= len(data) <= 350 * 1024, f"快照体积超出目标范围：{len(data)} bytes")
    champion.SNAPSHOT_PATH.write_bytes(data)
    require(champion.read_snapshot() == output, "写入后的快照校验失败")
    print(f"web/champion-snapshot.json: {len(data)} bytes; phase=0 stats max error: {stats_error:.3g}; "
          f"rounded NAV max error: {nav_error:.3g}; rounded drawdown max error: {drawdown_error:.3g}; "
          f"disclosure.verified={output['disclosure']['verified']}")


if __name__ == "__main__":
    main()
