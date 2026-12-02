from __future__ import annotations

import numpy as np
import pandas as pd

from research.common import config
from quant_platform.metrics import closed_positions


def sharpe(returns):
    r = np.asarray(returns, dtype=float)
    std = r.std(ddof=1) if len(r) > 1 else 0
    return float(r.mean() / std * np.sqrt(252)) if std > 1e-12 else 0.0


def block_bootstrap_sharpe(returns, samples=1000, block=5, seed=20261029):
    r = np.asarray(returns, dtype=float)
    if len(r) < block * 2 or not np.isfinite(r).all():
        raise ValueError('bootstrap日收益不足或包含非有限值')
    rng = np.random.default_rng(seed)
    output = np.empty(samples)
    blocks = int(np.ceil(len(r) / block))
    for i in range(samples):
        starts = rng.integers(0, len(r) - block + 1, size=blocks)
        indices = (starts[:, None] + np.arange(block)).ravel()[:len(r)]
        output[i] = sharpe(r[indices])
    return output


def yearly_diagnostics(result):
    curve = pd.DataFrame(result['equity_curve'])
    if curve.empty:
        return {}
    curve['year'] = curve['trade_date'].str[:4]
    closed = {}
    for position in closed_positions(result['trades']):
        year = position['exit_date'][:4]
        closed[year] = closed.get(year, 0) + 1
    return {str(year): {'return': float(np.prod(1 + rows['daily_return']) - 1), 'trades': closed.get(str(year), 0), 'days': len(rows)} for year, rows in curve.groupby('year')}


def score_result(result, doubled_cost_result=None, dimensions=8, calibrated=False):
    settings = config()
    constraints = settings['constraints']
    metrics = result['metrics']
    yearly = yearly_diagnostics(result)
    reasons = []
    threshold = max(constraints['min_trades'], 20 * dimensions, settings['decisions']['trade_count_absolute_floor'])
    if metrics.get('trade_count', 0) < threshold:
        reasons.append(f'完整持仓数低于{threshold}笔')
    if not yearly or any(y['trades'] < constraints['min_year_trades'] or y['return'] <= 0 for y in yearly.values()):
        reasons.append('逐年交易数不足12或年度收益非正')
    if metrics.get('max_drawdown', -1) < -constraints['max_drawdown']:
        reasons.append('连续回撤超限')
    if metrics.get('worst_trade_return', -1) < constraints['worst_trade']:
        reasons.append('最差完整持仓收益超限')
    double_annual = (doubled_cost_result or {}).get('metrics', {}).get('annual_return')
    if double_annual is None or double_annual <= 0:
        reasons.append('缺少成本×2正年化证据')
    constraints_ok = not reasons
    calibration_ok = result.get('engine') != 'event_proxy' or bool(calibrated)
    if not calibration_ok:
        reasons.append('事件代理尚未通过5组分钟一致性校准，只能粗排')
    returns = [r['daily_return'] for r in result['equity_curve']]
    bootstrap = settings['bootstrap']
    scores = block_bootstrap_sharpe(returns, bootstrap['samples'], bootstrap['block'], settings['seed']) if len(returns) >= bootstrap['block'] * 2 else np.array([0.0])
    lower = float(np.quantile(scores, bootstrap['quantile']))
    return lower, {'constraints_ok': constraints_ok, 'calibration_ok': calibration_ok, 'reasons': reasons, 'yearly': yearly, 'bootstrap_p05': lower, 'bootstrap_median': float(np.median(scores)), 'dimensions': dimensions, 'trade_count_threshold': threshold, 'constraints_version': settings['version']}
