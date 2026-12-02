from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant_platform.execution import EXECUTION_VERSION, process_intraday_events
from quant_platform.metrics import calculate_metrics
from quant_platform.minute_backtest import DivergenceMinuteBacktestEngine
from quant_platform.minute_data import require_coverage
from quant_platform.strategy import DivergenceStrategy
from research.common import config, digest
from research.eval_fast import select_events


RESEARCH_DEFAULTS = {
    'day2_min_close_vs_day1_close': 0, 'day2_min_pct_chg': -100,
    'day2_max_pct_chg': 100, 'day2_min_close_position': 0,
    'day2_max_upper_shadow': 100, 'range_min_return_20': -1,
    'min_turnover': 0, 'max_turnover': 1000000, 'amount_pct60_min': 0,
    'hold_days': 5, 'max_positions': 1, 'stop_atr_k': 1, 'partial_atr_k': 0,
    'entry_min_open_gap_pct_chg': 1.55, 'entry_max_open_gap_pct_chg': 4.1,
    'entry_min_high_from_open_pct_chg': 2.4,
}
EXECUTION_DEFAULTS = {
    'stop_loss': -.02, 'profit_protect_trigger': 0, 'profit_protect_floor': 0,
    'trailing_stop_trigger': 0, 'trailing_stop_drawdown': 0,
    'partial_take_profit_trigger': 0, 'partial_take_profit_ratio': 0,
    'partial_take_profit2_trigger': 0, 'partial_take_profit2_ratio': 0,
    'entry_confirm_bars': 0, 'entry_confirm_pullback': 0,
    'account_stop_drawdown': 0, 'account_stop_cooldown_days': 0,
    'large_loss_cooldown_pct': 0, 'large_loss_cooldown_days': 0,
}


def execution_parameters(params, settings=None, impact_coefficient=None):
    unknown = set(params) - set(RESEARCH_DEFAULTS) - {'factor_bounds'}
    if unknown:
        raise ValueError(f'未知研究参数: {sorted(unknown)}')
    capacity = (settings or config())['capacity']
    return {**RESEARCH_DEFAULTS, **{k: v for k, v in params.items() if k != 'factor_bounds'},
            **EXECUTION_DEFAULTS, 'participation_rate': capacity['participation_rate'],
            'prior_amount_rate': capacity['prior_amount_rate'],
            'impact_coefficient': capacity['impact_coefficient'] if impact_coefficient is None else float(impact_coefficient)}


def evaluate_minute(events, params, manifest, split, cost=None, initial_cash=None, candidate_override=None, impact_coefficient=None, diagnostic=False, equity_floor=None, minute_cache=None, nominal_capital=None, research_options=None):
    settings = config()
    cost = cost or settings['cost']
    spec = settings['splits'][split]
    calendar = [day for day in manifest['calendar'] if spec['start'] <= day <= spec['end']]
    if not calendar:
        raise ValueError('分钟回测日历为空')
    parameters = execution_parameters(params, settings, impact_coefficient)
    if research_options:
        allowed={'research_fixed_hold_exit','research_entry_mode','research_disable_stop','research_collect_frequency'}
        if not diagnostic or set(research_options)-allowed:
            raise ValueError('研究结构参数仅允许显式列出的诊断选项')
        parameters.update(research_options)
    if nominal_capital is not None:
        if not diagnostic or equity_floor is not None or nominal_capital <= 0:
            raise ValueError('固定名义本金仅用于关闭破产保护的诊断校准')
        parameters['research_nominal_capital'] = float(nominal_capital)
    strategy = DivergenceStrategy(**parameters)
    candidates = select_events(events, params, diagnostic=True) if diagnostic and candidate_override is None else select_events(events, params) if candidate_override is None else candidate_override
    if not diagnostic and not candidates.empty and not candidates['eligible_strict'].all():
        raise ValueError('分钟精算不接受缺失历史ST资格的事件')
    by_date = {}
    for row in candidates.to_dict('records'):
        by_date.setdefault(row['t2_date'], {})[row['symbol']] = {'previous_row': {'close': row['close_t1'], 'high': row['high_t1']}, 'atr20_pct': row['atr20_pct'], 'prior_amount5': row['prior_amount5'], 'entry_open': row['open_t2'], 'event_id':(row['symbol'],row.get('t_date',row['t2_date']))}
    reader = DivergenceMinuteBacktestEngine.__new__(DivergenceMinuteBacktestEngine)
    reader.config = {'minute_parquet_root': manifest['root']}
    initial_cash = float(initial_cash or settings['initial_cash'])
    cash = initial_cash
    positions, trades, curve = {}, [], []
    risk = {'peak_equity': cash, 'cooldown_until_index': -1, 'last_prices': {}}
    calendar_index = {day: index for index, day in enumerate(calendar)}
    previous_value = cash
    previous_closes = {}
    previous_factors = {}
    max_single_name_weight = 0.0
    bankrupt = False
    consumed=set()
    occupied_days=0
    valuation_uncertainties=[]
    for index, day in enumerate(calendar):
        day_candidates = {} if bankrupt else {s:r for s,r in by_date.get(day,{}).items() if r['event_id'] not in consumed}
        symbols = sorted(set(day_candidates) | set(positions))
        daily = {}
        rows = []
        if symbols:
            daily_path = Path(manifest['root']) / '1d_price' / f'{day.replace("-", "")}.parquet'
            if not daily_path.exists():
                raise ValueError(f'缺少日线: {day}')
            records = minute_cache.daily(day, symbols) if minute_cache is not None else pd.read_parquet(daily_path, filters=[('code', 'in', symbols)]).to_dict('records')
            for r in records:
                symbol = r['code']
                daily[symbol] = {day: {'close': r['close'], 'pre_close': r['pre_close'], 'open': r['open'], 'volume': r['vol']}}
                if symbol in positions and previous_closes.get(symbol, 0) > 0 and abs(r['pre_close'] / previous_closes[symbol] - 1) > settings['rules']['corporate_action_tolerance']:
                    if not diagnostic:
                        raise ValueError(f'{day} {symbol}持仓遇除权/价格基准变化，需公司行为记账；禁止静默结算')
                    factor = float(r.get('adj_factor') or 0)
                    old_factor = previous_factors.get(symbol, 0)
                    ratio = factor / old_factor if old_factor > 0 else 0
                    expected = previous_closes[symbol] / r['pre_close']
                    if ratio <= 0 or abs(ratio / expected - 1) > .005:
                        raise ValueError(f'{day} {symbol}复权因子与除权价格基准不一致')
                    position = positions[symbol]
                    old_quantity = position.quantity
                    position.quantity *= ratio
                    position.entry_price /= ratio
                    position.high_watermark /= ratio
                    previous_closes[symbol] /= ratio
                    trades.append(dict(symbol=symbol, trade_date=day, side='corporate_action',
                                       quantity=position.quantity-old_quantity, price=0, amount=0,
                                       ratio=ratio, basis='synthetic_total_return_units_not_actual_distribution'))
                previous_factors[symbol] = float(r.get('adj_factor') or 0)
            missing = set(symbols) - set(daily)
            rows = minute_cache.minute(day, symbols) if minute_cache is not None else reader._query_minutes_parquet(day, symbols)
            for symbol in list(missing):
                bars = [r for r in rows if r['symbol'] == symbol]
                previous = previous_closes.get(symbol, 0)
                if (diagnostic and symbol in positions and previous > 0 and len(bars) >= 230
                    and all(float(r['volume'] or 0) == 0 for r in bars)):
                    daily[symbol] = {day: {'close': previous, 'pre_close': previous, 'open': previous,
                                           'volume': 0, 'valuation_only': 'zero_volume_minute_evidence'}}
                    missing.remove(symbol)
                    if any(abs(float(r['close'])/previous-1)>=.001 for r in bars):
                        valuation_uncertainties.append({'symbol':symbol,'trade_date':day,'price':previous,
                            'reason':'zero_volume_quote_changed_without_daily_factor; defer action to next daily observation'})
                elif diagnostic and symbol in positions and previous > 0 and not bars:
                    daily[symbol]={day:{'close':previous,'pre_close':previous,'open':previous,
                                         'volume':0,'valuation_only':'both_quotes_absent_unverified'}}
                    valuation_uncertainties.append({'symbol':symbol,'trade_date':day,'price':previous})
                    missing.remove(symbol)
            if missing:
                raise ValueError(f'{day} 持仓/候选缺日线: {sorted(missing)}')
            required = [symbol for symbol in symbols if daily[symbol][day]['volume'] > 0]
            require_coverage(rows, required, day)
        trade_start=len(trades)
        cash = process_intraday_events(rows, day_candidates, positions, trades, day, daily, strategy, parameters, calendar_index, index, risk, int(params.get('hold_days', 5)), int(params.get('max_positions', 1)), cash, cost['commission_rate'], cost['stamp_tax_rate'], cost['slippage_rate'])
        for trade in trades[trade_start:]:
            if trade['side']=='buy':consumed.add(day_candidates[trade['symbol']]['event_id'])
        value = cash
        for symbol, position in positions.items():
            price = daily.get(symbol, {}).get(day, {}).get('close', previous_closes.get(symbol, position.entry_price))
            value += position.quantity * price
            previous_closes[symbol] = price
        risk['peak_equity'] = max(risk['peak_equity'], value)
        if value > 0:
            max_single_name_weight = max(max_single_name_weight, max((p.quantity * previous_closes[s] / value for s, p in positions.items()), default=0))
        curve.append(dict(trade_date=day, total_value=value, cash=cash, market_value=value - cash, daily_return=value / previous_value - 1))
        previous_value = value
        occupied_days+=len(positions)
        if equity_floor is not None and value < initial_cash * equity_floor:
            bankrupt = True
    return {'engine':'minute','execution_version':EXECUTION_VERSION,'data_version':manifest['data_version'],
            'params':params,'execution_parameters':parameters,'execution_parameters_hash':digest(parameters),
            'cost':cost,'start_date':calendar[0],'end_date':calendar[-1],'split':split,'initial_cash':initial_cash,
            'universe_rule':'exploratory_ST_unknown' if diagnostic else 'historical_observed_sh_sz_pit_st_no_current_snapshot',
            'metrics':calculate_metrics(curve,trades,initial_cash),'trades':trades,'equity_curve':curve,
            'open_positions':list(positions),'max_single_name_weight':max_single_name_weight,'bankrupt':bankrupt,
            'occupied_position_days':occupied_days,'skipped_no_slots':len(risk.get('capacity_blocked',[])),
            'valuation_uncertainties':valuation_uncertainties,
            'daily_trigger_counts':{d:sum(day==d for day,symbol in risk.get('triggered_opportunities',[])) for d in calendar} if parameters.get('research_collect_frequency') else {},
            'diagnostics':{'skipped_bad_atr':risk.get('skipped_bad_atr',0)},
            'capacity_basis':'截至触发分钟累计成交额，绝不预取首30分钟未来成交额'}
