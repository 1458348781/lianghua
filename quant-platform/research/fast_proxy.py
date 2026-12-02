"""Cached numpy event proxy; preserves reference execution and deterministic ties."""
import hashlib
import numpy as np
from quant_platform.metrics import calculate_metrics, closed_positions
from quant_platform.execution import board_lot_size
from research.common import config, digest


class FastProxy:
    def __init__(self, events, calendar):
        self.calendar = list(calendar)
        self.columns = {c: events[c].to_numpy(copy=True) for c in events}
        self.n = len(events)
        self.path = {k: np.column_stack([events[f'path_{k}_d{d}'].to_numpy(float) for d in range(1, 11)])
                     for k in ['open', 'high', 'low', 'close', 'volume']}
        self.dates = np.column_stack([events[f'path_date_d{d}'].to_numpy() for d in range(1, 11)])
        self.numeric = {c: events[c].to_numpy(float) for c in ['open_gap', 'pct_chg_t1', 'amount_pct60',
                        'close_t1', 'close', 'atr20_pct', 'high_t1', 'open_t2', 'observed_high_t2', 'observed_close_t2']}
        self.exits = {}
        self.relative_paths = {}

    def prepare(self, amplitudes, stops, slippage=.001):
        a = self.numeric
        for amplitude in amplitudes:
            trigger = np.maximum(a['high_t1'], a['open_t2'] * (1 + amplitude / 100))
            entry = trigger * (1 + slippage)
            # Relative paths are fixed for this entry definition and shared by all filters/holdings.
            relative_low = self.path['low'] / trigger[:, None] - 1
            self.relative_paths[(amplitude, slippage)] = {
                k: self.path[k] / trigger[:, None] - 1 for k in ['open', 'high', 'low', 'close']}
            for k in stops:
                fraction = np.minimum(.95, np.maximum(.001, a['atr20_pct'] * k))
                stop = entry * (1 - fraction)
                relative_stop = stop / trigger - 1
                prices = self.path['close'].copy()
                dates = self.dates.copy()
                pending = np.ones(self.n, dtype=bool)
                locked_price = np.zeros(self.n)
                locked_date = np.empty(self.n, dtype=object)
                for day in range(10):
                    below = relative_low[:,day] <= relative_stop
                    boundary = np.isclose(relative_low[:,day], relative_stop, rtol=0, atol=1e-12)
                    below[boundary] = self.path['low'][boundary,day] <= stop[boundary]
                    hit = pending & below & (self.path['volume'][:,day] > 0)
                    locked_price[hit] = np.minimum(self.path['open'][hit,day], stop[hit])
                    locked_date[hit] = self.dates[hit,day]
                    pending[hit] = False
                    prices[~pending,day] = locked_price[~pending]
                    dates[~pending,day] = locked_date[~pending]
                self.exits[(amplitude,k,slippage)] = (trigger, entry, prices * (1-slippage), dates)

    def run(self, params, cost=None, diagnostic=False, equity_floor=.5, nominal_capital=None):
        if nominal_capital is not None and (not diagnostic or equity_floor is not None or nominal_capital<=0):
            raise ValueError('固定名义本金仅用于无破产保护的诊断校准')
        cost = cost or config()['cost']
        a, c = self.numeric, self.columns
        mask = ~c['corporate_action'].astype(bool)
        if not diagnostic:
            mask &= c['eligible_strict'].astype(bool)
        gap = a['open_gap']
        mask &= (gap >= params.get('entry_min_open_gap_pct_chg', 1.55)) & (gap <= params.get('entry_max_open_gap_pct_chg', 4.1))
        mask &= (a['pct_chg_t1'] >= params.get('day2_min_pct_chg', -100)) & (a['pct_chg_t1'] <= params.get('day2_max_pct_chg', 6))
        mask &= a['amount_pct60'] >= params.get('amount_pct60_min', 0)
        mask &= a['close_t1'] >= a['close'] * params.get('day2_min_close_vs_day1_close', 0)
        for factor, (low, high) in params.get('factor_bounds', {}).items():
            values = c[factor].astype(float)
            mask &= (values >= low) & (values <= high)
        mask &= np.isfinite(a['atr20_pct']) & (a['atr20_pct'] > 0)
        key = (params.get('entry_min_high_from_open_pct_chg',2.4), params.get('stop_atr_k',1), cost['slippage_rate'])
        if key not in self.exits:
            raise ValueError('请在搜索前用prepare预计算完整入场/止损档位')
        trigger, entry, exit_matrix, date_matrix = self.exits[key]
        mask &= (a['observed_high_t2'] >= trigger) & (a['observed_high_t2'] > a['high_t1'])
        hold = int(params.get('hold_days', 5))
        if not 1 <= hold <= 10:
            raise ValueError('持有期必须为1至10')
        exit_price = exit_matrix[:,hold-1]
        exit_dates = date_matrix[:,hold-1]
        mask &= np.isfinite(exit_price) & (exit_dates != None)
        grouped = {}
        for i in np.flatnonzero(mask):
            grouped.setdefault(c['t2_date'][i], []).append(i)
        cash = float(config()['initial_cash'])
        initial = previous = cash
        positions, trades, curve = {}, [], []
        bankrupt, bankruptcy_date, skipped = False, None, 0
        occupied = 0
        param_hash = digest(params)
        for day in self.calendar:
            for symbol, item in list(positions.items()):
                i, quantity, basis, last = item
                if exit_dates[i] == day:
                    price = float(exit_price[i])
                    gross = price * quantity
                    fees, tax = gross * cost['commission_rate'], gross * cost['stamp_tax_rate']
                    cash += gross - fees - tax
                    pnl = gross - fees - tax - basis
                    trades.append(dict(symbol=symbol, trade_date=day, side='sell', quantity=quantity, price=price,
                                       amount=gross, commission=fees, tax=tax, pnl=pnl, pnl_pct=pnl / basis))
                    del positions[symbol]
            tied = sorted(grouped.get(day, []), key=lambda i: c['symbol'][i])
            seed = int(hashlib.sha256(f'{day}|{param_hash}'.encode()).hexdigest()[:8], 16)
            order = np.random.default_rng(seed).permutation(len(tied)) if tied else []
            for ix in order:
                i = tied[ix]
                symbol = c['symbol'][i]
                slots = int(params.get('max_positions', 1)) - len(positions)
                if slots <= 0:
                    skipped += 1
                    continue
                if bankrupt or symbol in positions:
                    continue
                price = float(entry[i])
                lot = board_lot_size(symbol)
                quantity = int(cash / slots / (price * (1 + cost['commission_rate'])) / lot) * lot
                if nominal_capital is not None:
                    quantity = int(nominal_capital / int(params.get('max_positions',1)) / price / lot) * lot
                if quantity <= 0:
                    continue
                gross = quantity * price
                fee = gross * cost['commission_rate']
                basis = gross + fee
                cash -= basis
                positions[symbol] = [i, quantity, basis, a['observed_close_t2'][i]]
                trades.append(dict(symbol=symbol, trade_date=day, side='buy', quantity=quantity, price=price,
                                   amount=gross, commission=fee, tax=0))
            value = 0.
            for item in positions.values():
                i = item[0]
                matches = np.flatnonzero(self.dates[i] == day)
                if len(matches):
                    price = self.path['close'][i, matches[0]]
                    if np.isfinite(price):
                        item[3] = float(price)
                value += item[1] * item[3]
            total = cash + value
            if equity_floor is not None and total < initial * equity_floor:
                bankrupt = True
                bankruptcy_date = bankruptcy_date or day
            occupied += len(positions)
            curve.append(dict(trade_date=day, cash=cash, market_value=value, total_value=total, daily_return=total / previous - 1))
            previous = total
        returns = np.asarray([t['pnl_pct'] for t in closed_positions(trades)], dtype=float)
        wins, losses = returns[returns > 0], returns[returns <= 0]
        distribution = dict(n=len(returns), mean=float(returns.mean()) if len(returns) else None,
                            median=float(np.median(returns)) if len(returns) else None,
                            p05=float(np.quantile(returns,.05)) if len(returns) else None,
                            p95=float(np.quantile(returns,.95)) if len(returns) else None,
                            win_rate=float((returns>0).mean()) if len(returns) else None,
                            payoff_ratio=float(wins.mean()/abs(losses.mean())) if len(wins) and len(losses) and losses.mean()!=0 else None,
                            t=float(returns.mean()/returns.std(ddof=1)*np.sqrt(len(returns))) if len(returns)>1 and returns.std(ddof=1)>0 else None)
        counts = np.asarray([len(grouped.get(d,[])) for d in self.calendar])
        frequency = dict(annual_trades=len(returns)/(len(self.calendar)/252) if self.calendar else 0,
                         position_utilization=occupied/(len(self.calendar)*int(params.get('max_positions',1))) if self.calendar else 0,
                         skipped_no_slots=skipped,
                         daily_trigger_proportions={str(k):float((counts==k).mean()) for k in [0,1,2]})
        frequency['daily_trigger_proportions']['3+']=float((counts>=3).mean())
        return dict(engine='numpy_event_proxy', metrics=calculate_metrics(curve, trades, initial), trades=trades,
                    distribution=distribution, frequency=frequency,
                    equity_curve=curve, bankrupt=bankrupt, bankruptcy_date=bankruptcy_date,
                    skipped_no_slots=skipped, occupied_position_days=occupied)
