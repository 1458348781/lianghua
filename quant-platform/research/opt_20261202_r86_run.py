"""Run the frozen R86 concentration comparisons and execution audits."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit

from research.opt_20261202_r86_engine import (
    ARMS, INITIAL_CASH, OUT, REJECTIONS, _gold_reference, _real_inputs,
    _sha256, compute_invvol, freeze, run_gold_r86, run_stock_r86,
)
from research.target_return_research import stats


KEYS = ['interval', 'cost_mult', 'phase']
METRICS = ('cagr', 'drawdown', 'sharpe', 'total_return')
VIOLATIONS = ('t_plus_1', 'buy_lot', 'capacity', 'negative_cash', 'buy_pool', 'invalid_fill')
STATE_FIELDS = ('returns', 'orders', 'held', 'units', 'marks', 'cash', 'nav')
DIAGNOSTIC_PEERS = {'S8_INVVOL': 'S8_B32', 'G8_INVVOL': 'G8_B32'}
REJECTION_DETAILS = ('sell_limit', 'cash_limited', 'below_one_lot')
COUNT_COLUMNS = ('sessions', 'trades', 'days_with_empty_slots', 'empty_slot_days',
                 *REJECTIONS, *REJECTION_DETAILS)


def interval_name(bounds):
    return f'{bounds[0][:4]}-{bounds[1][:4]}'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                            encoding='utf-8')


def exact(actual, expected, context):
    np.testing.assert_array_equal(actual, expected, err_msg=str(context))
    return 0.0


class Baselines:
    def __init__(self, spec, labels):
        signal = spec['signal']
        r81 = OUT.parent / 'opt-20261202-r81' / 'cache' / signal
        stock_rows = []
        self.sources = {}
        for period in ('development', 'full'):
            source = r81 / f'replay-{period}.json'
            self.sources[source.as_posix()] = _sha256(source)
            stock_rows.extend(dict(row, interval=labels[period]) for row in read_json(source))
        self.stock = pd.DataFrame(stock_rows).set_index(KEYS, verify_integrity=True)
        r85 = OUT.parent / 'opt-20261202-r85' / 'paired.csv'
        r82 = OUT.parent / 'opt-20261202-r82' / 'module-c-paired.csv'
        self.sources.update({p.as_posix(): _sha256(p) for p in (r85, r82)})
        c0 = pd.read_csv(r85, float_precision='round_trip').query("arm == 'C0'")
        self.gold = {
            'R85_C0': c0.set_index(KEYS, verify_integrity=True),
            'R82_C': pd.read_csv(r82, float_precision='round_trip').set_index(KEYS, verify_integrity=True),
        }
        self.checked = {'R81_R77_A3_full': set(), **{source: set() for source in self.gold}}
        self.engine_checks = []
        starts = len(spec['start_days']) * len(spec['fees'])
        assert len(self.stock) == 2 * starts and all(len(frame) == 3 * starts for frame in self.gold.values())

    def check_row(self, row, result, segment):
        key = tuple(row[field] for field in KEYS)
        if row['arm'] == 'S12_B48':
            if key[0] not in self.stock.index.get_level_values('interval'):
                return
            actual = dict(row, mean_exposure=float(result.diagnostics['stock_weight'].to_numpy()[segment].mean()),
                          annual_turnover=float(result.upstream_turns[segment].mean() * 252))
            self.compare('R81_R77_A3_full', self.stock, key, actual,
                         (*METRICS, 'mean_exposure', 'annual_turnover'))
        elif row['arm'] == 'G12_C0':
            weights = result.upstream_daily[segment, 3:6].mean(axis=0)
            actual = dict(row, **dict(zip(('stock_actual', 'gold_actual', 'cash_actual'), weights)))
            for source, frame in self.gold.items():
                fields = (*METRICS, 'stock_actual', 'gold_actual', 'cash_actual') if source == 'R85_C0' else METRICS
                self.compare(source, frame, key, actual, fields)

    def compare(self, source, reference, key, actual, fields):
        saved = reference.loc[key]
        for field in ('first_trade_session', *fields):
            exact(actual[field], saved[field], (source, *key, field))
        self.checked[source].add(key)

    def check_gold_engine(self, result, args, lo, hi, fee, key):
        actual = (result.returns, result.ledger, result.upstream_daily, result.cash[-1],
                  result.upstream_state, result.orders)
        fields = ('returns', 'ledger', 'daily', 'cash', 'state', 'orders')
        expected = _gold_reference(args, lo, hi, fee)
        self.engine_checks.append(dict(**key, **{
            field: exact(a, b, ('R85 engine', key, field)) for field, a, b in zip(fields, actual, expected)
        }))

    def report(self):
        counts = {source: len(keys) for source, keys in self.checked.items()}
        assert counts['R81_R77_A3_full'] == len(self.stock)
        assert all(counts[source] == len(frame) for source, frame in self.gold.items())
        assert len(self.engine_checks) == len(self.stock)
        return dict(archives={source: dict(rows=count, max_abs_error=0.) for source, count in counts.items()},
                    r85_engine=dict(accounts=len(self.engine_checks), max_abs_error=0., checks=self.engine_checks),
                    archive_sha256=self.sources)


@njit(cache=True)
def audit_days(ledger, cash, nav, units, marks, raw, am, vol, ranks, valid, lo, slots, mult, is_gold):
    """Reconcile cash and validate the chronological fills for each session."""
    day_count, symbols = len(cash), raw.shape[1]
    last_buy = np.full(symbols, -1, np.int32)
    used_day = np.full(symbols, -1, np.int32)
    used_qty, used_value = np.zeros(symbols), np.zeros(symbols)
    counts = np.zeros((day_count, 6), np.int32)
    trades = np.zeros(day_count, np.int32)
    cash_error, nav_error = np.empty(day_count), np.empty(day_count)
    slippage = np.zeros(day_count)
    position, balance = 0, INITIAL_CASH
    for i in range(day_count):
        day = lo + i
        while position < len(ledger) and ledger[position, 0] == day:
            fill = ledger[position]
            sid, side, qty, price, flow, fee = int(fill[1]), fill[2], fill[3], fill[4], fill[5], fill[6]
            assert 0 <= sid < symbols and (side == 1. or side == -1.)
            assert (np.isfinite(qty) and qty > 0. and np.isfinite(price) and price > 0.
                    and np.isfinite(flow) and np.isfinite(fee))
            value = qty * price
            if used_day[sid] != day:
                used_day[sid] = day
                used_qty[sid], used_value[sid] = 0., 0.
            used_qty[sid] += qty
            used_value[sid] += value
            cap_qty, cap_value = .005 * vol[day - 1, sid], .005 * am[day - 1, sid]
            if not (used_qty[sid] <= cap_qty + 1e-7 and used_value[sid] <= cap_value + 1e-7):
                counts[i, 2] += 1
            if side > 0.:
                if qty % 100. != 0.:
                    counts[i, 1] += 1
                if not (is_gold and sid == symbols - 1):
                    if not (valid[day - 1, sid] and 0 < ranks[day - 1, sid] < 32767):
                        counts[i, 4] += 1
                last_buy[sid] = day
            elif last_buy[sid] < 0 or day - last_buy[sid] < 1 or day - last_buy[sid] != fill[8]:
                counts[i, 0] += 1
            mid = raw[day, sid]
            expected_fee = value * (.0003 * mult + (.001 * mult if side < 0. else 0.))
            if (not (np.isfinite(mid) and mid > 0.) or abs(price - mid * (1. + side * .001 * mult)) > 1e-8
                    or abs(fee - expected_fee) > 1e-8 or abs(flow - (-side * value - fee)) > 1e-7):
                counts[i, 5] += 1
            slippage[i] += side * qty * (price - mid)
            balance += flow
            if balance < 0.:
                counts[i, 3] += 1
            trades[i] += 1
            position += 1
        if cash[i] < 0.:
            counts[i, 3] += 1
        cash_error[i] = abs(balance - cash[i])
        nav_error[i] = abs(cash[i] + np.sum(units[i] * marks[i]) - nav[i])
    assert position == len(ledger)
    assert np.isfinite(cash_error).all() and np.isfinite(nav_error).all()
    return counts, trades, cash_error, nav_error, slippage


def audit_result(result, market, valid, lo, arm, fee):
    is_gold = arm.startswith('G')
    _, _, raw, _, am, vol, ranks = market[:7]
    return audit_days(result.ledger, result.cash, result.nav, result.units, result.marks,
                      raw, am, vol, ranks, valid, lo, ARMS[arm]['slots'], fee, is_gold)


def audit_row(result, checks, key, segment, start):
    counts, trades, cash_error, nav_error, _ = checks
    opening_cash = INITIAL_CASH if not start else float(result.cash[start - 1])
    first_day = int(result.diagnostics.index[start])
    flows = result.ledger[result.ledger[:, 0] >= first_day, 5]
    final_error = abs(opening_cash + float(flows.sum(dtype=np.float64)) - result.cash[-1])
    return dict(**key, sessions=len(result.cash[segment]), trade_count=int(trades[segment].sum()),
                min_cash=float(result.cash[segment].min()),
                cash_conservation_error=max(float(cash_error[segment].max()), float(final_error)),
                nav_identity_error=float(nav_error[segment].max()),
                **dict(zip(VIOLATIONS, counts[segment].sum(axis=0).tolist())))


def audit_totals(rows):
    return dict(accounts=len(rows), trades=sum(row['trade_count'] for row in rows),
                min_cash=min(row['min_cash'] for row in rows),
                max_cash_conservation_error=max(row['cash_conservation_error'] for row in rows),
                max_nav_identity_error=max(row['nav_identity_error'] for row in rows),
                violations={key: sum(row[key] for row in rows) for key in VIOLATIONS})


def prefix_check(full, short, cut, lo, key):
    n = cut - lo
    expected = full.ledger[full.ledger[:, 0] < cut]
    errors = {field: exact(getattr(full, field)[:n], getattr(short, field), (key, field))
              for field in STATE_FIELDS}
    errors['fills'] = exact(expected, short.ledger, (key, 'fills'))
    errors['daily_diagnostics'] = exact(full.diagnostics.to_numpy()[:n], short.diagnostics.to_numpy(),
                                        (key, 'daily_diagnostics'))
    if full.upstream_state is not None:
        errors['upstream_state'] = exact(full.upstream_state[:n], short.upstream_state,
                                        (key, 'R85-style state'))
    return dict(**key, sessions=n, order_attempts=int(np.count_nonzero(short.orders[:, :, 4] >= 1.)),
                fills=len(short.ledger), errors=errors)


def diagnostics_row(result, checks, key, segment, start, cash_target):
    daily = result.diagnostics.iloc[segment]
    counts = {name: int(daily[name].sum()) if name in daily else 0 for name in (*REJECTIONS, *REJECTION_DETAILS)}
    nav = result.nav[segment]
    opening_nav = INITIAL_CASH if not start else result.nav[start - 1]
    previous = np.r_[opening_nav, nav[:-1]]
    turnover = {side: float((daily[f'{side}_value'].to_numpy() / previous).mean() * 252)
                for side in ('buy', 'sell')}
    fees, slippage = float(daily.fees.sum()), float(checks[-1][segment].sum())
    cost = fees + slippage
    return dict(**key, sessions=len(daily), trades=int(checks[1][segment].sum()),
                buy_annual_turnover=turnover['buy'], sell_annual_turnover=turnover['sell'],
                two_way_annual_turnover=turnover['buy'] + turnover['sell'],
                fees=fees, slippage_cost=slippage, total_cost=cost,
                cost_to_initial_nav=cost / opening_nav, cost_to_mean_nav=cost / float(nav.mean()),
                stock_weight=float(daily.stock_weight.mean()),
                gold_weight=float(daily.gold_weight.mean()) if 'gold_weight' in daily else 0.,
                cash_weight=float(daily.cash_weight.mean()),
                cash_excess_mean=float((daily.cash_weight - cash_target).clip(lower=0.).mean()),
                days_with_empty_slots=int((daily.open_slots > 0).sum()),
                empty_slot_days=int(daily.open_slots.sum()), **counts)


def replay(spec, labels, stock, gold, close, valid, dates, offset, baselines):
    bounds = spec['intervals']
    dev = int(dates.searchsorted(bounds['development'][1], side='right'))
    end = int(dates.searchsorted(bounds['full'][1], side='right'))
    carried = int(dates.searchsorted(bounds['carried'][0]))
    carried_end = int(dates.searchsorted(bounds['carried'][1], side='right'))
    assert dev == carried and carried_end == end
    cutoff = spec['promotion']['exact_prefix_cutoff']
    cut = int(dates.searchsorted(cutoff, side='right'))
    assert dates[cut - 1] == cutoff and cut < dev < end
    sigma = compute_invvol(close[:offset + end], valid[:end], offset)
    short_sigma = compute_invvol(close[:offset + cut], valid[:cut], offset)
    weight_error = exact(sigma[:cut], short_sigma, ('independently truncated inverse volatility', cutoff))
    rows, diagnostics, audits, short_audits, prefixes = [], [], [], [], []
    for arm, settings in ARMS.items():
        registered = spec['arms'][arm]
        assert all(registered[key] == value for key, value in settings.items())
        is_gold = registered['sleeve'] == 'gold'
        engine, market = (run_gold_r86, gold) if is_gold else (run_stock_r86, stock)
        market = tuple(array[:end] for array in market)
        short_market = tuple(array[:cut] for array in market)
        options = dict(**settings, inv_sigma=sigma if settings['invvol_mode'] else None)
        short_options = dict(**settings, inv_sigma=short_sigma if settings['invvol_mode'] else None)
        if not is_gold:
            short_options['allow_final_open'] = True
        for origin in spec['start_days']:
            phase = origin['k']
            lo = int(dates.searchsorted(origin['date']))
            assert lo == int(dates.searchsorted(bounds['full'][0])) + phase and dates[lo] == origin['date']
            for fee in spec['fees']:
                key = dict(arm=arm, phase=phase, cost_mult=fee, first_trade_session=origin['date'])
                full = engine(*market, lo, end, fee, **options)
                development = engine(*market, lo, dev, fee, **options)
                short = engine(*short_market, lo, cut, fee, **short_options)
                prefixes.append(prefix_check(full, short, cut, lo, key))
                if settings['invvol_mode']:
                    prefixes[-1]['errors']['inverse_weights'] = weight_error
                short_checks = audit_result(short, short_market, valid[:cut], lo, arm, fee)
                short_audits.append(audit_row(short, short_checks, key, slice(None), 0))
                full_checks = audit_result(full, market, valid, lo, arm, fee)
                dev_checks = audit_result(development, market, valid, lo, arm, fee)
                for period, result, checks, start in (
                    ('development', development, dev_checks, 0),
                    ('full', full, full_checks, 0),
                    ('carried', full, full_checks, carried - lo),
                ):
                    ident = dict(**key, interval=labels[period])
                    segment = slice(start, None)
                    returns = result.returns[segment]
                    if period != 'carried':
                        returns = np.r_[np.zeros(phase), returns]
                    row = dict(**ident, **stats(returns))
                    baselines.check_row(row, result, segment)
                    rows.append(row)
                    audits.append(audit_row(result, checks, ident, segment, start))
                    diagnostics.append(diagnostics_row(result, checks, ident, segment, start,
                                                       spec['gold_execution']['stock_gold_cash'][2]))
                    if arm == 'G12_C0' and period != 'carried':
                        baselines.check_gold_engine(result, market, lo, dev if period == 'development' else end,
                                                    fee, ident)
        print(f'{arm}: {len(prefixes)} prefix checks, {len(rows)} evaluation rows', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(diagnostics), audits, short_audits, prefixes, weight_error


def paired_metrics(rows, spec):
    gate = spec['promotion']
    paired = []
    for arm, records in rows.groupby('arm', sort=False):
        baseline = gate['paired_baselines'][spec['arms'][arm]['sleeve']]
        predecessor = DIAGNOSTIC_PEERS.get(arm, gate['direct_predecessors'].get(arm, baseline))
        rows_for_arm = records.copy()
        for label, peer in (('baseline', baseline), ('peer', predecessor)):
            comparison = rows.loc[rows.arm.eq(peer), KEYS + list(METRICS)].rename(
                columns={name: f'{name}_{label}' for name in METRICS})
            rows_for_arm = rows_for_arm.merge(comparison, on=KEYS, validate='1:1')
            rows_for_arm[label] = peer
            for metric in ('cagr', 'sharpe', 'total_return'):
                rows_for_arm[f'{metric}_delta_vs_{label}'] = rows_for_arm[metric] - rows_for_arm[f'{metric}_{label}']
            rows_for_arm[f'mdd_deepening_vs_{label}'] = rows_for_arm[f'drawdown_{label}'] - rows_for_arm.drawdown
            rows_for_arm[f'cagr_win_vs_{label}'] = rows_for_arm[f'cagr_delta_vs_{label}'] > 0.
        paired.append(rows_for_arm)
    paired = pd.concat(paired, ignore_index=True)
    paired['mdd_le_final_limit'] = -paired.drawdown <= spec['final_acceptance']['mdd_depth_max']
    grouped = paired.groupby(['arm', 'interval', 'cost_mult'], sort=False)
    median_cols = [*METRICS, *(col for col in paired if '_delta_vs_' in col or 'mdd_deepening_vs_' in col)]
    summary = grouped[median_cols].median().add_suffix('_median')
    summary['mdd_depth_median'] = -summary.drawdown_median
    summary['mdd_depth_worst'] = -grouped.drawdown.min()
    summary['starts'] = grouped.size()
    for col in ('cagr_win_vs_baseline', 'cagr_win_vs_peer', 'mdd_le_final_limit'):
        summary[col + '_starts'] = grouped[col].sum()
    assert len(paired) == len(rows) and summary.starts.eq(gate['starts']).all()
    return paired, summary.reset_index()


def diagnostic_summary(diagnostics):
    group_cols = ['arm', 'interval', 'cost_mult']
    excluded = set(group_cols + ['phase', 'first_trade_session'])
    aggregations = {column: 'sum' if column in COUNT_COLUMNS else 'mean'
                    for column in diagnostics.columns if column not in excluded}
    return diagnostics.groupby(group_cols, sort=False).agg(starts=('phase', 'size'),
        **{name: (name, method) for name, method in aggregations.items()}).reset_index()


def decide(summary, spec, labels):
    gate, final = spec['promotion'], spec['final_acceptance']
    indexed = summary.set_index(['arm', 'interval', 'cost_mult'])
    decisions = {}
    for arm, settings in spec['arms'].items():
        axis = settings['sleeve']
        baseline = gate['paired_baselines'][axis]
        role = ('baseline' if arm == baseline else
                'diagnostic' if arm in gate['diagnostic_arms'] else 'candidate')
        limits = gate['sleeve_thresholds'][axis]
        full = indexed.loc[arm, gate['interval'], gate['cost_mult']]
        carried = indexed.loc[arm, labels['carried'], gate['cost_mult']]
        predecessor = gate['direct_predecessors'].get(arm)
        observed = dict(cagr_delta=float(full.cagr_delta_vs_baseline_median),
                        mdd_deepening=float(full.mdd_deepening_vs_baseline_median),
                        sharpe_delta=float(full.sharpe_delta_vs_baseline_median),
                        cagr_wins=int(full.cagr_win_vs_baseline_starts),
                        carried_cagr_delta=float(carried.cagr_delta_vs_baseline_median),
                        peer_cagr_delta=float(full.cagr_delta_vs_peer_median),
                        peer_wins=int(full.cagr_win_vs_peer_starts))
        checks = {}
        if role == 'candidate':
            checks = dict(
                starts=bool(full.starts == gate['starts'] and carried.starts == gate['starts']),
                cagr=observed['cagr_delta'] >= limits['cagr_delta_median_min'],
                mdd=observed['mdd_deepening'] <= limits['mdd_deepening_median_max'],
                sharpe=observed['sharpe_delta'] >= gate['sharpe_delta_median_min'],
                wins=observed['cagr_wins'] >= gate['cagr_win_starts_min'],
                carried=observed['carried_cagr_delta'] > gate['carried_cagr_delta_median_strictly_gt'],
            )
            if predecessor:
                checks['direct_predecessor'] = (
                    observed['peer_cagr_delta'] > gate['predecessor_cagr_delta_median_strictly_gt'])
        final_row = indexed.loc[arm, final['interval'], final['cost_mult']]
        final_checks = dict(starts=bool(final_row.starts == final['starts']),
                            cagr=bool(final_row.cagr_median >= final['cagr_median_min']),
                            mdd=bool(final_row.mdd_le_final_limit_starts >= final['mdd_le_15_min_starts']))
        decisions[arm] = dict(role=role, baseline=baseline,
                              peer=DIAGNOSTIC_PEERS.get(arm, predecessor or baseline),
                              observed=observed, checks=checks,
                              promoted=role == 'candidate' and all(checks.values()),
                              final_acceptance=dict(passed=all(final_checks.values()), checks=final_checks))
    return dict(promotion=gate, final_acceptance=final, arms=decisions,
                promoted_arms=[arm for arm, row in decisions.items() if row['promoted']])


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def conclusion(summary, diagnostics, decision, audit, prefix):
    gate = decision['promotion']
    full = summary[summary.interval.eq(gate['interval']) & summary.cost_mult.eq(gate['cost_mult'])]
    details = diagnostics[diagnostics.interval.eq(gate['interval']) & diagnostics.cost_mult.eq(gate['cost_mult'])]
    failed_labels = dict(starts='起点数', cagr='年化增幅', mdd='回撤加深', sharpe='Sharpe',
                         wins='胜出起点数', carried='续期增幅', direct_predecessor='直接前序臂')
    rows = []
    for row in full.itertuples(index=False):
        item = decision['arms'][row.arm]
        values = item['observed']
        if item['role'] == 'baseline':
            status = '基准'
        elif item['role'] == 'diagnostic':
            status = f"诊断，较 {item['peer']} {values['peer_cagr_delta'] * 100:+.2f} pp"
        elif item['promoted']:
            status = '晋级'
        else:
            status = '未晋级，' + '、'.join(failed_labels[k] for k, passed in item['checks'].items() if not passed)
        rows.append((row.arm, f'{row.cagr_median:.2%}', f'{row.mdd_depth_median:.2%}', f'{row.sharpe_median:.3f}',
                     f"{values['cagr_delta'] * 100:+.2f}", f"{values['mdd_deepening'] * 100:+.2f}",
                     f"{values['cagr_wins']}/20", f"{values['carried_cagr_delta'] * 100:+.2f}", status))
    perf = markdown_table(('臂', 'CAGR', 'MDD', 'Sharpe', 'CAGR Δ pp', 'MDD 加深 pp', '胜基准',
                           '续期 CAGR Δ pp', '判定'), rows)
    execution = markdown_table(('臂', '双边年化换手', '成本/期初净值', '成本/平均净值', '股/金/现金',
                                '现金超额日均正差', '空槽日数'), [
        (r.arm, f'{r.two_way_annual_turnover:.2%}', f'{r.cost_to_initial_nav:.2%}', f'{r.cost_to_mean_nav:.2%}',
         f'{r.stock_weight:.2%} / {r.gold_weight:.2%} / {r.cash_weight:.2%}', f'{r.cash_excess_mean:.2%}',
         r.empty_slot_days) for r in details.itertuples(index=False)
    ])
    promoted = '、'.join(decision['promoted_arms']) or '无'
    accepted = '、'.join(arm for arm, row in decision['arms'].items() if row['final_acceptance']['passed']) or '无'
    return f"""# R86 集中度回放结论

全期 2× 费率下，晋级臂为 **{promoted}**。通过独立最终验收门槛的臂为 **{accepted}**。

## 全期 2× 配对表现

{perf}

收益、最大回撤和 Sharpe 取 20 个起点的中位数。差值取逐起点配对差的中位数。续期从全期账户的 2022 年末状态自然承接。

## 全期 2× 执行诊断

{execution}

双边换手按开盘成交额除以上日收盘净值后年化。成本包含佣金、卖出税和开盘滑点。比例先按账户计算再取 20 起点均值。空槽日数为 20 起点逐日空槽数之和。各臂、费率及区间的拒单分类见 diagnostics.csv，容量和现金限制计数可包括部分成交。

## 审计

- R81 两期共 80 行，R85 与 R82 各 120 行，R85 引擎另做 80 个账户逐项对照，最大误差均为 0.0。
- {prefix['accounts']} 个账户独立截断至 {prefix['cutoff']}，逐日订单、成交、持仓、现金、净值及独立重算逆波权重最大误差为 0.0。
- 开发期和全期共 {audit['independent']['accounts']} 个独立账户，续期 {audit['carried']['accounts']} 个承接视图，另审计 {audit['prefix']['accounts']} 个截断账户。执行违规 0，最大现金守恒误差 {audit['max_cash_conservation_error']:.3g}，最大净值恒等式误差 {audit['max_nav_identity_error']:.3g}。
"""


def main():
    started = perf_counter()
    spec = freeze()
    labels = {key: interval_name(spec['intervals'][key]) for key in ('development', 'full', 'carried')}
    baselines = Baselines(spec, labels)
    rows, diagnostic_rows, audits, short_audits, prefixes, weight_error = replay(
        spec, labels, *_real_inputs(), baselines)
    expected = len(spec['arms']) * len(spec['start_days']) * len(spec['fees'])
    assert len(rows) == 3 * expected and len(audits) == len(rows) and len(prefixes) == len(short_audits) == expected
    main_audits = [row for row in audits if row['interval'] != labels['carried']]
    carried_audits = [row for row in audits if row['interval'] == labels['carried']]
    independent = main_audits + short_audits
    audit = dict(**audit_totals(independent), independent=audit_totals(main_audits),
                 carried=audit_totals(carried_audits), prefix=audit_totals(short_audits),
                 baselines=baselines.report(), checks=audits, prefix_checks=short_audits)
    limit = spec['promotion']['audit']['cash_conservation_error_lt']
    for totals in (audit, audit['carried']):
        assert sum(totals['violations'].values()) == spec['promotion']['audit']['violations'], totals['violations']
        assert totals['max_cash_conservation_error'] < limit
        assert totals['max_nav_identity_error'] < 1e-6
    errors = dict(inverse_weights=weight_error)
    for record in prefixes:
        for field, error in record['errors'].items():
            errors[field] = max(errors.get(field, 0.), error)
    assert not any(errors.values())
    prefix = dict(cutoff=spec['promotion']['exact_prefix_cutoff'], accounts=len(prefixes),
                  inverse_accounts=sum('inverse_weights' in row['errors'] for row in prefixes),
                  max_abs_errors=errors, checks=prefixes)
    paired, summary = paired_metrics(rows, spec)
    diagnostics = diagnostic_summary(diagnostic_rows)
    decision = decide(summary, spec, labels)
    for name, table in (('summary', summary), ('paired', paired), ('diagnostics', diagnostics)):
        table.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    write_json('prefix-audit.json', prefix)
    write_json('audit.json', audit)
    write_json('decision.json', decision)
    (OUT / '结论.md').write_text(conclusion(summary, diagnostics, decision, audit, prefix), encoding='utf-8')
    print(f"R86 complete in {perf_counter() - started:.1f}s. Promoted: {decision['promoted_arms']}", flush=True)
    print(summary.loc[(summary.interval == labels['full']) & (summary.cost_mult == 2.),
                      ['arm', 'cagr_median', 'mdd_depth_median', 'sharpe_median', 'cagr_win_vs_baseline_starts',
                       'cagr_delta_vs_baseline_median']].to_string(index=False), flush=True)
    print(f"R81 80 rows, R85/R82 120 rows each. {len(prefixes)} exact prefixes, zero violations. "
          f"Max cash error {audit['max_cash_conservation_error']:.6g}. Reports: {OUT}", flush=True)


if __name__ == '__main__':
    main()
