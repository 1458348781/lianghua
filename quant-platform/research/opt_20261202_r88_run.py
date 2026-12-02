"""Run the frozen R88 replay, audits, and promotion gates."""

import csv
import hashlib
import json
from fractions import Fraction
from itertools import product

import numpy as np

from . import opt_20261202_r88_engine as engine
from .opt_20261202_r87_run import (
    FULL, LIMIT, METRICS, PERIODS, audit_account, row_key, stat_rows, stats,
)


ROOT = engine.OUT.parent
BASELINE = 'E_EQ3'
YEARS = tuple(range(2018, 2026))
ASSET_COLUMNS = ('stock_actual', 'gold_actual', 'nasdaq_actual', 'bond_actual')
CHANGE_ORDER = {
    BASELINE: (),
    'E_EQ3_AFFORD': ('affordability_substitution',),
    'E_EQ3_FULL': ('affordability_substitution', 'cash_reserve'),
    'E_TILT_40': ('affordability_substitution', 'cash_reserve', 'invested_asset_split'),
}


def save_csv(name, rows):
    with (engine.OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(name, value):
    (engine.OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                   encoding='utf-8')


def load_reference(offsets, fees):
    path = engine.R87_OUT / 'paired.csv'
    reference = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['arm'] != BASELINE:
                continue
            key = row_key(row)
            if key in reference:
                raise ValueError(f'Duplicate R87 E_EQ3 row {key}')
            reference[key] = row
    if set(reference) != set(product(offsets, fees, PERIODS)):
        raise ValueError('Expected exactly 120 distinct R87 E_EQ3 rows')
    return reference


def check_reference(row, reference, errors):
    key = row_key(row)
    expected = reference[key]
    if row['first_trade_session'] != expected['first_trade_session']:
        raise AssertionError(f'R87 E_EQ3 {key}: first_trade_session differs')
    for name in METRICS[:3]:
        error = abs(row[name] - float(expected[name]))
        if error != 0.:
            raise AssertionError(f'R87 E_EQ3 {key} {name}: absolute error {error!r}')
        errors[name] = max(errors[name], error)


def load_factors(universe):
    cache = ROOT / 'factor-census/cache'
    valid_path = cache / 'valid.npy'
    if not valid_path.is_file():
        valid_path = ROOT / 'regularized-factor/cache/valid.npy'
    valid = np.load(valid_path, mmap_mode='r', allow_pickle=False)
    liquidity = np.load(cache / 'log_amount_20.npy', mmap_mode='r', allow_pickle=False)
    meta = universe.legacy_meta
    np.testing.assert_array_equal(meta['calendar'][meta['start']:], universe.dates)
    if (tuple(meta['symbols']) != universe.symbols or valid.dtype != np.bool_
            or liquidity.shape != valid.shape or valid.shape != universe.ranks.shape):
        raise ValueError('Stock axes or factor cache shape do not match the frozen universe')
    return valid, liquidity, valid_path.as_posix()


def component_error(expected, actual):
    if np.array_equal(expected, actual, equal_nan=True):
        return 0.
    if expected.shape != actual.shape:
        return None
    different = expected != actual
    different &= ~(np.isnan(expected) & np.isnan(actual))
    error = np.abs(expected[different].astype(float) - actual[different].astype(float)).max()
    return float(error) if np.isfinite(error) else None


def audit_prefix(full, short, end, identity):
    days = len(short.nav)
    errors = {name: component_error(getattr(full, name)[:days], getattr(short, name))
              for name in engine.DAILY_FIELDS}
    for name in (*engine.EVENT_FIELDS, 'skipped', 'substitutions'):
        events = getattr(full, name)
        errors[name] = component_error(events[events[:, 0] < end], getattr(short, name))
    if full.diagnostics.keys() != short.diagnostics.keys():
        errors['diagnostics_keys'] = None
    for name in full.diagnostics.keys() & short.diagnostics.keys():
        errors[f'diagnostics.{name}'] = component_error(full.diagnostics[name][:days], short.diagnostics[name])
    return {**identity, 'sessions': days, 'passed': all(error == 0. for error in errors.values()),
            'component_max_abs': errors}


def audit_replay(universe, valid, result, lo, identity, account, execution):
    record, _ = audit_account(universe, valid, result, lo, {**identity, 'account': account}, execution)
    record['violations']['negative_receivable'] = int(np.count_nonzero(result.receivables < 0.))
    try:
        engine._audit_execution(universe, identity['arm'], result, lo, identity['cost_mult'])
    except AssertionError as error:
        record['execution_error'] = str(error)
    record['violations']['execution_trace'] = int('execution_error' in record)
    return record


def median(values):
    return float(np.median(values))


def portfolio_diagnostics(result, lo, reserve):
    day, _, _, qty, price = result.ledger[:, :5].T
    previous_nav = np.r_[engine.r87.INITIAL, result.nav[:-1]]
    idle = np.maximum(result.cash - reserve * result.nav, 0.)
    return {
        **dict(zip(ASSET_COLUMNS, result.weights.mean(axis=0))),
        'cash_actual': float(np.mean(result.cash / result.nav)),
        'receivable_actual': float(np.mean(result.receivables / result.nav)),
        'idle_cash_positive_weight': float(np.mean(idle / result.nav)),
        'idle_cash_positive_yuan': float(idle.mean()),
        'annual_two_sided_turnover': float(np.sum(qty * price / previous_nav[day.astype(int) - lo])
                                           * 252 / len(result.nav)),
    }


def liquidity_quintiles(valid, liquidity, signal_days):
    bounds = np.full((len(valid), 4), np.nan)
    for day in signal_days:
        values = liquidity[day]
        eligible = values[valid[day] & np.isfinite(values)]
        if eligible.size >= 5:
            bounds[day] = np.quantile(eligible, [.2, .4, .6, .8])
    return bounds


def substitution_stats(identity, portfolios, events, skipped, valid, liquidity, bounds, reserve):
    substitutions = np.concatenate(events)
    fields = dict(zip(engine.SUBSTITUTION_COLUMNS, substitutions.T))
    rank_drop = fields['chosen_rank'] - fields['first_rank']
    row = {**identity, 'interval': FULL, 'starts': len(portfolios), 'cash_reserve': reserve,
           'skipped_count': skipped, 'substitution_count': len(substitutions),
           'substitution_filled_count': int(fields['filled_flag'].sum()),
           'rank_drop_mean': float(rank_drop.mean()) if rank_drop.size else None,
           'rank_drop_median': median(rank_drop) if rank_drop.size else None,
           **{name: median([p[name] for p in portfolios]) for name in portfolios[0]}}
    days = fields['day'].astype(int) - 1
    for label in ('first', 'chosen'):
        prices = fields[f'{label}_pre_close']
        prices = prices[np.isfinite(prices) & (prices > 0.)]
        ids = fields[f'{label}_sid'].astype(int)
        values = liquidity[days, ids]
        observed = valid[days, ids] & np.isfinite(values) & np.isfinite(bounds[days]).all(axis=1)
        quintiles = (values[observed, None] > bounds[days[observed]]).sum(axis=1)
        n = len(quintiles)
        row[f'{label}_pre_close_n'] = len(prices)
        row[f'{label}_pre_close_mean'] = float(prices.mean()) if len(prices) else None
        row[f'{label}_pre_close_median'] = median(prices) if len(prices) else None
        row[f'{label}_liquidity_n'] = n
        row[f'{label}_liquidity_missing_n'] = len(substitutions) - n
        for q, count in enumerate(np.bincount(quintiles, minlength=5), 1):
            row[f'{label}_liquidity_q{q}_count'] = int(count)
            row[f'{label}_liquidity_q{q}_share'] = float(count / n) if n else None
    return row


def summarize(paired, fees, gates):
    summary = []
    for arm, fee, interval in product(engine.ARMS, fees, PERIODS):
        rows = [r for r in paired if (r['arm'], r['cost_mult'], r['interval']) == (arm, fee, interval)]
        record = {'arm': arm, 'cost_mult': fee, 'interval': interval, 'starts': len(rows)}
        for name in (*METRICS, 'drawdown_depth'):
            record[f'median_{name}'] = median([r[name] for r in rows])
        for name in METRICS[:3]:
            worst = min(rows, key=lambda r: r[name])
            record[f'worst_{name}'] = worst[name]
            record[f'worst_{name}_k'] = worst['phase']
        record['worst_drawdown_depth'] = -record['worst_drawdown']
        record['mdd_le_15_starts'] = sum(r['drawdown_depth'] <= gates['mdd_depth_lte'] for r in rows)
        summary.append(record)
    return summary


def decision_for(summary, gates, audit, prefix):
    rows = {r['arm']: r for r in summary if (r['cost_mult'], r['interval']) == (gates['fee_multiplier'], FULL)}
    cagr_ref, sharpe_ref = rows[gates['median_cagr_gt']], rows[gates['median_sharpe_gte']]
    candidates = {}
    for arm, row in rows.items():
        checks = {
            'median_cagr_at_least_floor': row['median_cagr'] >= gates['unrounded_median_cagr_gte'],
            'median_cagr_above_E_EQ3': row['median_cagr'] > cagr_ref['median_cagr'],
            'all_start_mdd_within_limit': row['starts'] == row['mdd_le_15_starts'] == gates['required_start_count'],
            'median_sharpe_at_least_E_EQ3': row['median_sharpe'] >= sharpe_ref['median_sharpe'],
            'compliance': audit['compliance_passed'],
            'independent_prefix_zero': prefix['passed'],
            'E_EQ3_reproduction_zero': audit['E_EQ3_reproduction']['passed'],
        }
        candidates[arm] = {**row, 'checks': checks, 'passed': all(checks.values()),
                           'changes_from_E_EQ3': CHANGE_ORDER[arm]}
    qualified = sorted((arm for arm, row in candidates.items() if row['passed']),
                       key=lambda arm: len(CHANGE_ORDER[arm]))
    return {'promotion': gates, 'fee_basis': 'conservative', 'etf_sensitivity_used': False,
            'qualified_arms': qualified, 'recommended_arm': qualified[0] if qualified else None,
            'arms': candidates}


def markdown_table(headers, rows):
    return ['| ' + ' | '.join(map(str, row)) + ' |' for row in (headers, ['---'] * len(headers), *rows)]


def pct(value):
    return '—' if value is None else f'{value:.2%}'


def number(value):
    return '—' if value is None else f'{value:.2f}'


def report(summary, yearly, sub, sensitive, audit, prefix, decision):
    recommended = decision['recommended_arm'] or '无'
    qualified = '、'.join(decision['qualified_arms']) or '无'
    lines = ['# R88 冻结回放结论', '', f'主推荐晋级臂为 **{recommended}**。全部达标臂为 **{qualified}**。', '',
             '晋级按保守费率全期 2× 的未舍入结果判断。CAGR 至少 18.12% 且严格高于 E_EQ3，20 个起点的 MDD 均不超过 15%，Sharpe 至少达到 E_EQ3，并通过全部审计。并列时按相对 E_EQ3 改动最少排序。', '',
             '## 全期 2018–2025', '']
    lines += markdown_table(('臂', '费率', '中位 CAGR', '中位 MDD', '最差 MDD', '中位 Sharpe', 'MDD ≤15%'), [
        (r['arm'], f"{r['cost_mult']:g}×", pct(r['median_cagr']), pct(r['median_drawdown_depth']),
         pct(r['worst_drawdown_depth']), f"{r['median_sharpe']:.4f}", f"{r['mdd_le_15_starts']}/{r['starts']}")
        for r in summary if r['interval'] == FULL])
    lines += ['', '### 全期 2× 晋级分项', '']
    lines += markdown_table(('臂', 'CAGR ≥18.12%', 'CAGR 高于基准', '20/20 回撤达标', 'Sharpe 达标', '总判定'), [
        (arm, *('通过' if checks[name] else '未通过' for name in
                ('median_cagr_at_least_floor', 'median_cagr_above_E_EQ3', 'all_start_mdd_within_limit',
                 'median_sharpe_at_least_E_EQ3')), '晋级' if r['passed'] else '未晋级')
        for arm, r in decision['arms'].items() for checks in [r['checks']]])
    lines += ['', '## 逐年收益与最大回撤', '',
              '各格为 20 起点中位收益率 / 中位最大回撤深度。每年以年初净值为起点并重置高水位，账户继续承接上一年持仓与现金。2018 年首笔交易前按零收益计。', '']
    lines += markdown_table(('年', '费率', *engine.ARMS), [
        (year, f'{fee:g}×', *(f"{pct(r['median_return'])} / {pct(r['median_mdd_depth'])}"
                             for r in yearly if (r['year'], r['cost_mult']) == (year, fee)))
        for year, fee in dict.fromkeys((r['year'], r['cost_mult']) for r in yearly)])
    lines += ['', '## 股票顺延补位', '',
              '全期汇总 20 起点的事件次数，同一事件可在不同起点重复出现。仓位、闲置现金和双边年化换手取账户统计的中位数。闲置现金为每日高于各臂冻结储备比例的现金，换手按成交买卖额除以前日净值并按 252 日年化。', '']
    lines += markdown_table(('臂', '费率', '跳过', '补位', '成交补位', '降幅均值 / 中位', '双边换手',
                             '股 / 金 / 纳 / 现金', '闲置现金占比 / 元'), [
        (r['arm'], f"{r['cost_mult']:g}×", r['skipped_count'], r['substitution_count'], r['substitution_filled_count'],
         f"{number(r['rank_drop_mean'])} / {number(r['rank_drop_median'])}", pct(r['annual_two_sided_turnover']),
         ' / '.join(pct(r[name]) for name in (*ASSET_COLUMNS[:3], 'cash_actual')),
         f"{pct(r['idle_cash_positive_weight'])} / {number(r['idle_cash_positive_yuan'])}") for r in sub])
    lines += ['', '### 首个被跳过股与补位股', '',
              '以每条选中补位记录为一对，含后续未成交记录。价格采用下单前可比昨收。流动性按前一交易日有效股票的 `log_amount_20` 横截面切分，Q1 为最低，Q5 为最高。同值落在边界时划进较低一档，缺失样本单列。', '',
              f"有效掩码使用 `{audit['valid_mask_path']}`。本地缺少历史时点流通市值与历史时点行业分类，本表仅比较价格和流动性。", '']
    lines += markdown_table(('臂', '费率', '对象', '昨收均值 / 中位（元）', '流动性有效 / 缺失', 'Q1 / Q2 / Q3 / Q4 / Q5'), [
        (r['arm'], f"{r['cost_mult']:g}×", title,
         f"{number(r[f'{key}_pre_close_mean'])} / {number(r[f'{key}_pre_close_median'])}",
         f"{r[f'{key}_liquidity_n']} / {r[f'{key}_liquidity_missing_n']}",
         ' / '.join(pct(r[f'{key}_liquidity_q{q}_share']) for q in range(1, 6)))
        for r in sub for key, title in (('first', '首个跳过'), ('chosen', '补位')) if r['substitution_count']])
    lines += ['', '## ETF 卖出印花税豁免敏感性', '',
              '仅取消 518880 和 513100 卖出印花税，股票印花税、全部佣金和滑点继续按冻结口径收取。每格为豁免中位值和相对保守口径的差值。晋级使用保守口径。', '']
    lines += markdown_table(('臂', '费率', '中位 CAGR（差值）', '中位 MDD（差值）', '中位 Sharpe（差值）'), [
        (r['arm'], f"{r['cost_mult']:g}×", f"{pct(r['median_cagr'])} ({100 * r['delta_median_cagr']:+.3f} pp)",
         f"{pct(r['median_mdd_depth'])} ({100 * r['delta_median_mdd_depth']:+.3f} pp)",
         f"{r['median_sharpe']:.4f} ({r['delta_median_sharpe']:+.4f})") for r in sensitive])
    lines += ['', '## 审计', '',
              f"- R88 `freeze()` 校验通过。E_EQ3 与 R87 对照 {audit['E_EQ3_reproduction']['rows']} 行，CAGR、MDD 和 Sharpe 最大绝对误差均为 `0.0`。",
              f"- 合规审计覆盖 {audit['portfolio_accounts']} 个 dev / full 独立账户，{audit['violation_count']} 项违规。现金守恒、应收守恒、净值恒等最大绝对误差依次为 `{audit['cash_max_abs']:.3g}`、`{audit['receivable_max_abs']:.3g}`、`{audit['nav_max_abs']:.3g}` 元。",
              f"- 独立截断至 {prefix['cutoff']} 的前缀审计通过 {prefix['portfolio_passed']}/{prefix['portfolio_groups']} 组，最大绝对误差为 `{prefix['max_abs_error']}`。逐日核对订单、成交、持仓、应收、现金、净值及顺延轨迹。",
              '- 2018–2022 使用独立 dev 账户，2018–2025 使用独立 full 账户，2023–2025 从 full 账户自然承接。历史回放为本轮晋级依据。', '']
    (engine.OUT / '结论.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    frozen_path = engine.OUT / 'frozen.json'
    frozen_bytes = frozen_path.read_bytes()
    mtime = frozen_path.stat().st_mtime_ns
    engine.freeze()
    frozen = json.loads(frozen_bytes)
    gates, execution = frozen['promotion'], frozen['execution']
    offsets = gates['start_offsets']
    fees = tuple(map(float, execution['fee_multipliers']))
    cutoff = gates['independent_prefix']['end']
    if (offsets, fees, cutoff) != (list(range(20)), (1., 2.), '2021-06-30'):
        raise ValueError('Unexpected frozen replay grid')
    reference = load_reference(offsets, fees)
    baseline_errors = dict.fromkeys(METRICS[:3], 0.)
    print('R88 freeze verified; loading full and independent cutoff universes', flush=True)

    universe = engine.r87.load_r87_universe()
    short = engine.r87.load_r87_universe(cutoff=cutoff)
    dates = universe.dates
    start, continuation = map(int, dates.searchsorted([gates['period'][0], '2023-01-01']))
    stop = int(dates.searchsorted(gates['period'][1], side='right'))
    end = len(short.dates)
    np.testing.assert_array_equal(dates[:end], short.dates)
    if dates[stop - 1] != gates['period'][1] or short.dates[-1] != cutoff:
        raise ValueError('Frozen full or cutoff final session is missing')
    valid, liquidity, valid_path = load_factors(universe)
    bounds = liquidity_quintiles(valid, liquidity, range(start - 1, stop - 1))
    year_bounds = dates.searchsorted([f'{year}-01-01' for year in (*YEARS, YEARS[-1] + 1)]) - start
    paired, accounts, prefixes, yearly, sub, sensitive = [], [], [], [], [], []
    baseline_count = 0
    for arm in engine.ARMS:
        reserve = float(Fraction(frozen['arms'][arm]['cash_reserve']))
        for fee in fees:
            group = {'arm': arm, 'cost_mult': fee}
            diagnostics, events, exempt_metrics, annual = [], [], [], []
            skipped = 0
            for k in offsets:
                lo = start + k
                identity = {**group, 'phase': k, 'first_trade_session': str(dates[lo])}
                dev = engine.run_r88_arm(universe, arm, lo, continuation, fee)
                full = engine.run_r88_arm(universe, arm, lo, stop, fee)
                for row in stat_rows(dev, full, lo, start, continuation, identity):
                    if arm == BASELINE:
                        check_reference(row, reference, baseline_errors)
                        baseline_count += 1
                    paired.append(row)
                for scope, result in (('dev', dev), ('full', full)):
                    accounts.append(audit_replay(universe, valid, result, lo, identity, scope, execution))
                cut = engine.run_r88_arm(short, arm, lo, end, fee)
                prefixes.append(audit_prefix(full, cut, end, identity))
                diagnostics.append(portfolio_diagnostics(full, lo, reserve))
                events.append(full.substitutions.copy())
                skipped += len(full.skipped)
                returns = np.r_[np.zeros(k), full.returns]
                annual.append([stats(returns[a:b]) for a, b in zip(year_bounds[:-1], year_bounds[1:])])

                exempt = engine.run_r88_arm(universe, arm, lo, stop, fee, etf_sell_tax_exempt=True)
                engine._audit_execution(universe, arm, exempt, lo, fee, etf_sell_tax_exempt=True)
                if np.any(exempt.ledger[:, 7] == 14.):
                    raise AssertionError('An ETF outside the sensitivity scope traded')
                exempt_metrics.append(stats(np.r_[np.zeros(k), exempt.returns]))

            sub.append(substitution_stats(group, diagnostics, events, skipped, valid, liquidity, bounds, reserve))
            for year, results in zip(YEARS, zip(*annual)):
                yearly.append({**group, 'year': year, 'starts': len(results),
                               'median_return': median([r['total_return'] for r in results]),
                               'median_mdd_depth': median([-r['drawdown'] for r in results])})
            conservative = [r for r in paired if (r['arm'], r['cost_mult'], r['interval']) == (arm, fee, FULL)]
            sensitivity_row = {**group, 'interval': FULL, 'starts': len(exempt_metrics)}
            for name, values, baseline_values in (
                ('cagr', [r['cagr'] for r in exempt_metrics], [r['cagr'] for r in conservative]),
                ('mdd_depth', [-r['drawdown'] for r in exempt_metrics], [r['drawdown_depth'] for r in conservative]),
                ('sharpe', [r['sharpe'] for r in exempt_metrics], [r['sharpe'] for r in conservative]),
            ):
                sensitivity_row[f'median_{name}'] = median(values)
                sensitivity_row[f'conservative_median_{name}'] = median(baseline_values)
                sensitivity_row[f'delta_median_{name}'] = median(values) - median(baseline_values)
            sensitive.append(sensitivity_row)
            print(f'{arm} {fee:g}x: {len(offsets)} starts (dev/full/prefix/ETF sensitivity)', flush=True)
        if arm == BASELINE:
            if baseline_count != len(reference):
                raise AssertionError('R87 E_EQ3 comparison did not cover all 120 rows')
            print('E_EQ3 reproduces all 120 R87 rows with max absolute error 0.0', flush=True)

    summary = summarize(paired, fees, gates)
    if (len(paired), len(summary), len(yearly), len(sub), len(sensitive)) != (480, 24, 64, 8, 8):
        raise AssertionError('Missing R88 output rows')
    errors = [value for row in prefixes for value in row['component_max_abs'].values()]
    prefix = {'cutoff': cutoff, 'absolute_tolerance': gates['independent_prefix']['absolute_tolerance'],
              'relative_tolerance': gates['independent_prefix']['relative_tolerance'],
              'portfolio_groups': len(prefixes), 'portfolio_passed': sum(r['passed'] for r in prefixes),
              'max_abs_error': max(errors) if all(e is not None for e in errors) else None, 'portfolios': prefixes}
    prefix['passed'] = prefix['portfolio_groups'] == prefix['portfolio_passed'] == 160 and prefix['max_abs_error'] == 0.
    violation_counts = {name: sum(r['violations'][name] for r in accounts) for name in accounts[0]['violations']}
    if frozen_path.read_bytes() != frozen_bytes or frozen_path.stat().st_mtime_ns != mtime:
        raise RuntimeError('R88 frozen.json changed during replay')
    audit = {'frozen': {'unchanged': True, 'sha256': hashlib.sha256(frozen_bytes).hexdigest()},
             'E_EQ3_reproduction': {'source': (engine.R87_OUT / 'paired.csv').as_posix(), 'rows': baseline_count,
                                    'max_abs_by_metric': baseline_errors, 'passed': baseline_count == 120},
             'valid_mask_path': valid_path, 'portfolio_accounts': len(accounts),
             'violation_count': sum(violation_counts.values()), 'violations_by_check': violation_counts,
             'balance_tolerance_exclusive': LIMIT, 'accounts': accounts}
    for name in ('cash_max_abs', 'receivable_max_abs', 'nav_max_abs'):
        audit[name] = max(r[name] for r in accounts)
    audit['compliance_passed'] = (len(accounts) == 320 and audit['violation_count'] == gates['violations']
                                  and max(audit[n] for n in ('cash_max_abs', 'receivable_max_abs', 'nav_max_abs')) < LIMIT)
    audit['passed'] = audit['compliance_passed'] and prefix['passed'] and audit['E_EQ3_reproduction']['passed']
    decision = decision_for(summary, gates, audit, prefix)
    for name, rows in (('summary.csv', summary), ('paired.csv', paired), ('yearly-performance.csv', yearly),
                       ('substitution-analysis.csv', sub), ('etf-tax-exempt-sensitivity.csv', sensitive)):
        save_csv(name, rows)
    for name, payload in (('prefix-audit.json', prefix), ('decision.json', decision), ('audit.json', audit)):
        save_json(name, payload)
    report(summary, yearly, sub, sensitive, audit, prefix, decision)
    print(f"{len(accounts)} accounts; {audit['violation_count']} violations; "
          f"{prefix['portfolio_passed']}/{prefix['portfolio_groups']} exact prefixes; "
          f"recommendation={decision['recommended_arm']}", flush=True)
    if not audit['passed']:
        raise SystemExit('R88 audit failed; see audit.json and prefix-audit.json')


if __name__ == '__main__':
    main()
