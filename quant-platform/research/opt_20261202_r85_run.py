"""Run R85 with frozen inputs, paired evaluations, and causal execution audits."""

import json
from time import perf_counter
from typing import NamedTuple

import numpy as np
import pandas as pd

from research import opt_20261202_r80 as r80
from research import opt_20261202_r81 as r81
from research.opt_20261202_r80_freeze import CENSUS, EXECUTION, GOLD, KEYS, VALID
from research.opt_20261202_r82_models import predictions
from research.opt_20261202_r85_checks import d1_defense, d2_defense, defense_at_open, weights_from_defense
from research.opt_20261202_r85_engine import ORDER_TRACE_SHAPE, OUT, STATE_COLUMNS, freeze, run_r85_engine
from research.target_return_research import stats


PAIR_KEYS = ['interval', 'cost_mult', 'phase']
METRICS = ['cagr', 'drawdown', 'sharpe']
VIOLATIONS = (*r80.VIOLATIONS, 'stock_buy_pool_violations')
DYNAMIC = ('D1', 'D2', 'D3')
EXPOSURE = ('stock_actual', 'gold_actual', 'cash_actual')


class Calendar(NamedTuple):
    dates: np.ndarray
    first: int
    dev: int
    cut: int
    feb: int
    mar: int


def load_inputs(spec):
    meta = json.loads((CENSUS / 'input_identity.json').read_text(encoding='utf-8'))
    offset = meta['start']
    dates = np.asarray(meta['calendar'][offset:])
    intervals = spec['intervals']
    end = int(dates.searchsorted(intervals['full'][1], side='right'))
    dates = dates[:end]
    first, dev, feb, mar = map(int, dates.searchsorted(
        [intervals['full'][0], intervals['carried'][0], '2024-02-01', '2024-03-01']))
    cut = int(dates.searchsorted(r81.CUTOFF, side='right'))
    assert dates[cut - 1] == r81.CUTOFF and dates[feb - 1] == '2024-01-31' and mar - feb == 15
    source = {key: np.load(CENSUS / 'cache' / f'{key}.npy', mmap_mode='r')[offset:offset+end]
              for key in KEYS[:2]}
    source.update({key: np.load(EXECUTION / f'{key}.npy', mmap_mode='r')[:end] for key in KEYS[2:]})
    valid = np.load(VALID, mmap_mode='r')[:end]
    quotes = pd.read_csv(GOLD, float_precision='round_trip')
    # R81 normally initializes its NumPy global from its own CLI entry point.
    r81.np = np
    ranks, orders = r81.arm_predictions(spec['arms']['C0']['prediction'], dates, valid.shape[1])
    primary = (ranks, orders)
    arrays = r80.execution(meta, source, dates, ranks, orders, quotes)
    short_source = {key: values[:cut] for key, values in source.items()}
    short_quotes = quotes.loc[quotes.date <= dates[cut - 1]]
    short_arrays = r80.execution(meta, short_source, dates[:cut], ranks[:cut], orders[:cut], short_quotes)
    return Calendar(dates, first, dev, cut, feb, mar), valid, primary, (arrays, short_arrays), source['close']


def check_exact(full, short):
    np.testing.assert_array_equal(full, short)
    return 0.0


def check_prefix(full, short, start, cut, full_state, short_state):
    n = cut - start
    fills = r80.exact_prefix(full, short, start, cut)
    positions = slice(2, STATE_COLUMNS)
    return dict(
        sessions=n, fills=fills,
        return_error=0.0, fill_error=0.0, daily_diagnostics_error=0.0,
        holding_state_error=check_exact(full_state[:n, positions], short_state[:, positions]),
        cash_error=check_exact(full_state[:n, 1], short_state[:, 1]),
        nav_error=check_exact(full_state[:n, 0], short_state[:, 0]),
    )


def shadow_signals(spec, cal, valid, scores, market, close, slots):
    arrays, short_arrays = market
    ranks, orders = scores
    end, cut = len(cal.dates), cal.cut
    shadow = spec['states']['D2']['shadow']
    shadow_weights = np.tile(shadow['weights'], (end - cal.first, 1))
    d1 = d1_defense(close, valid)
    d1_short = d1_defense(close[:cut], valid[:cut])
    d1_audit = dict(zip(('d1_close_error', 'd1_rolling_return_error', 'd1_near_limit_fraction_error'),
                        (check_exact(full[:cut], short) for full, short in zip(d1, d1_short))))
    signals, audits = {}, []
    for phase in spec['phases']:
        start = cal.first + phase
        n, short_n = end - start, cut - start
        state, short_state = np.empty((n, STATE_COLUMNS)), np.empty((short_n, STATE_COLUMNS))
        full = run_r85_engine(*arrays, ranks, orders, shadow_weights[:n], slots[:n], start, end,
                              shadow['fee'], state_trace=state)
        short = run_r85_engine(*short_arrays, ranks[:cut], orders[:cut], shadow_weights[:short_n],
                               slots[:short_n], start, cut, shadow['fee'], state_trace=short_state)
        nav, short_nav = state[:, 0], short_state[:, 0]
        d2, d2_short = d2_defense(nav), d2_defense(short_nav)
        opens = defense_at_open(close, valid, nav, start, end, d1_close=d1[0], d2_close=d2)
        short_opens = defense_at_open(close[:cut], valid[:cut], short_nav, start, cut,
                                      d1_close=d1_short[0], d2_close=d2_short)
        row = check_prefix(full, short, start, cut, state, short_state)
        row['d2_close_error'] = check_exact(d2[:short_n], d2_short)
        row['d3_close_error'] = check_exact(d1[0][start:cut] | d2[:short_n],
                                            d1_short[0][start:cut] | d2_short)
        for arm, opened, short_opened in zip(DYNAMIC, opens, short_opens):
            row[f'{arm.lower()}_open_error'] = check_exact(opened[:short_n], short_opened)
            signals[arm, phase] = opened, short_opened
        audits.append(dict(phase=phase, cost_mult=shadow['fee'], **row))
    return signals, d1_audit, audits


def baseline_check(spec):
    reference = pd.read_csv(spec['path'], float_precision='round_trip').set_index(PAIR_KEYS, verify_integrity=True)
    if len(reference) != spec['rows']:
        raise RuntimeError(f'Unexpected R82 Module C row count: {len(reference)}')
    verified = set()

    def verify(row):
        key = tuple(row[k] for k in PAIR_KEYS)
        for metric in spec['metrics']:
            expected = float(reference.at[key, metric])
            if row[metric] != expected:
                raise RuntimeError(f'C0 differs from R82 at {key}, {metric}: {row[metric]!r} != {expected!r}')
        verified.add(key)

    return verify, verified


def performance_row(ident, interval, returns, daily, defense, previous_defense=False):
    return dict(
        **ident, interval=interval, **stats(returns),
        defense_ratio=float(defense.mean()),
        switch_count=int(np.count_nonzero(np.diff(defense, prepend=previous_defense))),
        **dict(zip(EXPOSURE, daily[:, 3:6].mean(axis=0).tolist())),
    )


def crisis_depth(nav, start, feb, mar):
    january_close = nav[feb - 1 - start]
    return max(0., 1. - float(nav[feb - start:mar - start].min() / january_close))


def replay_arm(arm, spec, cal, valid, scores, market, slots, signals, verify=None):
    arrays, short_arrays = market
    ranks, orders = scores
    end, dev, cut = len(cal.dates), cal.dev, cal.cut
    rows, audits, prefixes, february = [], [], [], []
    for phase in spec['phases']:
        start = cal.first + phase
        n, dev_n, short_n = end - start, dev - start, cut - start
        if arm in DYNAMIC:
            defense, short_defense = signals[arm, phase]
            weights, short_weights = weights_from_defense(defense), weights_from_defense(short_defense)
        else:
            defense = np.zeros(n, dtype=bool)
            weights = np.tile(spec['arms'][arm]['weights'], (n, 1))
            short_weights = np.tile(spec['arms'][arm]['weights'], (short_n, 1))
        weight_error = check_exact(weights[:short_n], short_weights)
        for fee in spec['fees']:
            key = dict(arm=arm, phase=phase, cost_mult=fee)
            ident = dict(**key, first_trade_session=str(cal.dates[start]))
            development = run_r85_engine(*arrays, ranks, orders, weights[:dev_n], slots[:dev_n], start, dev, fee)
            dev_row = performance_row(ident, r80.DEV, np.r_[np.zeros(phase), development[0]],
                                      development[2], defense[:dev_n])
            if verify is not None:
                verify(dev_row)
            rows.append(dev_row)
            audits.append(dict(**key, interval=r80.DEV, **r80.check_account(development, arrays, valid, ranks, start)))

            state, short_state = np.empty((n, STATE_COLUMNS)), np.empty((short_n, STATE_COLUMNS))
            attempts = np.zeros((short_n, *ORDER_TRACE_SHAPE))
            short_attempts = np.zeros_like(attempts)
            full = run_r85_engine(*arrays, ranks, orders, weights, slots[:n], start, end, fee,
                                  state_trace=state, order_trace=attempts)
            aligned = np.r_[np.zeros(phase), full[0]]
            full_row = performance_row(ident, r80.FULL, aligned, full[2], defense)
            carried = performance_row(ident, r80.CARRIED, aligned[dev - cal.first:], full[2][dev_n:],
                                      defense[dev_n:], defense[dev_n - 1])
            if verify is not None:
                verify(full_row)
                verify(carried)
            rows.extend((full_row, carried))
            audits.append(dict(**key, interval=r80.FULL, **r80.check_account(full, arrays, valid, ranks, start)))

            short = run_r85_engine(*short_arrays, ranks[:cut], orders[:cut], short_weights, slots[:short_n],
                                   start, cut, fee, state_trace=short_state, order_trace=short_attempts)
            prefixes.append(dict(**key, weight_error=weight_error, orders=int(np.count_nonzero(attempts[:, :, 4])),
                                 order_error=check_exact(attempts, short_attempts),
                                 **check_prefix(full, short, start, cut, state, short_state)))

            open_state = np.empty_like(state)
            allowed = run_r85_engine(*arrays, ranks, orders, weights, slots[:n], start, end, fee,
                                     allow_sell_limit_lo=cal.feb, allow_sell_limit_hi=cal.mar,
                                     state_trace=open_state)
            window = slice(cal.feb - start, cal.mar - start)
            blocked = int(full[2][window, 15].sum())
            assert allowed[2][window, 15].sum() == 0
            check_exact(state[:window.start], open_state[:window.start])
            crisis = crisis_depth(state[:, 0], start, cal.feb, cal.mar)
            open_crisis = crisis_depth(open_state[:, 0], start, cal.feb, cal.mar)
            depth = -full_row['drawdown']
            open_depth = -stats(np.r_[np.zeros(phase), allowed[0]])['drawdown']
            february.append(dict(
                **key, february_sessions=cal.mar - cal.feb, sell_limit_blocks=blocked,
                crisis_drawdown_depth=crisis, crisis_drawdown_depth_unblocked=open_crisis,
                crisis_drawdown_depth_change=open_crisis - crisis,
                full_drawdown_depth=depth, full_drawdown_depth_unblocked=open_depth,
                full_drawdown_depth_change=open_depth - depth,
            ))
    return rows, audits, prefixes, february


def summarize(rows, spec):
    paired = pd.DataFrame(rows)
    paired['drawdown_depth'] = -paired.drawdown
    paired['mdd_le_15'] = paired.drawdown_depth.le(spec['promotion']['mdd_depth_max'])
    for reference in ('C0', 'C80'):
        baseline = paired.loc[paired.arm.eq(reference), PAIR_KEYS + METRICS]
        baseline = baseline.rename(columns={metric: f'{metric}_{reference}' for metric in METRICS})
        paired = paired.merge(baseline, on=PAIR_KEYS, validate='many_to_one', sort=False)
        for metric in METRICS:
            name = 'drawdown_depth_reduction' if metric == 'drawdown' else f'{metric}_delta'
            paired[f'{name}_vs_{reference}'] = paired[metric] - paired[f'{metric}_{reference}']
    differences = [name for name in paired if '_vs_' in name]
    fields = [*METRICS, 'total_return', 'drawdown_depth', 'defense_ratio', 'switch_count', *EXPOSURE, *differences]
    groups = paired.groupby(['arm', 'interval', 'cost_mult'], sort=False)
    summary = groups[fields].median()
    summary['starts'] = groups.size()
    summary['mdd_le_15_count'] = groups.mdd_le_15.sum()
    assert len(paired) == 720 and len(summary) == 36 and summary.starts.eq(20).all()
    return paired, summary.reset_index()


def account_totals(rows):
    return dict(accounts=len(rows), violations={key: sum(row[key] for row in rows) for key in VIOLATIONS},
                max_cash_conservation_error=max(row['cash_conservation_error'] for row in rows),
                trades=sum(row['trade_count'] for row in rows))


def decide(spec, summary, audit, baseline_rows):
    promotion, acceptance = spec['promotion'], spec['final_acceptance']
    gate, dynamic = promotion['audit'], promotion['dynamic']
    audit_pass = all(
        sum(audit['by_cost_mult'][str(fee)]['violations'].values()) == gate['violations']
        and audit['by_cost_mult'][str(fee)]['max_cash_conservation_error'] < gate['cash_conservation_error_lt']
        for fee in gate['cost_mults']
    )
    result = {}
    for arm in spec['arms']:
        p = summary.loc[(arm, promotion['interval'], promotion['cost_mult'])]
        a = summary.loc[(arm, acceptance['interval'], acceptance['cost_mult'])]
        assert p.starts == promotion['starts'] and a.starts == acceptance['starts']
        tests = dict(mdd_starts=bool(p.mdd_le_15_count >= promotion['mdd_le_15_min_starts']),
                     cagr_vs_C0=bool(p.cagr_delta_vs_C0 >= promotion['cagr_delta_vs_C0_median_min']),
                     audit_both_fees=audit_pass)
        if arm in dynamic['arms']:
            tests['cagr_vs_C80'] = bool(p.cagr_delta_vs_C80 >= dynamic['cagr_delta_vs_C80_median_min'])
            tests['drawdown_reduction_vs_C80'] = bool(
                p.drawdown_depth_reduction_vs_C80 > dynamic['drawdown_depth_reduction_vs_C80_median_gt'])
        final = dict(cagr=bool(a.cagr >= acceptance['cagr_median_min']),
                     mdd_starts=bool(a.mdd_le_15_count >= acceptance['mdd_le_15_min_starts']))
        result[arm] = dict(cagr_median=float(a.cagr), drawdown_depth_median=float(a.drawdown_depth),
                           mdd_le_15_count=int(a.mdd_le_15_count), cagr_delta_vs_C0_median=float(p.cagr_delta_vs_C0),
                           cagr_delta_vs_C80_median=float(p.cagr_delta_vs_C80),
                           drawdown_depth_reduction_vs_C80_median=float(p.drawdown_depth_reduction_vs_C80),
                           promotion_checks=tests, promotion_pass=all(tests.values()),
                           final_acceptance_checks=final, final_acceptance_pass=all(final.values()))
    return dict(promotion=promotion, final_acceptance=acceptance,
                c0_r82_equivalence=dict(rows=baseline_rows, max_abs_error={key: 0.0 for key in METRICS}),
                arms=result, promoted=[arm for arm, row in result.items() if row['promotion_pass']],
                accepted=[arm for arm, row in result.items() if row['final_acceptance_pass']])


def markdown_table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
            *('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)]


def conclusion(summary, february, audit, prefix, decision):
    promoted = '、'.join(decision['promoted']) or '无'
    accepted = '、'.join(decision['accepted']) or '无'
    lines = [
        '# R85 股金组合回放结论', '',
        f'通过晋级门槛的臂为 **{promoted}**。达到终验标尺的臂为 **{accepted}**。'
        '晋级要求全期 2× 费率下至少 16/20 个起点回撤深度不超过 15%，相对 C0 的配对 CAGR 中位增量至少 2 个百分点，'
        '且两个费率下均零违规、现金守恒误差小于 0.0001 元。D1–D3 另外要求相对 C80 的配对 CAGR 增量中位数非负'
        '且回撤深度下降中位数严格为正。终验要求全期 2× CAGR 中位数至少 30%，且 20/20 起点回撤深度不超过 15%。',
        '', '## 全期表现与防守', '',
        '各项取 20 个起点的中位数。仓位先按起点计算实际收盘仓位的日均值。CAGR 与回撤配对差值用百分点表示，'
        '回撤改善为基准深度减本臂深度，正值表示改善。切换从起始非防守状态计数。', '',
    ]
    full = summary.loc[summary.interval.eq(r80.FULL)]
    lines += markdown_table(
        ['臂', '费率', 'CAGR', '最大回撤深度', 'Sharpe', '回撤≤15%起点', '防守日', '切换', '股/金/现金',
         '较 C0 CAGR / 回撤改善', '较 C80 CAGR / 回撤改善'],
        [(r.arm, f'{r.cost_mult:g}×', f'{r.cagr:.2%}', f'{r.drawdown_depth:.2%}', f'{r.sharpe:.3f}',
          f'{r.mdd_le_15_count}/20', f'{r.defense_ratio:.2%}', f'{r.switch_count:g}',
          '/'.join(f'{getattr(r, k):.2%}' for k in EXPOSURE),
          f'{r.cagr_delta_vs_C0 * 100:+.2f} / {r.drawdown_depth_reduction_vs_C0 * 100:+.2f}',
          f'{r.cagr_delta_vs_C80 * 100:+.2f} / {r.drawdown_depth_reduction_vs_C80 * 100:+.2f}')
         for r in full.itertuples(index=False)])
    lines += ['', '## 开发期与自然承接续期', '',
              '开发期账户独立起跑。2023–2025 续期沿用全期账户的持仓、现金和轮换相位。'
              '绩效采用 R82 的日收益对齐和年化口径。', '']
    lines += markdown_table(
        ['臂', '费率', '区间', 'CAGR', '最大回撤深度', 'Sharpe', '回撤≤15%起点'],
        [(r.arm, f'{r.cost_mult:g}×', r.interval, f'{r.cagr:.2%}', f'{r.drawdown_depth:.2%}',
          f'{r.sharpe:.3f}', f'{r.mdd_le_15_count}/20')
         for r in summary.loc[summary.interval.ne(r80.FULL)].itertuples(index=False)])
    peer = full.loc[full.arm.eq('C0_O') & full.cost_mult.eq(2.)].iloc[0]
    lines += ['', f'全期 2× 下，去掉 Peer1 的 C0_O 相对 C0 的配对 CAGR 差为 '
              f'{peer.cagr_delta_vs_C0 * 100:+.2f} 个百分点，回撤深度改善 '
              f'{peer.drawdown_depth_reduction_vs_C0 * 100:+.2f} 个百分点。'
              '两臂使用相同的股金权重和执行规则。', '',
              '## 2024 年 2 月跌停卖出限制', '',
              '全月共 15 个交易日。拦截笔数为同臂同费率 20 个起点合计。危机回撤以各自 1 月 31 日收盘净值为固定峰值。'
              '表中回撤和变化均为逐起点计算后的中位数，变化为放开后减实际值，单位为百分点。'
              '反事实固定原防守信号，仅在 2 月放开跌停卖出。', '']
    groups = february.groupby(['arm', 'cost_mult'], sort=False)
    impact = groups.median(numeric_only=True)
    impact['sell_limit_blocks'] = groups.sell_limit_blocks.sum()
    lines += markdown_table(
        ['臂', '费率', '拦截笔数', '2月实际 → 放开', '2月变化', '全期实际 → 放开', '全期变化'],
        [(r.arm, f'{r.cost_mult:g}×', int(r.sell_limit_blocks),
          f'{r.crisis_drawdown_depth:.2%} → {r.crisis_drawdown_depth_unblocked:.2%}',
          f'{r.crisis_drawdown_depth_change * 100:+.2f}',
          f'{r.full_drawdown_depth:.2%} → {r.full_drawdown_depth_unblocked:.2%}',
          f'{r.full_drawdown_depth_change * 100:+.2f}') for r in impact.reset_index().itertuples(index=False)])
    lines += ['', '## 复现与账户审计', '',
              f'- C0 对齐 R82 Module C 的 {decision["c0_r82_equivalence"]["rows"]} 行。'
              'CAGR、最大回撤和 Sharpe 的最大绝对误差均为 0.0。',
              f'- 两档费率的 {audit["accounts"]} 个开发期及全期独立账户共 {audit["trades"]:,} 笔成交，'
              f'零违规。最大现金守恒误差为 {audit["max_cash_conservation_error"]:.3g} 元。',
              f'- {prefix["cutoff"]} 独立截断前缀覆盖 {prefix["accounts"]} 个股金账户和 '
              f'{prefix["shadow_accounts"]} 个纯股影子账户。'
              '信号、影子净值、订单、成交、逐日持仓、现金和净值的最大绝对误差均为 0.0。',
              '- D2 的每个起点使用独立 10 万元纯股影子账户，固定 2× 费率。'
              '同一起点的 1× 和 2× 股金账户共用该影子信号。', '']
    return '\n'.join(lines)


def main():
    started = perf_counter()
    spec = freeze()
    verify_baseline, verified = baseline_check(spec['baseline_equivalence'])
    cal, valid, primary, market, close = load_inputs(spec)
    slots = np.full(len(cal.dates) - cal.first, spec['slots'], dtype=np.int64)

    rows, audits, prefixes, february = replay_arm('C0', spec, cal, valid, primary, market, slots, {},
                                                  verify=verify_baseline)
    assert len(verified) == spec['baseline_equivalence']['rows']
    print(f'C0 R82 Module C exact match: {len(verified)} rows, max absolute error 0.0', flush=True)
    alternative = predictions(spec['arms']['C0_O']['prediction'], valid)
    signals, d1_audit, shadow_audits = shadow_signals(spec, cal, valid, primary, market, close, slots)
    print(f'D1/D2/D3 prefix exact: {len(shadow_audits)} shadow accounts', flush=True)
    for arm in spec['arms']:
        if arm == 'C0':
            continue
        scores = alternative if arm == 'C0_O' else primary
        result = replay_arm(arm, spec, cal, valid, scores, market, slots, signals)
        for target, additions in zip((rows, audits, prefixes, february), result):
            target.extend(additions)
        print(f'{arm} complete: {len(audits)}/480 audited accounts', flush=True)

    assert len(audits) == 480 and len(prefixes) == len(february) == 240 and len(shadow_audits) == 20
    paired, summary = summarize(rows, spec)
    february = pd.DataFrame(february)
    audit = account_totals(audits)
    audit['by_cost_mult'] = {str(fee): account_totals([row for row in audits if row['cost_mult'] == fee])
                             for fee in spec['fees']}
    audit['checks'] = audits
    assert not any(audit['violations'].values())
    assert audit['max_cash_conservation_error'] < spec['promotion']['audit']['cash_conservation_error_lt']
    errors = {**d1_audit}
    for row in [*prefixes, *shadow_audits]:
        for key, value in row.items():
            if key.endswith('_error'):
                errors[key] = max(errors.get(key, 0.0), value)
    assert all(value == 0.0 for value in errors.values())
    prefix = dict(cutoff=r81.CUTOFF, accounts=len(prefixes), shadow_accounts=len(shadow_audits),
                  max_abs_errors=errors, checks=prefixes, shadow_checks=shadow_audits)
    decision = decide(spec, summary.set_index(['arm', 'interval', 'cost_mult']), audit, len(verified))
    r81.csv(OUT / 'summary.csv', summary)
    r81.csv(OUT / 'paired.csv', paired)
    r81.csv(OUT / 'february-limit-impact.csv', february)
    r81.write_json(OUT / 'prefix-audit.json', prefix)
    r81.write_json(OUT / 'decision.json', decision)
    r81.write_json(OUT / 'audit.json', audit)
    notes = conclusion(summary, february, audit, prefix, decision)
    r81.commit(OUT / '结论.md', lambda stream: stream.write(notes.encode('utf-8')))
    print(notes, flush=True)
    print(f'R85 complete in {perf_counter() - started:.1f}s. Reports: {OUT}', flush=True)


if __name__ == '__main__':
    main()
