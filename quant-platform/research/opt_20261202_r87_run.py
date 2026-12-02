"""Run the frozen R87 replay, independently audit it, and evaluate promotion."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from research import opt_20261202_r87_data as data
from research import opt_20261202_r87_engine as engine
from research.target_return_research import stats


ROOT = Path('reports/iter-v2')
OUT = ROOT / 'opt-20261202-r87'
FROZEN = OUT / 'frozen.json'
PERIODS = ('2018-2022', '2018-2025', '2023-2025')
FULL = PERIODS[1]
METRICS = ('cagr', 'drawdown', 'sharpe', 'total_return')
ASSETS = ('stock', '518880', '513100', '511010')
LIMIT = 1e-4
HISTORY = '所有历史区间已经多轮选模。最终实盘验证须在冻结后各起点首 252 个新交易日复核相同门槛。'
DATA_NOTES = (
    '2016-01-04 熔断日有双源 OHLC 微差，位于本次 2018 年起的回放区间之前。',
    '2020-08-21、24、25、26、27 存在 1 tick 级双源微差。数据审计记录的双源最大价差为 513100 的 0.001 元和 511010 的 0.041 元。',
    '511010 在 2017-10-20、2017-10-24、2018-01-09 有三天债券大宗均价微偏，成交额除以成交份数仍超报价区间一档，三天中仅 2018-01-09 落在回放区间。',
    '归档数据审计的回放数据门槛标注为「暂未通过」，并列出待核的双源价差及量价超界。此处照录其状态与日期，分红实到时间也仍待实盘核验。',
)
LEGACY_LOTS = 'C0 的 R85 旧订单轨迹没有以下单金额和 R87 reason==2 标识的整手拒单记录，股票及 518880 相关统计留空。'


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                            encoding='utf-8')


def save_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row_key(row):
    return int(row['phase']), float(row['cost_mult']), row['interval']


def load_references(expected):
    references = {}
    for path in (ROOT / 'opt-20261202-r82/module-c-paired.csv', ROOT / 'opt-20261202-r85/paired.csv'):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r.get('arm', 'C0') == 'C0']
        by_key = {row_key(row): row for row in rows}
        if len(rows) != len(expected) or by_key.keys() != expected:
            raise RuntimeError(f'{path}: incorrect C0 key set')
        references[str(path.as_posix())] = by_key
    return references


def check_c0(row, references, errors):
    key = row_key(row)
    for source, ref in references.items():
        prior = ref[key]
        if row['first_trade_session'] != prior['first_trade_session']:
            raise RuntimeError(f'{source} {key}: start date mismatch')
        for metric in METRICS[:3]:
            error = abs(row[metric] - float(prior[metric]))
            if error != 0.0:
                raise RuntimeError(f'{source} {key} {metric}: C0 exact-match gate failed ({error!r})')
            errors[source][metric] = max(errors[source][metric], error)


def run_shadow(universe, lo, hi):
    # The public API returns only its signals. Audit the same replay's detailed ledger.
    signal = engine.run_stock_shadow(lo, hi, universe)
    state, ledger, held, units, marks, orders, actions, targets, weights, rebalance = (
        engine._stock_shadow_replay(universe, lo, hi))
    returns, nav, cash, receivables = state.T
    np.testing.assert_array_equal(signal[0], nav)
    np.testing.assert_array_equal(signal[1], held[:, :12])
    replay = engine.Replay(returns, ledger, held, units, marks, cash, nav, receivables,
                           orders, actions, targets, weights, rebalance, {})
    return signal, replay


def max_abs(values):
    return float(np.max(np.abs(values), initial=0.))


def prefix_check(full, short, end, identity):
    sparse = {'ledger', 'actions'} | ({'orders'} if full.legacy_state is None else set())
    errors = {}
    for name, actual in vars(short).items():
        expected = getattr(full, name)
        if name in sparse:
            expected = expected[expected[:, 0] < end]
        elif name == 'diagnostics':
            for key, values in actual.items():
                errors[f'diagnostics.{key}'] = array_error(values, expected[key][:len(short.nav)])
            continue
        elif actual is None:
            continue
        else:
            expected = expected[:len(short.nav)]
        errors[name] = array_error(actual, expected)
    passed = all(error == 0.0 for error in errors.values())
    return {**identity, 'sessions': len(short.nav), 'passed': passed, 'component_max_abs': errors}


def array_error(actual, expected):
    if actual.shape != expected.shape:
        return None
    if np.array_equal(actual, expected):
        return 0.0
    error = max_abs(actual.astype(float) - expected.astype(float))
    return error if np.isfinite(error) else None


def trade_quotes(universe, legacy, day, sid, slot):
    if legacy:
        _, _, raw, _, amount, volume = universe.legacy_inputs()
        return raw[day, sid].astype(float), amount[day - 1, sid].astype(float), volume[day - 1, sid].astype(float)
    stock = slot < 12
    values = np.empty((3, len(day)))
    for mask, ids, inputs, columns in (
        (stock, sid, universe.stock, (2, 4, 5)),
        (~stock, slot - 12, universe.etf, (0, 3, 4)),
    ):
        for dest, idx, lag in zip(values, columns, (0, 1, 1)):
            dest[mask] = inputs[idx][day[mask] - lag, ids[mask]]
    return values


def audit_account(universe, valid, result, lo, identity, execution):
    ledger = result.ledger
    day, sid, side, qty, price, flow, fee, slot, age, _ = ledger.T
    day, sid, slot = day.astype(int), sid.astype(int), slot.astype(int)
    relative = day - lo
    buy, sell, stock = side == 1, side == -1, slot < 12
    legacy = result.legacy_state is not None
    n = len(result.nav)
    raw, amount, volume = trade_quotes(universe, legacy, day, sid, slot)

    # Group both sides by session and instrument to check aggregate capacity.
    _, first, groups = np.unique(day * (len(universe.symbols) + 3) + sid,
                                 return_index=True, return_inverse=True)
    volume_excess = np.bincount(groups, weights=qty) - execution['prior_day_volume_cap_fraction'] * volume[first]
    amount_excess = np.bincount(groups, weights=qty * price) - execution['prior_day_amount_cap_fraction'] * amount[first]
    wanted_pool = buy & stock
    buy_day, buy_sid = day[wanted_pool] - 1, sid[wanted_pool]

    # Independently derive T+1 from the ledger's acquisition dates per slot.
    bought = np.full((n, result.units.shape[1]), -1, dtype=int)
    bought[relative[buy], slot[buy]] = day[buy]
    np.maximum.accumulate(bought, axis=0, out=bought)
    previous_buy = bought[relative[sell] - 1, slot[sell]]
    t1 = (relative[sell] == 0) | (previous_buy == -1) | (age[sell] < 1)
    # The same slot can close an old lot before opening a replacement that day.
    if not legacy:
        filled = result.orders[result.orders[:, 5] > 0.]
        trace_mismatch = int(not np.array_equal(filled[:, [0, 1, 2, 3, 5]], ledger[:, [0, 1, 2, 7, 3]]))
        t1 += age[sell] != day[sell] - previous_buy
    else:
        trace = result.orders
        idx, col = np.where(trace[:, :, 4] == 3.)
        traced = trace[idx, col]
        # R85 reserves the first half of each day's trace for sells.
        trace_side = np.where(col < trace.shape[1] // 2, -1, 1)
        submissions = set(zip(idx + lo, traced[:, 0], trace_side, traced[:, 1]))
        trace_mismatch = int(not len(ledger) or not all(
            trade in submissions for trade in zip(day, sid, side, slot)))

    def actions(kind):
        events = result.actions[result.actions[:, 2] == kind]
        return np.bincount(events[:, 0].astype(int) - lo, weights=events[:, 4], minlength=n)

    paid, booked = actions(2), actions(1)
    flows = np.bincount(relative, weights=flow, minlength=n)
    cash_error = max_abs(result.cash - engine.INITIAL - np.cumsum(flows + paid))
    receivable_error = max_abs(result.receivables - np.cumsum(booked - paid))
    nav_error = max_abs(result.nav - result.cash - result.receivables - (result.units * result.marks).sum(axis=1))
    expected_fee = qty * price * (execution['commission_each_side'] + sell * execution['sell_stamp_tax']) * identity['cost_mult']
    violations = {
        't_plus_one': int(np.count_nonzero(t1)),
        'buy_lot': int(np.count_nonzero((qty[buy] < execution['lot_size']) | (qty[buy] % execution['lot_size'] != 0))),
        'prior_volume_cap': int(np.count_nonzero(~np.isfinite(volume_excess) | (volume_excess > 1e-7))),
        'prior_amount_cap': int(np.count_nonzero(~np.isfinite(amount_excess) | (amount_excess > 1e-7))),
        'negative_cash': int(np.count_nonzero(~np.isfinite(result.cash) | (result.cash < 0.))),
        'negative_receivable': int(np.count_nonzero(~np.isfinite(result.receivables) | (result.receivables < -1e-8))),
        'invalid_stock_pool': int(np.count_nonzero(~valid[buy_day, buy_sid] | (universe.ranks[buy_day, buy_sid] == 32767))),
        'invalid_position_or_nav': int(np.count_nonzero((result.units < 0.).any(axis=1) | ~np.isfinite(result.nav) | (result.nav <= 0.))),
        'trade_trace_mismatch': trace_mismatch,
        'fee_mismatch': int(np.count_nonzero(np.abs(fee - expected_fee) > 1e-8)),
        'trade_cash_flow_mismatch': int(np.count_nonzero(np.abs(flow + side * qty * price + fee) > 1e-8)),
        'cash_conservation': int(not cash_error < LIMIT),
        'receivable_conservation': int(not receivable_error < LIMIT),
        'nav_identity': int(not nav_error < LIMIT),
    }
    return {**identity, 'sessions': n, 'fills': len(ledger), 'violations': violations,
            'cash_max_abs': cash_error, 'nav_max_abs': nav_error, 'receivable_max_abs': receivable_error,
            'minimum_cash_yuan': float(result.cash.min()),
            'minimum_receivables_yuan': float(result.receivables.min())}, raw


def diagnose(result, raw, lo, start):
    offset = start - lo
    cash = result.cash[offset:] / result.nav[offset:]
    ledger = result.ledger
    inc = ledger[:, 0] >= start
    ledger = ledger[inc]
    day, _, side, qty, price, _, fee, _, _, _ = ledger.T
    previous_nav = np.r_[engine.INITIAL, result.nav[:-1]]
    slippage = float(np.sum(side * qty * (price - raw[inc])))
    row = dict(zip(('stock_actual', 'gold_actual', 'ndx_actual', 'bond_actual'), result.weights[offset:].mean(axis=0)))
    row.update(cash_actual=float(cash.mean()), idle_cash_positive_weight=float(np.maximum(cash - .05, 0.).mean()),
               idle_cash_positive_yuan=float(np.maximum(result.cash[offset:] - .05 * result.nav[offset:], 0.).mean()),
               receivable_actual=float(np.mean(result.receivables[offset:] / result.nav[offset:])),
               annual_two_sided_turnover=float(np.sum(qty * price / previous_nav[day.astype(int) - lo]) * 252 / len(cash)),
               commission_and_tax_yuan=float(fee.sum()), slippage_yuan=slippage,
               total_trade_cost_yuan=float(fee.sum()) + slippage)
    legacy = result.legacy_state is not None
    orders = np.empty((0, len(engine.ORDER_COLUMNS))) if legacy else result.orders[result.orders[:, 0] >= start]
    order_day, _, direction, slot, _, filled, requested, reason, cap, _, _, _, _, _ = orders.T
    ndx_buy = (slot == 13) & (direction == 1.)
    gap = ndx_buy & (reason == 3.)
    bond_cap = (slot == 14) & (cap > 0.)
    bond_fill_days = np.unique(order_day[(slot == 14) & (filled > 0.)])
    row.update(ndx_buy_orders=int(ndx_buy.sum()), ndx_gap_count=int(gap.sum()),
               ndx_gap_buy_fraction=float(gap.sum() / ndx_buy.sum()) if ndx_buy.any() else None,
               ndx_gap_unfilled_yuan=float(requested[gap].sum()), bond_cap_unfilled_yuan=float(cap[bond_cap].sum()),
               bond_cap_zero_fill_days=len(np.setdiff1d(order_day[bond_cap], bond_fill_days)))
    for index, asset in enumerate(ASSETS):
        mask = (reason == 2.) & (slot < 12 if index == 0 else slot == index + 11)
        missing = legacy and index < 2
        row[f'lot_{asset}_count'] = None if missing else int(mask.sum())
        row[f'lot_{asset}_yuan'] = None if missing else float(requested[mask].sum())
        row[f'lot_{asset}_buy_count'] = None if missing else int(np.count_nonzero(mask & (direction == 1.)))
    return row


def stat_rows(dev, full, lo, start, continuation, identity):
    k = lo - start
    padded_full = np.r_[np.zeros(k), full.returns]
    values = (np.r_[np.zeros(k), dev.returns], padded_full, padded_full[continuation - start:])
    for interval, returns in zip(PERIODS, values):
        metrics = {name: float(value) for name, value in stats(returns).items()}
        depth = -metrics['drawdown']
        yield {**identity, 'interval': interval, **metrics, 'drawdown_depth': depth, 'mdd_le_15': depth <= .15}


def summarize(paired, fees):
    summary = []
    for arm in engine.ARMS:
        for fee in fees:
            for interval in PERIODS:
                rows = [r for r in paired if (r['arm'], r['cost_mult'], r['interval']) == (arm, fee, interval)]
                record = {'arm': arm, 'cost_mult': fee, 'interval': interval, 'starts': len(rows)}
                for metric in (*METRICS, 'drawdown_depth'):
                    record[f'median_{metric}'] = float(np.median([r[metric] for r in rows]))
                for metric in METRICS[:3]:
                    worst = min(rows, key=lambda r: r[metric])
                    record[f'worst_{metric}'] = worst[metric]
                    record[f'worst_{metric}_k'] = worst['phase']
                record['worst_drawdown_depth'] = -record['worst_drawdown']
                record['mdd_le_15_starts'] = sum(r['mdd_le_15'] for r in rows)
                summary.append(record)
    return summary


def decision_for(summary, gates, audit_passed):
    medians = {(r['arm'], r['cost_mult']): {m: r[f'median_{m}'] for m in ('cagr', 'drawdown_depth', 'sharpe')}
               for r in summary if r['interval'] == FULL}
    thresholds = gates['2x_median']
    base = medians['C0', 1.]
    decisions = {}
    for arm in engine.ARMS:
        a, b = medians[arm, 1.], medians[arm, 2.]
        main = {'cagr': b['cagr'] >= thresholds['cagr_gte'], 'drawdown_depth': b['drawdown_depth'] <= thresholds['mdd_depth_lte'],
                'sharpe': b['sharpe'] >= thresholds['sharpe_gte']}
        review = {'cagr': a['cagr'] >= base['cagr'], 'drawdown_depth': a['drawdown_depth'] <= base['drawdown_depth'],
                  'sharpe': a['sharpe'] >= base['sharpe']}
        eligible = all(main.values()) and all(review.values()) and audit_passed
        decisions[arm] = {'median_1x': a, 'median_2x': b, 'main_2x': main, 'review_1x': review,
                          'compliance_and_audits_passed': audit_passed, 'all_gates_passed': eligible,
                          'baseline': arm == 'C0', 'promoted': arm != 'C0' and eligible}
    return {'frozen_promotion': gates, 'arms': decisions, 'final_acceptance_verified': False,
            'historical_selection_disclosure': HISTORY}


def write_conclusion(summary, diagnostics, audit, prefix, decision, bond_lot_range):
    arms = decision['arms']
    promoted = [arm for arm in engine.ARMS if arms[arm]['promoted']]
    outcome = f'历史晋级候选为 {"、".join(promoted)}。' if promoted else '本轮无候选臂晋级。'
    lines = ['# R87 四臂回放结论', '', outcome, HISTORY, '', '## 三个区间的 20 起点中位数', '',
             '| 策略 | 费率 | 区间 | CAGR | MDD 深度 | Sharpe | 总收益 | MDD ≤15% 起点数 |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['arm']} | {r['cost_mult']:g}× | {r['interval']} | {r['median_cagr']:.2%} | "
                     f"{r['median_drawdown_depth']:.2%} | {r['median_sharpe']:.3f} | "
                     f"{r['median_total_return']:.2%} | {r['mdd_le_15_starts']}/{r['starts']} |")
    lines += ['', '## 最差起点', '', '| 策略 | 费率 | 区间 | 最低 CAGR（k） | 最大 MDD 深度（k） | 最低 Sharpe（k） |',
              '|---|---:|---|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['arm']} | {r['cost_mult']:g}× | {r['interval']} | {r['worst_cagr']:.2%} ({r['worst_cagr_k']}) | "
                     f"{r['worst_drawdown_depth']:.2%} ({r['worst_drawdown_k']}) | {r['worst_sharpe']:.3f} ({r['worst_sharpe_k']}) |")
    lines += ['', '## 全期持仓与交易诊断', '',
              '权重基于实际开户后的日末净值，先按日再等权平均各起点。闲置现金是日末现金占比超过 5% 的正差。'
              '年化双边换手以买卖成交额除以前一日净值逐日累计后按 252 日折算。成本含佣金、印花税及相对原始开盘价的滑点，表中为单账户均值。', '',
              '| 策略 | 费率 | 股票 | 黄金 | 纳指 | 国债 | 现金 | 闲置现金 | 双边换手 | 交易成本元 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    groups = [(r['arm'], r['cost_mult'], [d for d in diagnostics if (d['arm'], d['cost_mult'], d['interval']) ==
               (r['arm'], r['cost_mult'], FULL)]) for r in summary if r['interval'] == FULL]
    for arm, fee, rows in groups:
        columns = ('stock_actual', 'gold_actual', 'ndx_actual', 'bond_actual', 'cash_actual',
                   'idle_cash_positive_weight', 'annual_two_sided_turnover')
        weights = ' | '.join(f'{np.mean([r[k] for r in rows]):.2%}' for k in columns)
        lines.append(f"| {arm} | {fee:g}× | {weights} | {np.mean([r['total_trade_cost_yuan'] for r in rows]):,.2f} |")
    lines += ['', '以下按 20 个全期账户累加。金额为元。513100 比例以全部提交的 513100 买单为分母。'
              '511010 零成交日按触及容量上限且当天该账户该标的无任何成交的账户日计。', '',
              '| 策略 | 费率 | 513100 跳空拒单 / 买单（占比） | 跳空未成交额 | 511010 容量未成交额 | 511010 容量零成交日 |',
              '|---|---:|---:|---:|---:|---:|']
    for arm, fee, rows in groups:
        rejects, buys, gap, cap, days = (sum(r[key] for r in rows) for key in ('ndx_gap_count', 'ndx_buy_orders',
                                           'ndx_gap_unfilled_yuan', 'bond_cap_unfilled_yuan', 'bond_cap_zero_fill_days'))
        fraction = f'{rejects / buys:.2%}' if buys else '—'
        lines.append(f'| {arm} | {fee:g}× | {rejects}/{buys}（{fraction}） | {gap:,.2f} | {cap:,.2f} | {days} |')
    lines += ['', '整手拒单按 `reason==2` 计，含买卖，单元格为次数 / 金额。', '',
              '| 策略 | 费率 | 股票 | 518880 | 513100 | 511010 |', '|---|---:|---:|---:|---:|---:|']
    for arm, fee, rows in groups:
        lots = []
        for asset in ASSETS:
            count, amount = f'lot_{asset}_count', f'lot_{asset}_yuan'
            lots.append('—' if rows[0][count] is None else f'{sum(r[count] for r in rows):,} / {sum(r[amount] for r in rows):,.2f}')
        lines.append(f'| {arm} | {fee:g}× | ' + ' | '.join(lots) + ' |')
    lines += ['', LEGACY_LOTS,
              f'10 万元起始本金下，E_4ASSET 的 10% 债券目标是 10,000 元。20 个起点 511010 买一手的报价含费成本为 '
              f'{bond_lot_range[0]:,.2f}–{bond_lot_range[1]:,.2f} 元（两种费率），这笔目标资金买不到一手。'
              '股票 12 槽按目标金额等分时，E_EQ3、E_4ASSET 及 E_MOM2 的等权初始目标给每槽约 2,639、2,361、2,639 元，分别对应约 26.39、23.61、26.39 元的未含费单价门槛。',
              '', '## 晋级与审计', '',
              '2× 全期中位数须同时满足 CAGR ≥18.12%、MDD 深度 ≤16.02%、Sharpe ≥1.407。'
              '1× 全期中位数三项均须不劣于 C0，并须通过合规、C0 复现和零差前缀审计。', '',
              '| 策略 | 2× 未满足指标 | 1× 未满足指标 | 合规和审计 | 判定 |', '|---|---|---|---|---|']
    labels = {'cagr': 'CAGR', 'drawdown_depth': 'MDD', 'sharpe': 'Sharpe'}
    for arm, r in arms.items():
        failed = ['、'.join(labels[k] for k, passed in r[field].items() if not passed) or '无'
                  for field in ('main_2x', 'review_1x')]
        checks = '通过' if r['compliance_and_audits_passed'] else '未通过'
        verdict = '基准' if r['baseline'] else ('历史晋级' if r['promoted'] else '未晋级')
        lines.append(f'| {arm} | {failed[0]} | {failed[1]} | {checks} | {verdict} |')
    lines += ['', f"- 冻结文件 SHA-256 `{audit['frozen']['sha256_after']}`，文件字节及修改时间均核对一致。",
              f"- C0 与 R82、R85 各核对 {audit['c0']['rows_per_reference']} 行，CAGR、MDD、Sharpe 最大绝对差均为 0.0。",
              f"- {audit['portfolio_accounts']} 个独立组合账户及 {audit['shadow_accounts']} 个独立 2× 影子账共发现 "
              f"{audit['violation_count']} 项违规，现金守恒最大误差 {audit['cash_max_abs']:.3g} 元，"
              f"净值恒等式最大误差 {audit['nav_max_abs']:.3g} 元。",
              f"- 独立截断至 {prefix['cutoff']}，{prefix['portfolio_passed']}/{prefix['portfolio_groups']} 组组合与 "
              f"{prefix['shadow_passed']}/{prefix['shadow_groups']} 个共享影子前缀通过逐日零差核对。"]
    for check, count in audit['violations_by_check'].items():
        if count:
            lines.append(f'- `{check}` 共 {count} 项，账户级记录见 [audit.json](audit.json)。')
    lines += ['', '## 数据与最终验证', '']
    lines += [f'- {note}' for note in DATA_NOTES]
    lines += ['', '[第一阶段数据审计](data/数据审计.md)', '']
    (OUT / '结论.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    frozen_before, mtime_before = FROZEN.read_bytes(), FROZEN.stat().st_mtime_ns
    data.freeze()
    frozen_after, mtime_after = FROZEN.read_bytes(), FROZEN.stat().st_mtime_ns
    if frozen_after != frozen_before or mtime_after != mtime_before:
        raise RuntimeError('R87 frozen.json changed during freeze()')
    frozen = json.loads(frozen_before)
    gates, execution = frozen['promotion'], frozen['execution']
    offsets = gates['start_offsets']
    fees = tuple(float(mult) for mult in execution['fee_multipliers'])
    cutoff = gates['independent_prefix']['end']
    assert offsets == list(range(20)) and fees == (1., 2.) and cutoff == '2021-06-30'
    assert gates['1x_median_vs_C0'] == {'cagr': '>=', 'mdd_depth': '<=', 'sharpe': '>='}
    assert gates['independent_prefix']['absolute_tolerance'] == gates['independent_prefix']['relative_tolerance'] == 0
    references = load_references({(k, f, period) for k in offsets for f in fees for period in PERIODS})
    c0_errors = {source: dict.fromkeys(METRICS[:3], 0.) for source in references}

    universe = engine.load_r87_universe()
    short = engine.load_r87_universe(cutoff=cutoff)
    start, continuation, stop = map(int, universe.dates.searchsorted([gates['period'][0], '2023-01-01', gates['period'][1]]))
    assert universe.dates[stop] == gates['period'][1] and short.dates[-1] == cutoff
    stop += 1
    end = len(short.dates)
    np.testing.assert_array_equal(short.dates, universe.dates[:end])
    valid = np.load(ROOT / 'regularized-factor/cache/valid.npy', mmap_mode='r')
    assert valid.shape == universe.ranks.shape

    paired, diagnostics, accounts, prefixes, shadow_prefixes = [], [], [], [], []
    for arm in engine.ARMS:
        for k in offsets:
            lo = start + k
            date = str(universe.dates[lo])
            signals = (None, None, None)
            if arm == 'E_MOM2':
                shadows = (run_shadow(universe, lo, continuation), run_shadow(universe, lo, stop), run_shadow(short, lo, end))
                signals = tuple(signal for signal, replay in shadows)
                identity = {'arm': arm, 'phase': k, 'cost_mult': 2., 'first_trade_session': date, 'kind': 'stock_shadow'}
                for scope, (_, replay) in zip(('dev', 'full'), shadows):
                    record, _ = audit_account(universe, valid, replay, lo, {**identity, 'account': scope}, execution)
                    accounts.append(record)
                shadow_prefixes.append(prefix_check(shadows[1][1], shadows[2][1], end, identity))
            for mult in fees:
                identity = {'arm': arm, 'phase': k, 'cost_mult': mult, 'first_trade_session': date}
                dev = engine.run_r87_arm(universe, arm, lo, continuation, mult, shadow=signals[0])
                full = engine.run_r87_arm(universe, arm, lo, stop, mult, shadow=signals[1])
                for row in stat_rows(dev, full, lo, start, continuation, identity):
                    if arm == 'C0':
                        check_c0(row, references, c0_errors)
                    paired.append(row)
                prefix = engine.run_r87_arm(short, arm, lo, end, mult, shadow=signals[2])
                prefixes.append(prefix_check(full, prefix, end, identity))
                for scope, replay, interval in zip(('dev', 'full'), (dev, full), PERIODS[:2]):
                    record, raw = audit_account(universe, valid, replay, lo, {**identity, 'account': scope, 'kind': 'portfolio'}, execution)
                    accounts.append(record)
                    diagnostics.append({**identity, 'interval': interval, **diagnose(replay, raw, lo, lo)})
                diagnostics.append({**identity, 'interval': PERIODS[2], **diagnose(full, raw, lo, continuation)})
        print(f'{arm}: 40 pairs, 120 metric rows, 40 independent prefix checks', flush=True)

    summary = summarize(paired, fees)
    prefix = {'cutoff': cutoff, 'exact_tolerance': 0., 'portfolio_groups': len(prefixes),
              'portfolio_passed': sum(r['passed'] for r in prefixes), 'shadow_groups': len(shadow_prefixes),
              'shadow_passed': sum(r['passed'] for r in shadow_prefixes), 'portfolios': prefixes, 'shadows': shadow_prefixes}
    all_prefixes = prefixes + shadow_prefixes
    shapes_match = all(error is not None for row in all_prefixes for error in row['component_max_abs'].values())
    prefix['max_abs_error'] = max(error for row in all_prefixes for error in row['component_max_abs'].values()) if shapes_match else None
    violation_counts = {key: sum(r['violations'][key] for r in accounts) for key in accounts[0]['violations']}
    if FROZEN.read_bytes() != frozen_before or FROZEN.stat().st_mtime_ns != mtime_before:
        raise RuntimeError('R87 frozen.json changed during replay')
    audit = {'frozen': {'unchanged': True, 'sha256_before': hashlib.sha256(frozen_before).hexdigest(),
                        'sha256_after': hashlib.sha256(frozen_after).hexdigest(), 'mtime_ns': mtime_before},
             'c0': {'rows_per_reference': sum(r['arm'] == 'C0' for r in paired), 'max_abs_by_reference': c0_errors},
             'portfolio_accounts': sum(r['kind'] == 'portfolio' for r in accounts),
             'shadow_accounts': sum(r['kind'] == 'stock_shadow' for r in accounts),
             'violation_count': sum(violation_counts.values()), 'violations_by_check': violation_counts,
             'cash_max_abs': max(r['cash_max_abs'] for r in accounts), 'nav_max_abs': max(r['nav_max_abs'] for r in accounts),
             'receivable_max_abs': max(r['receivable_max_abs'] for r in accounts), 'balance_tolerance_exclusive': LIMIT,
             'data_audit_source': 'data/数据审计.md', 'data_disclosures': DATA_NOTES, 'legacy_lot_diagnostic': LEGACY_LOTS,
             'historical_selection_disclosure': HISTORY, 'final_acceptance_verified': False, 'accounts': accounts}
    assert (len(paired), len(diagnostics), len(summary)) == (480, 480, 24)
    assert (audit['portfolio_accounts'], audit['shadow_accounts'], audit['c0']['rows_per_reference']) == (320, 40, 120)
    audit_passed = (audit['violation_count'] == gates['violations'] and audit['cash_max_abs'] < LIMIT
                    and audit['nav_max_abs'] < LIMIT and prefix['portfolio_passed'] == prefix['portfolio_groups'] == 160
                    and prefix['shadow_passed'] == prefix['shadow_groups'] == 20)
    decision = decision_for(summary, gates, audit_passed)
    audit['passed'] = audit_passed
    bond_open = universe.etfs['511010'].raw_open[start + np.asarray(offsets)]
    bond_lot_range = (float(np.nanmin(bond_open) * 100 * (1 + .001) * (1 + .0003)),
                      float(np.nanmax(bond_open) * 100 * (1 + .002) * (1 + .0006)))
    save_csv('summary.csv', summary)
    save_csv('paired.csv', paired)
    save_csv('diagnostics.csv', diagnostics)
    save_json('prefix-audit.json', prefix)
    save_json('decision.json', decision)
    save_json('audit.json', audit)
    write_conclusion(summary, diagnostics, audit, prefix, decision, bond_lot_range)
    print(f"C0 120 rows exact vs both baselines; prefix {prefix['portfolio_passed']}/160 and shadows "
          f"{prefix['shadow_passed']}/20; violations={audit['violation_count']}; "
          f"cash/NAV max errors={audit['cash_max_abs']:.3g}/{audit['nav_max_abs']:.3g}; {OUT}", flush=True)
    if not audit_passed:
        raise SystemExit('R87 compliance or prefix audit failed. See audit.json and prefix-audit.json.')


if __name__ == '__main__':
    main()
