"""R83 part 1: frozen O reproduction, liquidity quotas, and February attribution."""

import json

import numpy as np
import pandas as pd

from research import opt_20261202_r81 as r81
from research.opt_20261202_r82_experiment import stock_account, stock_metrics
from research.opt_20261202_r82_models import audit_stock, predictions
from research.opt_20261202_r83_freeze import BASE, LIMITS, OUT, THRESHOLDS, freeze
from research.opt_20261202_r83_quota import quintiles, quota, reconcile


METRICS = ('cagr', 'drawdown', 'sharpe', 'total_return', 'mean_exposure', 'annual_turnover')
BUCKETS = ('Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'out_of_pool', 'cash')
ATTRIBUTION = ('existing_pnl', 'new_buy_pnl', 'opening_slippage_cost', 'explicit_fees')
BOOK_FIELDS = ('cash_before', 'cash_balance', 'nav_change', 'pnl_residual', 'nav_residual')


def load_market():
    # The frozen R81 module loads these arrays inside run().
    meta = json.loads((r81.CENSUS / 'input_identity.json').read_text(encoding='utf-8'))
    start = meta['start']
    dates = np.asarray(meta['calendar'][start:])
    valid = np.load(r81.LINEAR / 'valid.npy', mmap_mode='r')
    cache = r81.CENSUS / 'cache'
    liquidity = np.load(cache / 'log_amount_20.npy', mmap_mode='r')
    if liquidity.shape == tuple(meta['shape']):
        liquidity = liquidity[start:]
    if liquidity.shape != valid.shape or len(dates) != len(valid):
        raise ValueError(f'Unaligned liquidity {liquidity.shape}, valid {valid.shape}, calendar {len(dates)}')
    dates = dates[:dates.searchsorted(r81.PERIODS['full'][1])]
    end = start + len(dates)
    execution = tuple(np.ascontiguousarray(np.load(cache / f'{key}.npy', mmap_mode='r')[start:end])
                      for key in ('open', 'close'))
    execution += tuple(np.load(r81.EXECUTION / f'{key}.npy', mmap_mode='r')[:len(dates)]
                       for key in r81.EXEC_KEYS)
    valid = valid[:len(dates)]
    if any(array.shape != valid.shape for array in execution[:6]) or execution[6].shape != dates.shape:
        raise ValueError('Execution arrays do not match the eligible pool and calendar')
    return dates, valid, liquidity[:len(dates)], execution


def reproduce(accounts, dates, execution, ranks, orders):
    source = json.loads((BASE / 'replay-a.json').read_text(encoding='utf-8'))
    rows = [row for entry in source for row in entry['rows']]
    frozen = {(row['period'], row['cost_mult'], row['k']): row for row in rows}
    if len(rows) != len(accounts) or frozen.keys() != accounts.keys():
        raise RuntimeError('Frozen replay does not contain the expected 120 unique accounts')
    results, metrics = {}, {}
    errors = dict.fromkeys(METRICS, 0.0)
    for key, (lo, hi) in accounts.items():
        _, fee, k = key
        expected = frozen[key]
        date = str(dates[lo])
        if date != expected['date']:
            raise RuntimeError(f'O reproduction date mismatch for {key}: {date} != {expected["date"]}')
        result = stock_account(execution, ranks, orders, lo, hi, fee, horizon=20, record=True)
        actual = stock_metrics(result, k)
        for metric in METRICS:
            error = abs(actual[metric] - expected[metric])
            if error != 0.0:
                raise RuntimeError(f'O reproduction mismatch for {key}, {metric}: '
                                   f'{actual[metric]!r} != {expected[metric]!r}')
            errors[metric] = max(errors[metric], error)
        results[key], metrics[key] = result, actual
    return results, metrics, errors


def audit_account(result, execution, valid, ranks, groups, lo, limits):
    ledger = result[5]
    audit = audit_stock(result, execution, valid, ranks)
    days = ledger[:, 0].astype(np.intp)
    symbols = ledger[:, 1].astype(np.intp)
    buy = ledger[:, 2] == 1
    audit['quota_bucket_violations'] = 0
    if len(result) == 8:
        objectives, slots = result[6:]
        offsets = days[buy] - lo
        batch = offsets // 5
        slot = slots[buy]
        target = objectives[offsets, slot // 4]
        observed = groups[days[buy] - 1, symbols[buy]]
        audit['quota_bucket_violations'] = int(np.count_nonzero(
            (offsets % 5 != 0) | (slot < 0) | (slot >= r81.TRADE['slots'])
            | (slot % 4 != batch % 4) | (target != (3 * batch + slot // 4) % 5)
            | (observed != target)))

    if len(ledger):
        ordered = np.lexsort((symbols, days))
        day, symbol = days[ordered], symbols[ordered]
        starts = np.r_[0, np.flatnonzero((day[1:] != day[:-1]) | (symbol[1:] != symbol[:-1])) + 1]
        qty = ledger[ordered, 3]
        shares = np.add.reduceat(qty, starts)
        value = np.add.reduceat(qty * ledger[ordered, 4], starts)
        prev, sid = day[starts] - 1, symbol[starts]
        participation = limits['max_participation']
        share_limit = execution[5][prev, sid].astype(np.float64) * participation
        value_limit = execution[4][prev, sid].astype(np.float64) * participation
        audit['capacity_violations'] = int(np.count_nonzero(
            ~np.isfinite(share_limit) | ~np.isfinite(value_limit)
            | (shares > share_limit + 1e-7) | (value > value_limit + 1e-7)))
    violations = {name: value for name, value in audit.items()
                  if name.endswith(('violations', 'cash_count'))}
    if any(violations.values()):
        raise RuntimeError(f'Trade audit failed: {violations}')

    weights, pnl, books = reconcile(*execution[:3], groups, ledger, result[1], lo)
    if not all(np.isfinite(array).all() for array in (weights, pnl, books)):
        raise RuntimeError('Nonfinite independent ledger')
    daily_cashflow = np.bincount(days - lo, weights=ledger[:, 5], minlength=len(books))
    initial_cash = r81.TRADE['cash_start']
    cash_path = initial_cash + np.cumsum(daily_cashflow)
    cash_before = np.r_[initial_cash, cash_path[:-1]]
    audit['cash_conservation_error'] = max(
        audit['cash_conservation_error'], float(np.max(np.abs(books[:, 1] - cash_path))),
        float(np.max(np.abs(books[:, 0] - cash_before))),
        float(np.max(np.abs((books[:, 1] - books[:, 0]) - daily_cashflow))))
    audit['pnl_reconciliation_error'] = float(np.max(np.abs(books[:, 3])))
    audit['nav_reconciliation_error'] = float(np.max(np.abs(books[:, 4])))
    if (audit['cash_conservation_error'] >= limits['cash_absolute_error_lt']
            or max(audit['pnl_reconciliation_error'], audit['nav_reconciliation_error'])
            >= limits['pnl_absolute_error_lt']):
        raise RuntimeError(f'Independent reconciliation failed: {audit}')
    return weights, pnl, books, audit


def check_prefix(arm, full, short, lo, cut):
    in_prefix = full[5][:, 0] < cut
    np.testing.assert_array_equal(short[0], full[0][:cut-lo], err_msg=f'{arm} prefix returns')
    np.testing.assert_array_equal(short[1], full[1][:cut-lo], err_msg=f'{arm} prefix NAV')
    np.testing.assert_array_equal(short[5], full[5][in_prefix], err_msg=f'{arm} prefix trades')
    if arm == 'A':
        np.testing.assert_array_equal(short[6], full[6][:cut-lo], err_msg='A prefix objectives')
        np.testing.assert_array_equal(short[7], full[7][in_prefix], err_msg='A prefix trade slots')


def february(nav, lo, feb, end):
    with_january = nav[feb-lo-1:end-lo]
    drawdown = with_january / np.maximum.accumulate(with_january) - 1
    return float(-drawdown[1:].min())


def attribution_report(crisis, dates):
    rows = []
    for (arm, fee), accounts in crisis.items():
        pnl = np.stack([item[0] for item in accounts])
        books = np.stack([item[1] for item in accounts])
        for scope, date, window in [
            *(('daily', date, slice(i, i+1)) for i, date in enumerate(dates)),
            ('month', '2024-02', slice(None)),
        ]:
            period_pnl = pnl[:, window].sum(axis=1)
            period_books = books[:, window]
            for label, aggregate in [('mean', np.mean), ('median', np.median)]:
                common = dict(arm=arm, cost_mult=fee, scope=scope, date=date, statistic=label,
                              accounts=len(accounts))
                for i, bucket in enumerate((*BUCKETS[:-1], 'account')):
                    values = period_pnl[:, :, i] if i < 6 else period_pnl.sum(axis=2)
                    market, entry, slip, fees = values.T
                    row = dict(**common, bucket=bucket,
                               **dict(zip(ATTRIBUTION, aggregate(values, axis=0))),
                               net_pnl=aggregate(market + entry - slip - fees))
                    if bucket == 'account':
                        totals = period_books.sum(axis=1)
                        cash_before, cash_balance = period_books[:, 0, 0], period_books[:, -1, 1]
                        totals[:, 0], totals[:, 1] = cash_before, cash_balance
                        row.update(zip(BOOK_FIELDS, aggregate(totals, axis=0)))
                        row.update(cash_change=aggregate(cash_balance - cash_before),
                                   max_abs_pnl_residual=np.max(np.abs(period_books[:, :, 3])),
                                   max_abs_nav_residual=np.max(np.abs(period_books[:, :, 4])))
                    rows.append(row)
    return pd.DataFrame(rows)


def audit_summary(audits):
    return dict(accounts=len(audits), trade_count=sum(a['trade_count'] for a in audits),
                minimum_cash=min(a['minimum_cash'] for a in audits),
                violations={key: sum(a[key] for a in audits) for key in audits[0]
                            if key.endswith(('violations', 'cash_count'))},
                **{f'max_{key}': max(a[key] for a in audits) for key in audits[0] if key.endswith('_error')})


def main():
    spec = freeze()
    limits = spec['audit']
    frozen_thresholds = spec['decisions']
    if (limits != LIMITS or frozen_thresholds != THRESHOLDS or limits['prefix_cutoff'] != r81.CUTOFF
            or spec['starts'] != list(range(20)) or spec['fees'] != list(r81.FEES)
            or spec['periods'] != {key: list(window) for key, window in r81.PERIODS.items()}):
        raise RuntimeError('Frozen Part 1 configuration and execution constants disagree')
    audit_limits = {**limits, 'max_participation': spec['execution']['max_daily_amount_and_shares']}
    dates, valid, liquidity, execution = load_market()
    ranks, orders = predictions('A_OMT', valid)
    windows = {key: tuple(map(int, dates.searchsorted(window))) for key, window in r81.PERIODS.items()}
    accounts = {(period, fee, k): (start+k, stop) for period, (start, stop) in windows.items()
                for fee in r81.FEES for k in spec['starts']}
    baseline, baseline_metrics, errors = reproduce(accounts, dates, execution, ranks, orders)
    print(f'O exact reproduction: {len(baseline)} accounts, max error {max(errors.values())}', flush=True)

    groups, within, candidates = quintiles(valid, liquidity, ranks)
    quota_inputs = (*execution[:6], groups, within, candidates)
    cut = int(dates.searchsorted(r81.CUTOFF, side='right'))
    feb, end = map(int, dates.searchsorted(('2024-02-01', '2024-03-01')))
    if dates[cut-1] != r81.CUTOFF or dates[feb-1] != '2024-01-31' or end <= feb:
        raise RuntimeError('Missing prefix cutoff, January peak anchor, or February sessions')
    short_exec = tuple(array[:cut] for array in execution)
    short_quota = tuple(array[:cut] for array in quota_inputs)
    weights_columns = tuple(f'weight_{bucket}' for bucket in BUCKETS)
    audits = {'O': [], 'A': []}
    prefix_counts = {'O': 0, 'A': 0}
    prefix_trades = {'O': 0, 'A': 0}
    crisis = {(arm, fee): [] for arm in audits for fee in r81.FEES}
    rows, paired = [], []
    for key, (lo, hi) in accounts.items():
        period, fee, k = key
        context = dict(period=period, cost_mult=fee, k=k, date=str(dates[lo]))
        results = {'O': baseline.pop(key), 'A': quota(*quota_inputs, lo, hi, fee)}
        metrics = {'O': baseline_metrics[key], 'A': stock_metrics(results['A'], k)}
        arm_rows = {}
        for arm, result in results.items():
            try:
                weights, pnl, books, audit = audit_account(result, execution, valid, ranks,
                                                           groups, lo, audit_limits)
                if period == 'full':
                    if arm == 'O':
                        short = stock_account(short_exec, ranks[:cut], orders[:cut], lo, cut, fee,
                                              horizon=20, record=True, prefix=True)
                    else:
                        short = quota(*short_quota, lo, cut, fee, allow_final_open=True)
                    check_prefix(arm, result, short, lo, cut)
                    prefix_counts[arm] += 1
                    prefix_trades[arm] += len(short[5])
            except (AssertionError, RuntimeError, ValueError) as error:
                raise RuntimeError(f'{arm} audit failed for {key}: {error}') from error
            audits[arm].append(audit)
            mean_weight = weights.sum(axis=0)
            mean_weight[-1] += k
            mean_weight /= len(weights) + k
            row = dict(arm=arm, **context, **metrics[arm], **dict(zip(weights_columns, mean_weight)))
            if period == 'full':
                row['crisis_depth'] = february(result[1], lo, feb, end)
                crisis[arm, fee].append((pnl[feb-lo:end-lo], books[feb-lo:end-lo]))
            rows.append(row)
            arm_rows[arm] = row
        o, a = arm_rows['O'], arm_rows['A']
        pair = dict(**context)
        for metric in (*METRICS, *weights_columns, 'crisis_depth'):
            pair.update({f'O_{metric}': o.get(metric, np.nan), f'A_{metric}': a.get(metric, np.nan),
                         f'delta_{metric}': a.get(metric, np.nan) - o.get(metric, np.nan)})
        pair.update(cagr_retention=a['cagr']/o['cagr'], crisis_mdd_narrowing=-pair['delta_crisis_depth'],
                    lowest_weight_delta=pair['delta_weight_Q1'])
        paired.append(pair)

    account_frame = pd.DataFrame(rows)
    summary = account_frame.groupby(['arm', 'period', 'cost_mult']).agg(
        **{f'{metric}_{stat}': (metric, stat) for metric in METRICS for stat in ('median', 'min', 'max')},
        **{key: (key, 'mean') for key in weights_columns},
        crisis_depth_median=('crisis_depth', 'median'), accounts=('k', 'size')).reset_index()
    paired = pd.DataFrame(paired)
    attrib = attribution_report(crisis, dates[feb:end])
    sample = paired[(paired.period == 'full') & (paired.cost_mult == frozen_thresholds['cost_mult'])]
    if len(sample) != frozen_thresholds['paired_starts'] or set(sample.k) != set(spec['starts']):
        raise RuntimeError('Incomplete full-period 2x paired sample')
    medians = {key: float(sample[key].median())
               for key in ('cagr_retention', 'crisis_mdd_narrowing', 'lowest_weight_delta')}
    thresholds = frozen_thresholds['A']
    gates = dict(cagr_retention_min=medians['cagr_retention'] >= thresholds['cagr_retention_min'],
                 crisis_mdd_narrowing_min=medians['crisis_mdd_narrowing'] >= thresholds['crisis_mdd_narrowing_min'],
                 lowest_weight_delta_lt=medians['lowest_weight_delta'] < thresholds['lowest_weight_delta_lt'])
    by_arm = {arm: audit_summary(records) for arm, records in audits.items()}
    overall = audit_summary(audits['O'] + audits['A'])
    passed = all(gates.values())
    decision = dict(arm='A', status='promote' if passed else 'do_not_promote', promote=passed,
                    period=frozen_thresholds['period'], cost_mult=frozen_thresholds['cost_mult'],
                    paired_starts=len(sample), decision_aggregation=spec['decision_aggregation'],
                    thresholds=thresholds, paired_medians=medians, gates=gates,
                    interpretation=spec['interpretation'], attribution=spec['attribution'],
                    reproduction=dict(accounts=len(baseline_metrics), exact_dates=True,
                                      max_error=max(errors.values()), max_error_by_metric=errors),
                    audit=dict(**overall, violation_count=sum(overall['violations'].values()), by_arm=by_arm),
                    prefix_audit=dict(cutoff=r81.CUTOFF, exact=True, max_error=0.0,
                                      accounts_by_arm=prefix_counts, trades_by_arm=prefix_trades,
                                      returns_max_error=0.0, nav_max_error=0.0, trades_max_error=0.0))
    for name, frame in [('summary', summary), ('paired', paired), ('attribution-202402', attrib)]:
        r81.commit(OUT / f'part1-{name}.csv',
                   lambda stream: stream.write(frame.to_csv(index=False).encode('utf-8-sig')))
    r81.write_json(OUT / 'part1-decision-a.json', decision)

    print(summary[['arm', 'period', 'cost_mult', *(f'{key}_median' for key in METRICS),
                   'weight_Q1', 'crisis_depth_median']].to_string(index=False), flush=True)
    month = attrib[(attrib.scope == 'month') & (attrib.statistic == 'median')]
    print(month[['arm', 'cost_mult', 'bucket', *ATTRIBUTION, 'net_pnl', 'cash_balance',
                 'cash_change', 'max_abs_pnl_residual']].to_string(index=False), flush=True)
    print(f'February sessions: {end-feb}; CSV rows: {len(summary)}, {len(paired)}, {len(attrib)}', flush=True)
    print(json.dumps(decision, ensure_ascii=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
