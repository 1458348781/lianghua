"""Run preregistered R80 and audit its point-in-time inputs and fills."""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from research.opt_20261202_r80_freeze import ARMS, EXECUTION, GOLD, H20, KEYS, OUT, VALID, sha256

os.environ.setdefault('NUMBA_CACHE_DIR', str((OUT/'numba-cache').resolve()))
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from research.factor_census import cache_data, labels
from research.gold_mix_20261106 import install_gold
from research.opt_20261202_r78 import audit_trades
from research.opt_20261202_r80_engine import run_r80_engine, shadow_signal, targets
from research.target_return_research import load_execution, stats

DEV, FULL, CARRIED = '2018-2022', '2018-2025', '2023-2025'
VIOLATIONS = ('negative_cash_count', 't_plus_1_violations', 'buy_lot_violations', 'capacity_violations')
RESTRICTIONS = ('missing_quote', 'price_limit_or_gap', 't_plus_1', 'capacity', 'cash_limited', 'below_one_lot')


def save_csv(name, data):
    path = OUT/name
    tmp = path.with_suffix('.tmp')
    data.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


def dump_audit(audit):
    tmp = OUT/'audit.tmp'
    tmp.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(OUT/'audit.json')


def execution(meta, arrays, dates, ranks, orders, quotes):
    _, mix = install_gold(meta, {**{k: arrays[k][:len(dates)] for k in KEYS},
                                'ranks': ranks, 'prediction_orders': orders},
                           dates, quotes[quotes.date <= dates[-1]])
    return tuple(mix[k] for k in KEYS)


def verify_inputs(dates, ranks, orders, valid, lo):
    original = np.load(EXECUTION/'rank-00.npy', mmap_mode='r')[:len(valid)]
    assert not np.any(valid & (original >= 32767))
    assert np.array_equal(ranks[lo:] < 32767, valid[lo:])
    for t in range(lo, len(valid)):
        ids = orders[t, orders[t] >= 0]
        assert len(ids) == min(orders.shape[1], valid[t].sum())
        np.testing.assert_array_equal(ranks[t, ids], np.arange(1, len(ids)+1))
        np.testing.assert_array_equal(np.sort(ranks[t, valid[t]]), np.arange(1, valid[t].sum()+1))
    meta, data = cache_data()
    # Original H20 model trained on H20/H60 common finite labels with a 60-day purge.
    counts = (np.isfinite(labels(meta, data, 20)[:len(dates)]) &
              np.isfinite(labels(meta, data, 60)[:len(dates)]) & valid).sum(axis=1)
    fit = pd.read_csv(H20/'fit-calendar.csv')
    assert fit.year.tolist() == list(range(2018, 2026))
    records = []
    for row in fit.itertuples(index=False):
        first = dates.searchsorted(str(row.year))
        stop = first-61
        days = np.flatnonzero(counts[:stop])
        last = days[-1]
        assert row.label_horizon == 20 and row.label_exit == 'close' and row.purge_horizon == 60
        assert row.first_training_signal == dates[0] and row.first_prediction_date == dates[first]
        assert row.last_training_signal == dates[last] and row.last_training_exit == dates[last+21]
        assert counts[:stop].sum() == row.training_rows and len(days) == row.training_dates
        assert last+21 < last+61 < first
        records.append(dict(year=row.year, training_rows=row.training_rows, training_days=len(days),
                            last_signal=dates[last], last_h20_close=dates[last+21],
                            last_h60_close=dates[last+61], first_prediction=dates[first]))
    return records


def check_account(result, arrays, valid, ranks, start):
    ret, trades, daily, cash = result
    check = audit_trades(trades, arrays[4], arrays[5])
    gap = abs(cash - (100000. + trades[:, 5].sum(dtype=np.float64)))
    t, symbols, j = (trades[:, k].astype(int) for k in (0, 1, 7))
    sell = trades[:, 2] < 0
    stock_buy = ~sell & (j < 12)
    signal_days, ids = t[stock_buy]-1, symbols[stock_buy]
    in_pool = valid[signal_days, ids] & (ranks[signal_days, ids] < 32767)
    assert all(check[k] == 0 for k in VIOLATIONS) and gap < .0001 and in_pool.all(), (check, gap)
    # T+1 checked from actual last buys as well as the engine's logged age.
    last_buy = {}
    for day, symbol, selling, age in zip(t, symbols, sell, trades[:, 8]):
        if selling:
            assert day-last_buy[symbol] == age and age >= 1
        else:
            last_buy[symbol] = day
    category = 2*(~sell) + np.where(sell, j == 12, j != 12)
    assert np.all(np.diff(t*4+category) >= 0)
    assert np.all(j[stock_buy] < daily[t[stock_buy]-start, 13])
    assert np.all((t[stock_buy]-start)%20 == (j[stock_buy]%4)*5)
    assert np.isfinite(ret).all()
    return dict(**check, final_cash=cash, cash_conservation_error=gap, stock_buys=len(ids),
                stock_buy_pool_violations=0, trade_sha256=hashlib.sha256(trades.tobytes()).hexdigest(),
                restricted_orders=dict(zip(RESTRICTIONS, daily[:, 7:13].sum(axis=0).astype(int).tolist())))


def exact_prefix(full, short, start, cut):
    np.testing.assert_array_equal(full[0][:cut-start], short[0])
    np.testing.assert_array_equal(full[1][full[1][:, 0] < cut], short[1])
    np.testing.assert_array_equal(full[2][:cut-start], short[2])
    return len(short[1])


def main():
    started = perf_counter()
    frozen = json.loads((OUT/'frozen.json').read_text(encoding='utf-8'))
    hashes = {name: sha256(Path(name)) for name in frozen['sha256']}
    assert hashes == frozen['sha256']
    meta, source = load_execution()
    assert hashlib.sha256(json.dumps(meta['calendar'], separators=(',', ':')).encode()).hexdigest() == frozen['calendar_sha256']
    dates = np.asarray(meta['calendar'][meta['start']:])
    lo, dev, cut, end = map(int, dates.searchsorted(['2018-01-01', '2023-01-01', '2021-07-01', '2026-01-01']))
    dates = dates[:end]
    assert dates[lo] == '2018-01-02' and dates[cut-1] == '2021-06-30' and dates[-1] == '2025-12-31'
    ranks, orders = (np.load(H20/'cache'/f'{key}.npy', mmap_mode='r')[:end]
                     for key in ('prediction-ranks', 'orders'))
    valid = np.load(VALID, mmap_mode='r')[:end]
    training = verify_inputs(dates, ranks, orders, valid, lo)
    quotes = pd.read_csv(GOLD)
    arrays = execution(meta, source, dates, ranks, orders, quotes)
    short_arrays = execution(meta, source, dates[:cut], ranks[:cut], orders[:cut], quotes)
    print('Input hashes, pool and training labels verified', flush=True)
    short_shadow, short_sigma, short_weights = shadow_signal(short_arrays, ranks[:cut], orders[:cut], lo, cut)
    checks, shadows, rows, yearly, daily_signals, histograms = [], [], [], [], [], []
    prefix = dict(end=dates[cut-1], phase=0, cost_mult=1, trades={})
    gate = frozen['promotion']
    annual_periods = [*frozen['intervals']['annual'], frozen['intervals']['stress']]
    annual_masks = {str(p): np.char.startswith(dates[lo:], str(p)) for p in annual_periods}
    for phase in frozen['phases']:
        start = lo+phase
        shadow, sigma, variable = shadow_signal(arrays, ranks, orders, start, end)
        shadows.append(dict(phase=phase, **check_account(shadow, arrays, valid, ranks, start)))
        if phase == 0:
            prefix['shadow_trades'] = exact_prefix(shadow, short_shadow, lo, cut)
            np.testing.assert_array_equal(sigma[:cut-lo], short_sigma)
            np.testing.assert_array_equal(variable[:cut-lo], short_weights)
        daily_signals.append(pd.DataFrame(dict(phase=phase, date=dates[start:], shadow_return=shadow[0],
                                               sigma_at_review=sigma, stock_target=variable[:, 0],
                                               gold_target=variable[:, 1], dynamic_k=targets(ARMS[3], variable)[1])))
        for arm in ARMS:
            weights, slots = targets(arm, variable)
            for interval, sl in ((DEV, slice(0, dev-start)), (FULL, slice(None)), (CARRIED, slice(dev-start, None))):
                distribution = pd.DataFrame(dict(stock_target=weights[sl, 0], gold_target=weights[sl, 1], k=slots[sl]))
                histograms.append(distribution.groupby(['stock_target', 'gold_target', 'k']).size().reset_index(name='account_days')
                                  .assign(phase=phase, arm=arm, interval=interval))
            if phase == 0:
                pre_w, pre_k = targets(arm, short_weights)
                np.testing.assert_array_equal(weights[:cut-lo], pre_w)
                np.testing.assert_array_equal(slots[:cut-lo], pre_k)
                short = run_r80_engine(*short_arrays, ranks[:cut], orders[:cut], pre_w, pre_k, lo, cut, 1.)
            for mult in frozen['fees']:
                ident = dict(arm=arm, cost_mult=mult, phase=phase)
                for span, hi in ((DEV, dev), (FULL, end)):
                    n = hi-start
                    result = run_r80_engine(*arrays, ranks, orders, weights[:n], slots[:n], start, hi, float(mult))
                    ret, _, daily, _ = result
                    checks.append(dict(**ident, interval=span, **check_account(result, arrays, valid, ranks, start)))
                    aligned = np.r_[np.zeros(phase), ret]
                    slices = [(span, aligned, daily)]
                    if hi == end:
                        slices.append((CARRIED, aligned[dev-lo:], daily[dev-start:]))
                        for period, mask in annual_masks.items():
                            yearly.append(dict(**ident, period=period, **stats(aligned[mask])))
                        if phase == 0 and mult == 1:
                            prefix['trades'][arm] = exact_prefix(result, short, lo, cut)
                    for interval, returns, exposure in slices:
                        metrics = stats(returns)
                        rows.append(dict(**ident, interval=interval, **metrics, stock_actual=exposure[:, 3].mean(),
                                         joint=metrics['cagr'] >= gate['cagr_min'] and
                                         metrics['drawdown'] >= -gate['max_drawdown_magnitude']))
        print(f'phase {phase:02d}: {len(checks)}/320 accounts', flush=True)
    assert len(checks) == 320 and len(shadows) == 20 and len(prefix['trades']) == 4
    prefix.update(exact_shadow=True, exact_sigma=True, exact_weights=True, exact_k=True,
                  exact_fills=True, exact_returns=True, trading_days=cut-lo,
                  scope='Truncated execution inputs and gold quotes; A1 rank and orders caches used as frozen inputs.')
    export(frozen, rows, yearly, histograms, daily_signals, checks, shadows, training, prefix, hashes, end-lo, started)


def export(frozen, rows, yearly, histograms, daily_signals, checks, shadows, training, prefix, hashes, pool_days, started):
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['interval', 'arm', 'cost_mult'], sort=False).agg(
        phases=('phase', 'size'), median_cagr=('cagr', 'median'), min_cagr=('cagr', 'min'),
        max_cagr=('cagr', 'max'), median_drawdown=('drawdown', 'median'), worst_drawdown=('drawdown', 'min'),
        joint_phases=('joint', 'sum'), mean_stock_actual=('stock_actual', 'mean')).reset_index()
    gate = frozen['promotion']
    counts = summary.loc[summary.arm.eq(gate['arm']) & summary.cost_mult.eq(gate['cost'])].set_index('interval').joint_phases
    assert set(counts.index) == {DEV, FULL, CARRIED} and summary.phases.eq(20).all()
    promoted = bool(counts.ge(gate['phases_min']).all())
    summary['candidate_interval_pass'] = [bool(counts[i] >= gate['phases_min']) if a == gate['arm'] and c == gate['cost'] else None
                                          for i, a, c in summary[['interval', 'arm', 'cost_mult']].itertuples(index=False, name=None)]
    index = ['interval', 'cost_mult', 'phase']
    metrics = ['cagr', 'drawdown', 'total_return', 'sharpe']
    candidate = frame[frame.arm.eq(ARMS[3])].set_index(index)[metrics]
    pairs = []
    for ref, effect in frozen['pairs'].items():
        base = frame[frame.arm.eq(ref)].set_index(index)[metrics]
        pairs.append((candidate-base).add_suffix('_delta').reset_index().assign(reference=ref, effect=effect))
    paired, annual, weights = pd.concat(pairs, ignore_index=True), pd.DataFrame(yearly), pd.concat(histograms, ignore_index=True)
    for filename, table in [('summary.csv', summary), ('paired-diff.csv', paired),
                            ('yearly-and-feb2024.csv', annual), ('weight-and-k-stats.csv', weights),
                            ('phase-performance.csv', frame), ('shadow-signal.csv', pd.concat(daily_signals, ignore_index=True))]:
        save_csv(filename, table)
    audit = dict(accounts=len(checks), shadow_accounts=len(shadows), trade_count=sum(x['trade_count'] for x in checks),
                 max_cash_conservation_error=max(x['cash_conservation_error'] for x in checks),
                 violations={k: sum(row[k] for row in checks) for k in (*VIOLATIONS, 'stock_buy_pool_violations')},
                 pool_days=pool_days, training=training, prefix=prefix, sha256_verified=len(hashes),
                 frozen_sha256=sha256(OUT/'frozen.json'), python=sys.executable,
                 implementation_clarifications=['Stock target down trims if actual stock exceeds new target, including inside band.',
                                                'Gold target up enables buys inside band when still below new target.'],
                 source_sha256={p.name:sha256(p) for p in Path('research').glob('opt_20261202_r80*.py')},
                 promotion_test=promoted, joint_phases=counts.to_dict(), replay_seconds=perf_counter()-started,
                 checks=checks, shadow_checks=shadows)
    dump_audit(audit)
    print('promotion_test', promoted, counts.to_dict(), flush=True)


if __name__ == '__main__':
    main()
