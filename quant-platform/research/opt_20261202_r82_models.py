"""R82 annual checkpoints, paired evaluation and cutoff audit."""
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

from research import opt_20261202_r81 as r81
from research.opt_20261202_r82_experiment import (
    CACHE, H20_ARM, HORIZONS, METRICS, NEW_ARMS, OLD_ARMS, OUT, PROMOTION,
    read_csv, read_json, signal_rows, stock_account, stock_metrics)


def checkpoint(arm, year):
    return CACHE/arm/f'prediction-{year}.npz'


def matrix(inputs, arm, day, ids):
    original, minute, peer = inputs
    parts = [original[day, ids], *(channel[day, ids, None] for channel in minute)]
    if arm != 'A_OMT':
        parts.append(peer[day, ids, None])
    return np.concatenate(parts, axis=1)


def tail_labels(meta, data, valid, horizons):
    start = meta['start']
    base = max(0, start-20)
    close = np.asarray(data['close'][base:start+len(valid)], dtype=np.float32)
    daily = np.full(close.shape, np.nan, dtype=np.float32)
    prior = data['close'][base-1] if base else np.full(close.shape[1], np.nan)
    np.divide(close[0], prior, out=daily[0], where=(close[0]>0)&(prior>0))
    np.divide(close[1:], close[:-1], out=daily[1:], where=(close[1:]>0)&(close[:-1]>0))
    daily -= 1
    std = pd.DataFrame(daily).rolling(20, min_periods=20).std(ddof=1).to_numpy(dtype='float32')[start-base:]
    values = {h:np.full(valid.shape, np.nan, dtype=np.float32) for h in horizons}
    for t in range(len(valid)-min(horizons)-1):
        sigma = std[t]
        eligible = valid[t] & np.isfinite(sigma)
        if not eligible.any():
            continue
        floor = np.percentile(sigma[eligible], 10)
        if floor <= 0:
            continue
        entry = data['open'][start+t+1]
        eligible &= (sigma>0)&(entry>0)
        for h, result in values.items():
            if t+h+1 >= len(valid):
                continue
            close_at_exit = data['close'][start+t+h+1]
            ids = np.flatnonzero(eligible & (close_at_exit>0))
            if ids.size:
                scaled = (close_at_exit[ids]/entry[ids]-1)/np.maximum(sigma[ids], floor)
                result[t, ids] = (rankdata(scaled)-.5)/len(ids)-.5
    return values


def predict(model, inputs, arm, valid, first, end):
    ranks = np.full((end-first, valid.shape[1]), 32767, dtype=np.int16)
    orders = np.full((end-first, 120), -1, dtype=np.int16)
    for i, day in enumerate(range(first, end)):
        ids = np.flatnonzero(valid[day])
        if ids.size:
            score = model.predict(matrix(inputs, arm, day, ids))
            seq = ids[np.argsort(-score, kind='stable')]
            ranks[i, seq] = np.arange(1, len(seq)+1)
            top = seq[:120]
            orders[i, :len(top)] = top
    return ranks, orders


def fit(arm, year, dates, valid, inputs, target, deadline):
    path = checkpoint(arm, year)
    if path.exists():
        return
    r81.budget(deadline, 5)
    tick = time.monotonic()
    first, end = map(int, dates.searchsorted([f'{year}-01-01', f'{year+1}-01-01']))
    purge = NEW_ARMS[arm]+1
    stop = first-purge
    rows, ids = np.nonzero(np.isfinite(target[:stop]))
    assert rows.size and rows[-1]+purge < first
    model_path = path.with_name(f'model-{year}.joblib')
    if model_path.exists():
        model = joblib.load(model_path)
    else:
        response = target[rows, ids]
        weights = np.where(np.abs(response)>=.35, 3., 1.)
        totals = np.bincount(rows, weights=weights, minlength=stop)
        weights /= totals[rows]
        weights *= len(weights)/np.count_nonzero(totals)
        model = HistGradientBoostingRegressor(**r81.MODEL)
        model.fit(matrix(inputs, arm, rows, ids), response, sample_weight=weights)
        r81.commit(model_path, lambda stream: joblib.dump(model, stream))
        print(f'R82 fit {arm} {year}, {len(rows)} rows, {time.monotonic()-tick:.1f}s', flush=True)
    r81.budget(deadline, 2)
    ranks, orders = predict(model, inputs, arm, valid, first, end)
    r81.save_npz(path, ranks=ranks, orders=orders, boundary=first, train_stop=stop,
                 training_rows=len(rows), last_training_exit=dates[rows[-1]+purge],
                 first_prediction_date=dates[first], model_sha256=r81.hash_file(model_path))
    print(f'R82 prediction {arm} {year} committed', flush=True)


def predictions(arm, valid):
    ranks = np.full(valid.shape, 32767, dtype=np.int16)
    orders = np.full((len(valid), 120), -1, dtype=np.int16)
    for year in r81.YEARS:
        path = checkpoint(arm, year)
        with np.load(path) as saved:
            assert saved['model_sha256'].item() == r81.hash_file(path.with_name(f'model-{year}.joblib'))
            first = int(saved['boundary'])
            end = first+len(saved['ranks'])
            ranks[first:end] = saved['ranks']
            orders[first:end] = saved['orders']
    return ranks, orders


def audit_stock(result, execution, valid, ranks):
    from research.opt_20261202_r78 import audit_trades
    ledger = result[5]
    audit = audit_trades(ledger, execution[4], execution[5])
    days, ids = ledger[:, 0].astype(int), ledger[:, 1].astype(int)
    buys = ledger[:, 2] == 1
    last_buy = np.full(valid.shape[1], -1, dtype=int)
    t1 = 0
    for day, sid, buy, age in zip(days, ids, buys, ledger[:, 8]):
        if buy:
            last_buy[sid] = day
        else:
            t1 += int(last_buy[sid] < 0 or day-last_buy[sid] != age or age < 1)
    eligible = valid[days[buys]-1, ids[buys]] & (ranks[days[buys]-1, ids[buys]]<32767)
    gap = abs(result[4][9]-(100000.+ledger[:, 5].sum(dtype=np.float64)))
    audit.update(stock_buy_pool_violations=int((~eligible).sum()), ledger_t_plus_1_violations=t1,
                 cash_conservation_error=gap)
    assert not any(v for k, v in audit.items() if k.endswith(('violations', 'cash_count'))), audit
    assert gap < .0001 and np.isfinite(result[0]).all(), audit
    return audit


def replay(arm, h, mode, dates, valid, execution, scores, deadline):
    from research.target_return_research import stats
    path = CACHE/arm/f'replay-{mode}.json'
    saved = read_json(path) if path.exists() else []
    done = {(r['cost_mult'], r['k']) for r in saved}
    ranks, orders = scores
    first, dev = map(int, dates.searchsorted(['2018-01-01', '2023-01-01']))
    cut = int(dates.searchsorted(r81.CUTOFF, side='right'))
    short_exec = tuple(a[:cut] for a in execution)
    for fee in r81.FEES:
        for k in range(20):
            if (fee, k) in done:
                continue
            r81.budget(deadline, 3)
            start = first+k
            windows = [('development', start, dev), ('full', start, len(dates))]
            if mode == 'a':
                windows.append(('continuation', dev+k, len(dates)))
            rows, audits = [], []
            ident = dict(arm=arm, k=k, phase=k%h, cost_mult=fee)
            for period, lo, hi in windows:
                result = stock_account(execution, ranks, orders, lo, hi, fee, h, record=True)
                audit = audit_stock(result, execution, valid, ranks)
                rows.append(dict(**ident, date=str(dates[lo]), period=period, **stock_metrics(result, k)))
                if period == 'full':
                    short = stock_account(short_exec, ranks[:cut], orders[:cut], lo, cut, fee, h,
                                          record=True, prefix=True)
                    np.testing.assert_array_equal(short[0], result[0][:cut-lo])
                    np.testing.assert_array_equal(short[5], result[5][result[5][:, 0]<cut])
                    audit['prefix_trades'] = len(short[5])
                    if mode == 'b':
                        rows.append(dict(**ident, date=str(dates[lo]), period='continuation',
                                         **stats(result[0][dev-lo:])))
                audits.append(dict(period=period, **audit))
            saved.append(dict(k=k, cost_mult=fee, rows=rows, audits=audits))
            r81.write_json(path, saved)
    return pd.DataFrame([r for s in saved for r in s['rows']]), [a for s in saved for a in s['audits']]


def prefix_models(meta, data, dates, valid, inputs, full_targets, scores, deadline):
    path = OUT/'prefix-model-audit.json'
    evidence = read_json(path) if path.exists() else []
    if len(evidence) == 12:
        return
    r81.budget(deadline, 8)
    cut = int(dates.searchsorted(r81.CUTOFF, side='right'))
    end = meta['start']+cut
    short_meta = {**meta, 'shape':[end, valid.shape[1]], 'calendar':meta['calendar'][:end]}
    short_data = {key:value[:end] for key, value in data.items()}
    short_targets = tail_labels(short_meta, short_data, valid[:cut], HORIZONS)
    minute = [r81.load_array(r81.PREFIX/f'minute-{i}.npy') for i in range(6)]
    for channel, whole in zip(minute, inputs[1]):
        np.testing.assert_array_equal(channel, whole[:cut])
    peer = np.empty_like(inputs[2][:cut])
    for month, first, stop in r81.month_blocks(dates[:cut]):
        with np.load(r81.PREFIX/f'month-{month}.npz') as short, np.load(r81.peer_path(month)) as whole:
            np.testing.assert_array_equal(short['peers'], whole['peers'])
            peer[first:stop] = short['feature']
    np.testing.assert_array_equal(peer, inputs[2][:cut])
    short_inputs = (inputs[0][:cut], minute, peer)
    done = {(r['arm'], r['year']) for r in evidence}
    for arm, h in NEW_ARMS.items():
        for year in range(2018, 2022):
            if (arm, year) in done:
                continue
            r81.budget(deadline, 3)
            first, stop = map(int, dates.searchsorted([f'{year}-01-01', f'{year+1}-01-01']))
            stop = min(cut, stop)
            train_stop = first-h-1
            np.testing.assert_array_equal(short_targets[h][:train_stop], full_targets[h][:train_stop])
            model = joblib.load(checkpoint(arm, year).with_name(f'model-{year}.joblib'))
            for part, whole in zip(predict(model, short_inputs, arm, valid[:cut], first, stop), scores[arm]):
                np.testing.assert_array_equal(part, whole[first:stop])
            evidence.append(dict(arm=arm, year=year, cutoff=r81.CUTOFF, prediction_days=stop-first, exact=True))
            r81.write_json(path, evidence)


def report_a(new, old):
    keys = ['period', 'cost_mult', 'k', 'date']
    wide = pd.concat([new, old]).pivot(index=keys, columns='arm', values=METRICS)
    v = {arm:wide.xs(arm, level=1, axis=1) for arm in (*OLD_ARMS, 'A_OMT')}
    i_mt = v['A_OMT']-v['OM']-v['OT']+v['O']
    j_p = v['OMPT']-v['A_OMT']-v['OP']+v['O']
    total = v['OMPT']-v['OM']-v['OT']-v['OP']+2*v['O']
    np.testing.assert_allclose(i_mt+j_p, total, atol=1e-14, rtol=0)
    frame = pd.concat([data.reset_index().assign(effect=key) for key, data in (
        ('I_MT', i_mt), ('J_P', j_p), ('OMPT_minus_OMT', v['OMPT']-v['A_OMT']), ('total_interaction', total))])
    r81.csv(OUT/'module-a-interaction-by-start.csv', frame)
    r81.csv(OUT/'module-a-summary.csv', frame.groupby(['period','cost_mult','effect'])[METRICS].median().reset_index())


def report_b(table):
    keys = ['period', 'cost_mult', 'k', 'date']
    grouped = ['arm', 'period', 'cost_mult']
    base = table[table.arm.eq(H20_ARM)].set_index(keys)[METRICS]
    paired = []
    for arm in ('B_H5', 'B_H10'):
        values = table[table.arm.eq(arm)].set_index(keys)[METRICS]
        delta = (values-base).add_suffix('_delta').reset_index().assign(arm=arm)
        assert len(delta) == 120 and delta.cagr_delta.notna().all()
        paired.append(delta.assign(drawdown_depth_delta=-delta.drawdown_delta))
    pairs = pd.concat(paired)
    r81.csv(OUT/'module-b-paired.csv', pairs)
    r81.csv(OUT/'module-b-holding-by-start.csv', table)
    r81.csv(OUT/'module-b-holding-summary.csv', table.groupby(grouped)[METRICS].median().reset_index())
    phase_groups = table.groupby(grouped+['phase'])
    phase = phase_groups[METRICS].median().join(phase_groups.size().rename('start_count')).reset_index()
    r81.csv(OUT/'module-b-by-phase.csv', phase)
    phase_equal = phase.groupby(grouped)
    r81.csv(OUT/'module-b-phase-equal-summary.csv', phase_equal[METRICS].mean().join(
        phase_equal.size().rename('phases')).reset_index())
    main = pairs[pairs.arm.eq('B_H10') & pairs.cost_mult.eq(PROMOTION['cost_mult'])]
    full = main[main.period.eq('full')]
    assert len(full) == 20
    values = dict(cagr_delta=float(full.cagr_delta.median()), sharpe_delta=float(full.sharpe_delta.median()),
                  drawdown_depth_delta=float(full.drawdown_depth_delta.median()),
                  cagr_wins=int((full.cagr_delta>0).sum()),
                  development_cagr_delta=float(main[main.period.eq('development')].cagr_delta.median()),
                  continuation_cagr_delta=float(main[main.period.eq('continuation')].cagr_delta.median()))
    checks = dict(cagr=values['cagr_delta']>=PROMOTION['cagr_delta'],
                  sharpe=values['sharpe_delta']>=PROMOTION['sharpe_delta'],
                  drawdown=values['drawdown_depth_delta']<=PROMOTION['drawdown_depth_delta_max'],
                  wins=values['cagr_wins']>=PROMOTION['cagr_wins_min'],
                  development=values['development_cagr_delta']>=PROMOTION['development_cagr_delta'],
                  continuation=values['continuation_cagr_delta']>=PROMOTION['continuation_cagr_delta'])
    return dict(promotion_test=all(checks.values()), checks=checks, values=values, thresholds=PROMOTION)


def finish(meta, data, dates, valid, execution, h20, deadline):
    from research.factor_census import labels
    r81.budget(deadline, 6)
    inputs = r81.feature_inputs(dates, valid)
    with np.load(r81.CACHE/'targets.npz') as saved:
        target = {20:saved['tail'][:len(dates)]}
    for year in r81.YEARS:
        fit('A_OMT', year, dates, valid, inputs, target[20], deadline)
    label_path = CACHE/'tail-short.npz'
    if not label_path.exists():
        r81.budget(deadline, 8)
        short = tail_labels(meta, data, valid, (5,10))
        r81.save_npz(label_path, h5=short[5], h10=short[10])
    with np.load(label_path) as saved:
        target.update({5:saved['h5'], 10:saved['h10']})
    for arm in ('B_H10', 'B_H5'):
        for year in r81.YEARS:
            fit(arm, year, dates, valid, inputs, target[NEW_ARMS[arm]], deadline)
    r81.budget(deadline, 8)
    training = {arm:predictions(arm, valid) for arm in NEW_ARMS}
    prefix_models(meta, data, dates, valid, inputs, target, training, deadline)
    old_prefix = read_json(r81.OUT/'prefix-audit.json')
    assert {r['arm'] for r in old_prefix} == set(OLD_ARMS.values())
    assert all(r['status']=='passed' and r['cutoff']==r81.CUTOFF for r in old_prefix)
    new_a, checks = replay('A_OMT', 20, 'a', dates, valid, execution, training['A_OMT'], deadline)
    old = read_csv(r81.OUT/'phases.csv')
    old = old[old.arm.isin(OLD_ARMS.values())].rename(columns={'phase':'k','first_trade_session':'date'}).copy()
    old.arm = old.arm.map({name:code for code,name in OLD_ARMS.items()})
    assert len(old)==600
    report_a(new_a, old)
    tables = []
    for arm, h, scores in (('B_H5',5,training['B_H5']), ('B_H10',10,training['B_H10']), (H20_ARM,20,h20)):
        table, audit = replay(arm, h, 'b', dates, valid, execution, scores, deadline)
        tables.append(table)
        checks.extend(audit)
    keys = ['period','cost_mult','k','date']
    for code, arm in OLD_ARMS.items():
        signals = h20 if arm==H20_ARM else r81.arm_predictions(arm, dates, valid.shape[1])
        frame, audit = replay(arm, 20, 'a', dates, valid, execution, signals, deadline)
        baseline = old[old.arm.eq(code)]
        np.testing.assert_array_equal(frame.set_index(keys).sort_index()[METRICS],
                                      baseline.set_index(keys).sort_index()[METRICS])
        checks.extend(audit)
    signal_path = OUT/'module-b-retrained-signals.csv'
    if not signal_path.exists():
        r81.budget(deadline, 5)
        gross = {h:labels(meta, data, h)[:len(dates)] for h in HORIZONS}
        first = int(dates.searchsorted('2018-01-01'))
        rows = signal_rows(dates, first, valid, gross, {5:training['B_H5'],10:training['B_H10'],20:h20}, deadline)
        r81.csv(signal_path, rows)
    outcome = report_b(pd.concat(tables, ignore_index=True))
    violations = {key:sum(r[key] for r in checks) for key in checks[0]
                  if key.endswith(('violations','cash_count'))}
    assert len(checks)==960 and not any(violations.values())
    r81.write_json(OUT/'account-audit.json', dict(stock_accounts=len(checks), violations=violations,
                   max_cash_conservation_error=max(r['cash_conservation_error'] for r in checks),
                   module_c=read_json(OUT/'module-c-audit.json'), checks=checks))
    r81.write_json(OUT/'promotion_test.json', outcome)
    q = outcome['values']
    verdict = '通过，可进入前瞻验证' if outcome['promotion_test'] else '未通过'
    report = (f'# R82 实验结论\n\nH10 硬晋级线 **{verdict}**。\n\n'
              f'全期 2× 配对 H20 的年化中位差 {q["cagr_delta"]*100:+.2f} 个百分点，'
              f'Sharpe 中位差 {q["sharpe_delta"]:+.3f}，回撤深度中位差 '
              f'{q["drawdown_depth_delta"]*100:+.2f} 个百分点，年化胜出 {q["cagr_wins"]}/20。\n\n'
              f'开发段及承接段 2× 年化中位差为 {q["development_cagr_delta"]*100:+.2f} 和 '
              f'{q["continuation_cagr_delta"]*100:+.2f} 个百分点。\n\n'
              '20 个启动情景共享历史。H5 用于诊断，H20 用于校验。C 的变化对应固定股金配置点。\n\n'
              'H20 满精度复现通过。2021-06-30 前缀的预测、成交与收益核对通过。股票及股金账户审计零违规。\n')
    r81.commit(OUT/'结论.md', lambda stream:stream.write(report.encode('utf-8')))
    r81.write_json(OUT/'complete.json', dict(models=24, stock_accounts=len(checks), **outcome))
    print('R82 complete', flush=True)
