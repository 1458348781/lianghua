"""R83 Part 2: advanced minute factors, stock replay, and promotion gates."""

import argparse
import json
import time

import numpy as np

from research import opt_20261202_r83_minute as minute


def _reference(bars):
    op, _, _, close, volume, amount = bars.T
    ret = np.log(close / op)
    score = abs(ret) / np.sqrt(volume)
    order = sorted(range(len(bars)), key=lambda i: (-score[i], i))
    v, a = volume[order], amount[order]
    remaining = .2 * v.sum() - np.r_[0., np.cumsum(v[:-1])]
    take = np.clip(remaining, 0., v)
    r2, std, log_v = ret ** 2, ret.std(), np.log(volume)
    spread = (np.sum(a * (take / v)) / take.sum()) / (a.sum() / v.sum()) - 1
    return [spread, r2[ret < 0].sum() / r2.sum() if r2.sum() > 0 else np.nan,
            np.mean((ret - ret.mean()) ** 3) / std ** 3 if std > 1e-12 else np.nan,
            np.max(1 - close / np.maximum.accumulate(close)),
            np.corrcoef(ret, log_v)[0, 1] if min(std, log_v.std()) > 1e-12 else np.nan,
            np.mean(abs(ret) / amount)]


def _reference_ranks(raw, valid):
    out = np.zeros_like(raw)
    for t, pool in enumerate(valid):
        window = raw[max(0, t - 19):t + 1]
        for factor in range(raw.shape[2]):
            ids, means = [], []
            for sid in np.flatnonzero(pool):
                values = window[:, sid, factor]
                values = values[np.isfinite(values)]
                if len(values) >= 10:
                    ids.append(sid)
                    means.append(values.mean(dtype=np.float64))
            means = np.asarray(means)
            for sid, value in zip(ids, means):
                midrank = (means < value).sum() + .5 * (means == value).sum()
                out[t, sid, factor] = midrank / len(means) - .5
    return out


def unit_test():
    from unittest.mock import patch

    def bars(op, cl, v, a):
        return np.column_stack((op, np.maximum(op, cl), np.minimum(op, cl), cl, v, a)).astype('float64')

    tied = bars([10, 5, 4, 20], [9, 10, 8, 20], [30, 10, 10, 25], [600, 100, 300, 500])
    flat = bars([10] * 4, [10] * 4, [10, 20, 30, 40], [100, 200, 300, 400])
    constant_v = bars([10] * 4, [10, 15, 11, 8], [20] * 4, [180, 260, 210, 160])
    cases = (tied, flat, constant_v)
    result = minute._compute_day(np.vstack((*cases, flat)), np.arange(0, 17, 4), np.arange(3))
    assert result.dtype == np.float32 and result.shape == (4, 6)
    np.testing.assert_allclose(result[:3], [_reference(case) for case in cases], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(result[0, [0, 3]], [-1 / 6, .2], rtol=1e-6)
    np.testing.assert_array_equal(result[1], [0., np.nan, np.nan, 0., np.nan, 0.])
    assert np.isnan(result[2, 4]) and np.isnan(result[3]).all()

    dates = np.arange('2021-06-01', '2021-07-06', dtype='datetime64[D]')
    dates = dates[np.is_busday(dates)].astype('U10')
    raw = np.empty((len(dates), 5, 6), dtype=np.float32)
    raw[:] = np.array([1., 1., 3., np.nan, np.nan])[:, None]
    raw[:10, 3] = 0
    raw[:, 4, 1:] = np.arange(len(dates))[:, None] - 10
    raw[:4, 4, 2] = np.inf
    valid = np.ones(raw.shape[:2], dtype=bool)
    valid[10, 2] = False
    indices = {day: i for i, day in enumerate(dates)}
    cutoff = '2021-06-30'
    cut = dates.searchsorted(cutoff, side='right')
    with patch.object(minute, '_identity', return_value=(dates, list('abcde'))), patch.object(
        minute, 'extract_day', side_effect=lambda day, _: (raw[indices[day]], {}),
    ) as read_day:
        ranked = minute.build_ranked_features(dates, valid, from_raw=True)
        read_day.reset_mock()
        prefix = minute.build_ranked_features(dates, valid, cutoff=cutoff, from_raw=True)
        assert [call.args[0] for call in read_day.call_args_list] == dates[:cut].tolist()
    assert ranked.dtype == np.float32
    np.testing.assert_array_equal(ranked, _reference_ranks(raw, valid))
    np.testing.assert_array_equal(prefix, ranked[:cut])
    np.testing.assert_array_equal(ranked[:9], 0.)
    np.testing.assert_array_equal(ranked[9, :, 0], [0., 0., .375, -.375, 0.])
    assert ranked[10, 2, 0] == 0. and ranked[19, 3, 0] == -.375 and ranked[20, 3, 0] == 0.
    print('UNIT TESTS PASSED', flush=True)


PURGE = 21


def _load_manifest(path, dates, symbols):
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if (manifest['years'] != list(minute.YEARS) or manifest['dates'] != dates.tolist()
            or manifest['symbols'] != symbols or tuple(manifest['factors']) != minute.FACTORS):
        raise ValueError('AdvMin manifest does not match the frozen dates, symbols, and factors')
    for year in manifest['years']:
        data_path, meta_path, _ = minute._year_paths(year)
        if not data_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f'Missing AdvMin annual cache for {year}')


def _fit_model(dates, first, target, inputs, r81, models, model_path=None):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    stop = first - PURGE
    rows, ids = np.nonzero(np.isfinite(target[:stop]))
    if stop <= 0 or not rows.size or rows[-1] + PURGE >= first:
        raise ValueError(f'Invalid purged training split at {dates[first]}')
    evidence = dict(boundary=first, train_stop=stop, training_rows=len(rows),
                    last_training_exit=str(dates[rows[-1] + PURGE]), first_prediction_date=str(dates[first]))
    if model_path is not None and model_path.is_file():
        return joblib.load(model_path), evidence
    response = target[rows, ids]
    weights = np.where(np.abs(response) >= .35, 3., 1.)
    totals = np.bincount(rows, weights=weights, minlength=stop)
    weights /= totals[rows]
    weights *= len(weights) / np.count_nonzero(totals)
    model = HistGradientBoostingRegressor(**r81.MODEL)
    # The A_OMT matrix appends the supplied minute channels without a peer feature.
    model.fit(models.matrix(inputs, 'A_OMT', rows, ids), response, sample_weight=weights)
    if model_path is not None:
        r81.commit(model_path, lambda stream: joblib.dump(model, stream))
    return model, evidence


def _annual_predictions(dates, valid, target, inputs, directory, deadline, r81, models):
    ranks = np.full(valid.shape, 32767, dtype='int16')
    orders = np.full((len(dates), 120), -1, dtype='int16')
    for year in r81.YEARS:
        path = directory / f'prediction-{year}.npz'
        model_path = directory / f'model-{year}.joblib'
        first, end = map(int, dates.searchsorted((f'{year}-01-01', f'{year+1}-01-01')))
        if not path.is_file():
            r81.budget(deadline, 0)
            model, evidence = _fit_model(dates, first, target, inputs, r81, models, model_path)
            r81.budget(deadline, 0)
            prediction, sequence = models.predict(model, inputs, 'A_OMT', valid, first, end)
            model_sha256 = r81.hash_file(model_path)
            r81.commit(path, lambda stream: np.savez(stream, ranks=prediction, orders=sequence,
                                                      **evidence, model_sha256=model_sha256))
            print(f'B {year}: {evidence["training_rows"]} training rows', flush=True)
        with np.load(path) as saved:
            if (saved['boundary'].item() != first or saved['train_stop'].item() != first - PURGE
                    or saved['training_rows'].item() <= 0 or saved['last_training_exit'].item() >= dates[first]
                    or saved['first_prediction_date'].item() != dates[first]
                    or saved['model_sha256'].item() != r81.hash_file(model_path)
                    or saved['ranks'].shape != ranks[first:end].shape
                    or saved['orders'].shape != orders[first:end].shape):
                raise ValueError(f'Invalid B prediction checkpoint for {year}')
            ranks[first:end], orders[first:end] = saved['ranks'], saved['orders']
    return ranks, orders


def _check_model_prefix(dates, valid, inputs, target, ranks, orders, identity, cut, r81, models):
    cutoff = r81.CUTOFF
    short_adv = minute.build_ranked_features(dates, valid, cutoff=cutoff)
    for i, channel in enumerate(inputs[1][6:]):
        np.testing.assert_array_equal(short_adv[:, :, i], channel[:cut], err_msg=f'AdvMin factor {i}')
    sym_index = {code: i for i, code in enumerate(identity['symbols'])}
    samples = []
    for day in ('2016-01-05', '2019-06-28', cutoff):
        raw, info = minute.extract_day(day, sym_index)
        data_path, meta_path, _ = minute._year_paths(day[:4])
        records = json.loads(meta_path.read_text(encoding='utf-8'))['days']
        index, saved = next((i, row) for i, row in enumerate(records) if row['day'] == day)
        np.testing.assert_array_equal(raw, np.load(data_path, mmap_mode='r')[index], err_msg=day)
        if any(info[key] != saved[key] for key in ('minute_sha256', 'daily_sha256')):
            raise ValueError(f'Raw parquet hash changed for {day}')
        samples.append(dict(**info, max_error=0.0))

    source_end = identity['start'] + cut
    data = {key: np.load(r81.CENSUS / 'cache' / f'{key}.npy', mmap_mode='r')[:source_end]
            for key in ('open', 'close')}
    short_target = models.tail_labels(identity, data, valid[:cut], (20,))[20]
    np.testing.assert_array_equal(short_target[:-PURGE], target[:cut - PURGE], err_msg='TailVol prefix')
    short_inputs = (inputs[0][:cut], (*[x[:cut] for x in inputs[1][:6]],
                                     *short_adv.transpose(2, 0, 1)), None)
    first = int(dates.searchsorted('2021-01-01'))
    model, evidence = _fit_model(dates[:cut], first, short_target, short_inputs, r81, models)
    short_ranks, short_orders = models.predict(model, short_inputs, 'A_OMT', valid[:cut], first, cut)
    np.testing.assert_array_equal(short_ranks, ranks[first:cut], err_msg='B refit ranks')
    np.testing.assert_array_equal(short_orders, orders[first:cut], err_msg='B refit orders')
    return dict(cutoff=cutoff, exact=True, max_error=0.0, advmin_max_error=0.0, raw_samples=samples,
                tailvol_max_error=0.0, prediction_days=cut-first, ranks_max_error=0.0,
                orders_max_error=0.0, **evidence)


def _replay(dates, valid, liquidity, execution, ranks, orders, cut, spec, directory, deadline, part1):
    r81 = part1.r81
    r81.budget(deadline, 0)
    groups = part1.quintiles(valid, liquidity, ranks)[0]
    short_exec = tuple(array[:cut] for array in execution)
    feb, end = map(int, dates.searchsorted(('2024-02-01', '2024-03-01')))
    if dates[cut-1] != r81.CUTOFF or dates[feb-1] != '2024-01-31' or end <= feb:
        raise ValueError('Missing audited February anchor or cutoff')
    limits = {**spec['audit'], 'max_participation': spec['execution']['max_daily_amount_and_shares']}
    rows, audits, prefix_trades = [], [], []
    crisis = {('B', fee): [] for fee in spec['fees']}
    for period, window in spec['periods'].items():
        start, hi = map(int, dates.searchsorted(window))
        for fee in spec['fees']:
            for k in spec['starts']:
                lo = start + k
                path = directory / 'accounts' / f'{period}-{fee:g}x-{k:02}.json'
                if path.is_file():
                    saved = json.loads(path.read_text(encoding='utf-8'))
                else:
                    r81.budget(deadline, 0)
                    result = part1.stock_account(execution, ranks, orders, lo, hi, fee, horizon=20, record=True)
                    weights, pnl, books, audit = part1.audit_account(result, execution, valid, ranks, groups, lo, limits)
                    average = weights.sum(axis=0)
                    average[-1] += k
                    average /= len(weights) + k
                    row = dict(arm='B', period=period, cost_mult=fee, k=k, date=str(dates[lo]),
                               **part1.stock_metrics(result, k), **{f'weight_{b}': float(w) for b, w in zip(part1.BUCKETS, average)})
                    saved = dict(row=row, audit=audit)
                    if period == 'full':
                        short = part1.stock_account(short_exec, ranks[:cut], orders[:cut], lo, cut, fee,
                                                    horizon=20, record=True, prefix=True)
                        part1.check_prefix('B', result, short, lo, cut)
                        row['crisis_depth'] = part1.february(result[1], lo, feb, end)
                        saved.update(prefix_trades=len(short[5]), pnl=pnl[feb-lo:end-lo].tolist(),
                                     books=books[feb-lo:end-lo].tolist())
                    r81.write_json(path, saved)
                rows.append(saved['row'])
                audits.append(saved['audit'])
                if period == 'full':
                    prefix_trades.append(saved['prefix_trades'])
                    crisis['B', fee].append((saved['pnl'], saved['books']))
    if len(rows) != 120 or len(prefix_trades) != 40:
        raise ValueError('Expected 120 B accounts and 40 full-period prefix audits')
    audit = part1.audit_summary(audits)
    audit['violation_count'] = sum(audit['violations'].values())
    if (audit['violation_count'] != 0
            or audit['max_cash_conservation_error'] >= limits['cash_absolute_error_lt']
            or max(audit['max_pnl_reconciliation_error'], audit['max_nav_reconciliation_error'])
            >= limits['pnl_absolute_error_lt']):
        raise ValueError(f'B replay audit failed: {audit}')
    prefix = dict(accounts=len(prefix_trades), trades=sum(prefix_trades), returns_max_error=0.0,
                  nav_max_error=0.0, trades_max_error=0.0)
    return rows, part1.attribution_report(crisis, dates[feb:end]), audit, prefix


def _reports(rows, attribution, audit, prefix, spec, part1):
    import pandas as pd

    out, r81 = part1.OUT, part1.r81
    frame = pd.DataFrame(rows)
    weights = tuple(f'weight_{bucket}' for bucket in part1.BUCKETS)
    keys = ['period', 'cost_mult', 'k', 'date']
    metrics = (*part1.METRICS, *weights, 'crisis_depth')
    original = pd.read_csv(out / 'part1-paired.csv', float_precision='round_trip')
    baseline = pd.read_csv(out / 'part1-summary.csv', float_precision='round_trip')
    a = json.loads((out / 'part1-decision-a.json').read_text(encoding='utf-8'))
    paired = original.merge(frame[[*keys, *metrics]].rename(columns={m: f'B_{m}' for m in metrics}),
                            on=keys, how='outer', indicator=True, validate='one_to_one')
    if (len(paired) != 120 or not paired.pop('_merge').eq('both').all()
            or set(baseline.arm) != {'O', 'A'} or len(baseline) != 12):
        raise ValueError('Part 1 reports do not align with B accounts')
    for metric in metrics:
        paired[f'B_delta_{metric}'] = paired[f'B_{metric}'] - paired[f'O_{metric}']
    paired['B_drawdown_depth_delta'] = -paired.B_delta_drawdown
    paired['B_crisis_mdd_narrowing'] = -paired.B_delta_crisis_depth
    summary_b = frame.groupby(['arm', 'period', 'cost_mult']).agg(
        **{f'{m}_{s}': (m, s) for m in part1.METRICS for s in ('median', 'min', 'max')},
        **{w: (w, 'mean') for w in weights}, crisis_depth_median=('crisis_depth', 'median'),
        accounts=('k', 'size')).reset_index()
    summary = pd.concat([baseline, summary_b], ignore_index=True)
    config = spec['decisions']
    sample = paired[(paired.period == 'full') & (paired.cost_mult == config['cost_mult'])]
    if len(sample) != config['paired_starts'] or set(sample.k) != set(spec['starts']):
        raise ValueError('Incomplete full-period promotion sample')
    t = config['B']
    actual = dict(cagr_delta_min=float(sample.B_delta_cagr.median()), cagr_wins_min=int((sample.B_delta_cagr > 0).sum()),
                  drawdown_depth_delta_max=float(sample.B_drawdown_depth_delta.median()),
                  crisis_mdd_narrowing_min=float(sample.B_crisis_mdd_narrowing.median()))
    gates = {key: actual[key] <= limit if key.endswith('_max') else actual[key] >= limit for key, limit in t.items()}
    promote = all(gates.values())
    b = dict(arm='B', status='promote' if promote else 'do_not_promote', promote=promote,
             period=config['period'], cost_mult=config['cost_mult'], paired_starts=len(sample), thresholds=t,
             gates=gates, paired_medians=dict(cagr_delta=actual['cagr_delta_min'],
                 drawdown_depth_delta=actual['drawdown_depth_delta_max'], crisis_mdd_narrowing=actual['crisis_mdd_narrowing_min']),
             cagr_wins=actual['cagr_wins_min'])
    full_audit = dict(by_arm={**a['audit']['by_arm'], 'B': audit}, B=audit)
    decision = dict(O=a['reproduction'], A=a, B=b, decision_aggregation=spec['decision_aggregation'])
    for name, table in [('summary', summary), ('paired', paired), ('attribution-202402', attribution)]:
        r81.commit(out / f'part2-{name}.csv', lambda stream: stream.write(table.to_csv(index=False).encode('utf-8-sig')))
    for name, value in [('prefix-audit', prefix), ('decision', decision), ('audit', full_audit)]:
        r81.write_json(out / f'{name}.json', value)
    labels = ('CAGR 增量中位数', 'CAGR 严格正差起点', '最大回撤深度差中位数', '危机回撤收窄中位数')
    lines = ['# R83 Part 2 结论', '', f'B 臂**{"晋级" if promote else "不晋级"}**。'
             f'A 臂沿用 Part 1 的判定（{"晋级" if a["promote"] else "不晋级"}）。', '',
             'B 臂使用 Orig27、Min6 和 AdvMin6 共 39 维特征。以 2016 年起的扩展窗口拟合 8 个年度模型，'
             '训练末端隔离 21 个交易日，使用与 R82 A_OMT 相同的 TailVol 标签和双尾 3 倍等日权。'
             '回放沿用 O 臂的股票账户规则。', '', '## 2018–2025 年双倍费率的 20 起点配对门槛', '',
             '| 指标 | B 相对 O | 门槛 | 结果 |', '|---|---:|---:|---|']
    for label, key in zip(labels, ('cagr_delta_min', 'cagr_wins_min', 'drawdown_depth_delta_max', 'crisis_mdd_narrowing_min')):
        measured = f'{actual[key]}/20' if key == 'cagr_wins_min' else f'{actual[key]:+.2%}'
        required = f'≥ {t[key]}/20' if key == 'cagr_wins_min' else f'{"≤" if key.endswith("_max") else "≥"} {t[key]:+.2%}'
        lines.append(f'| {label} | {measured} | {required} | {"通过" if gates[key] else "未通过"} |')
    lines.extend(['', '## 各区间账户表现', '', '| 分组 | 区间 | 费率 | CAGR 中位数 | 最大回撤深度中位数 | 夏普中位数 | Q1 平均权重 |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    periods = {'development': '开发期', 'continuation': '延续期', 'full': '全期'}
    for row in summary.itertuples(index=False):
        lines.append(f'| {row.arm} | {periods[row.period]} | {row.cost_mult:g}× | {row.cagr_median:.2%} | '
                     f'{-row.drawdown_median:.2%} | {row.sharpe_median:.3f} | {row.weight_Q1:.2%} |')
    lines.extend(['', '## 2024 年 2 月归因与审计', '', '危机区间以 1 月末净值作为初始峰值。'
                  '分组采用历史时点的成交额流动性五分位。', '',
                  '| B 账户中位数 | 持仓损益 | 新买损益 | 开盘滑点费用 | 显式费用 | 净损益 |',
                  '|---|---:|---:|---:|---:|---:|'])
    month = attribution.query("scope == 'month' and statistic == 'median' and bucket == 'account'")
    for row in month.itertuples(index=False):
        lines.append(f'| {row.cost_mult:g}×（元） | {row.existing_pnl:,.2f} | {row.new_buy_pnl:,.2f} | '
                     f'{row.opening_slippage_cost:,.2f} | {row.explicit_fees:,.2f} | {row.net_pnl:,.2f} |')
    lines.extend(['', f'B 臂 {audit["accounts"]} 个账户共 {audit["trade_count"]} 笔交易，违规 0。'
                  f'现金、损益、净值最大对账误差依次为 {audit["max_cash_conservation_error"]:.3g}、'
                  f'{audit["max_pnl_reconciliation_error"]:.3g}、{audit["max_nav_reconciliation_error"]:.3g} 元。', '',
                  '截至 2021-06-30，AdvMin 滚动排名、3 个历史交易日原始分钟因子、截断 TailVol、'
                  '2021 年独立重拟合的预测排名和顺序、40 个全期账户的收益、净值及交易记录均逐元素一致，最大误差为 0。', '',
                  '完整五分位仓位、现金、池外持仓和逐日起点配对见汇总及配对表。'
                  '2 月逐日和整月的分组损益、费用与现金见归因表。历史时点流通市值缺失，归因按成交额流动性解释。', ''])
    r81.commit(out / '结论.md', lambda stream: stream.write('\n'.join(lines).encode('utf-8')))
    print(f'R83 Part 2 complete: B {b["status"]}', flush=True)


def run(seconds):
    from threadpoolctl import threadpool_limits
    from research import opt_20261202_r82_models as models, opt_20261202_r83_part1 as part1

    r81 = part1.r81
    deadline = float('inf') if seconds is None else time.monotonic() + seconds
    manifest = minute.CACHE / 'advmin-manifest.json'
    if not manifest.is_file():
        raise FileNotFoundError(f'Complete the minute extraction before training: {manifest}')
    spec = part1.freeze()
    if (spec['starts'] != list(range(20)) or spec['fees'] != list(r81.FEES)
            or spec['periods'] != {k: list(w) for k, w in r81.PERIODS.items()}
            or spec['audit'] != part1.LIMITS or spec['decisions'] != part1.THRESHOLDS
            or spec['model'] != r81.MODEL or spec['model_threads'] != 2
            or spec['model_years'] != list(r81.YEARS) or spec['B']['dimensions'] != 39):
        raise ValueError('Frozen specifications do not match the B experiment')
    dates, valid, liquidity, execution = part1.load_market()
    identity = json.loads((r81.CENSUS / 'input_identity.json').read_text(encoding='utf-8'))
    _load_manifest(manifest, dates, identity['symbols'])
    directory = minute.CACHE / 'B'
    provenance = dict(frozen_sha256=r81.hash_file(part1.OUT / 'frozen.json'), manifest_sha256=r81.hash_file(manifest))
    stamp = directory / 'inputs.json'
    if stamp.is_file():
        if json.loads(stamp.read_text(encoding='utf-8')) != provenance:
            raise ValueError('B checkpoints refer to a different frozen specification or AdvMin manifest')
    else:
        r81.write_json(stamp, provenance)
    cut = int(dates.searchsorted(r81.CUTOFF, side='right'))
    prefix_path = directory / 'prefix-model.json'
    with threadpool_limits(limits=2):
        r81.budget(deadline, 0)
        original = np.load(r81.LINEAR / 'rank-features.npy', mmap_mode='r')[:len(dates)]
        min6 = tuple(np.load(r81.CACHE / f'minute-{i}.npy', mmap_mode='r')[:len(dates)] for i in range(6))
        with np.load(r81.CACHE / 'targets.npz') as labels:
            target = labels['tail'][:len(dates)]  # The exact array used by R82 A_OMT.
        advmin = minute.build_ranked_features(dates, valid)
        if (original.shape != (*valid.shape, 27) or any(x.shape != valid.shape for x in (*min6, target))
                or advmin.shape != (*valid.shape, 6)):
            raise ValueError('R83 feature or TailVol dimensions are misaligned')
        inputs = (original, (*min6, *advmin.transpose(2, 0, 1)), None)
        ranks, orders = _annual_predictions(dates, valid, target, inputs, directory, deadline, r81, models)
        if prefix_path.is_file():
            prefix = json.loads(prefix_path.read_text(encoding='utf-8'))
        else:
            r81.budget(deadline, 0)
            prefix = _check_model_prefix(dates, valid, inputs, target, ranks, orders, identity, cut, r81, models)
            r81.write_json(prefix_path, prefix)
        del inputs, advmin, target
        rows, attribution, audit, accounts = _replay(dates, valid, liquidity, execution, ranks, orders,
                                                     cut, spec, directory, deadline, part1)
        _reports(rows, attribution, audit, {**prefix, **accounts}, spec, part1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-test', action='store_true')
    parser.add_argument('--seconds', type=float)
    args = parser.parse_args()
    if args.unit_test:
        unit_test()
        return
    from research.opt_20261202_r81 import BudgetStop
    try:
        run(args.seconds)
    except BudgetStop:
        print('R83 Part 2 paused; rerun to resume from committed checkpoints.', flush=True)


if __name__ == '__main__':
    main()
