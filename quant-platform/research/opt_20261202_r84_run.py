"""Run the frozen R84 experiment, resuming at model and account checkpoints."""
import argparse
import json
import operator
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from research import opt_20261202_r81 as r81, opt_20261202_r83_part1 as part1, opt_20261202_r84_freeze as r84
from research.opt_20261202_r82_models import predictions, tail_labels
OUT, CACHE = r84.OUT, r84.CACHE
ARMS = ('M1', 'M2', 'M3', 'M4')
FIELDS = ('ranks', 'orders')
WEIGHTS = tuple(f'weight_{bucket}' for bucket in part1.BUCKETS)
DELTAS = ('cagr_delta', 'drawdown_depth_delta', 'crisis_depth_delta')
def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))
def require(condition, message):
    if not condition: raise RuntimeError(message)
def fit(arm, dates, valid, getter, target, first, end):
    start = int(dates.searchsorted('2016-01-01'))
    if arm == 'M2':
        state, scores, ranks, orders = r84.fit_predict_m2(
            lambda day, ids: getter(start+day, ids), target[start:], valid[start:],
            first-start, end-start, seed=r84.SEED)
        return state, dict(scores=scores, ranks=ranks, orders=orders)
    stop = first-r84.PURGE
    days, ids = np.nonzero(valid[start:stop] & np.isfinite(target[start:stop]))
    days += start
    require(len(days) and days[-1]+r84.PURGE < first, f'{arm}: invalid training window')
    response = target[days, ids]
    weights = np.where(np.abs(response) >= .35, 3., 1.)
    daily = np.bincount(days, weights=weights, minlength=stop)
    weights /= daily[days]
    weights *= len(weights)/np.count_nonzero(daily)
    design = np.empty((len(days), r84.FEATURES), dtype=np.float32)
    edges = np.r_[0, np.flatnonzero(days[1:] != days[:-1])+1, len(days)]
    for left, right in zip(edges[:-1], edges[1:]):
        design[left:right] = getter(days[left], ids[left:right])
    with threadpool_limits(limits=2):
        model = HistGradientBoostingRegressor(**(r84.M1_HGB if arm == 'M1' else r84.M3_HGB))
        model.fit(design, response, sample_weight=weights)
        _, ranks, orders = r84._predict_scores(model.predict, getter, valid, first, end, np.float64)
    return model, dict(ranks=ranks, orders=orders, training_rows=len(days),
                       last_training_exit=dates[days[-1]+r84.PURGE], first_prediction_date=dates[first])
def combine(getter, valid, year, first, end, scores, prefix=False):
    if prefix:
        path = r84.OMT / f'model-{year}.joblib'
        with np.load(r84.OMT / f'prediction-{year}.npz') as saved, threadpool_limits(limits=2):
            require(int(saved['boundary']) == first and saved['model_sha256'].item() == r81.hash_file(path),
                    f'O checkpoint mismatch: {year}')
            original, ranks, orders = r84._predict_scores(joblib.load(path).predict, getter, valid, first, end, np.float64)
            for field, array in zip(FIELDS, (ranks, orders)):
                np.testing.assert_array_equal(array, saved[field][:end-first], err_msg=f'O prefix {field}')
    else:
        original = r84.frozen_o_scores(getter, valid, year, first, end)
    blended = r84.blend_m4(original, scores, valid[first:end])
    _, ranks, orders = r84._predict_scores(lambda values: values, lambda day, ids: blended[day-first, ids],
                                          valid, first, end, np.float64)
    return dict(ranks=ranks, orders=orders)
def annual(dates, valid, getter, targets, deadline):
    result = {arm: (np.full(valid.shape, r84.MISSING_RANK, dtype=np.int16),
                    np.full((len(dates), r84.ORDER_WIDTH), -1, dtype=np.int16)) for arm in ARMS}
    for year in r84.YEARS:
        first, end = map(int, dates.searchsorted((f'{year}-01-01', f'{year+1}-01-01')))
        stop = first-r84.PURGE
        for arm in ARMS:
            path = CACHE / arm / f'prediction-{year}.npz'
            model_path = path.with_name(f'model-{year}.' + ('pt' if arm == 'M2' else 'joblib'))
            key = 'm2_model_sha256' if arm == 'M4' else 'model_sha256'
            if path.exists():
                with np.load(path) as saved:
                    data = dict(saved)
                digest = m2_hash if arm == 'M4' else r81.hash_file(model_path)
                require((int(data['boundary']), int(data['train_stop']), data[key].item()) == (first, stop, digest),
                        f'Invalid checkpoint: {path}')
            else:
                r81.budget(deadline, 0)
                print(f'R84 {arm} {year}', flush=True)
                if arm == 'M4':
                    data, digest = combine(getter, valid, year, first, end, m2_scores), m2_hash
                else:
                    model, data = fit(arm, dates, valid, getter, targets[arm], first, end)
                    dump = torch.save if arm == 'M2' else joblib.dump
                    r81.commit(model_path, lambda stream: dump(model, stream))
                    digest = r81.hash_file(model_path)
                data.update(boundary=first, train_stop=stop, **{key: digest})
                r81.commit(path, lambda stream: np.savez(stream, **data))
            if arm == 'M2': m2_scores, m2_hash = data['scores'], str(np.asarray(data[key]).item())
            for dest, field in zip(result[arm], FIELDS):
                require(dest[first:end].shape == data[field].shape, f'Invalid {field} shape: {path}')
                dest[first:end] = data[field]
    return result
def prefix_models(dates, valid, meta, prices, targets, result, cut, deadline):
    path = OUT / 'prefix-audit.json'
    evidence = read_json(path) if path.exists() else dict(cutoff=r84.CUTOFF, cut=cut, models={})
    checked = evidence['models']
    if set(checked) == set(ARMS): return evidence
    r81.budget(deadline, 0)
    year = int(r84.CUTOFF[:4])
    first, raw_end = int(dates.searchsorted(f'{year}-01-01')), meta['start']+cut
    short_meta = {**meta, 'calendar': meta['calendar'][:raw_end]}
    short_prices = {key: array[:raw_end] for key, array in prices.items()}
    features = np.load(r84.LINEAR / 'rank-features.npy', mmap_mode='r')[:cut]
    minutes = []
    for name in (f'minute-{index}.npy' for index in range(6)):
        minutes.append(np.load(r84.PREFIX / name, mmap_mode='r'))
        np.testing.assert_array_equal(minutes[-1], np.load(r84.R81_CACHE / name, mmap_mode='r')[:cut], err_msg=name)
    def getter(day, ids):
        return np.concatenate([features[day, ids], *(array[day, ids, None] for array in minutes)], axis=1)
    tail = tail_labels(short_meta, short_prices, valid[:cut], (r84.HORIZON,))[r84.HORIZON]
    downside = r84.downside_tail_labels(short_meta, short_prices['open'], short_prices['close'], valid[:cut])
    short_targets, mature = dict(M1=tail, M2=tail, M3=downside), cut-r84.PURGE
    for arm in ('M1', 'M3'):
        np.testing.assert_array_equal(short_targets[arm][:mature], targets[arm][:mature], err_msg=f'{arm} labels')
    evidence.update(minute_max_abs_error=[0.0]*6, label_max_abs_error={'TailVol': 0.0, 'Downside-TailVol': 0.0})
    for arm in ('M1', 'M3', 'M2'):
        if arm in checked: continue
        r81.budget(deadline, 0)
        _, data = fit(arm, dates[:cut], valid[:cut], getter, short_targets[arm], first, cut)
        outputs = {arm: data}
        if arm == 'M2':
            outputs['M4'] = combine(getter, valid[:cut], year, first, cut, data['scores'], prefix=True)
        for name, prediction in outputs.items():
            for field, expected in zip(FIELDS, result[name]):
                np.testing.assert_array_equal(prediction[field], expected[first:cut], err_msg=f'{name} {field}')
            checked[name] = dict(days=cut-first, ranks_max_abs_error=0.0, orders_max_abs_error=0.0)
        r81.write_json(path, evidence)
    return evidence
def replay(spec, dates, valid, liquidity, execution, result, cut, deadline):
    windows = {key: tuple(map(int, dates.searchsorted(value))) for key, value in r81.PERIODS.items()}
    accounts = {(period, fee, start): (lo+start, hi) for period, (lo, hi) in windows.items()
                for fee in r81.FEES for start in spec['start_days']}
    require(len(accounts) == 120, 'Expected 120 accounts per arm')
    result = {'O': predictions('A_OMT', valid), **result}
    ranks, orders = result['O']
    proof, baseline = CACHE / 'O' / 'reproduction.json', {}
    if not proof.exists():
        r81.budget(deadline, 0)
        baseline, _, errors = part1.reproduce(accounts, dates, execution, ranks, orders)
        require(len(baseline) == 120 and not any(errors.values()), 'O reproduction failed')
        r81.write_json(proof, dict(accounts=len(baseline), max_abs_error=errors))
    groups, _, _ = part1.quintiles(valid, liquidity, ranks)
    limits = dict(max_participation=spec['stock_execution']['capacity_per_day'],
                  cash_absolute_error_lt=1e-4, pnl_absolute_error_lt=1e-4)
    feb, end = map(int, dates.searchsorted(('2024-02-01', '2024-03-01')))
    require(dates[feb-1] == '2024-01-31' and feb < end, 'Missing February crisis window')
    short_exec = tuple(array[:cut] for array in execution)
    rows, audits, prefixes = [], {}, {}
    for arm, (ranks, orders) in result.items():
        audited, prefixes[arm] = [], []
        for (period, fee, start), (lo, hi) in accounts.items():
            path = CACHE / arm / 'accounts' / f'{period}-{fee:g}x-{start:02}.json'
            if path.exists():
                saved = read_json(path)
            else:
                r81.budget(deadline, 0)
                full = baseline.pop((period, fee, start), None) if arm == 'O' else None
                if full is None:
                    full = part1.stock_account(execution, ranks, orders, lo, hi, fee, record=True)
                weights, _, _, audit = part1.audit_account(full, execution, valid, ranks, groups, lo, limits)
                totals = weights.sum(axis=0); totals[-1] += start
                row = dict(arm=arm, period=period, cost_mult=fee, k=start, date=str(dates[lo]),
                           **part1.stock_metrics(full, start), **dict(zip(WEIGHTS, (totals/(len(weights)+start)).tolist())))
                if lo < feb < end <= hi: row['crisis_depth'] = part1.february(full[1], lo, feb, end)
                prefix = None
                if period == 'full':
                    short = part1.stock_account(short_exec, ranks[:cut], orders[:cut], lo, cut, fee, record=True, prefix=True)
                    part1.check_prefix(arm, full, short, lo, cut)
                    prefix = dict(k=start, cost_mult=fee, trades=len(short[5]), returns_max_abs_error=0.0,
                                  nav_max_abs_error=0.0, trades_max_abs_error=0.0)
                saved = dict(row=row, audit=audit, prefix=prefix)
                r81.write_json(path, saved)
            rows.append(saved['row'])
            audited.append(saved['audit'])
            if saved['prefix'] is not None: prefixes[arm].append(saved['prefix'])
        require(len(prefixes[arm]) == 40, f'{arm}: incomplete account prefix audit')
        audits[arm] = part1.audit_summary(audited)
    return rows, audits, prefixes, read_json(proof)
def report(spec, rows, audits, proof, prefixes):
    rules, compare = spec['promotion'], {'>=': operator.ge, '<=': operator.le}
    baseline = {(row['period'], row['cost_mult'], row['k']): row for row in rows if row['arm'] == 'O'}
    paired, summary, decisions = [], [], {}
    for (arm, period, fee), frame in pd.DataFrame(rows).groupby(['arm', 'period', 'cost_mult'], sort=False):
        accounts = frame.sort_values('k').to_dict('records')
        require([row['k'] for row in accounts] == list(range(20)), f'Incomplete pairing: {arm} {period} {fee}')
        has_crisis = 'crisis_depth' in frame.columns and frame['crisis_depth'].notna().all()
        crisis = ('crisis_depth',) if has_crisis else ()
        item = dict(arm=arm, period=period, cost_mult=float(fee), accounts=len(accounts),
                    **{key: float(frame[key].median()) for key in (*part1.METRICS, *WEIGHTS, *crisis)})
        for key in ('cagr', 'drawdown', *crisis):
            index = frame[key].idxmax() if key == 'crisis_depth' else frame[key].idxmin()
            item.update({f'worst_{key}_start': int(frame.at[index, 'k']), f'worst_{key}': float(frame.at[index, key])})
        if arm != 'O':
            pairs = []
            for row in accounts:
                other = baseline[period, fee, row['k']]
                pair = dict(arm=arm, period=period, cost_mult=float(fee), k=row['k'], date=row['date'],
                            cagr_delta=row['cagr']-other['cagr'], drawdown_depth_delta=(-row['drawdown'])-(-other['drawdown']))
                if has_crisis and other.get('crisis_depth') is not None:
                    pair['crisis_depth_delta'] = row['crisis_depth']-other['crisis_depth']
                pairs.append(pair)
            paired.extend(pairs)
            for key in (key for key in DELTAS if all(key in pair for pair in pairs)):
                worst = (min if key == 'cagr_delta' else max)(pairs, key=operator.itemgetter(key))
                item.update({key: float(np.median([pair[key] for pair in pairs])),
                             f'worst_{key}_start': worst['k'], f'worst_{key}': worst[key]})
            item.update(cagr_wins=sum(pair['cagr_delta'] > 0 for pair in pairs),
                        drawdown_wins=sum(pair['drawdown_depth_delta'] < 0 for pair in pairs))
            if (period, fee) == (rules['period'], rules['cost_mult']):
                gates = {line: all(compare[op](item[key], value) for key, (op, value) in rules[line].items())
                         for line in ('revenue', 'risk')}
                decisions[arm] = dict(**item, **gates, promote=any(gates.values()))
        summary.append(item)
    require(set(decisions) == set(ARMS), 'Missing frozen promotion cohort')
    for name, table in (('summary', summary), ('paired', paired)):
        r81.commit(OUT / f'{name}.csv', lambda stream: stream.write(pd.DataFrame(table).to_csv(index=False).encode('utf-8-sig')))
    r81.write_json(OUT / 'decision.json', dict(criteria=rules, arms=decisions, breakdown=summary))
    r81.write_json(OUT / 'audit.json', dict(reproduction=proof, arms=audits, prefix_counts={
        arm: len(values) for arm, values in prefixes.items()}))
    lines = ['# R84 实验结论', '', '2016 年起按年扩窗、隔离 21 个交易日，回放 2018–2025 年。',
             'M1 为双尾加权 HGB，M2 为 ListNet，M3 为下行尾部标签 HGB，M4 为 O 与 M2 等权百分位融合。',
             f'O 精确复现 120 账户；四臂新增 480 账户，账户审计通过；{r84.CUTOFF} 独立截断精确一致。',
             '晋级按全期 2× 费率的 20 个逐起点差值中位数判定；2024 年 2 月回撤以 1 月末净值为初始峰值。', '']
    for arm, item in decisions.items():
        status = ['通过' if item[key] else '未通过' for key in ('promote', 'revenue', 'risk')]
        lines.append(f"- {arm}：{status[0]}（收益线{status[1]}、风控线{status[2]}）；年化差 {item['cagr_delta']:+.2%}，"
                     f"回撤深度差 {item['drawdown_depth_delta']:+.2%}，危机回撤深度差 {item['crisis_depth_delta']:+.2%}；"
                     f"年化／回撤胜出 {item['cagr_wins']}/20、{item['drawdown_wins']}/20。")
    lines += ['', '开发期、续期、全期两档费率、最差起点和分桶权重见 summary.csv，逐起点配对见 paired.csv。']
    r81.commit(OUT / '结论.md', lambda stream: stream.write(('\n'.join(lines)+'\n').encode('utf-8')))
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=float('inf'))
    deadline = time.monotonic()+parser.parse_args().seconds
    try:
        r81.budget(deadline, 0)
        spec = r84.freeze()
        dates, valid, liquidity, execution = part1.load_market()
        feature_dates, feature_valid, getter = r84._load_features()
        np.testing.assert_array_equal(dates, feature_dates)
        np.testing.assert_array_equal(valid, feature_valid)
        cut = int(dates.searchsorted(r84.CUTOFF, side='right'))
        require(cut and dates[cut-1] == r84.CUTOFF and tuple(spec['promotion']['years']) == r84.YEARS,
                'Inconsistent frozen calendar')
        meta = read_json(r84.CENSUS / 'input_identity.json')
        prices = {key: np.load(r84.CENSUS / 'cache' / f'{key}.npy', mmap_mode='r') for key in ('open', 'close')}
        with np.load(r84.R81_CACHE / 'targets.npz') as saved:
            tail = saved['tail'][:len(dates)]
        path = CACHE / 'downside_tail.npy'
        if not path.exists():
            r81.budget(deadline, 0)
            labels = r84.downside_tail_labels(meta, prices['open'], prices['close'], valid)
            r81.commit(path, lambda stream: np.save(stream, labels))
        downside = np.load(path, mmap_mode='r')
        require(tail.shape == valid.shape == downside.shape, 'Unaligned targets')
        targets = dict(M1=tail, M2=tail, M3=downside)
        result = annual(dates, valid, getter, targets, deadline)
        evidence = prefix_models(dates, valid, meta, prices, targets, result, cut, deadline)
        rows, audit, prefixes, proof = replay(spec, dates, valid, liquidity, execution, result, cut, deadline)
        r81.write_json(OUT / 'prefix-audit.json', {**evidence, 'accounts': prefixes})
        report(spec, rows, audit, proof, prefixes)
    except r81.BudgetStop:
        print('R84 time budget reached; resume with the same command.', flush=True)
        return 75
    return 0
if __name__ == '__main__': raise SystemExit(main())
