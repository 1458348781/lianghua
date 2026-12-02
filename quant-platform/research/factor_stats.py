from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t

from research.common import config, read_events, read_json, select_split, update_gate, write_json
from research.eval_fast import event_outcomes


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(0, 1)
    result = np.empty(len(p))
    result[order] = adjusted
    return result


def cluster_effect(data, factor):
    data = data[[factor, 'net_return', 't_date']].dropna()
    if len(data) < config()['selection']['min_events'] or data[factor].nunique() < 3:
        return {'factor': factor, 'n': len(data), 'status': 'insufficient', 'p': 1.0, 'ic': 0.0, 'monotonic': False, 'bins': []}
    data['bin'] = pd.qcut(data[factor], 5, labels=False, duplicates='drop')
    bins = []
    for b, group in data.groupby('bin'):
        bins.append({'bin': int(b), 'n': len(group), 'mean': float(group['net_return'].mean()), 'median': float(group['net_return'].median()), 'win_rate': float((group['net_return'] > 0).mean()), 'low': float(group[factor].min()), 'high': float(group[factor].max())})
    daily_ic = []
    for _, group in data.groupby('t_date'):
        if len(group) >= 3 and group[factor].nunique() > 1 and group['net_return'].nunique() > 1:
            daily_ic.append(spearmanr(group[factor], group['net_return']).statistic)
    # Date clusters address same-day dependence; HAC lags cover the 10-day overlapping labels.
    values = np.asarray(daily_ic, dtype=float)
    n = len(values)
    if n < 20 or values.std() == 0:
        p = 1.0
        statistic = 0.0
    else:
        centered = values - values.mean()
        variance = np.dot(centered, centered) / n
        for lag in range(1, min(10, n - 1) + 1):
            variance += 2 * (1 - lag / 11) * np.dot(centered[lag:], centered[:-lag]) / n
        statistic = values.mean() / np.sqrt(max(variance, 1e-12) / n)
        p = float(2 * student_t.sf(abs(statistic), n - 1))
    means = [b['mean'] for b in bins]
    monotonic = len(means) >= 3 and (bool(np.all(np.diff(means) >= 0)) or bool(np.all(np.diff(means) <= 0)))
    return {'factor': factor, 'n': len(data), 'status': 'tested', 'ic': float(values.mean()) if n else 0.0, 'ic_dates': n, 't_hac': float(statistic), 'p': p, 'monotonic': monotonic, 'bins': bins}


def purged_fold_checks(data, factors):
    dates = sorted(data['t_date'].unique())
    folds = []
    for test_dates in np.array_split(dates, 5)[1:]:
        if len(test_dates) == 0:
            continue
        start = test_dates[0]
        train = data[(data['t_date'] < start) & (data['label_end_date'] < start)]
        valid = data[data['t_date'].isin(test_dates)]
        scores = {}
        for factor in factors:
            if train[factor].nunique() < 3 or valid[factor].nunique() < 3 or len(valid) < 30:
                scores[factor] = None
                continue
            train_ic = spearmanr(train[factor], train['net_return'], nan_policy='omit').statistic
            test_ic = spearmanr(valid[factor], valid['net_return'], nan_policy='omit').statistic
            scores[factor] = bool(np.isfinite(test_ic) and train_ic * test_ic > 0)
        folds.append({'train_n': len(train), 'test_n': len(valid), 'test_start': start, 'test_end': test_dates[-1], 'direction_consistent': scores})
    return folds


def forward_select(data, factors, max_factors=6):
    from sklearn.linear_model import Ridge
    dates = sorted(data['t_date'].unique())
    folds = []
    for validation_dates in np.array_split(dates, 5)[1:]:
        if not len(validation_dates):
            continue
        train = data[(data['t_date'] < validation_dates[0]) & (data['label_end_date'] < validation_dates[0])]
        valid = data[data['t_date'].isin(validation_dates)]
        if len(train) >= 100 and len(valid) >= 30:
            folds.append((train, valid))
    selected, trace, best = [], [], 0.0
    if len(folds) < 3:
        return selected, trace
    while len(selected) < max_factors:
        candidates = []
        for factor in factors:
            if factor in selected:
                continue
            columns = selected + [factor]
            scores = []
            for train, valid in folds:
                median = train[columns].median()
                scale = train[columns].std().replace(0, 1)
                x = (train[columns].fillna(median) - median) / scale
                xv = (valid[columns].fillna(median) - median) / scale
                model = Ridge(alpha=10).fit(x, train['net_return'])
                pred = model.predict(xv)
                value = spearmanr(pred, valid['net_return']).statistic if np.std(pred) > 0 else 0
                scores.append(float(value) if np.isfinite(value) else 0)
            candidates.append((float(np.mean(scores)), factor, scores))
        if not candidates:
            break
        score, factor, fold_scores = max(candidates)
        trace.append({'candidate': factor, 'mean_purged_cv_ic': score, 'fold_ic': fold_scores, 'increment': score - best})
        if score <= best + .01 or any(s <= 0 for s in fold_scores):
            break
        selected.append(factor)
        best = score
    return selected, trace


def analyze(events, factors):
    reports = [cluster_effect(events, factor) for factor in factors]
    for report, q in zip(reports, bh_fdr([r['p'] for r in reports])):
        report['q'] = float(q)
    correlation = events[factors].corr(method='spearman')
    selection = config()['selection']
    candidates = sorted([r for r in reports if r['q'] <= selection['fdr_q'] and r['monotonic']], key=lambda r: -abs(r['ic']))
    kept = []
    for item in candidates:
        if all(abs(correlation.loc[item['factor'], previous]) < selection['max_correlation'] for previous in kept):
            kept.append(item['factor'])
    folds = purged_fold_checks(events, kept)
    selected = []
    for factor in kept:
        consistency = [fold['direction_consistent'].get(factor) for fold in folds]
        if len(consistency) >= 3 and all(v is True for v in consistency):
            selected.append(factor)
    selected, trace = forward_select(events, selected, selection['max_factors'])
    return {'factors': reports, 'correlation': correlation.to_dict(), 'purged_folds': folds, 'forward_selection': trace, 'selected': selected, 'selection_method': 'FDR + monotonic bins + correlation pruning + purged expanding folds + forward Ridge selection; no automatic live promotion'}


def main():
    parser = argparse.ArgumentParser(description='Dev期事件级单因子IC、五分层、HAC、FDR及purged时间折验证')
    parser.add_argument('--events', required=True)
    parser.add_argument('--split', choices=['dev'], default='dev')
    parser.add_argument('--out', default='reports/research/factors')
    parser.add_argument('--diagnostic', action='store_true', help='允许历史ST未知样本作诊断，但不能放行G1')
    args = parser.parse_args()
    events, manifest = read_events(args.events)
    dev = select_split(events, 'dev')
    space = read_json(Path(__file__).with_name('params_v2.yaml'))
    params = {**space['fixed'], **{key: choices[0] for key, choices in space['space'].items()}}
    # Conditional-return diagnostics use frozen baseline entry gates, not a searched threshold.
    diagnostic_trigger = config()['diagnostic_trigger']
    params.update(day2_min_close_vs_day1_close=0, day2_max_pct_chg=100, amount_pct60_min=0, entry_min_open_gap_pct_chg=diagnostic_trigger['open_gap_min_pct'], entry_max_open_gap_pct_chg=diagnostic_trigger['open_gap_max_pct'], entry_min_high_from_open_pct_chg=diagnostic_trigger['high_from_open_pct'])
    outcomes = event_outcomes(dev, params, diagnostic=args.diagnostic)
    report = analyze(outcomes, manifest['factor_columns']) if not outcomes.empty else {'selected': [], 'factors': [], 'correlation': {}, 'purged_folds': []}
    report.update(data_version=manifest['data_version'], split='dev', diagnostic=args.diagnostic, diagnostic_unconstrained=True, diagnostic_scope_note='传统日线筛选已放宽；仍使用预先固定的开盘跳空和突破触发条件', monotonicity_note='仅检查分桶方向一致，未做趋势显著性检验', n_events=len(dev), n_filled_proxy=len(outcomes), target='costed_atr_stop_hold5_daily_proxy', probability_of_trigger=float(dev['filled_proxy'].mean()) if len(dev) else None)
    # Keep P(trigger|X) distinct from conditional return; all unfilled samples remain in this table.
    report['trigger_layers'] = {}
    for factor in manifest['factor_columns']:
        pairs = dev[[factor, 'filled_proxy']].dropna()
        if len(pairs) >= 300 and pairs[factor].nunique() >= 5:
            report['trigger_layers'][factor] = pairs.groupby(pd.qcut(pairs[factor], 5, duplicates='drop'), observed=True)['filled_proxy'].agg(['count', 'mean']).reset_index(drop=True).to_dict('records')
    out = Path(args.out)
    write_json(out / 'factor_report.json', report)
    passed = len(report['selected']) >= config()['selection']['min_factors'] and not args.diagnostic
    update_gate(args.events, 'G1', passed, [] if passed else ['显著、单调、低相关且时间折方向稳定的严格时点因子不足3个，或当前为诊断样本'], {'data_version': manifest['data_version'], 'selected': report['selected'], 'report': str(out / 'factor_report.json')})
    print(f'事件{len(dev)}，代理触发{len(outcomes)}，保留因子{report["selected"]}；G1={passed}')


if __name__ == '__main__':
    main()
