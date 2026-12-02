"""R61. Test one change to the R41 buy queue using observable downside market beta."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from research.common import read_json, write_json
from research.factor_census import cache_data
from research.long_horizon_research import OUT as BASE
from research.p0_constants import DEFECTS
from research.target_return_research import simulate
from research.trial16_2026 import OUT as RECENT

OUT = Path('reports/iter-v2/downside-beta-20261124')
WINDOW = 252
MIN_DOWNS = 60


def freeze():
    spec = OUT / 'frozen.json'
    if spec.exists():
        return
    write_json(spec, {
        'timestamp': datetime.now(timezone.utc).isoformat(), 'round': 'R61',
        'hypothesis': '在原排名前40只中，优先买入下跌日市场敏感度低的股票可以改善组合回撤。',
        'prediction_before_running': '2018—2022的20起点年化中位至少为对照90%，回撤中位改善至少2个百分点，至少60%起点改善。完整历史固定起点年化至少22.5%且回撤不超过20%。20起点年化中位也必须至少22.5%，至少80%起点回撤不超过20%。还需通过原验证器的样本数、年度、费用及容量要求。',
        'decision': '单一前40候选池，按252日下行beta升序重排，保留原排名用于前40退出。分母为本地可见沪深股票等权市场下跌日收益方差，分子为个股与市场这些共同下跌交易日收益协方差。至少60日，估计失败排在有限估计之后，平手依原预测排名。使用截至信号收盘的相邻交易日复权收盘收益，两个价格都为正，当日有成交，不填充停牌。未搜索其他窗口、池大小、风险权重、最小样本数。',
        'execution': '仅调整新买入队列。10万初始资金、10股票、每20日调仓、95%预算、原前40排名保留、T+1、整手、双边佣金0.03%、卖印花税0.1%、双边滑点0.1%、原容量。2026沿用冻结数据截至10-29，仅报告累计。',
        'novelty': 'R40使用普通市场beta调整训练标签，R13使用股票间正相关惩罚。本轮沿用R41原模型，直接比较同一买入候选池中低下行beta的10个新仓机会。',
        'selection': '开发期2018—2022先锁定，全历史2018—2025再比较，2026不许回选。使用此前已查看的历史；结果不能当独立样本外。通过的必要条件为配对验证器通过且完整20起点年化中位达到22.5%。',
        'files_sha256': {str(path): sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), BASE/'h20/cache/prediction-ranks.npy', RECENT/'cache/ranks-2026.npy')},
        'history_version': read_json('reports/iter-v2/target-return/frozen.json')['data_version'],
        'recent_version': read_json(RECENT/'frozen.json')['source_version_2026'],
        'defects': DEFECTS
    })


def downside_order(stock_returns, market_returns, original_ranks):
    """Return columns in ascending beta order, breaking ties by original rank."""
    down = np.isfinite(market_returns) & (market_returns < 0)
    market = market_returns[down, None]
    returns = stock_returns[down]
    paired = np.isfinite(returns)
    counts = paired.sum(axis=0)
    denominator = np.maximum(counts, 1)
    stock_mean = np.where(paired, returns, 0.).sum(axis=0) / denominator
    market_mean = np.where(paired, market, 0.).sum(axis=0) / denominator
    centered_market = np.where(paired, market - market_mean, 0.)
    centered_stock = np.where(paired, returns - stock_mean, 0.)
    variance = np.square(centered_market).sum(axis=0)
    betas = np.divide((centered_stock * centered_market).sum(axis=0), variance,
                      out=np.full(len(original_ranks), np.nan),
                      where=(counts >= MIN_DOWNS) & (variance > 0))
    priority = np.lexsort((original_ranks, np.where(np.isfinite(betas), betas, np.inf)))
    return priority, betas


def prepare():
    freeze()
    if (OUT/'prepared.json').exists():
        return
    meta, history = cache_data()
    recent = RECENT/'cache'
    dates = meta['calendar'] + read_json(RECENT/'daily-ready.json')['dates']
    closes = np.concatenate([history['close'], np.load(recent/'close.npy')]).astype(np.float64)
    volume = np.concatenate([history['vol'], np.load(recent/'vol.npy')])
    returns = np.full_like(closes, np.nan)
    good = (closes[1:] > 0) & (closes[:-1] > 0) & (volume[1:] > 0)
    np.divide(closes[1:], closes[:-1], out=returns[1:], where=good)
    returns[1:] -= 1
    counts = np.isfinite(returns).sum(axis=1)
    market = np.divide(np.nansum(returns, axis=1), counts,
                       out=np.full(len(returns), np.nan), where=counts>0)
    del closes, volume, good
    ranks = np.concatenate([np.load(BASE/'h20/cache/prediction-ranks.npy'), np.load(recent/'ranks-2026.npy')])
    orders = np.full((len(ranks), 10), -1, dtype=np.int16)
    assert len(ranks) + meta['start'] == len(returns) == len(dates)
    coverage = []
    for t, rank in enumerate(ranks):
        ids = np.flatnonzero(rank <= 40)
        if not len(ids):
            continue
        signal = meta['start'] + t
        window = slice(signal-WINDOW+1, signal+1)
        priority, beta = downside_order(returns[window][:, ids], market[window], rank[ids])
        chosen = priority[:10]
        orders[t, :len(chosen)] = ids[chosen]
        base = rank[ids] <= 10
        coverage.append({'date': dates[signal], 'candidates': len(ids),
                         'estimable': np.isfinite(beta).sum(), 'overlap_top10': base[chosen].sum(),
                         'base_mean_beta': np.nanmean(beta[base]), 'candidate_mean_beta': np.nanmean(beta[chosen])})
    np.save(OUT/'orders.npy', orders)
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv', index=False)
    write_json(OUT/'prepared.json', {'complete': True, 'orders_sha256': sha256((OUT/'orders.npy').read_bytes()).hexdigest(),
                                      'only_changes_buy_queue': True, 'source_market_days': len(dates)})


def configurations():
    return [{'trial_id': i, 'name': name, 'cash': 100000, 'slots': 10, 'period': 20, 'buffer': 4}
            for i, name in enumerate(['原股票模型', '前40只中优先买入低下行beta']) ]


def install_models(a):
    a['downside_orders'] = np.load(OUT/'orders.npy', mmap_mode='r')


def execute(a, p, lo, hi=None, mult=1., record=False, minfee=0.):
    orders = a['downside_orders'] if p['trial_id'] else a['prediction_orders']
    return simulate(a['open'], a['close'], a['raw_open'], a['pre_close'], a['amount20'], a['volume20'],
                    a['ranks'], orders, a['risk_on'], lo, len(orders) if hi is None else hi,
                    10, 20, 0, 4, mult, 100000., record, False, minfee)


def summarize():
    r = read_json(OUT/'result.json')
    median = r['candidate_full_phase_median_cagr']
    qualified = r['historical_qualified'] and median >= .225
    write_json(OUT/'registered-decision.json', {'qualified': qualified, 'absolute_phase_median_cagr': median,
               'phase_median_minimum': .225, 'base_paired_result': r['historical_qualified'],
               'frozen_sha256': sha256((OUT/'frozen.json').read_bytes()).hexdigest()})
    stats = pd.read_csv(OUT/'coverage.csv')
    history = stats[stats.date < '2026']
    data = pd.read_csv(OUT/'all-results.csv')
    c = data.iloc[1]
    text = (f'按冻结标准，本候选通过全部门槛为 {qualified}。2018—2025固定起点年化{c.full_cagr:.2%}、回撤{abs(c.full_drawdown):.2%}。'
            f'20起点年化中位{median:.2%}，回撤中位{abs(r["candidate_full_phase_median_drawdown"]):.2%}，'
            f'{r["full_phase_fraction_DD20"]:.0%}满足20%回撤。费用翻倍年化{c.cost2_cagr:.2%}。'
            f'2026年1月5日至10月29日连续账户累计{c.carried2026_return:.2%}，区间回撤{abs(c.carried2026_drawdown):.2%}。\n\n'
            f'每日候选前10只与原前10只平均重叠{history.overlap_top10.mean():.2f}只，'
            f'原前10只平均下行beta为{history.base_mean_beta.mean():.3f}，新前10只为{history.candidate_mean_beta.mean():.3f}。这些是信号日风险估计。'
            f'原排名跌出40的退出规则与原模型一致。\n\n{DEFECTS}\n')
    (OUT/'登记判定.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    from research.paired_model_review_20261106 import evaluate
    prepare()
    evaluate('downside_beta_20261124')
    summarize()
