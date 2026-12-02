"""Summarize only completed baseline runs and explicitly mark outstanding work."""
import json
from pathlib import Path
import pandas as pd

OUT = Path('reports/iter-v2/opt-20261202')


def main():
    df = pd.read_csv(OUT/'baseline-phases.csv')
    audit = json.loads((OUT/'baseline-audit.json').read_text(encoding='utf-8'))
    rows = []
    for (name, cost), g in df.groupby(['scheme', 'cost_mult'], sort=False):
        g = g.sort_values('phase'); qualified = g.loc[g.drawdown >= -.15, 'cagr'].sort_values(ascending=False)
        rows.append(dict(scheme=name, cost_mult=cost, fixed_cagr=g.iloc[0].cagr,
            fixed_drawdown=g.iloc[0].drawdown, cagr_median=g.cagr.median(), cagr_min=g.cagr.min(),
            cagr_max=g.cagr.max(), drawdown_median=g.drawdown.median(), drawdown_worst=g.drawdown.min(),
            dd_le_15=int((g.drawdown >= -.15).sum()), joint_27_15=int(((g.cagr >= .27)&(g.drawdown >= -.15)).sum()),
            joint_30_15=int(((g.cagr >= .30)&(g.drawdown >= -.15)).sum()),
            qualified_cagr_16th=qualified.iloc[15] if len(qualified) >= 16 else None,
            mean_stock_exposure=g.mean_exposure.mean(), annual_turnover=g.annual_turnover.mean(), crisis_fraction=None))
    pd.DataFrame(rows).to_csv(OUT/'summary.csv', index=False, encoding='utf-8-sig')
    pairs = []
    for cost, frame in df.groupby('cost_mult'):
        for base in ['B0_orig_10','B0_orig_12']:
            ref = frame[frame.scheme == base].set_index('phase')
            for name, g in frame.groupby('scheme'):
                g = g.set_index('phase').join(ref[['cagr','drawdown']], rsuffix='_ref')
                dc = g.cagr-g.cagr_ref; dd = g.drawdown-g.drawdown_ref
                pairs.append(dict(scheme=name, reference=base, cost_mult=cost, phases=len(g),
                                  median_cagr_diff=dc.median(), cagr_win_rate=(dc>0).mean(),
                                  median_drawdown_improvement=dd.median(), drawdown_win_rate=(dd>0).mean()))
    pd.DataFrame(pairs).to_csv(OUT/'paired_diff.csv',index=False,encoding='utf-8-sig')
    result = {'complete':False, 'completed_accounts':len(audit),
              'capacity_excesses':sum(x['capacity_excesses'] for x in audit),
              'minimum_cash':min(x['minimum_cash'] for x in audit),
              'all_t_plus_1':all(x['t_plus_1'] for x in audit),
              'all_round_lot':all(x['round_lot'] for x in audit),
              'archive_original_0_exact':next(x['original_archive_exact_returns'] for x in audit if x['original_archive_exact_returns'] is not None),
              'future_truncation_test':'not run', 'tests':'217 passed, 1 warning; tests/ only',
              'uncompleted':['R77 new features, models and A2-A4','R78 all arms','full causal audit'],
              'lot_evidence':'B0 phase 0 cost 1: 65 sell trades not multiples of 100; zero buy trades non-lot; possible adjustment/share conversion requires investigation; do not assert compliance'}
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'结论.md').write_text('# 阶段一：未完成\n\n仅完成原模型三个对照的开发期回放，summary.csv 和 paired_diff.csv 仅包括这三组，不能作为完整 R77/R78 结论。20 个起点共享同一行情，并非独立样本。原起点基准费用 B0 收益序列与旧档案完全一致。\n\n120 个账户容量超限为零、现金非负、卖出记录年龄至少 1 日；严格按成交记录原始股数核对整手未通过：B0 原起点基准费用有 65 笔卖出非整百股，买入均为整百股。持有期间复权与股数换算及真实公司行动需进一步核实，不能据此声称全部合规。未完成新特征、模型、R78 或未来截断审计，不得使用本次结果调参。\n',encoding='utf-8')


if __name__ == '__main__':
    main()
