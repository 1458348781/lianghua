"""Render the completed R80 evidence and record the regression result."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from research.opt_20261202_r80_freeze import ARMS, OUT, sha256

PERIODS = ('2018-2022', '2018-2025', '2023-2025')


def markdown(headers, rows):
    return '\n'.join('|'+'|'.join(map(str, row))+'|' for row in (headers, ['---']*len(headers), *rows))


def main(exit_code):
    audit_path = OUT/'audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    log_path = OUT/'pytest.log'
    log = log_path.read_text(encoding='utf-8-sig', errors='replace')
    passed = re.findall(r'(\d+) passed\b', log)
    test = dict(command='D:\\anconda3\\python.exe -B -m pytest -q tests/', exit_code=exit_code,
                passed=int(passed[-1]) if passed else 0, expected=217, log=log_path.name, sha256=sha256(log_path))
    test['status'] = 'passed' if test['passed'] == 217 and exit_code == 0 else 'failed'
    audit['pytest'] = test
    tmp = audit_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(audit_path)

    summary = pd.read_csv(OUT/'summary.csv').set_index(['interval', 'arm', 'cost_mult'])
    pairs = pd.read_csv(OUT/'paired-diff.csv')
    annual = pd.read_csv(OUT/'yearly-and-feb2024.csv')
    distribution = pd.read_csv(OUT/'weight-and-k-stats.csv')
    phases = pd.read_csv(OUT/'phase-performance.csv')
    assert len(summary) == 24 and len(pairs) == 360 and len(annual) == 1440 and len(phases) == 480
    assert set(annual.period) == {*map(str, range(2018, 2026)), '2024-02'}
    assert len(audit['checks']) == audit['accounts'] == 320
    assert not any(audit['violations'].values())
    assert audit['frozen_sha256'] == sha256(OUT/'frozen.json')

    summary_rows = []
    feb_rows = []
    feb = annual[annual.period.eq('2024-02')]
    for arm in ARMS:
        for cost in (1, 2):
            row = [arm, f'{cost}×']
            for period in PERIODS:
                g = summary.loc[period, arm, cost]
                row.append(f'{g.median_cagr:.2%} / {-g.median_drawdown:.2%} / {int(g.joint_phases)}/20')
            summary_rows.append(row)
            g = feb[feb.arm.eq(arm) & feb.cost_mult.eq(cost)]
            feb_rows.append([arm, f'{cost}×', f'{g.total_return.median():.2%}', f'{-g.drawdown.median():.2%}',
                             f'{g.total_return.min():.2%} 至 {g.total_return.max():.2%}',
                             f'{-g.drawdown.min():.2%}'])
    paired_rows = []
    for period in PERIODS:
        for cost in (1, 2):
            row = [period, f'{cost}×']
            for reference in (ARMS[1], ARMS[2], ARMS[0]):
                g = pairs[pairs.interval.eq(period) & pairs.cost_mult.eq(cost) & pairs.reference.eq(reference)]
                row.append(f'{g.cagr_delta.median()*100:+.2f} / {g.drawdown_delta.median()*100:+.2f}')
            paired_rows.append(row)
    weight_rows = []
    for period in PERIODS:
        for arm in ARMS:
            g = distribution[distribution.interval.eq(period) & distribution.arm.eq(arm)]
            w = np.repeat(g.stock_target.to_numpy(), g.account_days.to_numpy())
            ks = g.groupby('k').account_days.sum()
            weight_rows.append([period, arm, f'{w.min():.2%} / {np.median(w):.2%} / {w.max():.2%}',
                                '、'.join(f'{k}槽 {n/len(w):.1%}' for k, n in ks.items())])

    counts = '、'.join(f'{p} {audit["joint_phases"][p]}/20' for p in PERIODS)
    verdict = '晋级' if audit['promotion_test'] else '淘汰'
    prefix = audit['prefix']
    trs = '、'.join(f'{a} {prefix["trades"][a]:,} 笔' for a in ARMS)
    buys = sum(x['stock_buys'] for x in audit['checks'])
    report = [
        '# R80 实验结论',
        f'**{verdict}，`promotion_test = {audit["promotion_test"]}`。** 唯一候选 VT12_Kdyn 在 2× 费用下的联合达标起点为 {counts}。晋级要求三区间各至少 16/20 个起点同时满足年化 ≥12%、最大回撤幅度 ≤15%。',
        '## 四臂三区间',
        '单元格依次为 20 起点净复合年化中位数、最大回撤幅度中位数、联合达标起点数。承接段使用全期账户延续的持仓与资金，以 2022 年末净值为绩效起点。年化按 252 个交易日计算，阶段起点前按现金零收益对齐。',
        markdown(['策略', '费用', *PERIODS], summary_rows),
        '## 逐起点配对效应',
        '先按区间、费用和起点配对作差，再取 20 个差值的中位数。单元格依次为净年化变化与回撤改善，单位为百分点。回撤改善为正表示回撤收窄。',
        markdown(['区间', '费用', '④−② 覆盖层', '④−③ 动态槽位', '④−① 总效应'], paired_rows),
        '## 2024 年 2 月',
        markdown(['策略', '费用', '月累计收益中位', '月回撤幅度中位', '月收益范围', '最差月回撤幅度'], feb_rows),
        '## 目标股仓与槽数分布',
        '按起点实际运行的交易日计数，两档费用共用目标。现金目标固定 5%，黄金目标为 95% 减股仓。',
        markdown(['区间', '策略', '股仓最小 / 中位 / 最大', 'K 分布'], weight_rows),
        '## 审计',
        f'- {audit["accounts"]} 个正式账户、{audit["shadow_accounts"]} 个费前影子账户。正式账户记录 {audit["trade_count"]:,} 笔成交，其中股票买入 {buys:,} 笔逐笔核对前一交易日有效池。现金、T+1、买入整手、0.5% 容量及买入池均零违规。现金守恒最大误差 {audit["max_cash_conservation_error"]:.3g} 元。',
        f'- 核对 {audit["sha256_verified"]} 个预登记文件的 SHA-256 及交易日历。{audit["pool_days"]:,} 个交易日的预测排名和有效池一致，8 个年度模型均重算并对齐训练样本数、H20 到期日及共同 H60 隔离窗口。',
        f'- 前缀截断至 {prefix["end"]}，phase 0 影子账户 {prefix["shadow_trades"]:,} 笔，四臂 1× 成交分别为 {trs}，全部逐笔一致。影子收益、σs、股金目标、K 和四臂收益序列完全一致。A1 排名与候选队列取冻结缓存的当时截面。',
        f'- 回归测试 {test["passed"]}/{test["expected"]}，退出码 {test["exit_code"]}。回放及审计耗时 {audit["replay_seconds"]:.2f} 秒。',
        '- 按开跑前确认的执行细节，目标股仓下调且实际股仓高于新目标时可减仓，黄金目标上调且仍低配时可买入。具体条件及代码哈希已记入审计。',
        '原始结果见 [summary.csv](summary.csv)、[paired-diff.csv](paired-diff.csv)、[yearly-and-feb2024.csv](yearly-and-feb2024.csv)、[weight-and-k-stats.csv](weight-and-k-stats.csv) 和 [audit.json](audit.json)。',
    ]
    content = '\n\n'.join(report)+'\n'
    output = OUT/'结论.md'
    output.write_text(content, encoding='utf-8')
    print(content)
    assert test['status'] == 'passed'


if __name__ == '__main__':
    import sys
    main(int(sys.argv[1]))
