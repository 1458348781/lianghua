"""Consolidate all 30 structure outcomes with the single cache-only retry."""
import sys
import json
import sqlite3
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from research.common import read_json,write_json
from research.p0_constants import DEFECTS

root=Path('reports/iter-v2')
original=read_json(root/'phase1-minute-final-cohort/progress.json')['rows']
retry=read_json(root/'phase1-structure6-cache-retry/progress.json')['rows'][0]
assert len(original)==30 and retry['structure_index']==6
assert original[5]['entry']==retry['entry'] and original[5]['hold_days']==retry['hold_days'] and original[5]['stop_atr_k']==retry['stop_atr_k']
rows=[{**r,'structure_index':i} for i,r in enumerate(original,1)]
rows[5]=retry
assert all('error' not in r for r in rows)
frame=pd.DataFrame(rows);frame.to_csv(root/'phase1_structure.csv',index=False,encoding='utf-8-sig')
controls=read_json(root/'entry-exit-controls/report.json')['rows']
total_attempts=0
for p in root.glob('phase1-*/ledger.sqlite'):
 with sqlite3.connect(p) as db:total_attempts+=db.execute('select count(*) from trials').fetchone()[0]
summary={'structure_configurations':30,'successful':30,'positive_mean':sum(r['mean']>0 for r in rows),
 'L0_passed':sum(r['L0'] for r in rows),'L1_passed':sum(r['L1'] for r in rows),
 'bankrupt':sum(r['bankrupt'] for r in rows),'less_than_90_trades':sum(r['n']<90 for r in rows),
 'engineering_and_research_structure_attempts':total_attempts,'event_control_evaluations':7,
 'note':'工程重试全部保留并计数，不是新的选参轮；未完成三方向/九轮或后续全因子网格。',
 'data_scope':'common minute-covered cohort excludes 3 known missing stock-days, uncertain valuations explicitly logged',
 'defects':DEFECTS}
write_json(root/'phase1_summary.json',summary)
heads=['入场','持1日','持3日','持5日','持10日','ATR1.5+10日','ATR3+10日']
lines=['# 分钟结构扫描结果（阶段报告）','',
 '开发期2016—2022，固定成本、最多3仓、T+2高开带宽1.55%—4.1%。完整枚举5×6，共30个结构。下面是原始诊断均值，不是破产组的候选排名。每格为费用后单笔均值及平仓n。',
 '', '|'+ '|'.join(heads)+'|','|'+'|'.join(['---']*7)+'|']
names={'t2_open':'T+2开盘','t2_breakout':'T+2突破','t2_close':'T+2收盘','t3_open':'T+3开盘','t2_t4_breakout':'T+2至T+4突破'}
for entry in names:
 group=[r for r in rows if r['entry']==entry]
 lines.append('|'+names[entry]+'|'+'|'.join(f"{100*r['mean']:.2f}%（n={r['n']}）" for r in group)+'|')
lines+=['',f"30组均值全部≤0；30组均触发50%权益保护，L0、L1通过数均为0。其中{summary['less_than_90_trades']}组n<90，这些组单独只能算样本不足，不能据此声称真实期望为负。破产组不进入排名；未生成所谓最优参数。",
 '所有30组结束均已无未平仓持仓。破产发生后停止新开仓，已有持仓按规则退出，故最终回撤可超过50%。后期逐年笔数为0可能由保护截断造成，不能冒称完整七年连续可交易表现。',
 '', '## 事件级归因对照（补充，日线近似，非分钟组合业绩）',
 '|对照|n|费用后单笔均值|普通t|','|---|---:|---:|---:|']
for c in controls:lines.append(f"|{c['control']}|{c['n']}|{100*c['mean']:.2f}%|{c['t']:.2f}|")
lines+=['', '这些t未处理日期聚类、重叠标签或多重检验，仅作描述，不能直接拿来确认显著性。开盘与突破的成交集合不同，不把两者均值差纯粹解释为追高溢价的因果贡献。',
 '归因证据：开盘无止损持5日仍为负（n=5753），原突破无止损持10日也为负（n=3034）。本批没有出现“无止损为正、加ATR转负”；ATR在这些事件对照中略减小损失。因此不支持“止损是唯一亏损原因”，更支持在这个高开条件事件池中入场后缺乏可覆盖费用的边际。该归因以日线近似支持，不能代替逐事件分钟因果实验。',
 '', '## 数据和执行限制',
 '1,703个开发期日期均有分钟文件；共同候选5762个股票—日期中有3个缺分钟，覆盖率99.95%。这3个事件从共同可复核队列单列，不删除原始事件。原池全量与此队列不是同一总体，结论仅限此队列。缺失清单见candidate-minute-audit/missing-stock-days.csv。',
 '300114.SZ与302132.SZ在首个问题日存在相同OHLC且分钟均缺，可能有历史代码映射问题，尚未证明全集无重复。',
 '部分持仓日无日线或只有零成交量分钟报价，采用最后已知价估值并禁止交易；价格基准变化待日线复权因子重新可用时才调整等值持仓。这不是经独立资料核实的停牌、实际分红或真实送转股记账；每组valuation_uncertainty_days有明示。',
 '缓存扩展只补入已出现的持仓所需源记录，不修改行情。第6组因缓存缺口单独重试，最终表采用该次结果；原错误和其他组结果保留，逐组data_version/code_version及来源见原始文件。',
 f"结构评估实际尝试{total_attempts}次（包括失败和缓存重试），另有7次事件归因对照。正式DSR若后续计算，必须纳入实际研究暴露，不能只按最终30组计N。",
 '', '## 研究状态与下一步',
 '根据预先约定的“结构扫描全部单笔均值≤0则不继续该结构阈值网格”，本批不进入L2A/L2B/L2C/L2D。没有宣称1971组全跑完，也没有宣称三方向九轮完成。T+1收盘方向尚未验证，走步/PBO/最终2023方向检验尚未开展。本轮2023使用次数0；2022校准暴露标注保留。',
 '三个可执行的新假设：①单独登记T+1收盘入场，严格只用T+1已知信息、不使用T+2高开筛选，检验提前入场是否改善收益；②重新定义事件为T日涨停后T+1回撤/延续两类，预先固定类别并用日期聚类检验，预期承接而非追高组更好；③固定市场趋势分层做机制诊断，检验亏损是否集中于弱市场，再用训练期单独确定规则和走步检验，禁止根据2023反挑阈值。',
 '', '这是一份有限结构和明确数据口径下的阶段性否定证据，不是对所有因子组合或所有事件定义的不存在性证明。',
 '', '数据缺陷：'+DEFECTS]
(root/'结构扫描阶段结论.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
with (root/'journal/journal.md').open('a',encoding='utf8') as f:
 f.write('\n## D1-R-a 结果 · '+datetime.now(timezone.utc).isoformat()+'\n结果：30组分钟结构全部单笔均值为负、全部触发破产保护，L0/L1无通过。完整频次、分布、t及n见phase1_structure.csv。补充事件对照开盘5日仍负，无止损10日仍负。\n偏差：原预测开盘优于突破并不在所有相同持有期组合中成立；两者交易集合不同，不能只归为溢价。数据缺失和估值不确定性限制全池结论。\n决定：停止本批结构的阈值/因子扩搜，不更改成本或阈值。T+1收盘新方向尚待独立登记及无未来信息的事件构建。\n')
with (root/'journal/hypotheses.md').open('a',encoding='utf8') as f:
 f.write('\nH-D1更新：否定“追突破溢价是唯一亏损原因”的本批预测；开盘事件对照仍负。\nH-ATR更新：否定“ATR是唯一耗损来源”的本批预测；无止损10日也负。\nH-T1：T+1收盘用严格已知信息能改善边际，待测，未使用2023挑选。\n')
with (root/'journal/decisions.md').open('a',encoding='utf8') as f:
 f.write('\n结构扫描共同队列30组全负且全部破产，不进入该批组合的后续网格。本决定不等于三方向穷尽。保留3个缺分钟事件、估值不确定性和所有重试记录。\n')
print(summary)
