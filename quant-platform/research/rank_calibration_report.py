"""Annotate calibration cohort coverage and bankruptcy eligibility, preserving raw values."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import read_json,write_json
from research.p0_constants import DEFECTS

p=Path('reports/iter-v2/rank-calibration-2022')
r=read_json(p/'report.json')
for row in r['rows']:
 b=read_json(p/f"{row['number']}-minute.json")
 row['minute_min_equity_ratio']=min(x['total_value'] for x in b['equity_curve'])/b['initial_cash']
 row['minute_bankrupt']=row['minute_min_equity_ratio']<.5
 row['ranking_eligible']=not row['proxy_bankrupt'] and not row['minute_bankrupt']
r['raw_group_rank_spearman']=r['group_rank_spearman']
r['eligible_group_count']=sum(x['ranking_eligible'] for x in r['rows'])
if r['eligible_group_count']!=5:
 r['group_rank_spearman']=None
 r['checks']['rank']=False
r['passed']=all(r['checks'].values())
r['ranking_note']='原始五组相关性仅诊断展示；破产组禁止进入正式排名，合格组不足五组时正式五组排序校准不可判定。'
write_json(p/'report_annotated.json',r)
lines=['# 空间分层校准：2022','',
 '本批参数依据空间覆盖预先冻结，不按开发期收益挑选。固定退出研究模式；equity_floor=0.5，触发后停止新开仓。',
 '逐笔配对主键为股票+入场日，退出日可不同；配对仅限已平仓交易，未配对交易另外报告覆盖率。偏差定义为分钟与代理全部已平仓交易的费用后均值之差。',
 '', '|组|代理/分钟笔数|笔数偏差|配对n|逐笔Spearman|代理/分钟配对覆盖率|破产（代理/分钟）|',
 '|---|---:|---:|---:|---:|---:|---|']
for x in r['rows']:
 lines.append(f"|{x['number']}|{x['proxy_n']}/{x['minute_n']}|{100*x['count_relative_error']:.2f}%|{x['matched_n']}|{x['paired_spearman']:.4f}|{100*x['proxy_match_coverage']:.1f}%/{100*x['minute_match_coverage']:.1f}%|{x['proxy_bankrupt']}/{x['minute_bankrupt']}|")
lines+=['',f"原始五组按费用后均值的排序Spearman：{r['raw_group_rank_spearman']:.4f}。因破产保护截断，正式可排名组数为{r['eligible_group_count']}，正式五组排序相关性不可判定，不把破产组排入候选名次。",
 f"收益偏差与max_positions的Pearson：{r['bias_positions_pearson']:.6f}；与hold_days：{r['bias_hold_pearson']:.6f}。均为5组描述性结果，不是因果检验；单一异常组及破产截断都会影响它们。",
 '', '判定：按新的排序验收规则仍不放行。逐笔相关性高不等于组合排序一致，尤其第2组只有3笔配对。未配对交易占比高，优先修代理账户层的信号接纳、同日入场顺序、资金/容量及持仓重叠；引擎仅按已证实语义问题修复，不按收益拟合。尚不能给出误差贡献的单一因果归因。',
 '年化只报告，不再作门槛；原始年化在report.json中。没有修改历史预测或成本配置。',
 '', '2022曾用于引擎校准（仅对照，不参与本批选参）。W3必须带此标注，其2022测试段不是完全未观察的样本。本轮2023最终方向检验使用数仍为0，历史探索曾查看2023的事实保留。',
 '', '数据缺陷：'+DEFECTS]
(p/'指标与决定.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
write_json('reports/iter-v2/walkforward/exposure_registry.json',{'W3':{'train':'2016-2021','test':'2022','engine_calibration_exposure':True,
 'required_note':'2022曾用于引擎校准（仅对照，不参与选参），W3并非完全未观察的测试段',
 'evidence':str(p/'frozen.json')},'defects':DEFECTS})
print('eligible',r['eligible_group_count'],'minute bankrupt',[x['minute_bankrupt'] for x in r['rows']])
