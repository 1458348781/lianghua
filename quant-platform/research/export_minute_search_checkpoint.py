"""Export actual measured readiness, not projected grid completion."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import read_json,write_json
from research.p0_constants import DEFECTS

root=Path('reports/iter-v2')
benchmark=read_json(root/'minute-cache-benchmark-decoded.json')
report=read_json(root/'fixed-nominal-calibration-2022/report.json')
write_json(root/'grid-plan/direct-minute-budget.json',{
 'parent_policy':'one survivor per layer; no multiplication by earlier top4/top2 limits',
 'minute_per_direction':{'L2A':240,'L2C':75,'L2D':18},'proxy_per_direction':{'L2B':324},
 'layer_total_per_direction':657,'three_direction_layers':1971,'structure_scan_per_direction':30,
 'total_with_structure_scans':2061,'previous_parent_multiplied_total':5472,
 'warning':'计划数，不是已跑次数；校准、重复计时、走步和稳健性另记实际台账。剩余验证预算在运行前预登记，总上限20000。',
 'defects':DEFECTS})
lines=['# 分钟直搜准备状态','',
 '停止修代理组合层。组合层采用分钟引擎；L2B单笔条件收益继续用代理。层内按原表全枚举，层间每层推进一条候选；未开始正式网格。',
 '', '## 计数口径',
 'L2A240 + L2C75 + L2D18 = 333次分钟回测/方向；L2B324次代理/方向。合计657/方向、三方向1971，另计结构扫描90后2061。旧5472按层间top4/top2上限累乘；不是同一推进口径。',
 '', '## 已完成工程检查',
 f"2022中位配置：原文件{benchmark['reference_seconds']:.2f}秒，缓存冷运行{benchmark['cold_seconds']:.2f}秒；预热后三次{benchmark['warm_seconds']}秒。逐笔和每日权益完全一致。",
 '缓存使用事件候选的参数无关股票全集及保守持仓窗口；持仓超范围时明确报错，不跳过、不静默回源。Arrow内存保留列式数据，已解码记录采用有界缓存，避免全市场分钟字典占满内存。',
 '只证明2022中位配置小于1.5秒；未证明高频宽过滤或完整7年一组也小于1.5秒。下面校准组的计时包含各自新增缓存加载/解码，不是纯预热速度。',
 '', '## 无截断、固定名义本金的2022校准',
 '同一批空间分层五组，无收益重选。固定每个仓位的名义资金单位，允许合成账户负现金，无融资费用；只用于工程对照，不作可投业绩。选参仍使用现金约束及50%破产保护。固定名义本金的复利年化不作解释，原始annual字段仅为旧指标函数机械输出。',
 '|组|代理/分钟完整持仓|笔数偏差|配对n|逐笔Spearman|分钟耗时秒（含增量缓存加载）|',
 '|---|---:|---:|---:|---:|---:|']
for r in report['rows']:
 lines.append(f"|{r['number']}|{r['proxy_n']}/{r['minute_n']}|{100*r['count_error']:.2f}%|{r['paired_n']}|{r['paired_spearman']:.4f}|{r['minute_seconds']:.2f}|")
lines += ['',f"五组均值排序Spearman={report['rank_spearman']:.4f}；偏差与max_positions相关={report['bias_positions_pearson']:.6f}，与hold_days相关={report['bias_hold_pearson']:.6f}。配对覆盖率见原始report.json；高相关不代表所有交易集合一致。按用户决定，不再用代理组合层校准阻挡分钟直搜路线。",
 '', '## 待完成',
 '2016—2019分钟数据由用户下载中，路径待提供。现有分钟缓存和速度证据只覆盖2022，未自行缩短正式开发期。收到路径后需先验格式、逐日覆盖、股票代码和价格口径，再构建完整开发期缓存。L2A权重、复利模式、L2C入场结构和L2D风控的完整搜索编排尚未交付，不能称1971组已实现或已跑。',
 '2022曾用于引擎校准，仅对照，不参与本批选参；W3必须保留此标注。本轮2023最终方向检验使用数为0。测试61项通过。',
 '', '数据缺陷：'+DEFECTS]
(root/'分钟直搜准备状态.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
write_json(root/'minute-search-status.json',{'status':'preparing_waiting_for_2016_2019_data_path','full_grid_started':False,
 'cache_years_built':[2022],'middle_configuration_2022_target_passed':benchmark['target_passed'],
 'all_configurations_target_verified':False,'year2023_batches_used':0,'tests_passed':61,'defects':DEFECTS})
print('checkpoint exported')
