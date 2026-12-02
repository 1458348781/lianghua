"""Export immutable P0 evidence and checkpoint; does not select strategies."""
import sys
import sqlite3
import json
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import read_json,write_json,digest,config,code_version
from research.ledger import behavior_hash
from research.p0_constants import DEFECTS

p=Path('reports/iter-v2')
speed=read_json(p/'p0_speedup_final.json')
cal=read_json(p/'p0_calibration_aligned_exit.json')
frozen=read_json(p/'frozen-p0.json')
assert digest(config())==frozen['config_hash'], '原配置已发生变化'
with sqlite3.connect(p/'trials.sqlite') as db:
 db.execute('''create table if not exists trials (trial_id integer primary key, round text, direction text,
 stage text, behavior_hash text, data_version text, code_version text, seed integer, params text,
 artifact text unique, diagnostics text)''')
 for source in sorted(p.glob('calibration-2022-*.json')):
  result=read_json(source)
  if 'trades' not in result: continue
  db.execute('insert or ignore into trials(round,direction,stage,behavior_hash,data_version,code_version,seed,params,artifact,diagnostics) values(?,?,?,?,?,?,?,?,?,?)',
             ('P0','D1','engineering-calibration',behavior_hash(result['trades']),frozen['data_version'],
              result.get('code_version','not_captured_at_run_time'),config()['seed'],json.dumps(result['params']),str(source),
              json.dumps({'year':2022,'not_selection':True,'defects':DEFECTS},ensure_ascii=False)))
def write(name,text):
 (p/name).write_text(text+'\n\n数据缺陷：'+DEFECTS+'\n',encoding='utf8')
table='\n'.join(f"| {r['number']} | {r['reference_seconds']:.4f} | {r['numpy_seconds']:.4f} | {r['speedup']:.1f} | {r['trades_identical']} | {r['equity_identical']} |" for r in speed['rows'])
write('p0_speedup.md','# P0 提速验收\n\n固定事件列、相对价格路径与各档位退出矩阵在prepare阶段计算一次，计时不含一次性准备。参数运行不再重算退出路径。账户层保留小规模每日循环以保证逐笔和权益顺序一致，并未声称账户层全部向量化。\n\n|组|旧秒/组|新秒/组|倍数|逐笔完全一致|权益完全一致|\n|---|---:|---:|---:|---|---|\n'+table+'\n\n校验使用2016—2022；关闭破产保护只用于新旧一致性对照，正式探索接口默认equity_floor=0.5，触发后不再开仓但允许原持仓退出；单独输出破产标记以排除排名。报告中的频次与分布统计使用开启保护的结果。t为普通单笔均值t统计，未处理日期聚类或多重检验，不可直接当作L2显著性确认。\n\n退出缓存每组按持有日取一列。原始价格仅用于恢复精确成交价格及浮点边界，保证参考实现逐笔一致。')
rows='\n'.join(f"| {r['number']} | {r.get('annual_absolute_pp',0):.2f} | {100*r.get('annual_relative_error',0):.2f}% | {100*r.get('count_relative_error',0):.2f}% | {r['passed']} |" for r in cal['rows'])
write('P0校准状态.md','# P0校准：尚未通过\n\n校准仅使用2022。先修复有零成交量分钟佐证的持仓估值日，再单独核对研究固定退出语义。原始、估值修复、退出语义修复三版结果全部保留，未挑选较好的版本替代最终验收。\n\n|组|年化绝对差（百分点）|年化相对误差|笔数相对误差|通过|\n|---|---:|---:|---:|---|\n'+rows+'\n\n研究专用固定退出模式没有limit_failed退出，expiry均为15:00；验收仍失败。已证实额外退出规则是语义差异，但不是全部误差来源。尚未完成对容量、入场时序、停牌时点和持仓重叠的逐笔误差分解，不能给出单一归因。相对与绝对误差同时记录，未放宽阈值。\n\n本轮2023最终方向检验使用数为0；历史探索已查看2023的事实保留，不能将2023称为从未观察的独立样本。P0失败属于工程证据，不是策略负结论。Phase1/2/3和走步前推尚未开始，不能交付正结论或合格的全网格负结论。')
stamp=datetime.now(timezone.utc).isoformat()
for name,text in {
 'journal.md':f'\n## P0工程检查结果 · {stamp}\n结果：最终5组提速均通过；逐笔和权益完全一致。59项测试通过。2022校准5组不通过；具体数字见P0校准状态.md。\n偏差：固定退出语义修复符合预测（无limit_failed，到期15:00），但年化校准仍失败；不能归因于阈值或策略无效。\n决定：不进入D1-R-a，不消耗2023额度；继续逐笔校准工程。破产保护与频次/分布字段见p0_speedup_final.json。\n',
 'hypotheses.md':'\nH-P0 更新：支持，见p0_speedup_final.json。\nH-CAL 更新：否定当前代理可直接近似分钟引擎的假设；不等于否定策略。\nH-EXIT 更新：支持存在隐藏退出语义差异；仅部分解释校准偏差。\n',
 'decisions.md':'\nP0校准未通过，D1-R-a未开始；不换到D2或D3，不把工程失败当作交易假设失败。\n',
 'open_questions.md':'\n待逐笔核对：共享成交与不同成交的收益贡献；容量约束和冲击成本；日内触发顺序导致的仓位占用差异；零成交量估值记录与真实停牌资料一致性。\n'} .items():
 with (p/'journal'/name).open('a',encoding='utf8') as f: f.write(text)
write_json(p/'status.json',{'phase':'P0','speed_passed':speed['passed'],'calibration_passed':cal['passed'],
           'research_complete':False,'phase1_started':False,'year2023_batches_used':0,'defects':DEFECTS,
           'config_unchanged':True,'code_version':code_version()})
print('P0 checkpoint exported; research not complete')
