"""P0 evidence: reference equivalence, performance, and 2022 calibration only."""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.common import config, digest, code_version, read_events, read_json, select_split, write_json
from research.eval_fast import evaluate
from research.fast_proxy import FastProxy
from research.minute_eval import evaluate_minute

DEFECTS = '历史ST未知；换手率缺失，仅用成交额分位；2026-03-16后新增日线pre_close口径及adj_factor未递推存在缺陷；新增分钟239根且缺14:58/14:59，旧分钟241根；2026分钟中间断档。'
out = Path('reports/iter-v2')
out.mkdir(parents=True, exist_ok=True)
journal = out / 'journal'
journal.mkdir(exist_ok=True)
timestamp = datetime.now(timezone.utc).isoformat()
for name, content in {
 'journal.md': f'# 研究日志\n\n## P0 · {timestamp}\n假设：固定事件列与退出矩阵缓存可消除主要DataFrame开销。\n预测：逐笔完全一致、单组低于0.15秒且加速至少15倍；2022校准相对年化偏差低于15%、笔数偏差低于10%。\n改动：只改变代理计算实现；破产保护对照时关闭，正式运行开启0.5。校准使用2022，2023本轮尚未使用。\n{DEFECTS}\n',
 'hypotheses.md': '# 假设登记\n\nH-P0：缓存提速保持逐笔一致，待测。\nH-CAL：日线代理足以近似分钟执行，待测。\nH-D1：开盘买入能改善突破溢价，尚未开始，未观察结构结果。\n',
 'decisions.md': '# 决策\n\n校准2022，2023最终方向检验最多2次。先完成P0；失败则修工程，不以失败推断策略无效。组数按明确档位乘积，不按标题估算。正式L2使用严格逐年要求。\n',
 'open_questions.md': '# 未解问题\n\n相对年化误差在接近零收益时不稳定，同时记录绝对百分点差，但不得用它替代严格验收。\nL2A档位乘积240不是180；L2C乘积75不是60；止损6档×止盈3档为18不是12；全持有期1至10与所列8档冲突，待进入相应阶段前冻结解释。\n负结论仅限已穷举的有限空间，不能证明所有可能策略都无正期望。\n'} .items():
 p = journal / name
 if p.exists():
  raise ValueError('日志已存在，禁止覆盖预先登记内容')
 p.write_text(content, encoding='utf8')

events, manifest = read_events('reports/exploration-20261029/events')
frozen = read_json('reports/exploration-20261029/comparison/frozen.json')['candidates']
params = [x['params'] for x in frozen]
write_json(out/'frozen-p0.json', {'timestamp':timestamp,'params':params,'code_version':code_version(),
           'data_version':manifest['data_version'],'config_hash':digest(config()),'defects':DEFECTS})
dev = select_split(events, 'dev')
calendar = [d for d in manifest['calendar'] if '2016-01-01'<=d<='2022-12-31']
start = time.perf_counter()
fast = FastProxy(dev, calendar)
fast.prepare(sorted({p['entry_min_high_from_open_pct_chg'] for p in params}), sorted({p['stop_atr_k'] for p in params}))
preparation = time.perf_counter()-start
speed = []
for i,p in enumerate(params,1):
 start = time.perf_counter(); reference = evaluate(dev,p,calendar,diagnostic=True); old = time.perf_counter()-start
 start = time.perf_counter(); result = fast.run(p,diagnostic=True,equity_floor=None); new = time.perf_counter()-start
 same = reference['trades'] == result['trades']
 speed.append({'number':i,'reference_seconds':old,'numpy_seconds':new,'speedup':old/new,'trades_identical':same,
               'equity_identical': reference['equity_curve']==result['equity_curve']})
 print('speed',speed[-1],flush=True)
write_json(out/'p0_speedup.json',{'preparation_seconds':preparation,'rows':speed,'defects':DEFECTS,
           'passed':all(r['trades_identical'] and r['equity_identical'] and r['numpy_seconds']<.15 and r['speedup']>=15 for r in speed)})

settings = {**config(),'splits':{**config()['splits'],'dev':{'start':'2022-01-01','end':'2022-12-31'}}}
sample = select_split(events,'dev',settings)
cal = [d for d in manifest['calendar'] if '2022-01-01'<=d<='2022-12-31']
rows=[]
write_json(out/'validation_usage.json',{'year2023_batches_used':0,'limit':2,'calibration_year':2022,
           'prior_exploration_2023_already_viewed':True,'note':'旧探索查看历史保留；本轮校准不再次使用2023'})
for i,p in enumerate(params,1):
 proxy = evaluate(sample,p,cal,diagnostic=True)
 row={'number':i,'params':p,'proxy':proxy['metrics']}
 try:
  with patch('research.minute_eval.config',return_value=settings):
   minute=evaluate_minute(sample,p,manifest,'dev',diagnostic=True)
  write_json(out/f'calibration-2022-{i}.json',minute)
  a,b=proxy['metrics'],minute['metrics']
  row.update(minute=b,annual_relative_error=abs(a['annual_return']-b['annual_return'])/max(abs(b['annual_return']),1e-9),
             annual_absolute_pp=100*abs(a['annual_return']-b['annual_return']),
             count_relative_error=abs(a['trade_count']-b['trade_count'])/max(b['trade_count'],1))
  row['passed']=row['annual_relative_error']<.15 and row['count_relative_error']<.1
 except ValueError as e:
  row.update(error=str(e),passed=False)
 rows.append(row)
 write_json(out/'p0_calibration.json',{'year':2022,'rows':rows,'passed':all(r['passed'] for r in rows),
            'defects':DEFECTS,'diagnostic':True,'method':'等值复权持仓，非真实分红股数税费记账'})
 print('calibration',i,row,flush=True)
