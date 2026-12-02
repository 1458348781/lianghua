"""Cache equivalence and fixed-nominal calibration timing, before direct grid search."""
import sys
import time
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import config,read_json,read_events,select_split,write_json,code_version
from research.minute_eval import evaluate_minute,execution_parameters
from research.minute_subset_cache import MinuteSubsetCache
from research.p0_constants import DEFECTS

root=Path('reports/iter-v2')
frozen=read_json(root/'rank-calibration-2022/frozen.json')
params=frozen['params'][2]
settings={**config(),'splits':{**config()['splits'],'dev':{'start':'2022-01-01','end':'2022-12-31'}}}
events,manifest=read_events('reports/exploration-20261029/events')
events=select_split(events,'dev',settings)
cache=MinuteSubsetCache(root/'minute-cache-2022')
def aligned(*args,**kwargs):return {**execution_parameters(*args,**kwargs),'research_fixed_hold_exit':True}
def run(c):
 with patch('research.minute_eval.config',return_value=settings),patch('research.minute_eval.execution_parameters',side_effect=aligned):
  return evaluate_minute(events,params,manifest,'dev',diagnostic=True,equity_floor=None,
                         minute_cache=c,nominal_capital=config()['initial_cash'])
t=time.perf_counter();reference=run(None);reference_seconds=time.perf_counter()-t
t=time.perf_counter();cold=run(cache);cold_seconds=time.perf_counter()-t
times=[]
for _ in range(3):
 t=time.perf_counter();warm=run(cache);times.append(time.perf_counter()-t)
write_json(root/'minute-cache-benchmark.json',{'year':2022,'params':params,'reference_seconds':reference_seconds,
 'cold_seconds':cold_seconds,'warm_seconds':times,'trades_identical':reference['trades']==cold['trades']==warm['trades'],
 'equity_identical':reference['equity_curve']==cold['equity_curve']==warm['equity_curve'],
 'target_passed':max(times)<1.5,'code_version':code_version(),'defects':DEFECTS,
 'mode':'固定名义本金，无破产保护，仅校准；允许合成资金账户负现金，不模拟借贷成本，不作为可投策略业绩。'})
print(reference_seconds,cold_seconds,times,'identical',reference['trades']==warm['trades'],flush=True)
