"""Repeat the frozen space-stratified diagnostic cohort without bankruptcy truncation."""
import sys
import time
from pathlib import Path
from datetime import datetime,timezone
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.common import config,read_events,select_split,read_json,write_json,digest,code_version
from research.minute_eval import evaluate_minute,execution_parameters
from research.minute_subset_cache import MinuteSubsetCache
from research.fast_proxy import FastProxy
from research.rank_calibration import matched_returns,correlation
from research.ledger import Ledger
from research.p0_constants import DEFECTS

out=Path('reports/iter-v2/fixed-nominal-calibration-2022')
if (out/'frozen.json').exists():raise ValueError('已有冻结记录，不得覆盖')
original=read_json('reports/iter-v2/rank-calibration-2022/frozen.json')
params=original['params']
write_json(out/'frozen.json',{'params':params,'timestamp':datetime.now(timezone.utc).isoformat(),
 'source':'previous space-stratified cohort; no parameter reselection',
 'nominal_capital':config()['initial_cash'],'equity_floor':None,'defects':DEFECTS,
 'mode':'固定名义本金盈亏账户，允许负现金，不模拟借贷；仅作校准，不作可投收益评价',
 'W3_note':'2022曾用于引擎校准，仅对照，不参与选参','code_version':code_version()})
settings={**config(),'splits':{**config()['splits'],'dev':{'start':'2022-01-01','end':'2022-12-31'}}}
events,manifest=read_events('reports/exploration-20261029/events');events=select_split(events,'dev',settings)
calendar=[d for d in manifest['calendar'] if '2022-01-01'<=d<='2022-12-31']
fast=FastProxy(events,calendar);fast.prepare(sorted({p['entry_min_high_from_open_pct_chg'] for p in params}),sorted({p['stop_atr_k'] for p in params}))
cache=MinuteSubsetCache('reports/iter-v2/minute-cache-2022');ledger=Ledger(out/'ledger.sqlite');rows=[]
def aligned(*a,**kw):return {**execution_parameters(*a,**kw),'research_fixed_hold_exit':True}
for i,p in enumerate(params,1):
 a=fast.run(p,diagnostic=True,equity_floor=None,nominal_capital=config()['initial_cash'])
 t=time.perf_counter()
 with patch('research.minute_eval.config',return_value=settings),patch('research.minute_eval.execution_parameters',side_effect=aligned):
  b=evaluate_minute(events,p,manifest,'dev',diagnostic=True,equity_floor=None,minute_cache=cache,nominal_capital=config()['initial_cash'])
 elapsed=time.perf_counter()-t
 for engine,result in [('proxy',a),('minute',b)]:
  result.update(calibration_only=True,nominal_capital=config()['initial_cash'],equity_floor=None,defects=DEFECTS)
  write_json(out/f'{i}-{engine}.json',result)
  ledger.record(p,'calibration_2022','P0-fixed-nominal-'+engine,manifest['data_version'],digest(settings),result,
                diagnostics={'round':'P0','direction':'D1','W3_note':'2022曾用于引擎校准，仅对照，不参与选参','defects':DEFECTS})
 x,y=matched_returns(a),matched_returns(b);common=sorted(set(x)&set(y))
 row={'number':i,'params':p,'proxy_n':len(x),'minute_n':len(y),'paired_n':len(common),
      'paired_spearman':correlation([x[k] for k in common],[y[k] for k in common],True),
      'count_error':abs(len(x)-len(y))/max(len(y),1),'proxy_mean':float(np.mean(list(x.values()))),
      'minute_mean':float(np.mean(list(y.values()))),'proxy_match_coverage':len(common)/max(len(x),1),
      'minute_match_coverage':len(common)/max(len(y),1),'minute_seconds':elapsed,
      'proxy_annual':a['metrics']['annual_return'],'minute_annual':b['metrics']['annual_return']}
 row['bias']=row['minute_mean']-row['proxy_mean'];rows.append(row)
 write_json(out/'progress.json',{'rows':rows,'defects':DEFECTS});print(row,flush=True)
rank=correlation([r['proxy_mean'] for r in rows],[r['minute_mean'] for r in rows],True)
pos=correlation([r['bias'] for r in rows],[p['max_positions'] for p in params])
hold=correlation([r['bias'] for r in rows],[p['hold_days'] for p in params])
checks={'counts':all(r['count_error']<.1 for r in rows),'paired_spearman':all(r['paired_spearman'] is not None and r['paired_spearman']>.8 for r in rows),
 'rank':rank is not None and rank>=.8,'bias_positions':pos is not None and abs(pos)<.3,'bias_hold':hold is not None and abs(hold)<.3}
write_json(out/'report.json',{'rows':rows,'rank_spearman':rank,'bias_positions_pearson':pos,'bias_hold_pearson':hold,
 'checks':checks,'passed':all(checks.values()),'defects':DEFECTS,'W3_note':'2022曾用于引擎校准，仅对照，不参与选参'})
print('ranking',rank,'bias',pos,hold,'checks',checks,flush=True)
