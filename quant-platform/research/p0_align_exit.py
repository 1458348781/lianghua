"""Engineering comparison of explicitly fixed-hold research exit policy, 2022 only."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.common import config,read_events,select_split,read_json,write_json,code_version
from research.minute_eval import evaluate_minute,execution_parameters

p=Path('reports/iter-v2')
old=read_json(p/'p0_calibration_valuation_repair.json')
s={**config(),'splits':{**config()['splits'],'dev':{'start':'2022-01-01','end':'2022-12-31'}}}
events,manifest=read_events('reports/exploration-20261029/events')
events=select_split(events,'dev',s)
rows=[]
def aligned_parameters(*args,**kwargs):
    return {**execution_parameters(*args,**kwargs),'research_fixed_hold_exit':True}
for original in old['rows']:
    row={'number':original['number'],'params':original['params'],'proxy':original['proxy']}
    try:
        with patch('research.minute_eval.config',return_value=s),patch('research.minute_eval.execution_parameters',side_effect=aligned_parameters):
            result=evaluate_minute(events,row['params'],manifest,'dev',diagnostic=True)
        result.update(diagnostic=True,corporate_action_method='synthetic equivalent units, not real distributions',code_version=code_version())
        write_json(p/f"calibration-2022-{row['number']}-aligned-exit.json",result)
        a,b=row['proxy'],result['metrics']
        row.update(minute=b,annual_relative_error=abs(a['annual_return']-b['annual_return'])/max(abs(b['annual_return']),1e-9),
                   annual_absolute_pp=100*abs(a['annual_return']-b['annual_return']),
                   count_relative_error=abs(a['trade_count']-b['trade_count'])/max(b['trade_count'],1))
        row['passed']=row['annual_relative_error']<.15 and row['count_relative_error']<.1
    except ValueError as error:
        row.update(error=str(error),passed=False)
    rows.append(row)
    write_json(p/'p0_calibration_aligned_exit.json',{'year':2022,'rows':rows,'passed':all(r['passed'] for r in rows),'defects':old['defects'],'code_version':code_version()})
    print(row['number'],row.get('annual_absolute_pp'),row.get('count_relative_error'),row['passed'],flush=True)
