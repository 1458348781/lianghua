"""Audit actual candidate-day coverage without silently removing missing stocks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from research.common import read_events,select_split,write_json,read_json
from research.eval_fast import select_events
from research.p0_constants import DEFECTS

root=Path('reports/iter-v2');cache=root/'minute-cache-dev-2016-2022'
events,manifest=read_events('reports/exploration-20261029/events');events=select_split(events,'dev')
fixed=dict(amount_pct60_min=0,day2_min_pct_chg=-100,day2_max_pct_chg=100,
           entry_min_open_gap_pct_chg=1.55,entry_max_open_gap_pct_chg=4.1)
events=select_events(events,fixed,diagnostic=True)
missing=[];years={};counts={}
for i,(day,group) in enumerate(events.groupby('t2_date'),1):
    rows=pd.read_parquet(cache/(day+'-minute.parquet'),columns=['code','trade_time'])
    available=rows.groupby('code')['trade_time'].agg(['count','min','max'])
    y=day[:4];stats=years.setdefault(y,{'candidate_stock_days':0,'absent_stock_days':0,'short_stock_days':0})
    for symbol in sorted(set(group.symbol)):
        stats['candidate_stock_days']+=1
        if symbol not in available.index:
            stats['absent_stock_days']+=1
            missing.append(dict(symbol=symbol,trade_date=day,rows=0,reason='absent'))
            counts[symbol]=counts.get(symbol,0)+1
        elif available.loc[symbol,'count']<230 or str(available.loc[symbol,'min'])[11:16]>'09:35' or str(available.loc[symbol,'max'])[11:16]<'14:55':
            stats['short_stock_days']+=1
            missing.append(dict(symbol=symbol,trade_date=day,rows=int(available.loc[symbol,'count']),reason='short_session'))
    if i%200==0:print(i,day,'missing',len(missing),flush=True)
for year,stats in years.items():stats['complete_ratio']=1-(stats['absent_stock_days']+stats['short_stock_days'])/stats['candidate_stock_days']
out=root/'candidate-minute-audit';out.mkdir(exist_ok=True)
pd.DataFrame(missing).to_csv(out/'missing-stock-days.csv',index=False,encoding='utf-8-sig')
write_json(out/'report.json',{'scope':'common T+2 filtered candidates only; not all possible holdings or all future grid cohorts',
 'years':years,'missing_stock_days':len(missing),'missing_by_symbol':dict(sorted(counts.items(),key=lambda x:-x[1])),
 'data_version':manifest['data_version'],'defects':DEFECTS,'exclusions_applied':False})
print(years,flush=True)
