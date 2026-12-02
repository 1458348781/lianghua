"""Complete remaining cached history for holdings diagnosed by explicit cache misses."""
import sys
import re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from research.common import read_json,write_json,digest

cache=Path('reports/iter-v2/minute-cache-dev-2016-2022');m=read_json(cache/'manifest.json')
progress=read_json('reports/iter-v2/phase1-covered-holding-aware/progress.json')
requests={}
for r in progress['rows']:
 error=r.get('error','')
 if '缓存缺持仓' not in error:continue
 for symbol in re.findall(r'\d{6}\.(?:SZ|SH|BJ)',error):
  requests[symbol]=min(requests.get(symbol,error[:10]),error[:10])
write_json(cache/'long-holding-backfill-plan.json',{'requests':requests,'method':'known holdings from explicit misses; cache all remaining dates, never future-based strategy filtering'})
root=Path(m['source_root']);added=[]
for i,day in enumerate(m['calendar'],1):
 extra=[s for s,start in requests.items() if day>=start and s not in m['universe'][day]]
 if not extra:continue
 for kind,source in [('minute',root/day[:4]/(day.replace('-','')+'.parquet')),('daily',root/'1d_price'/(day.replace('-','')+'.parquet'))]:
  target=cache/(day+'-'+kind+'.parquet');old=pd.read_parquet(target)
  cols=['code','trade_time','date','open','high','low','close','vol','amount'] if kind=='minute' else None
  new=pd.read_parquet(source,columns=cols,filters=[('code','in',extra)])
  if not new.empty:pd.concat([old,new],ignore_index=True).to_parquet(target,index=False)
 m['universe'][day]=sorted(set(m['universe'][day])|set(extra))
 added.extend({'trade_date':day,'symbol':s} for s in extra)
 if i%100==0:print('holding cache',i,day,'added',len(added),flush=True)
m['long_holding_extensions']=added;m['cache_revision']=digest([m.get('holding_extensions',[]),added])
write_json(cache/'manifest.json',m)
print('finished',len(added),flush=True)
