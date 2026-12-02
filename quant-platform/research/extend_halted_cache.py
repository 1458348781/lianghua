"""Add diagnosed long-held stock dates to cache; no source quotes are fabricated."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from research.common import read_json,write_json,digest

cache=Path('reports/iter-v2/minute-cache-dev-2016-2022');m=read_json(cache/'manifest.json')
backup=cache/'manifest-before-holding-extension.json'
if backup.exists():raise ValueError('已扩展，不覆盖原缓存记录')
write_json(backup,m)
root=Path(m['source_root']);extensions=[]
for day in m['calendar']:
 if not '2016-05-06'<=day<='2016-06-28':continue
 symbol='300221.SZ'
 if symbol in m['universe'][day]:continue
 paths=[('minute',root/'2016'/(day.replace('-','')+'.parquet')),
        ('daily',root/'1d_price'/(day.replace('-','')+'.parquet'))]
 for kind,source in paths:
  target=cache/(day+'-'+kind+'.parquet')
  existing=pd.read_parquet(target)
  extra=pd.read_parquet(source,filters=[('code','in',[symbol])])
  if kind=='minute':extra=extra[['code','trade_time','date','open','high','low','close','vol','amount']]
  if not extra.empty:pd.concat([existing,extra],ignore_index=True).to_parquet(target,index=False)
 m['universe'][day].append(symbol);m['universe'][day].sort()
 extensions.append({'trade_date':day,'symbol':symbol})
m['holding_extensions']=extensions;m['cache_revision']=digest(extensions)
write_json(cache/'manifest.json',m)
print('extended stock-days',len(extensions))
