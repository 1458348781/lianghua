"""Versioned daily candidate/possible-holding subsets; never silently fall back to source."""
import argparse
import sys
from collections import OrderedDict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from research.common import read_events,write_json,read_json,source_version
from research.p0_constants import DEFECTS


def build(events_path,out,start,end):
    events,manifest=read_events(events_path)
    out=Path(out)
    if (out/'manifest.json').exists():raise ValueError('缓存已完成，请复用或选择新目录')
    root=Path(manifest['root'])
    calendar=[d for d in manifest['calendar'] if start<=d<=end]
    index={d:i for i,d in enumerate(calendar)}
    by_day={d:set() for d in calendar}
    for row in events.loc[events['t2_date'].between(start,end),['symbol','t1_date','t2_date']].to_dict('records'):
        i=index[row['t2_date']]
        # Full parameter-independent entry/hold window; longer suspended holdings cause explicit miss.
        for day in calendar[max(0,i-1):i+16]:by_day[day].add(row['symbol'])
    paths=[];counts={};universe={}
    out.mkdir(parents=True,exist_ok=True)
    for i,day in enumerate(calendar,1):
        symbols=sorted(by_day[day]);universe[day]=symbols
        minute=root/day[:4]/(day.replace('-','')+'.parquet')
        daily=root/'1d_price'/(day.replace('-','')+'.parquet')
        if not minute.exists() or not daily.exists():raise ValueError(f'缓存构建缺源文件: {day}')
        paths.extend([minute,daily])
        cols=['code','trade_time','date','open','high','low','close','vol','amount']
        frame=(pd.read_parquet(minute,columns=cols,filters=[('code','in',symbols)]) if symbols
               else pa.Table.from_batches([],schema=pq.read_schema(minute)).select(cols).to_pandas())
        frame.to_parquet(out/(day+'-minute.parquet'),index=False)
        df=(pd.read_parquet(daily,filters=[('code','in',symbols)]) if symbols
            else pa.Table.from_batches([],schema=pq.read_schema(daily)).to_pandas())
        df.to_parquet(out/(day+'-daily.parquet'),index=False)
        counts[day]=len(frame)
        if i==1 or i%50==0:print('cache',i,len(calendar),day,len(frame),flush=True)
    write_json(out/'manifest.json',{'calendar':calendar,'universe':universe,'rows':counts,
        'data_version':manifest['data_version'],'source_version':source_version(paths),'source_root':str(root),
        'coverage_window':'T+1 through T+2 plus15 sessions; explicit error if holdings exceed cached superset',
        'defects':DEFECTS})


class MinuteSubsetCache:
    def __init__(self,path):
        self.path=Path(path);self.manifest=read_json(self.path/'manifest.json');self.loaded=OrderedDict()
        self.day_limit=80
        self.decoded=OrderedDict()
        self.decode_limit=4096

    def _day(self,day,symbols):
        available=set(self.manifest['universe'].get(day,[]))
        missing=set(symbols)-available
        if missing:raise ValueError(f'{day}缓存缺持仓/候选，需扩展缓存，不回源: {sorted(missing)}')
        if day not in self.loaded:
            minutes=pq.read_table(self.path/(day+'-minute.parquet'))
            daily={r['code']:r for r in pd.read_parquet(self.path/(day+'-daily.parquet')).to_dict('records')}
            self.loaded[day]=(daily,minutes)
        self.loaded.move_to_end(day)
        while len(self.loaded)>self.day_limit:self.loaded.popitem(last=False)
        return self.loaded[day]

    def daily(self,day,symbols):
        daily,_=self._day(day,symbols)
        return [daily[s] for s in symbols if s in daily]

    def minute(self,day,symbols):
        _,minute=self._day(day,symbols)
        missing=[s for s in symbols if (day,s) not in self.decoded]
        if missing:
            records=minute.filter(pc.is_in(minute['code'],value_set=pa.array(missing))).to_pylist()
            grouped={s:[] for s in missing}
            for row in records:
                row['symbol']=row.pop('code');row['volume']=row.pop('vol');row.pop('date',None);row['trade_date']=day
                grouped[row['symbol']].append(row)
            for s,rows in grouped.items():self.decoded[(day,s)]=rows
        output=[]
        for s in symbols:
            key=(day,s);output.extend(self.decoded[key]);self.decoded.move_to_end(key)
        while len(self.decoded)>self.decode_limit:self.decoded.popitem(last=False)
        return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--events',default='reports/exploration-20261029/events')
    parser.add_argument('--out',required=True)
    parser.add_argument('--start',required=True)
    parser.add_argument('--end',required=True)
    a=parser.parse_args();build(a.events,a.out,a.start,a.end)
