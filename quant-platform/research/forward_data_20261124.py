"""Read completed Sina sessions into an isolated continuation of the frozen price account."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
from datetime import date, datetime, time as wall_time
from functools import partial
import json
import threading
import time
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import akshare as ak

OUT=Path('reports/iter-v2/forward-data-20261124')
RAW=Path('D:/BaiduNetdiskDownload/lianghua/1d_price')
RECENT=Path('reports/iter-v2/long-horizon-2026-trial16')
META=Path('reports/iter-v2/factor-census/input_identity.json')
LOCAL=threading.local()
GLOBALS=ak.stock_zh_a_daily.__globals__


def fetch_symbol(code, through='2026-11-23'):
    prefix=code[-2:].lower()+code[:6]
    if not hasattr(LOCAL,'js'):
        LOCAL.js=GLOBALS['py_mini_racer'].MiniRacer()
        LOCAL.js.eval(GLOBALS['hk_js_decode'])
        LOCAL.js.eval("function recent(src,through){const x=d(src);return [x.length, x.length?x[x.length-1].date.toISOString().slice(0,10):null, x.filter(b=>b.date.toISOString().slice(0,10)>='2026-10-28' && b.date.toISOString().slice(0,10)<=through)];}")
        LOCAL.client=requests.Session()
    url=GLOBALS['zh_sina_a_stock_hist_url'].format(prefix)
    error=''
    for attempt in range(2):
        try:
            response=LOCAL.client.get(url,timeout=(5,10),headers={'User-Agent':'Mozilla/5.0','Referer':'https://finance.sina.com.cn'})
            response.raise_for_status()
            encoded=response.text.split('=',1)[1].split(';')[0].strip().strip('"')
            n,last,rows=LOCAL.js.call('recent',encoded,through)
            return code,n,last,rows,''
        except (ValueError,IndexError,requests.RequestException,RuntimeError) as exc:
            error=str(exc)[:130]
            if '404' in error:break
            time.sleep(.4)
        except Exception as exc:
            error=str(exc)[:130]
            break
    return code,None,None,[],error


def main(through, out):
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    if not date(2026,10,30)<=through<=date(2026,12,31) or through.weekday()>=5:
        raise ValueError('日期不在已核2026年10月30日至12月31日交易日历内')
    if through>now.date() or (through==now.date() and now.time()<wall_time(15,0)):
        raise ValueError(f'{through} 尚未收盘，未下载或写入行情')
    through=through.isoformat()
    if out.resolve()==OUT.resolve() and through!='2026-11-23':
        raise ValueError('既有11月23日行情已封存，请为新观察日指定独立目录')
    receipt=out/'coverage.json'
    if receipt.is_file():
        previous=json.loads(receipt.read_text(encoding='utf-8'))
        if previous['cutoff']!=through or previous['provider_errors'] or previous['unanchored_count']:
            raise ValueError('既有目录的日期或验收状态不同，请使用独立新目录')
        print('已存在该日行情覆盖清单，保留原件',receipt)
        return
    context=out/'acquisition-context.json'
    if out.exists() and any(out.iterdir()) and not context.exists():
        raise ValueError('目录已含其他来源的文件，请使用独立新目录')
    out.mkdir(parents=True,exist_ok=True)
    if context.is_file():
        if json.loads(context.read_text(encoding='utf-8'))['through']!=through:
            raise ValueError('临时下载目录的截止日期不同')
    else:
        with context.open('x',encoding='utf-8') as stream:
            json.dump({'through':through,'source':GLOBALS['zh_sina_a_stock_hist_url']},stream)
    cache=out/'batches';cache.mkdir(exist_ok=True)
    symbols=json.loads(META.read_text(encoding='utf-8'))['symbols']
    with ThreadPoolExecutor(8) as pool:
        for i in range(0,len(symbols),100):
            marker=cache/f'{i:04d}.json'
            if marker.exists():continue
            results=list(pool.map(partial(fetch_symbol,through=through),symbols[i:i+100]))
            failures=[r[0] for r in results if r[-1]]
            if failures:
                raise ValueError(f'本批次行情查询失败，下次按原命令续跑 {failures}')
            tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(results,ensure_ascii=False),encoding='utf-8');tmp.replace(marker)
            if i%400==0:print('frozen pool',i+len(results),'/',len(symbols),flush=True)
    meta=json.loads((RECENT/'daily-ready.json').read_text(encoding='utf-8'))
    # Carry exactly the source account's latest per-security raw factor across the seam.
    # This reproduces its price-account convention. No claim of corporate-action-complete total return.
    anchor={}
    for iso in reversed(meta['dates']):
        old=pd.read_parquet(RAW/(iso.replace('-','')+'.parquet'),columns=['code','close','adj_factor'])
        for r in old.itertuples():anchor.setdefault(r.code,(float(r.close),float(r.adj_factor)))
    last=pd.read_parquet(RAW/'20261029.parquet').set_index('code')
    m=np.load(RECENT/'cache/amount.npy',mmap_mode='r')
    possible=np.isfinite(m[-19:]).all(axis=0)
    rows=[];coverage=[];seams=[];unknown=[]
    for mark in sorted(cache.glob('*.json')):
        for code,n,end,recent,error in json.loads(mark.read_text(encoding='utf-8')):
            i=symbols.index(code);last_close,af=anchor.get(code,(np.nan,np.nan));ds=[r['date'][:10] for r in recent]
            coverage.append({'code':code,'history_bars':n,'provider_last':end,'has_1030':'2026-10-30' in ds,'error':error,'could_have_20_complete_amounts':bool(possible[i])})
            for r in recent:
                day=r['date'][:10]
                if day=='2026-10-29' and code in last.index:
                    a=last.loc[code]
                    seams.append({'code':code,**{k:abs(float(r[k])-float(a['vol' if k=='volume' else k])) for k in ['open','high','low','close','volume','amount']}})
                if day<='2026-10-29':continue
                c=float(r['close']);volume=float(r.get('volume',0));amount=float(r.get('amount',0))
                if not np.isfinite(af) or not np.isfinite(last_close) or last_close<=0:
                    unknown.append({'code':code,'date':day,'reason':'no current frozen adjustment anchor'});continue
                rows.append({'code':code,'date':day.replace('-',''),'open':r['open'],'high':r['high'],'low':r['low'],'close':c,'pre_close':last_close,'change':c-last_close,'pct_chg':c/last_close-1,'vol':volume,'amount':amount,'adj_factor':af,'vwap':amount/volume if volume>0 else c});last_close=c
    if not rows or through.replace('-','') not in {row['date'] for row in rows}:
        raise ValueError(f'行情源尚未返回 {through} 的完整交易日，请在盘后数据就绪时使用独立目录重取')
    df=pd.DataFrame(rows).sort_values(['date','code']);assert not df.duplicated(['date','code']).any()
    g=pd.DataFrame(coverage);s=pd.DataFrame(seams)
    g.to_csv(out/'provider-coverage.csv',index=False);s.to_csv(out/'seam-differences.csv',index=False);pd.DataFrame(unknown).to_csv(out/'unanchored.csv',index=False)
    for day,z in df.groupby('date'):
        p=out/(day+'.parquet');tmp=p.with_suffix('.tmp');z.to_parquet(tmp,index=False);tmp.replace(p)
    info={'raw_source':GLOBALS['zh_sina_a_stock_hist_url'],'frozen_universe':len(symbols),'provider_errors':int(g.error.astype(bool).sum()),'errors_potential_eligible':g.loc[g.error.astype(bool)&g.could_have_20_complete_amounts,'code'].tolist(),'overlap_1029':len(s),'max_overlap_diff':s.drop(columns='code').max().to_dict(),'rows_by_day':df.groupby('date').size().to_dict(),'unanchored_count':len(unknown),'new_adjustment':'frozen account fixed raw factor anchor, not verified total return','cutoff':'2026-11-23','no_zero_fill_for_missing_raw':True}
    info['cutoff']=through
    temp_receipt=receipt.with_suffix('.tmp')
    temp_receipt.write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    temp_receipt.replace(receipt)
    print(info,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through',type=date.fromisoformat,default=date(2026,11,23))
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    try:
        main(args.through,args.output_dir)
    except (ValueError,FileExistsError) as exc:
        parser.exit(2,str(exc)+'\n')
