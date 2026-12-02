"""R31: next-bar market entry after a predeclared dip, with historical minute capacity."""
from __future__ import annotations
import argparse,itertools,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from research.common import write_json
from research.target_return_research import simulate,load_execution
from research.nonlinear_factor_research import OUT as BASE
from research.adaptive_window_research import OUT as ROLL
from research.bounded_grid import run_grid
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/dip-execution')
DATA=Path('D:/BaiduNetdiskDownload/lianghua')
CLOCK=[str(x.time()) for x in pd.date_range('2000-01-01 09:30',periods=121,freq='min')]+[str(x.time()) for x in pd.date_range('2000-01-01 13:00',periods=121,freq='min')]


def continuous_clock_mask(times):
    return ((times>=0)&(times<CLOCK.index('11:30:00')))|((times>=CLOCK.index('13:00:00'))&(times<CLOCK.index('14:57:00')))


def execution_cache():
    return OUT/'continuous-cache'


def repair_session_cache():
    cache=execution_cache();cache.mkdir(exist_ok=False);source=OUT/'cache';times=np.load(source/'times.npy',mmap_mode='r');valid=continuous_clock_mask(times)
    for name in ['raw_prices','adjusted_prices','share_caps','times']:
        old=np.load(source/(name+'.npy'),mmap_mode='r');new=np.lib.format.open_memmap(cache/(name+'.npy'),mode='w+',dtype=old.dtype,shape=old.shape)
        missing=-1 if name=='times' else 0. if name=='share_caps' else np.nan
        new[:]=np.where(valid,old,missing);new.flush()
    write_json(cache/'repair.json',{'complete':True,'excluded_quote_cells':int(((times>=0)&~valid).sum()),'rule':'clock in[09:30,11:30) or[13:00,14:57);uniformconservativecrossyearproxy,no closingauctionmarketfill','old_cache_preserved':True})


def day_quotes(frame,symbols,pre,opening):
    """Choose fills by chronological trigger then next observed bar, never today's low price."""
    N=len(symbols);frame=frame.drop_duplicates(['code','trade_time'],keep='last')
    ids=pd.Index(symbols).get_indexer(frame.code);clock=pd.Index(CLOCK).get_indexer(frame.trade_time.str[-8:])
    op=frame.open.to_numpy(float);low=frame.low.to_numpy(float);volume=frame.vol.to_numpy(float)
    valid=(ids>=0)&(clock>=0)&np.isfinite(op)&(op>0)&np.isfinite(low)&(low>0)&np.isfinite(volume)&(volume>=0)
    ids=ids[valid];clock=clock[valid];op=op[valid];low=low[valid];volume=volume[valid]
    order=np.lexsort((clock,ids));ids=ids[order];clock=clock[order];op=op[order];low=low[order];volume=volume[order]
    volmatrix=np.zeros((len(CLOCK),N),dtype='float32');volmatrix[clock,ids]=volume
    prices=np.full((3,N),np.nan,dtype='float32');times=np.full((3,N),-1,dtype='int16');first=np.full(N,np.nan)
    take=clock==0;first[ids[take]]=op[take]
    # Opening agreement is knowable before any dip order; no entry-day close/completeness filter.
    known=np.isfinite(first)&(opening>0)&(np.abs(first-opening)<=np.maximum(.011,.001*opening))
    atopen=take&(volume>0)&known[ids];prices[0,ids[atopen]]=op[atopen];times[0,ids[atopen]]=0
    for j,dip in enumerate([.01,.02],start=1):
        triggered=known[ids]&np.isfinite(pre[ids])&(pre[ids]>0)&(low<=pre[ids]*(1-dip))
        firstrow=np.full(N,len(ids),dtype=np.int64);np.minimum.at(firstrow,ids[triggered],np.flatnonzero(triggered))
        stock=np.flatnonzero(firstrow<len(ids)-1);nextrow=firstrow[stock]+1
        same=(ids[nextrow]==stock)&(clock[nextrow]>clock[firstrow[stock]])&(volume[nextrow]>0)
        stock=stock[same];nextrow=nextrow[same]
        prices[j,stock]=op[nextrow];times[j,stock]=clock[nextrow]
    return prices,times,volmatrix,{'opening_matches':int(known.sum()),'opening_mismatches':int((np.isfinite(first)&~known).sum()),'dip1_fills_available':int(np.isfinite(prices[1]).sum()),'dip2_fills_available':int(np.isfinite(prices[2]).sum())}


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='固定回落触发可能降低买入成本、减少涨后追买，但容易买到继续下跌的股票且损失未触发机会；分钟量能限制还会降低实际仓位。'
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R31','hypothesis':'an unchanged closingrank may be tradable more favorably after a nextdaydip ratherthan payingopeningprice;testpricepaidand missedopportunities withcausalminuteevents',
      'prediction':prediction,'signal':'unchangedR6expanding/R17rolling3 forecasts,topNdecidedatpriorclose,no limitupeventfamily',
      'execution_modes':['originaldailyopencontrol','09:30openwithhistoricalsameclockcap','dip1%thenNEXTobservedminuteopen','dip2%thenNEXTobservedminuteopen'],
      'trigger':'minute low<=currentdayofficialpreclose*(1-dip),only after barcompleted;nextbaropen+original0.1%slip;notlowprice/triggerprice fill;lastbartriggerunfilled;zero-volume nextbarunfilled rather than search favorablefuturequote',
      'chronology':'sellsremainnextdayopening frompriorclose signals;plannedtopN buyorders processedactualfillclockascending,stablepriorrankties;no backfill lower-ranked name whenuntriggered;same-day newlyboughtnever sold',
      'capacity':'min(original .5% prior20dailysharevolume,5% previous20marketdays sameclockbarsharevolume);missingbarvolume zero;no currentdaybarvolumeused tosize;cash wholelots andamountcap unchanged',
      'dataquality':'opening09:30mustmatchdailyopen withinmax(.011,.1%);knownatopening;no dayclose/count200futurefilter;zeros in actualnextbar volume imply nofill,not fullcapacitycertification',
      'space':'4executionmodes×2forecasts×N5/10/30×period5/20×cash100k/1m×ATRoff/3=192;buffer4,95%,otherfills/fees unchanged',
      'configs':192,'cumulative_conservative_scenarios':5170,'range':['2018-01-01','2025-12-31'],
      'stop':'no otherdipthresholds/window/fillassumptions afterresult','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R31 · {now}\n假设：固定信号回落后再执行可能降低追价损耗。\n预测（运行前）：{prediction}\n改动：只改买入执行，1%／2%触发后下一分钟开盘，实际顺序执行，历史同分钟容量；开盘对照单列容量影响。192行，结果待运行。\n')


def extract():
    meta,a=load_execution();dates=meta['calendar'][meta['start']:];D,N=a['open'].shape;cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    prices=np.lib.format.open_memmap(cache/'raw_prices.npy',mode='w+',dtype='float32',shape=(3,D,N));prices[:]=np.nan
    times=np.lib.format.open_memmap(cache/'times.npy',mode='w+',dtype='int16',shape=(3,D,N));times[:]=-1
    caps=np.lib.format.open_memmap(cache/'share_caps.npy',mode='w+',dtype='float32',shape=(3,D,N));caps[:]=0
    ring=np.zeros((20,len(CLOCK),N),dtype='float32');total=np.zeros((len(CLOCK),N),dtype='float64');rows=[];begun=time.perf_counter()
    def work(t):
        date=dates[t];path=DATA/date[:4]/(date.replace('-','')+'.parquet')
        if not path.exists():return t,None,None,None,{'date':date,'missing':True}
        frame=pq.read_table(path,columns=['code','trade_time','open','low','vol'],use_threads=False).to_pandas(use_threads=False)
        p,q,v,info=day_quotes(frame,meta['symbols'],a['pre_close'][t],a['raw_open'][t]);return t,p,q,v,{'date':date,'missing':False,**info}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for t,p,q,v,info in pool.map(work,range(D)):
            if p is not None:
                prices[:,t]=p;times[:,t]=q
                for mode in range(3):
                    ids=np.flatnonzero(q[mode]>=0);caps[mode,t,ids]=total[q[mode,ids],ids]/20*.05
            total-=ring[t%20]
            if v is None:ring[t%20]=0
            else:ring[t%20]=v;total+=v
            rows.append(info)
            if (t+1)%100==0:
                pd.DataFrame(rows).to_csv(OUT/'source-coverage.csv',index=False,encoding='utf-8-sig');print('R31extract',t+1,'/',D,'sec',round(time.perf_counter()-begun,1),flush=True)
    for z in [prices,times,caps]:z.flush()
    pd.DataFrame(rows).to_csv(OUT/'source-coverage.csv',index=False,encoding='utf-8-sig');write_json(OUT/'extracted.json',{'complete':True,'days':D,'seconds':time.perf_counter()-begun})


def source(model):return BASE/'cache' if model==0 else ROLL/'rolling/cache'


def prepare():
    if not (OUT/'extracted.json').exists():extract()
    meta,a=load_execution();D,N=a['open'].shape;cache=OUT/'cache';raw=np.load(cache/'raw_prices.npy',mmap_mode='r');times=np.load(cache/'times.npy',mmap_mode='r')
    adjusted=np.lib.format.open_memmap(cache/'adjusted_prices.npy',mode='w+',dtype='float32',shape=raw.shape)
    af=np.divide(a['open'],a['raw_open'],out=np.full_like(a['open'],np.nan),where=a['raw_open']>0);adjusted[:]=raw*af[None,:,:];adjusted.flush()
    orders=np.full((2,3,3,D,60),-1,dtype='int16')
    for model in [0,1]:
        old=np.load(source(model)/'orders.npy',mmap_mode='r')
        for mode in range(3):
            for j,n in enumerate([5,10,30]):
                for s in range(D-1):
                    ids=old[s,:n];ids=ids[ids>=0];clock=times[mode,s+1,ids];key=np.where(clock>=0,clock,32767);seq=ids[np.argsort(key,kind='stable')];orders[model,mode,j,s,:len(seq)]=seq
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'execution_queue':'fixedsignal topN,actualtimeascending,no favorablefuturecandidatebackfill'})


def configurations():
    return [{'trial_id':i,'model':m,'mode':mode,'model_name':('rolling3' if m else 'expanding')+'-'+['dailyopen','minutecappedopen','dip1','dip2'][mode],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(mode,m,n,p,c,at) in enumerate(itertools.product(range(4),[0,1],[5,10,30],[5,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;folder=source(p['model']);rank=np.load(folder/'prediction-ranks.npy',mmap_mode='r');execution=None
    if p['mode']==0:orders=np.load(folder/'orders.npy',mmap_mode='r')
    else:
        mode=p['mode']-1;j=[5,10,30].index(p['slots']);cache=execution_cache();orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['model'],mode,j]
        execution=(np.load(cache/'adjusted_prices.npy',mmap_mode='r')[mode],np.load(cache/'raw_prices.npy',mmap_mode='r')[mode],np.load(cache/'share_caps.npy',mmap_mode='r')[mode])
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,0.,.2,False,None,None,None,0,0,None,execution)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    if not (execution_cache()/'repair.json').exists():repair_session_cache()
    run_grid(OUT,configurations(),execute,'R31',5170)


def audit(trades,p,a,out):
    """Audit buys at their actual intraday clocks; never compare dip fills to 09:30."""
    from research.target_return_validation import minute_audit
    if p['mode']==0:return minute_audit(trades,out=out)
    meta,_=load_execution();mode=p['mode']-1;times=np.load(execution_cache()/'times.npy',mmap_mode='r')[mode];caps=np.load(execution_cache()/'share_caps.npy',mmap_mode='r')[mode]
    buys=trades[trades.side>0].sort_values(['date','symbol']);chosen=buys.iloc[np.linspace(0,len(buys)-1,min(24,len(buys)),dtype=int)] if len(buys) else buys;rows=[]
    for r in chosen.itertuples():
        t,sid=int(r.day_index),int(r.symbol_index);clock=CLOCK[int(times[t,sid])];path=DATA/r.date[:4]/(r.date.replace('-','')+'.parquet')
        frame=pq.read_table(path,columns=['code','trade_time','open','vol'],filters=[('code','=',r.symbol)]).to_pandas();bar=frame[frame.trade_time.str.endswith(clock)].iloc[-1]
        rows.append({'date':r.date,'symbol':r.symbol,'clock':clock,'quantity':r.quantity,'modeled_fill':r.price,'bar_open':bar.open,
          'price_matches_open_plus_slip':abs(r.price-float(bar.open)*1.001)<.011,'historical_same_clock_share_cap':float(caps[t,sid]),'within_historical_cap':r.quantity<=caps[t,sid]+.01,
          'observed_bar_volume':float(bar.vol),'within5pct_observed_bar_volume_necessary_only':r.quantity<=float(bar.vol)*.05})
    f=pd.DataFrame(rows);f.to_csv(Path(out)/'actual-clock-minute-audit.csv',index=False,encoding='utf-8-sig')
    return {'buy_samples':len(f),'actual_clocks_used':True,'prices_matching_open_plus_slip':int(f.price_matches_open_plus_slip.sum()) if len(f) else 0,
      'within_prior_sameclock_cap':int(f.within_historical_cap.sum()) if len(f) else 0,'within_observed5pct_barvolume_necessary_only':int(f.within5pct_observed_bar_volume_necessary_only.sum()) if len(f) else 0,
      'auction_or_intrabar_capacity_certified':False,'note':'historicalcap controls order sizing;actualbarvol audited afterthefact,does not retroactively select trades;no queue reconstruction'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','extract','run']);args=parser.parse_args();{'freeze':freeze,'extract':extract,'run':run}[args.stage]()
