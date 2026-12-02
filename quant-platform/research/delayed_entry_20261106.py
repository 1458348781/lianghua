"""R56: one fixed 10:00 purchase quote, historical same-clock capacity only."""
from __future__ import annotations
import argparse,hashlib,sys,time
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from research.common import read_json,write_json,digest
from research.target_return_research import load_execution,simulate
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.dip_execution_research import execution_cache
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/delayed-entry-20261106')
DATA=Path('D:/BaiduNetdiskDownload/lianghua')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R56','hypothesis':'original closingrank paid atopening may suffer openingtransientprice/volumeconditions; delaynewbuys toexact10:00 while preservingprior-selectedstocks andsamefee mayreduceentrycost andlefttail',
      'prediction_before_reading_quotes':'development2018..2022all20phase medianCAGR>=90%existing09:30minutecappedcontrol ANDmedianDDimprovement>=2pp;also retain>=90%originaldailybaseline phase-medianCAGR for adoption. FullhistoricalCAGR>=22.5%andDD<=20 plusphase/cost/chronologicalevidence remains unproven,notguaranteed.',
      'arms':['originaldaily09:30pricecontrol','existingDIPcontinuouscache09:30minuteprice-and-historicalcapacitycontrol','newexact10:00OPENpurchase'],
      'fixed_strategy':'originalR41trial16model/ranks/top10candidatequeue,N10,20dayrebalance,100kcash,buffer4,notopup,noATRorCPPI;ALLsellsremainoriginaldailyopen basedonpriorclosesignals;newstockcannotresellsameday',
      'entry':'newBUYat10:00barOPEN+originalslip;exactclockrequired,no searchingnextfavorablebar;currentbarvol>0 onlynecessaryavailabilitycheck,neverusedtosize. HIGH/LOW/CLOSEnot usedorread toselectprice. Same original±4%gapbandappliedtoactualfilltimequote againstcurrentofficialpreclose,so comparison isnotpureprice-only.',
      'known_quality':'09:30minuteOPENmustagreetodailyofficialopen withinmax(.011,.001*dailyopen),knowablebefore10:00;nofull-dayclose/barcountfilter',
      'capacity':'rawshares<=5%meanprevious20MARKETdays10:00barvolume,missingvolume0,divisor20;current/futurebarvolumeNOTinsizing;alsooriginal.5%prior20dailyshareANDamount,cashand100sharelots. Matchingprintedvoldoesnotproveactualqueuefill.',
      'io_only_mask':'planned[t]=immutableoriginalmodel orders[t-1,:10]. Forread dayd, unionplanned[d:d+21]onlytoavoidfull-universeIO. Forcandidate ondayt,eachk in[max0,t-20..t]includesit because t<=k+20. Futurequeue membership ONLYdetermineswhichpastcolumnsare read;eligibility/order/sizing neverdepends onfuturenamepresence. Exhaustivecoverageproofsaved.',
      'coverage':'extract2016..2025onlyalloriginalmarketcalendarfiles,root/year/YYYYMMDD.parquet;two-threadreads,exact09:30and10:00bars. 2016/17warmupmostlyemptycandidatequeuesbutbeforeany2018candidateallprior20volumecellscovered. No2026minuteextensionorclaims;all2026entryarraysNaN/cap0,execute rejects2026.',
      'validation':'parent willrunlimitedhistorical3-arm comparator,base/cost2/minfee,developmentlockbeforepost2022,all20phases,trade/quote/capacityaudits;thismoduleextractsonlyanddoesnotcomputestrategyoutcomesorselectnewtimewindows',
      'stop':'one10:00clockonly,no10:05/10:30/afternoon/windowsearchafteroutcome;no riskmodelcascade. 09:30controlreusespreviouslystoredquotes,makescapacity effect visible.',
      'overfit':'thisisnewexecutionhypothesisonalreadyusedhistoricaldata,notfullminuteengineornovelindependentholdout;modelarchitecturerankalreadyhistoricallyselected',
      'seed':20261030,'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'defects':DEFECTS,
      'data_version_daily_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],
      'original_order_file':str(BASE/'h20/cache/orders.npy'),'original_order_sha256':file_hash(BASE/'h20/cache/orders.npy'),
      'existing09_30_cache':str(execution_cache()),'continuous_cache_repair_sha256':file_hash(execution_cache()/'repair.json'),
      'code_sha256_at_registration':file_hash(__file__)}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R56 · {now}\n假设：{spec["hypothesis"]}\n预测（读取新分钟报价前）：{spec["prediction_before_reading_quotes"]}\n改动：新买固定延至10:00 OPEN，卖出仍原开盘；原日线／原09:30分钟容量控制并列；只这一时点，先缓存和因果容量校验，不根据收益选择窗口。2026不参与。\n')


def planned_orders(orders):
    orders=np.asarray(orders);D=orders.shape[0];planned=np.full((D,10),-1,dtype='int16')
    planned[1:]=orders[:-1,:10]
    return planned


def io_stock_ids(planned,day):
    ids=np.unique(np.asarray(planned)[day:min(len(planned),day+21)].ravel())
    return ids[ids>=0].astype(int)


def verify_io_coverage(planned):
    masks=[set(io_stock_ids(planned,d).tolist()) for d in range(len(planned))];checks=0
    for t,row in enumerate(planned):
        for sid in set(int(s) for s in row if s>=0):
            for day in range(max(0,t-20),t+1):
                if sid not in masks[day]:raise AssertionError((t,sid,day))
                checks+=1
    return {'candidate_day_previous20_marketday_cells_checked':checks,'all_required_cells_covered':True,'current_and_history_membership_tested':True,'future_names_only_IO_not_strategy':True,'max_stock_ids_per_read':max(map(len,masks)) if masks else 0}


def day_quotes(frame,symbols,opening):
    """Read no high/low/close: only fixed-clock opening prints and share volumes."""
    frame=frame.drop_duplicates(['code','trade_time'],keep='last');N=len(symbols)
    ids=pd.Index(symbols).get_indexer(frame.code);clock=frame.trade_time.astype(str).str[-8:].to_numpy();op=frame.open.to_numpy(float);volume=frame.vol.to_numpy(float)
    first=np.full(N,np.nan);raw=np.full(N,np.nan,dtype='float32');vol10=np.zeros(N,dtype='float32')
    take=(ids>=0)&(clock=='09:30:00')&np.isfinite(op)&(op>0);first[ids[take]]=op[take]
    known=np.isfinite(first)&np.isfinite(opening)&(opening>0)&(np.abs(first-opening)<=np.maximum(.011,.001*opening))
    ten=(ids>=0)&(clock=='10:00:00');valid_volume=ten&np.isfinite(volume)&(volume>=0);vol10[ids[valid_volume]]=volume[valid_volume]
    available=ten&np.isfinite(op)&(op>0)&np.isfinite(volume)&(volume>0);available &= np.where(ids>=0,known[np.maximum(ids,0)],False)
    raw[ids[available]]=op[available]
    return raw,vol10,{'opening_matches':int(known.sum()),'opening_mismatches':int((np.isfinite(first)&~known).sum()),'ten_oclock_positive_volume_stocks':int((ten&np.isfinite(volume)&(volume>0)).sum()),'ten_oclock_quotes_available':int(np.isfinite(raw).sum()),'duplicate_code_time_rows':int(frame.duplicated(['code','trade_time']).sum())}


def previous20_caps(volume):
    """A row T cap uses exactly T-20..T-1, with missing volume zero and divisor20."""
    volume=np.where(np.isfinite(volume)&(volume>0),volume,0.).astype(float)
    cs=np.vstack([np.zeros((1,volume.shape[1])),np.cumsum(volume,axis=0)]);days=np.arange(len(volume));first=np.maximum(0,days-20)
    return ((cs[days]-cs[first])/20*.05).astype('float32')


def prepare():
    freeze();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.json').exists():return
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);D,N=a['open'].shape;symbols=meta['symbols'];orders=np.load(BASE/'h20/cache/orders.npy',mmap_mode='r');planned=planned_orders(orders);proof=verify_io_coverage(planned);write_json(OUT/'io-mask-proof.json',proof)
    np.save(cache/'planned-top10.npy',planned)
    prices=np.lib.format.open_memmap(cache/'raw-10.npy',mode='w+',dtype='float32',shape=(D,N));prices[:]=np.nan
    volumes=np.lib.format.open_memmap(cache/'vol-10.npy',mode='w+',dtype='float32',shape=(D,N));volumes[:]=0
    caps=np.lib.format.open_memmap(cache/'cap-10.npy',mode='w+',dtype='float32',shape=(D,N));caps[:]=0
    ring=np.zeros((20,N),dtype='float32');total=np.zeros(N,dtype='float64');rows=[];begun=time.perf_counter()
    def worker(t):
        ids=io_stock_ids(planned,t);date=str(dates[t]);path=DATA/date[:4]/(date.replace('-','')+'.parquet');info={'day_index':t,'date':date,'source':str(path),'io_stock_count':len(ids),'planned_count_today':int(np.count_nonzero(planned[t]>=0)),'missing_source':not path.exists()}
        if path.exists():info.update(source_bytes=path.stat().st_size,source_mtime_ns=path.stat().st_mtime_ns)
        if not len(ids):return t,None,None,{**info,'skip_empty_IO_mask':True}
        if not path.exists():return t,None,None,{**info,'skip_empty_IO_mask':False}
        wanted=[symbols[i] for i in ids]
        # Old local sources use string YYYY-MM-DD HH:MM:SS; exact string filters
        # select clocks as well as codes. The extraction still validates suffixes.
        clock_values=[date+' 09:30:00',date+' 10:00:00']
        frame=pq.read_table(path,columns=['code','trade_time','open','vol'],filters=[('code','in',wanted),('trade_time','in',clock_values)],use_threads=False).to_pandas(use_threads=False)
        raw,vol,stats_=day_quotes(frame,symbols,a['raw_open'][t])
        info.update(skip_empty_IO_mask=False,selected_source_rows=len(frame),**stats_)
        return t,raw,vol,info
    with ThreadPoolExecutor(max_workers=2) as pool:
        for t,raw,volume,info in pool.map(worker,range(D)):
            # Cap is set BEFORE adding this day's observed volume into the ring.
            caps[t]=total/20*.05
            if raw is not None:prices[t]=raw
            total-=ring[t%20];ring[t%20]=0 if volume is None else volume;total+=ring[t%20]
            if volume is not None:volumes[t]=volume
            rows.append(info)
            if (t+1)%100==0:
                prices.flush();volumes.flush();caps.flush();pd.DataFrame(rows).to_csv(OUT/'source-coverage.csv',index=False,encoding='utf-8-sig');print('R56extract',t+1,'/',D,'seconds',round(time.perf_counter()-begun,1),flush=True)
    for array in [prices,volumes,caps]:array.flush()
    expected=previous20_caps(volumes);np.testing.assert_allclose(caps,expected,rtol=0,atol=.01)
    coverage=pd.DataFrame(rows);coverage.to_csv(OUT/'source-coverage.csv',index=False,encoding='utf-8-sig');availability=[]
    for t,stock in enumerate(planned):
        ids=stock[stock>=0]
        availability.append({'date':dates[t],'planned_candidates':len(ids),'ten_oclock_quotes':int(np.isfinite(prices[t,ids]).sum()),'within_history_cap_atleast100':int(((caps[t,ids]>=100)&np.isfinite(prices[t,ids])).sum())})
    av=pd.DataFrame(availability);av.to_csv(OUT/'planned-quote-coverage.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'historical_days':D,'symbols':N,'source_start':dates[0],'source_end':dates[-1],'elapsed_seconds':time.perf_counter()-begun,'workers':2,
      'selected_source_rows':int(coverage.selected_source_rows.fillna(0).sum()),'days_with_IO':int((coverage.io_stock_count>0).sum()),'missing_sources_for_required_IO':int(((coverage.io_stock_count>0)&coverage.missing_source).sum()),
      'planned_candidates':int(av.planned_candidates.sum()),'ten_oclock_quotes_for_planned_candidates':int(av.ten_oclock_quotes.sum()),'planned_candidates_with_100_share_historical_capacity':int(av.within_history_cap_atleast100.sum()),
      'previous20_capacity_reproduced_from_saved_volumes':True,'io_coverage_proof':proof,'source_coverage_sha256':file_hash(OUT/'source-coverage.csv'),'raw_quote_sha256':file_hash(cache/'raw-10.npy'),'historical_volume_sha256':file_hash(cache/'vol-10.npy'),'cap_sha256':file_hash(cache/'cap-10.npy'),
      'original_order_sha256_unchanged':file_hash(BASE/'h20/cache/orders.npy')==read_json(OUT/'frozen.json')['original_order_sha256'],'registered_spec_sha256':file_hash(OUT/'frozen.json'),'code_version_completion':file_hash(__file__),'no2026extraction':True,'no_strategy_returns_evaluated':True})


def configurations():
    return [{'trial_id':i,'mode':i,'name':name,'cash':100000,'slots':10,'period':20,'buffer':4} for i,name in enumerate(['原日线开盘对照','09:30分钟容量对照','10:00固定时点买入'])]


def install_models(a):
    status=read_json(OUT/'prepared.json');oldD=int(status['historical_days']);D,N=a['open'].shape;assert oldD<=D
    a['delayed_oldD']=oldD;a['delayed_entry']=[None]
    minute=execution_cache()
    opening=[np.load(minute/(name+'.npy'),mmap_mode='r')[0] for name in ['adjusted_prices','raw_prices','share_caps']]
    for source in opening:assert source.shape==(oldD,N)
    def extend(source,missing):
        value=np.full((D,N),missing,dtype='float32');value[:oldD]=source;return value
    a['delayed_entry'].append(tuple(extend(source,0. if j==2 else np.nan) for j,source in enumerate(opening)))
    raw=np.load(OUT/'cache/raw-10.npy',mmap_mode='r');cap=np.load(OUT/'cache/cap-10.npy',mmap_mode='r');ratio=np.divide(a['open'][:oldD],a['raw_open'][:oldD],out=np.full((oldD,N),np.nan,dtype='float32'),where=a['raw_open'][:oldD]>0)
    adjusted=raw*ratio;a['delayed_entry'].append((extend(adjusted,np.nan),extend(raw,np.nan),extend(cap,0.)))


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    oldD=int(a['delayed_oldD']);hi=oldD if hi is None else hi
    if hi>oldD or lo>=oldD:raise ValueError('R56 only has2016..2025 minute extraction;2026 execution is not validated')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False,entry_execution=a['delayed_entry'][p['mode']])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
