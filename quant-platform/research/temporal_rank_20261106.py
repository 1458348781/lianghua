"""R54: one fixed five-completed-signal-date average of existing percentile ranks."""
from __future__ import annotations
import argparse,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,read_json
from research.factor_census import cache_data
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.target_return_research import simulate
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/temporal-rank-20261106')
WINDOW=5


def smooth_ranks(raw_ranks):
    """Use only last five known market dates; keep today's eligibility exactly."""
    raw=np.asarray(raw_ranks);valid=raw<32767
    daily_count=valid.sum(axis=1)
    normalized=np.divide(raw,daily_count[:,None],out=np.full(raw.shape,np.nan,dtype='float64'),where=valid&(daily_count[:,None]>0))
    # Missing historical predictions remain missing; a newly eligible stock can use T alone.
    score=pd.DataFrame(normalized).rolling(WINDOW,min_periods=1).mean().to_numpy()
    count=pd.DataFrame(valid.astype('int8')).rolling(WINDOW,min_periods=1).sum().to_numpy(dtype='int8')
    rank=np.full(raw.shape,32767,dtype='int16');orders=np.full((len(raw),60),-1,dtype='int16')
    for t in range(len(raw)):
        ids=np.flatnonzero(valid[t]);seq=ids[np.argsort(score[t,ids],kind='stable')]
        rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
    np.testing.assert_array_equal(rank<32767,valid)
    return rank,orders,count,score


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R54','hypothesis':'existing daily stock rank fluctuations may add selection-date noise; a fixed weekly average of completed signal-date percentile ranks may retain persistent stock selection while avoiding single-date extreme choices',
      'prediction_before_running':'development2018..2022 all20offset candidate medianCAGR>=90%baseline ANDmedianDDimprovement>=2pp;otherwise fixedhypothesis unsupported. Full2018..2025CAGR>=22.5% AND DD<=20plusallphase/cost/chronologicalchecksrequired beforeadoption;not promised.',
      'source':'EXACT originalR41h20 annualpurged27feature forecasts plus previously frozenRECENT2026 ranks; no new fitting, factors, labels or outcomes',
      'rule':'for eachsignaldate T, rank/count amongrawvalidstocks (lowerbetter), arithmetic mean across last5 MARKETcalendar signal dates includingT, ignoring missingpast predictions; onlyCURRENT rawvalidstocks eligible; sameknownuniverse, no futureavailability filter; partial1..5date history allowed andcounted; sort ascending smoothedscore stable symboltie',
      'window':5,'aggregation':'arithmeticmean ONLY, fixedweekly5dates; no median/otherwindows/weights/gates afteroutcome','eligibility':'CURRENTrawrank<32767 only; predictionpoolassertedbitwiseidenticaltobaseline, no requiredfivecompleteobservations toexclude earlyeligible stocks',
      'execution':'twoarmsbaseline0/new1,100kcash,max10stocks,20dayreview/buycycle,buffer4,notopup,no risk overlay,originalcommission/tax/slippage,cash/T+1/capacity; no portfolio grid',
      'attribution':'signal-time smoothing is distinctfrom R15labelhorizonforecastaveraging,R17trainingwindows andR52deleted-yearcomponents; it is denoising existing predictions, not claimed new information',
      'validation':'parent fixedpairedframework all20developmentphaseslocksdecisionbeforepost2022returns,all20fullphases,cost1.5/2/3/minfee5,chronological2023..2025,fresh/carried2026noannualization,annualpast-onlyselector2021..2025thenbaselineifnone; futureperturbation/poolidentity/availablehistory tests',
      'stop_this_space':'one five-date mean candidate only; no alternativewindows/aggregation/weights/labels/portfolios afteroutcome; no combiningwithcontext/deleted-year/tailrisk torescue',
      'overfit':'allhistoricalyearsalreadycontaminated; underlying annualtrainingcutoffs unchanged, no cleanOOS claim; componentdatecount not independentalphas; frozenbeforeR52ensembleperformance isinspected',
      'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'seed':20261030,'defects':DEFECTS,
      'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],
      'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(OUT/'frozen.json',spec)


def prepare():
    freeze()
    if (OUT/'prepared.json').exists():return
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    meta,_=cache_data();ready=read_json(RECENT/'daily-ready.json');dates=np.array(meta['calendar'][meta['start']:]+ready['dates'])
    original=np.load(BASE/'h20/cache/prediction-ranks.npy',mmap_mode='r');recent=np.load(RECENT/'cache/ranks-2026.npy',mmap_mode='r');raw=np.concatenate([original,recent])
    rank,orders,count,score=smooth_ranks(raw)
    assert rank.shape==(len(dates),len(meta['symbols']))
    np.save(cache/'prediction-ranks.npy',rank);np.save(cache/'orders.npy',orders);np.save(cache/'history-observation-count.npy',count)
    daily=[]
    for t,date in enumerate(dates):
        ids=np.flatnonzero(raw[t]<32767);obs=count[t,ids]
        daily.append({'date':date,'raw_valid':len(ids),'smoothed_valid':int((rank[t]<32767).sum()),'one_history_date':int((obs==1).sum()),'two_history_dates':int((obs==2).sum()),'three_history_dates':int((obs==3).sum()),'four_history_dates':int((obs==4).sum()),'five_history_dates':int((obs==5).sum())})
    pd.DataFrame(daily).to_csv(OUT/'history-coverage.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'new_model_fits':0,'candidate_models':1,'window':5,'days':len(dates),'symbols':len(meta['symbols']),'pool_matches_original_bitwise':True,'no_new_labels_or_outcomes':True,
      'first_2026open_uses_2025last_completed_signal_history':True,'rank_sha256':hashlib.sha256((cache/'prediction-ranks.npy').read_bytes()).hexdigest(),'orders_sha256':hashlib.sha256((cache/'orders.npy').read_bytes()).hexdigest(),'registered_spec_sha256':hashlib.sha256((OUT/'frozen.json').read_bytes()).hexdigest()})
    print('R54 prepared',len(dates),'days',len(meta['symbols']),'symbols','samecurrentpool',flush=True)


def configurations():
    return [{'trial_id':i,'model':i,'name':'原27因子对照' if i==0 else '已完成5信号日百分位平均','cash':100000,'slots':10,'period':20,'buffer':4} for i in [0,1]]


def install_models(a):
    a['modelranks']=[a['ranks'],np.load(OUT/'cache/prediction-ranks.npy',mmap_mode='r')]
    a['modelorders']=[a['prediction_orders'],np.load(OUT/'cache/orders.npy',mmap_mode='r')]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;i=p['model']
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['modelranks'][i],a['modelorders'][i],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
