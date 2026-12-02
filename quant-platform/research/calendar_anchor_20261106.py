"""R60: a single canonical calendar-month execution schedule, no date search."""
from __future__ import annotations
import argparse,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.factor_census import OUT as CENSUS
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.target_return_research import simulate
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/calendar-anchor-20261106')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execution_month_first(dates,previous_day=None):
    """Known trading calendar only, independent of sample/account start or price."""
    dates=np.asarray(dates,dtype=str);mask=np.zeros(len(dates),bool)
    if not len(dates):return mask
    months=np.array([d[:7] for d in dates]);mask[1:]=months[1:]!=months[:-1]
    # An unknown predecessor never creates an invented month-start opportunity.
    if previous_day is not None:mask[0]=months[0]!=str(previous_day)[:7]
    return mask


def monthly_routing(raw_ranks,raw_orders,dates,previous_day=None):
    """Routing sentinels are not forecasts: rank0 disables unscheduled rank exits."""
    raw_ranks=np.asarray(raw_ranks);raw_orders=np.asarray(raw_orders)
    if len(raw_ranks)!=len(raw_orders) or len(raw_ranks)!=len(dates):raise ValueError('calendar and frozen forecast lengths differ')
    schedule=execution_month_first(dates,previous_day);enabled=np.zeros(len(schedule),bool)
    enabled[:-1]=schedule[1:]
    ranks=np.zeros(raw_ranks.shape,dtype=raw_ranks.dtype);orders=np.full(raw_orders.shape,-1,dtype=raw_orders.dtype)
    ranks[enabled]=raw_ranks[enabled];orders[enabled]=raw_orders[enabled]
    return ranks,orders,schedule,enabled


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R60','hypothesis':'original20-marketday review drifts through naturalcalendar andis stronglyinitialphase dependent; onecanonicalmonth-firsttradingday review mayreplace arbitraryphase without changingstockselectionorpayingforfast-refill noise',
      'prediction_before_running':'development2018..2022all20initialoffsets candidate medianCAGR>=90%originalbaseline ANDmedianDDimprovement>=2pp;otherwisefixedhypothesisunsupported. FINALfull2018..2025all20initialoffset medianCAGR MUST>=22.5%ABSOLUTE inadditiontoanyrelative90%criterion;actualDD<=20,costandchronologicalchecksstillrequired. Not promised.',
      'additional_final_absolute_phase_median_cagr_min':.225,
      'schedule':'executionday isfirst observedmarkettradingdayofanaturalmonth, determinedbyexecutiondate month != previousmarketdate month. Signalremainspriorclose. Accountrestartmidmonthmustwaituntilnextcanonicalmonthfirst,not inventaninitialtrade. No searchingmonthend/secondtradingday/weekday/otherdate.',
      'wrapper_implementation':'originalkernelperiod1 ONLYasrouting mechanism. Forpriorsignalrows whose nextdayisNONmonthfirst, setexecution-routing orders=-1and ranks=0, so no newbuys andno rank>40 exits. Onmonthfirst copyEXACToriginalpriorclosesignalranks/top10queue;retainedrank<=40stocksstay. These routingzeros/-1areNOTnewforecastsornewvaliditypool.',
      'stock_model':'unchangedR41trial16 original27factorannualpurgedforecasts andRECENT2026fit;NOnewfeatures/training/label/rankaggregation/riskoverlay. Rawpredictionfilesnotmodified;onlydedicatedroutingcache.',
      'arms':'baseline0original20marketdaycycle/new1canonicalmonthfirstONLY;onecashwallet100k,max10stocks,buffer4,notopup,stopFalse,noATR/CPPI/otherflags;alloriginalcosts/T+1/capacity remain',
      'fees':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},
      'validation':'parentpaired_model_review:developmentall20initialstartslockdecisionbeforepost2022alternativeoutcomes,full2018..2025base/cost1.5/2/3/minfee5,all20fullinitialstarts,chronological2023..2025,fresh/carried2026,earlier-onlyannualselector. 2026partialreturnsnotannualized. Additionalfinalabsolutephase-medianfloor22.5% mustnotbeignored.',
      'phase_interpretation':'candidatecalendaranchordoesnotshiftwithstartoffset;all20checksareinitialization/startperturbations,NOT20distinctmonthlyanchorchoices. Theytestinitialcash/positionseffects,notindependentalphas. Baselineperiod20stillshiftswithstartasoriginal.',
      'known_baseline_limit':'baselineall20fullphaseCAGRmedian15.69%,min10.17%,max25.89%;original25%isnotestablishedphase-robustedge. Acanonicalcalendar mightstabilizeorlowerreturns; cannotraisegoalbycherry-pickingmonthday.',
      'stop':'ONEcanonicalmonth-firstcandidate,noothercalendardays/windows/cohortcounts/overlaycombosafteroutcome;failureclosesfixedcalendarmechanism ratherthanthenchoosingbestmonthday',
      'historical_contamination':'all2016..2026yearsandbaselinearchitecture alreadyused;chronologicalchecksdo not restorecleanOOS;paper/futureconfirmation remainsneeded','defects':DEFECTS,'seed':20261030,
      'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],
      'source_original_rank_sha256':file_hash(BASE/'h20/cache/prediction-ranks.npy'),'source_original_orders_sha256':file_hash(BASE/'h20/cache/orders.npy'),'source_recent_rank_sha256':file_hash(RECENT/'cache/ranks-2026.npy'),'source_recent_orders_sha256':file_hash(RECENT/'cache/orders-2026.npy'),'code_sha256_at_registration':file_hash(__file__)}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R60 · {now}\n假设：{spec["hypothesis"]}\n预测（组合表现前）：{spec["prediction_before_running"]}\n改动：仅把每20市场日调仓改成自然月首交易日；原模型与前收信号不动，非计划日专用路由屏蔽订单／rank退出；不搜其他日期，最终全部起点年化中位必须绝对≥22.5%。\n')


def prepare():
    freeze()
    if (OUT/'prepared.json').exists():return
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    meta=read_json(CENSUS/'input_identity.json');start=meta['start'];old_dates=meta['calendar'][start:];recent_dates=read_json(RECENT/'daily-ready.json')['dates'];dates=np.array(old_dates+recent_dates);previous=meta['calendar'][start-1] if start else None
    raw=np.concatenate([np.load(BASE/'h20/cache/prediction-ranks.npy',mmap_mode='r'),np.load(RECENT/'cache/ranks-2026.npy',mmap_mode='r')]);original_orders=np.concatenate([np.load(BASE/'h20/cache/orders.npy',mmap_mode='r'),np.load(RECENT/'cache/orders-2026.npy',mmap_mode='r')])
    ranks,orders,schedule,enabled=monthly_routing(raw,original_orders,dates,previous)
    np.testing.assert_array_equal(ranks[enabled],raw[enabled]);np.testing.assert_array_equal(orders[enabled],original_orders[enabled]);assert (ranks[~enabled]==0).all() and (orders[~enabled]==-1).all()
    np.save(cache/'routing-ranks.npy',ranks);np.save(cache/'routing-orders.npy',orders);np.save(cache/'month-first-execution.npy',schedule);np.save(cache/'signal-routing-enabled.npy',enabled)
    rows=[]
    for t in np.flatnonzero(schedule):
        rows.append({'execution_date':str(dates[t]),'prior_signal_date':str(dates[t-1]) if t else previous,'execution_month':str(dates[t])[:7],'original_forecasts_available':int((raw[t-1]<32767).sum()) if t else 0,'top10_prior_candidates':int((original_orders[t-1,:10]>=0).sum()) if t else 0})
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'canonical-calendar.csv',index=False,encoding='utf-8-sig');assert not frame.execution_month.duplicated().any()
    spec=read_json(OUT/'frozen.json');source_checks={str(BASE/'h20/cache/prediction-ranks.npy'):file_hash(BASE/'h20/cache/prediction-ranks.npy')==spec['source_original_rank_sha256'],str(BASE/'h20/cache/orders.npy'):file_hash(BASE/'h20/cache/orders.npy')==spec['source_original_orders_sha256'],str(RECENT/'cache/ranks-2026.npy'):file_hash(RECENT/'cache/ranks-2026.npy')==spec['source_recent_rank_sha256'],str(RECENT/'cache/orders-2026.npy'):file_hash(RECENT/'cache/orders-2026.npy')==spec['source_recent_orders_sha256']};assert all(source_checks.values())
    write_json(OUT/'prepared.json',{'complete':True,'new_model_fits':0,'candidate_rules':1,'days':len(dates),'symbols':len(meta['symbols']),'canonical_months':int(schedule.sum()),'schedule_is_known_date_comparison_only':True,'scheduled_signal_rows_exactly_original_ranks_orders':True,'unscheduled_ranks_zero_routing_only':True,'unscheduled_orders_minus1':True,'original_source_files_unchanged':source_checks,'additional_final_absolute_phase_median_cagr_min':.225,'routing_rank_sha256':file_hash(cache/'routing-ranks.npy'),'routing_order_sha256':file_hash(cache/'routing-orders.npy'),'registered_spec_sha256':file_hash(OUT/'frozen.json'),'source_code_completion_sha256':file_hash(__file__),'no_portfolio_outcomes_computed':True})


def configurations():
    return [{'trial_id':i,'model':i,'name':'原20市场日调仓对照' if i==0 else '固定自然月首交易日调仓','cash':100000,'slots':10,'period':20 if i==0 else 1,'buffer':4,'execution_calendar':'original20day' if i==0 else 'canonical-month-first'} for i in [0,1]]


def install_models(a):
    a['modelranks']=[a['ranks'],np.load(OUT/'cache/routing-ranks.npy',mmap_mode='r')]
    a['modelorders']=[a['prediction_orders'],np.load(OUT/'cache/routing-orders.npy',mmap_mode='r')]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;i=p['model'];period=20 if i==0 else 1
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['modelranks'][i],a['modelorders'][i],a['risk_on'],lo,hi,10,period,0,4,mult,100000.,record,False,minfee,rebalance_topup=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
