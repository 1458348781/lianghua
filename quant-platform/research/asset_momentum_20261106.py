"""R59: a single fixed 252-session stock-shadow/gold momentum rotation."""
from __future__ import annotations
import argparse,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.target_return_research import simulate
from research.trial16_risk_review import load_data
from research.gold_mix_20261106 import OUT as GOLD,install_gold
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/asset-momentum-20261106')
LOOKBACK=252


def price_momentum(prices):
    """Exactly252 rows on the existing market calendar, no forward filling."""
    prices=np.asarray(prices,float);result=np.full(len(prices),np.nan)
    current=prices[LOOKBACK:];past=prices[:-LOOKBACK]
    np.divide(current,past,out=result[LOOKBACK:],where=np.isfinite(current)&np.isfinite(past)&(current>0)&(past>0));result[LOOKBACK:]-=1
    return result


def shadow_momentum(nav,start,cash=100000.):
    """At start+251 the shadow has252 completed returns, from known initial cash."""
    nav=np.asarray(nav,float);extended=np.full(start+len(nav),np.nan)
    if start<1:raise ValueError('the fixed2018 shadow requires a known preceding calendar date')
    extended[start-1]=cash;extended[start:]=nav
    momentum=price_momentum(extended);momentum[:start+LOOKBACK-1]=np.nan
    return momentum


def rotation_choices(stock_momentum,gold_momentum):
    """0=cash,1=stock,2=gold. Positive equal returns choose stock, as registered."""
    stock=np.asarray(stock_momentum,float);gold=np.asarray(gold_momentum,float)
    if stock.shape!=gold.shape:raise ValueError('asset momentum series must share one calendar')
    choice=np.zeros(len(stock),dtype='int8');stockgood=np.isfinite(stock)&(stock>0);goldgood=np.isfinite(gold)&(gold>0)
    choice[goldgood]=2;choice[stockgood&(~goldgood|(stock>=gold))]=1
    return choice


def masked_inputs(base_ranks,stock_orders,gold_index,choice):
    """Mask both loser ranks AND orders: engine buys do not independently check ranks."""
    base_ranks=np.asarray(base_ranks);choice=np.asarray(choice);D,N=base_ranks.shape
    if gold_index!=N-1:raise ValueError('gold must be the final symbol installed by install_gold')
    ranks=np.full((D,N),32767,dtype='int16');orders=np.full((D,11),-1,dtype='int16')
    stock=choice==1;gold=choice==2;ranks[stock,:gold_index]=base_ranks[stock,:gold_index];ranks[gold,gold_index]=0
    # Queue columns remain [gold, originalstock0..9]; no lower-ranked stock replacement.
    orders[stock,1:]=np.asarray(stock_orders)[stock,:10];orders[gold,0]=gold_index
    weights=np.full(N,.1,dtype='float32');weights[gold_index]=1.
    return ranks,orders,np.broadcast_to(weights,(D,N))


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat();quotes=GOLD/'data/quotes.csv'
    spec={'timestamp':now,'round':'R59','hypothesis':'crossasset relative/absolute trend continuation may diversify when the original stock selection return stream loses trend leadership; this is a switch mechanism, not another fixedstock/goldratio',
      'prediction_before_running':'development2018..2022 all20phase candidate medianDDimprovement>=3pp versusoriginalstocks with>=90%baselinephase-medianCAGR and>=60%pairedphasesDDimprovement. FulladoptionadditionallyrequiresABSOLUTEfull2018..2025all20phase medianCAGR>=22.5%,atleast80%phasesDD<=20,phase0CAGR>=22.5%ANDDD<=20,cost2positive,capacityvalid;notpromised.',
      'signals':'stock_momentum=originalstockshadowNAV[T]/NAV[T-252]-1;gold_momentum=rawgoldclose[T]/goldclose[T-252]-1 onSAMEexistingmarketcalendar;rawgoldpricesusablebecausepriorR57data/actionaudit,no new price adjustment or future filling. SignalTcompletedclose ->T+1open onlyoriginal20daycycle.',
      'lookback':252,'choice':'if maxknownmomentum>0 choosehighermomentumasset;positiveequalvalueschooseSTOCK;bothnonpositiveorunavailablecash. Nootherlookback/smoothing/threshold/ratio/hedgeleverage.',
      'shadow':'eachof20original2018startoffsetsusesOWNoriginaltrial16notopup100kshadowfromthat2018date through2026,notactualrotationaccount. Shadowlo=original2018lo+((currentexecutelo-original2018lo)%20). Annualcashrestartandfresh2026reusematching2018shadow;no freshfuturebaselineorbestphasechosen.',
      'warmup':'stocklegineligibleuntil252COMPLETEDshadowdailyreturns;firsteligibleclosingrow=start+251 withdenominatorprestartknown100kcash. No invented pre2018modelreturns,shortenedlookback or removalof2018. Gold2015historymaturesbefore2018;duringstockwarmupgoldonlyifitsknown252return>0,elsecash. Reportinitialstockineligible/gold/cashdaysandzero-stockyears;doNOTclaiminactive2018 wasforecastskill.',
      'execution':'sameone100kwallet;95%targetwinningleg/5%cash. StocklegoriginalR41trial16model/top10buys/20review/buffer40/notopup;goldlegONLYsame518880.SH. Candidate11slots+stockgroupcap10,buffer40/11 preservesrank40. Staticnewbuyfractionsstock.1each,gold1,loserorders-1ANDloserranks32767;candidate_order_count11goldcolumn+original10stockcolumns,noextra lowerstockfill.',
      'switches':'onlyscheduledreviewattempts sellloseroldpositions,nextopenlimit/capacity/T+1remain;unfilledloserpositionsremainmarked,onlyactualcashcanbuywinner. No freecapitaltransfer or averaging CAGRs. No winner topup/forcednormalrebalance;betweenreviewdaysnoassetchangeorders.',
      'control':'baseline0original10slotstockmodel,unchangednotopup;candidate1fixedrotationONLY. Goldbenchmark/startingwarmupcountsdiagnosticnotalternatecandidate. Newstockentryeligibilityremainsoriginalcausal modelpool.',
      'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001,'gold_treatment':'sameconservativeoriginalsellmodeltaxALSOgold,notclaimactualETFtaxrate;runningfeesembeddedmarketprice'},
      'validation':'parentvalidatesall20developmentphaseslocksdecisionbeforepost2022candidateperformance,full20phases,coststress,minfee5,2023..2025continuation,2026freshANDcarriednoannualprojection,annualpast-onlyselector;no postresult samplegateexemptions. Original120complete/12yearcriteriaifusedmustreportwarmupfailure,notrelaxafteroutcome.',
      'stop_this_space':'single252winnerrotation only;no 126/63days,tacticalweights,monthlyvsweeklyperiod,tiechanges,assetpool/costrescueorcrosswithfailedriskrulesafteroutcome',
      'overfit':'allhistoricalyearsalreadyusedincludinggold;notcleanOOS. Stockshadowmomentumusescounterfactualbutknown-by-T pricesandpastannualforecasts,neverfuturemodeloutcomes. Apparentgainfromstartingassetavailabilitymustbedisclosed.',
      'seed':20261030,'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],'gold_quotes_sha256':hashlib.sha256(quotes.read_bytes()).hexdigest(),'defects':DEFECTS,'source_sha256_at_registration':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(OUT/'frozen.json',spec)
    # This is appended before any original-shadow return calculation or candidate evaluation.
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R59 · {now}\n假设：{spec["hypothesis"]}\n预测（运行前）：{spec["prediction_before_running"]}\n改动：只按固定252日原股票影子／黄金相对且绝对动量选择一腿，原20日周期和交易约束不变；2018股票未成熟时只可黄金／现金，启动影响全报，不搜比例或窗口。\n')


def install_context(meta,a,dates,quotes=None):
    freeze();quotes_path=GOLD/'data/quotes.csv';spec=read_json(OUT/'frozen.json');assert hashlib.sha256(quotes_path.read_bytes()).hexdigest()==spec['gold_quotes_sha256'],'goldsourcechanged'
    quotes=pd.read_csv(quotes_path,dtype={'date':str}) if quotes is None else quotes
    if 'gold_index' not in a:meta,a=install_gold(meta,a,dates,quotes)
    assert a['gold_index']==len(meta['symbols'])-1
    dates=np.asarray(dates);fullcalendar=np.array(meta['calendar']);np.testing.assert_array_equal(fullcalendar[meta['start']:],dates)
    gold=quotes.set_index('date')['close'].reindex(fullcalendar).to_numpy(float)
    a['asset_gold_momentum']=price_momentum(gold)[meta['start']:];a['asset_dates']=dates;a['asset_original_lo']=int(np.searchsorted(dates,'2018-01-01'));a['asset_contexts']={};a['asset_expanded_phase']=None
    return meta,a


def phase_for_start(a,lo):
    if lo<a['asset_original_lo']:raise ValueError('R59 evaluatesfrom2018originalforecaststartonly')
    return int((lo-a['asset_original_lo'])%20)


def ensure_context(a,lo):
    phase=phase_for_start(a,lo)
    if phase in a['asset_contexts']:return a['asset_contexts'][phase]
    start=a['asset_original_lo']+phase;D=len(a['open'])
    # The ONLY return simulation during preparation is the already specified original stock shadow.
    shadow=simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],start,D,10,20,0,4,1.,100000.,False,False,0.,rebalance_topup=False)
    stock=shadow_momentum(shadow[1],start);gold=a['asset_gold_momentum'];choice=rotation_choices(stock,gold)
    context={'phase':phase,'original_shadow_start':start,'stock_momentum':stock,'gold_momentum':gold,'choice':choice,'shadow_nav':shadow[1]}
    a['asset_contexts'][phase]=context
    if phase==0:
        reference=np.load(BASE/'returns.npy',mmap_mode='r')[16];oldend=int(np.searchsorted(a['asset_dates'],'2026-01-01'));np.testing.assert_allclose(shadow[0][:oldend-start],reference,rtol=0,atol=1e-12)
    return context


def expanded_context(a,lo):
    phase=phase_for_start(a,lo)
    if a.get('asset_expanded_phase')!=phase:
        context=ensure_context(a,lo);ranks,orders,weights=masked_inputs(a['ranks'],a['prediction_orders'],a['gold_index'],context['choice'])
        a['asset_current_ranks']=ranks;a['asset_current_orders']=orders;a['asset_current_weights']=weights;a['asset_expanded_phase']=phase
    return a['asset_current_ranks'],a['asset_current_orders'],a['asset_current_weights']


def prepare():
    freeze();meta,a,dates,oldD=load_data();meta,a=install_context(meta,a,dates);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);rows=[];counts=[]
    for phase in range(20):
        start=a['asset_original_lo']+phase;context=ensure_context(a,start);np.savez(cache/f'phase-{phase}.npz',stock_momentum=context['stock_momentum'],gold_momentum=context['gold_momentum'],choice=context['choice'],shadow_nav=context['shadow_nav'])
        for year in range(2018,2027):
            take=np.char.startswith(dates,str(year))&(np.arange(len(dates))>=start);counts.append({'phase':phase,'year':year,'shadow_start_date':dates[start],'days':int(take.sum()),'stock_ineligible_days':int((take&~np.isfinite(context['stock_momentum'])).sum()),'stock_choice_days':int((take&(context['choice']==1)).sum()),'gold_choice_days':int((take&(context['choice']==2)).sum()),'cash_choice_days':int((take&(context['choice']==0)).sum())})
        mature=np.flatnonzero(np.isfinite(context['stock_momentum']));rows.append({'phase':phase,'shadow_start':dates[start],'first_stock_momentum_eligible_close':dates[mature[0]] if len(mature) else None,'warmup_completed_returns_required':252,'original_shadow_only_not_candidate':True,'context_sha256':hashlib.sha256((cache/f'phase-{phase}.npz').read_bytes()).hexdigest()})
        print('R59context',phase,'shadowstart',dates[start],flush=True)
    pd.DataFrame(counts).to_csv(OUT/'startup-and-choice-counts.csv',index=False,encoding='utf-8-sig');pd.DataFrame(rows).to_csv(OUT/'context-identity.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'shadow_baseline_calls':20,'candidate_performance_runs':0,'lookback':252,'phase_specific_original2018shadows':True,'annualrestarts_reuse_matching2018phase':True,'gold_calendar_no_future_fill':True,'frozen_sha256':hashlib.sha256((OUT/'frozen.json').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def configurations():
    return [{'trial_id':i,'name':'原股票27因子对照' if i==0 else '固定252日股票影子与黄金动量轮换','mode':i,'cash':100000,'slots':10 if i==0 else 11,'period':20,'buffer':4 if i==0 else 40/11} for i in [0,1]]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    if p['mode']==0:
        return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False)
    ranks,orders,weights=expanded_context(a,lo)
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders,a['risk_on'],lo,hi,11,20,0,40/11,mult,100000.,record,False,minfee,rebalance_topup=False,stock_allocations=weights,group_ids=a['mix_groups'],max_group_positions=10,candidate_order_count=11)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
