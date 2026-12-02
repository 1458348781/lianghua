"""R53: one fixed date-level left-tail forecast, with proportional inventory risk."""
from __future__ import annotations
import argparse,gc,hashlib,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,roc_auc_score
from research.common import read_json,write_json
from research.factor_census import cache_data
from research.absolute_regime_research import market_states,MACROS
from research.trial16_2026 import OUT as RECENT
from research.target_return_research import simulate
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/tail-context-20261106')
LOGISTIC={'C':1.,'penalty':'l2','class_weight':None,'solver':'lbfgs','max_iter':1000,'random_state':20261030}


def forward_tail_labels(index,horizon=20,decline=.10):
    """Signal T label: min(index[T+1:T+21])/index[T]-1 <= -.10.

    This is decline from the signal close, not maximum peak-to-trough drawdown.
    Future outcomes are labels only, never prediction features or direct gates.
    """
    index=np.asarray(index,float);label=np.full(len(index),np.nan,dtype='float32')
    for t in range(len(index)-horizon):
        future=index[t+1:t+1+horizon]
        if index[t]>0 and np.isfinite(index[t]) and np.isfinite(future).all():
            # Multiplicative comparison preserves the inclusive exact10% boundary.
            label[t]=float(future.min()<=index[t]*(1-decline))
    return label


def training_mask(features,labels,boundary,horizon=20):
    """Only targets whose entire forward interval finished before boundary."""
    rows=np.arange(len(labels))
    return np.isfinite(features).all(axis=1)&np.isfinite(labels)&(rows+horizon<int(boundary))


def probability_budget(probabilities,frequency):
    """Economic probability scaling, no probability threshold optimization."""
    if not np.isfinite(frequency) or not 0<=frequency<1:raise ValueError('training tail frequency must be in [0,1)')
    p=np.asarray(probabilities,float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('probabilities must be finite in [0,1]')
    return np.clip(.95*(1-p)/(1-frequency),0.,.95).astype('float32')


def market_index(m):
    """Same positive-volume, available-previous-close adjusted equalweight proxy."""
    close=np.asarray(m['close']);previous=np.vstack([np.full((1,close.shape[1]),np.nan),close[:-1]])
    valid=(close>0)&(previous>0)&(m['vol']>0)
    returns=np.full(close.shape,np.nan,dtype='float32');np.divide(close,previous,out=returns,where=valid);returns-=1
    count=valid.sum(axis=1);mean=np.divide(np.nansum(returns,axis=1),count,out=np.zeros(len(close)),where=count>0)
    return np.cumprod(1+mean)


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R53','hypothesis':'market-return direction forecasts can fail while conditional severe left-tail risk remains forecastable; proportional stock exposure may preserve ordinary upside while reducing crash exposure',
      'prediction_before_running':'date-leveltailprobabilitybudget versusoriginal2018..2022all20phase medianCAGR>=90%baseline andmedianDDimprovement>=2pp;otherwise fixedhypothesis unsupported. Full2018..2025CAGR>=22.5% AND DD<=20plusallphase/cost/chronologicalchecksrequired beforeadoption;notpromised.',
      'features':{'raw_causal_market_states':MACROS,'formulas':'unchangedR12market_states, fullavailablehistoricalwarmup, no fullsamplequantiles orcrosssectionrankingofsharedfeatures','effective_sample_unit':'DATES, never repeatedstockrows'},
      'market_proxy':'daily equalweight adjustedclose return among originallocal5432symboluniverse withpositivecurrentvolume andavailablepositivepreviousclose. 2026retainsoriginalsymbols,doesnotadd2026IPOs;not a verifiedofficialindex orcompletehistoricaldelistedAuniverse.',
      'target':'Tcloseindex reference;1iffmin(index[T+1:T+21])/index[T]-1<=-.10. 20tradingdays,10%declinefromsignalclose,NOTfuturemaximumpeakdrawdown. Nootherhorizon/declinethresholds.',
      'model':{'pipeline':'StandardScaler fitontrainingdatesONLY + LogisticRegression',**LOGISTIC},
      'training':'annual2018..2026expandingallfinitehistorical2010..prioryearDATEsamples;labelendT+20strictlybeforeyearboundary;no2026labels in2026fit. Noresampling,classbalance,threshold/calibrationfit ormodelselection. PredictwithinannualyearfromTclose,executeT+1open;first2026openusestheknown2025-12-31probabilityfrom2025fit.',
      'budget':'min(.95,.95*(1-p_tail)/(1-training_tail_frequency));frequencycomputedonlyonthatannualtrainingdataset. p<=basefreqmeans95%,higherriskmeansproportionallylowerexposure;range0..95%,no leverage or learnedthreshold.',
      'execution':'originalR41trial16rankforecastsunchanged;100k,max10stocks,20daynewbuys,buffer4,notopup;newarmexternal_risk_trim=True,risk_trim_proportional=True,dailyoldinventoryproportionaltrimtoaccounttarget,NOTequal10slotcap;newbuysrespectsameexposurebudget. Noadditionalsaleofnewlyboughtshares orrisk-on topup;allfees/capacity/T+1 remainoriginal.',
      'novelty':'R27forecastmeanreturn/positive-directiongate;thisround ONLY fixed20day10%lefttail event probability andoneanalyticbudget. R48shadowvol/drawdownrules were not supervisedtailforecasts.',
      'validation':'onlybaseline0/new1;all20developmentphaseslocksupportflagbeforepost2022alternativeoutcomes,all20fullphases,cost1.5/2/3/minfee5,2023..2025chronological,2026fresh+carriednoannualization;yearlypast-only2021..2025selection,elsebaseline;futureperturbationtests. Calibrationtablesdiagnosticonly,neverusedtune.',
      'overfit':'oneclassifier,oneevent,onebudget,no hyperparameter/threshold/window/featuregrid. Allhistoricalyearsalreadycontaminated;annualoutoftime forecasts do notrestorecleanholdout. Overlapping20daylabelsaredependent;nostockrow-independentstatisticalclaim.',
      'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'seed':20261030,'defects':DEFECTS,
      'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],
      'stop_this_space':'no probabilitycutoff,taildecline,horizon,logisticC,marketfeatureablationorbudgetfunctionrescue afteroutcome'}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R53 · {now}\n假设：{spec["hypothesis"]}\n预测（运行前）：{spec["prediction_before_running"]}\n改动：只拟合固定左尾概率并按一个事前公式缩减风险；日期样本、原选股排序与交易成本保持，不搜阈值。\n')


def prepare():
    freeze();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);meta,m=cache_data();start=meta['start'];ready=read_json(RECENT/'daily-ready.json');calendar=np.array(meta['calendar']+ready['dates'])
    extended={k:np.vstack([m[k],np.load(RECENT/'cache'/(k+'.npy'))]) for k in ['close','vol','amount']}
    contexts=market_states(extended,0);features=contexts[MACROS].to_numpy(dtype='float64');index=market_index(extended);del extended;gc.collect()
    target=forward_tail_labels(index);contexts.insert(0,'date',calendar);contexts['market_index']=index;contexts['tail_label_diagnostic_only']=target;contexts['tail_label_available_date']=[calendar[t+20] if t+20<len(calendar) else None for t in range(len(calendar))];contexts.to_csv(OUT/'market-history.csv',index=False,encoding='utf-8-sig')
    original=pd.read_csv('reports/iter-v2/absolute-regime/market-states.csv')[MACROS].to_numpy();oldD=len(meta['calendar'])-start;np.testing.assert_allclose(features[start:start+oldD],original,rtol=1e-6,atol=1e-7)
    probabilities=np.full(len(calendar),np.nan,dtype='float32');budgets=np.full(len(calendar),.95,dtype='float32');fit_year=np.zeros(len(calendar),dtype='int16');basefrequency=np.full(len(calendar),np.nan);fits=[]
    for year in range(2018,2027):
        begun=time.perf_counter();boundary=int(np.searchsorted(calendar,f'{year}-01-01'));mask=training_mask(features,target,boundary);ids=np.flatnonzero(mask);y=target[mask].astype(int)
        assert len(ids)>0 and ids[-1]+20<boundary;assert len(np.unique(y))==2,'both tail outcomes are required for the registered logistic model'
        frequency=float(y.mean());model=make_pipeline(StandardScaler(),LogisticRegression(**LOGISTIC));model.fit(features[mask],y);model_path=cache/f'model-{year}.joblib';joblib.dump(model,model_path)
        predrows=np.flatnonzero(np.char.startswith(calendar,str(year)));assert np.isfinite(features[predrows]).all();prob=model.predict_proba(features[predrows])[:,1]
        probabilities[predrows]=prob;budgets[predrows]=probability_budget(prob,frequency);fit_year[predrows]=year;basefrequency[predrows]=frequency
        fits.append({'year':year,'training_dates':len(ids),'first_training_signal':calendar[ids[0]],'last_training_signal':calendar[ids[-1]],'last_training_label_exit':calendar[ids[-1]+20],'first_prediction_day':calendar[predrows[0]],'training_positive_dates':int(y.sum()),'training_tail_frequency':frequency,'no_class_balance':True,'features':len(MACROS),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest()})
        pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R53fit',year,'dates',len(ids),'freq',round(frequency,4),'seconds',round(time.perf_counter()-begun,2),flush=True)
    predictions=pd.DataFrame({'date':calendar[start:],'model_year':fit_year[start:],'tail_probability':probabilities[start:],'training_tail_frequency':basefrequency[start:],'stock_budget':budgets[start:],'tail_label_diagnostic_only':target[start:]});predictions.to_csv(OUT/'probability-history.csv',index=False,encoding='utf-8-sig');np.save(cache/'target-budget.npy',budgets[start:]);np.save(cache/'tail-probability.npy',probabilities[start:])
    calibration=[];metrics=[];bins=np.array([0.,.05,.10,.20,.40,1.])
    for year in range(2018,2027):
        valid=np.char.startswith(calendar,str(year))&np.isfinite(probabilities)&np.isfinite(target);p=probabilities[valid];y=target[valid]
        metrics.append({'year':year,'outcome_known_dates':len(p),'brier':float(brier_score_loss(y,p)) if len(p) else None,'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,'mean_predicted_probability':float(p.mean()) if len(p) else None,'observed_tail_frequency':float(y.mean()) if len(y) else None,'diagnostic_only_not_used_for_calibration_or_selection':True})
        for j in range(len(bins)-1):
            take=(p>=bins[j])&((p<bins[j+1]) if j<len(bins)-2 else (p<=bins[j+1]))
            calibration.append({'year':year,'probability_low':bins[j],'probability_high':bins[j+1],'dates':int(take.sum()),'mean_predicted':float(p[take].mean()) if take.any() else None,'observed_frequency':float(y[take].mean()) if take.any() else None})
    pd.DataFrame(calibration).to_csv(OUT/'calibration-diagnostic.csv',index=False,encoding='utf-8-sig');pd.DataFrame(metrics).to_csv(OUT/'forecast-diagnostic.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':9,'features':MACROS,'date_sample_only':True,'history_market_matches':True,'no2026labels_in2026fit':True,'first2026open_uses2025_probability':True,'2026_market_proxy_excludesnewIPOs':True,'fresh_model_selection_or_calibration':False,'unpredicted2016_2017_budget':.95,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def configurations():
    return [{'trial_id':i,'model':i,'name':'原27因子对照' if i==0 else '固定左尾概率比例减仓','cash':100000,'slots':10,'period':20,'buffer':4} for i in [0,1]]


def install_models(a):
    a['tail_probability_budget']=np.load(OUT/'cache/target-budget.npy',mmap_mode='r')
    assert len(a['tail_probability_budget'])==len(a['open'])


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;candidate=p['model']==1
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,
      target_weights=a['tail_probability_budget'] if candidate else None,rebalance_topup=False,external_risk_trim=candidate,risk_trim_proportional=candidate)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
