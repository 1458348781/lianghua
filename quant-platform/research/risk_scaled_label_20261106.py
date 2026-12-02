"""R58: one fixed costed forward-return rank normalized by known trailing risk."""
from __future__ import annotations
import argparse,gc,hashlib,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from research.common import write_json,read_json
from research.factor_census import cache_data,labels,OUT as CENSUS
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.target_return_research import simulate
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/risk-scaled-label-20261106')
FEE_FACTOR=(1-.001)*(1-.0003-.001)/((1+.001)*(1+.0003))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def costed_scaled_return(forward_gross,sigma):
    """Future outcome is a label; denominator is only risk known at signal close."""
    forward_gross=np.asarray(forward_gross,float);sigma=np.asarray(sigma,float)
    net=(1+forward_gross)*FEE_FACTOR-1
    return np.divide(net,sigma*np.sqrt(21.),out=np.full(net.shape,np.nan),where=np.isfinite(sigma)&(sigma>0))


def scaled_rank_target(forward_gross,sigma,eligible):
    target=np.full(forward_gross.shape,np.nan,dtype='float32')
    for t in range(len(target)):
        ids=np.flatnonzero(eligible[t]);values=costed_scaled_return(forward_gross[t,ids],sigma[t,ids])
        if len(ids):
            if not np.isfinite(values).all():raise ValueError('non-finite scaled return on preaudited training pool')
            target[t,ids]=(rankdata(values)-.5)/len(ids)-.5
    return target


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R58','hypothesis':'originalraw-return ranking may reward high-risk right-tail outcomes; learn conditional costed return perunit riskknownatsignal ratherthanposthocvolatilitypenalty or exposurecut',
      'prediction_before_running':'development2018..2022all20phase candidate medianCAGR>=90%originalbaseline ANDmedianDDimprovement>=2pp;otherwisefixedhypothesisunsupported. Full2018..2025netCAGR>=22.5%andactualDD<=20 plusphase/cost/chronologicalchecksrequired beforeadoption;not promised.',
      'label':'rank_T((((1+f20)*(1-.001)*(1-.0003-.001)/((1+.001)*(1+.0003)))-1)/(raw_std60_T*sqrt(21)))-.5 afterpercentilecentering; f20adjustedopenT+1->closeT+21grossreturn; scale usesONLY knownsignalclose60dayreturnstd,notfuturevolatility',
      'fee_factor_exact_equation':'(1-0.001)*(1-0.0003-0.001)/((1+0.001)*(1+0.0003))','fee_factor':FEE_FACTOR,
      'features':'unchanged27causalcrosssectionranks,NOadditionalfactororwindow;rawstd60isexistingknownfactorusedONLYtoscaletraininglabel,not newforecastinput',
      'training':'EXACTR41 finitef20ANDf60 +originalvalid27 mask, common61daypurge,annualexpanding2016..prior for2018..2026;dailyunitweights; originalfulltrainingcountsasserttoR41andRECENT2026. Beforefitting auditrawstd60<=0/nonfiniteonoriginaleligibility;ifanypauseforroot, no tunedfloor or silentpoolchange.',
      'prediction_pool':'originalvalid27unchanged,not conditionedonfuturelabels orriskthreshold;2026featuresfromRECENTfrozencache;first2026openuses2025ensemble-free2025fit signalat2025lastclose,new2026fitpredictionsstartfirst2026close',
      'model_parameters':MODEL,'new_models':9,'execution':'sameoriginaltrial16,cash100k,N10,20dayrebalance,buffer4,notopup,noATR/CPPI,originalfees/capacity/T+1;twoarmsbaseline0/new1ONLY',
      'novelty':'R7penalizedoldforecast rankswithoutrefitting;R16usedMAE/probabilitytargets,R44lowerabsolutequantile,R40marketbetaresidual. HereONLYtrainingrankingcriterion isknown-risk-normalizedcostedreturn;no lambda/volwindow/riskpowersearch.',
      'validation':'parentpaired_model_review_20261106,all20developmentphaseslockbeforepost2022performance;full2018..2025base/cost2/minfee5/fullphases,chronological2023..2025,fresh/carried2026,earlier-onlyannualselection. No portfoliooutcomescomputedbythispreparationmodule.',
      'limitation':'risknormalizationcan dilutegoodhighvolatilitywinners,and negativeoutcomesdividedbylargesigma canlook lessbad;notguaranteedlowDD. Allhistoricalarchitectureandyearscontaminated,notcleanOOS.',
      'stop':'onefixedrisk-scaledtarget,do not changevolwindow,power,fee,coefficient,horizon,modeloraggregatewithfailedmodelsafteroutcome;no R57allocationchanges',
      'seed':20261030,'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'defects':DEFECTS,
      'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],
      'code_sha256_at_registration':file_hash(__file__),'raw_std60_source':str(CENSUS/'cache/std_60.npy')}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R58 · {now}\n假设：{spec["hypothesis"]}\n预测（构造新目标与拟合前）：{spec["prediction_before_running"]}\n改动：只将训练排名目标改为费用后20日收益／信号日已知60日波动，不改变27因子、预测股票池、年度训练边界或执行规则；不搜风险参数，先审计零分母，异常则暂停核对。\n')


def prepare():
    freeze();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.json').exists():return
    meta,m=cache_data();dates=np.array(meta['calendar'][meta['start']:]);oldD=len(dates);newdates=np.array(read_json(RECENT/'daily-ready.json')['dates']);calendar=np.r_[dates,newdates];D=len(calendar);N=len(meta['symbols'])
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');risk=np.load(CENSUS/'cache/std_60.npy',mmap_mode='r');newcube=np.load(RECENT/'cache/features.npy',mmap_mode='r');newvalid=np.load(RECENT/'cache/valid.npy',mmap_mode='r')
    f20=labels(meta,m,20);f60=labels(meta,m,60);eligible=valid&np.isfinite(f20)&np.isfinite(f60);bad=eligible&(~np.isfinite(risk)|(risk<=0));riskrows=[]
    for year in range(2018,2027):
        boundary=int(np.searchsorted(calendar,f'{year}-01-01'));stop=purge_cutoff(boundary,60);riskrows.append({'prediction_year':year,'original_training_candidates':int(eligible[:stop].sum()),'nonpositive_or_nonfinite_risk_training_rows':int(bad[:stop].sum())})
    pd.DataFrame(riskrows).to_csv(OUT/'risk-denominator-audit.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'risk-denominator-audit.json',{'complete':True,'original_eligible_rows':int(eligible.sum()),'invalid_risk_on_original_eligibility':int(bad.sum()),'invalid_risk_by_training_year':riskrows,'prediction_pool_will_remain_original':True,'risk_source_sha256':file_hash(CENSUS/'cache/std_60.npy'),'no_denominator_floor':True})
    if bad.any():raise ValueError('R58 requires root review: nonpositive/nonfinite std60 on originaltrainingpool; no model fitted, no silentpool change')
    target=scaled_rank_target(f20,risk,eligible);counts=eligible.sum(axis=1);del f20,f60,bad;gc.collect()
    originalfits=pd.read_csv(BASE/'h20/fit-calendar.csv');rank=np.lib.format.open_memmap(cache/'prediction-ranks.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16');fits=[]
    for year in range(2018,2027):
        begun=time.perf_counter();boundary=int(np.searchsorted(calendar,f'{year}-01-01'));stop=purge_cutoff(boundary,60);mask=np.isfinite(target[:stop]);daycounts=counts[:stop];X=np.asarray(cube[:stop][mask]);y=target[:stop][mask]
        expected=int(originalfits.loc[originalfits.year.eq(year),'training_rows'].iloc[0]) if year<2026 else int(read_json(RECENT/'training.json')['training_rows']);assert len(y)==expected,(year,len(y),expected)
        model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(daycounts));model_path=cache/f'model-{year}.joblib';joblib.dump(model,model_path);last=int(np.flatnonzero(daycounts)[-1]);assert calendar[last+61]<calendar[boundary]
        fits.append({'year':year,'training_rows':len(y),'training_dates':int(np.count_nonzero(daycounts)),'last_training_signal':calendar[last],'last_label20_exit':calendar[last+21],'last_matching60_exit':calendar[last+61],'first_prediction_day':calendar[boundary],'feature_count':27,'matched_original_training_rows':True,'invalid_risk_training_rows':0,'model_sha256':file_hash(model_path)})
        del X,y;gc.collect()
        for t in np.flatnonzero(np.char.startswith(calendar,str(year))):
            known=valid[t] if t<oldD else newvalid[t-oldD];ids=np.flatnonzero(known)
            if not len(ids):continue
            xx=cube[t,ids] if t<oldD else newcube[t-oldD,ids];pred=model.predict(xx);seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
        pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');rank.flush();np.save(cache/'orders.npy',orders);print('R58fit',year,'rows',fits[-1]['training_rows'],'seconds',round(time.perf_counter()-begun,1),flush=True)
        del model;gc.collect()
    rank.flush();np.save(cache/'orders.npy',orders)
    write_json(OUT/'prepared.json',{'complete':True,'annual_models':9,'feature_count':27,'training_rows_identical_to_baseline':True,'invalid_risk_training_rows':0,'original_prediction_pool_unchanged':True,'no2026labels':True,'fee_factor':FEE_FACTOR,'frozen_spec_sha256':file_hash(OUT/'frozen.json'),'rank_sha256':file_hash(cache/'prediction-ranks.npy'),'orders_sha256':file_hash(cache/'orders.npy'),'source_code_completion_sha256':file_hash(__file__)})


def configurations():
    return [{'trial_id':i,'model':i,'name':'原27因子对照' if i==0 else '费用后收益按已知风险归一化训练','cash':100000,'slots':10,'period':20,'buffer':4} for i in [0,1]]


def install_models(a):
    a['modelranks']=[a['ranks'],np.load(OUT/'cache/prediction-ranks.npy',mmap_mode='r')]
    a['modelorders']=[a['prediction_orders'],np.load(OUT/'cache/orders.npy',mmap_mode='r')]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;i=p['model']
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['modelranks'][i],a['modelorders'][i],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
