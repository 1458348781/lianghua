"""R52: fixed median rank across leave-one-past-signal-year-out fits."""
from __future__ import annotations
import argparse,gc,hashlib,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from research.common import write_json,read_json,digest
from research.factor_census import cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.target_return_research import simulate
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/year-delete-ensemble-20261106')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percentiles(prediction):
    """Higher is better; normalize each component within its known daily universe."""
    prediction=np.asarray(prediction,float)
    if not len(prediction):return np.empty(0,dtype='float32')
    if not np.isfinite(prediction).all():raise ValueError('non-finite component prediction')
    return ((rankdata(prediction,method='average')-.5)/len(prediction)).astype('float32')


def median_order(component_percentiles,ids):
    """All fixed components contribute once, no outcome-dependent choice or weights."""
    values=np.asarray(component_percentiles)
    ids=np.asarray(ids,int)
    if values.ndim!=2 or values.shape[1]!=len(ids):raise ValueError('component predictions must share the same known universe')
    if not len(values):raise ValueError('at least one fixed component required')
    if not np.isfinite(values).all():raise ValueError('components must have finite daily percentiles')
    score=np.median(values,axis=0)
    # Caller passes increasing symbol indices, giving stable symbol tie-breaks.
    return ids[np.argsort(-score,kind='stable')]


def training_mask(target,signal_years,stop,omitted_year):
    """Deletion changes training only; target's forward exits remain purged beforehand."""
    eligible=np.isfinite(target[:stop]).copy()
    eligible[np.asarray(signal_years[:stop])==omitted_year]=False
    return eligible


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    files=[Path(__file__),Path('research/nonlinear_factor_research.py'),Path('research/target_return_research.py')]
    spec={'timestamp':now,'round':'R52','hypothesis':'stock ranking may depend excessively on a particular past signalyear; fixed median aggregation across all leave-one-signalyear-out fits can reduce training-regime sensitivity without choosing ensemble weights',
      'prediction_before_running':'development2018..2022 all20phase ensemble medianCAGR>=90%matchedoriginalbaseline ANDmedianDDimprovement>=2pp;otherwise fixedhypothesisnot supported. Full2018..2025goalCAGR>=22.5%andactualDD<=20 pluscost/chronological/allphasechecks required beforeadoption;not promised.',
      'features':'unchanged27causalcrosssectionranks fromoriginalR41/trial16; no marketcontext,extra predictor,featureablation or modelsize search',
      'model_parameters':MODEL,'training':'exactR41h20closeforwardcrosssectionrank on finiteh20ANDh60 labels, common61daypurge, annualexpanding2016..prior for2018..2026; firstfulleligiblecounts matchedR41 andRECENT2026training.json; thenforeachknownpastSIGNALcalendar-year remove thatyear only, recompute unit-date weights afterdeletion',
      'components':'ALLpastsignalyears2016..predictionyear-1,2components in2018,10in2026,total54fits; eachomitsoneyear; no fulltrainedmodel addedtoensemble,no bestcomponentselection,no randomrowsampling',
      'aggregation':'for eachdayeachcomponent predictions rankedwithinidenticalknownvaliduniverse,average-tiepercentiles;componentpercentiles median thenhigherto lower sort,stable symboltie;never fitweights or substitute mean/trimmedmean afteroutcome',
      'year_deletion_scope':'deletes signalcalendar-year,NOTindependent full outcome blocks; labels from neighboring signalyears may cross calendar boundary inside pastknown data; no claim deletedyears areindependent marketregimes',
      '2026':'trainingtargetends2025; no2026labelorfeatures in training; predictionfeaturesRECENTfrozencache; first2026open uses original2025ensembleprediction at2025lastclose, not fitted2026signal beforefirstclose',
      'execution':'twoarmsONLY,baselineoriginal27 vs fixedmedianensemble; cash100k,N10,period20,buffer4,notopup,noATR/CPPI,originalcosts/T+1/capacity; no portfolio search',
      'validation':'parent commonpaired framework runs all20developmentphases,locksdecisionbeforepost2022performance,full2018..2025base/cost2/minfee5/all20phases,chronological2023..2025,fresh/carried2026,yearlyearlier-onlyselector; trainingcutoff/models/components/fingerprints saved',
      'overfit':'allhistoricalyearsandbaselinearchitecturealreadyselectedoncontaminateddata; this is one fixed newmodel,54fits arecomponents not54independentalphas. Previousrollingwindow/randomtree/forecastagreement failures retained; ensembledoesnot createnewinformation andmay diluteedge.',
      'stop':'do not removebadcomponents,chooseomittedyear,changeaggregation/depth/window orcrosswithcontextafteroutcome; allfixedcomponents retained',
      'seed':20261030,'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'defects':DEFECTS,
      'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],
      'code_sha256_at_registration':{str(p):file_hash(p) for p in files}}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R52 · {now}\n假设：{spec["hypothesis"]}\n预测（运行前）：{spec["prediction_before_running"]}\n改动：只改变固定模型集成，逐个过去信号年份删除后训练，全部组件取同日百分位名次中位数；27因子、标签、共同隔离与执行不变，不学习权重，不看测试收益剔除组件。54组件拟合仅一个新增模型。\n')


def prepare():
    freeze();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.json').exists():return
    meta,m=cache_data();start=meta['start'];dates=np.array(meta['calendar'][start:]);oldD=len(dates)
    ready=read_json(RECENT/'daily-ready.json');calendar=np.r_[dates,np.array(ready['dates'])];D=len(calendar);N=len(meta['symbols']);signal_years=np.array([int(d[:4]) for d in dates])
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');newcube=np.load(RECENT/'cache/features.npy',mmap_mode='r');newvalid=np.load(RECENT/'cache/valid.npy',mmap_mode='r')
    f20=labels(meta,m,20);f60=labels(meta,m,60);target=np.full(valid.shape,np.nan,dtype='float32');counts=np.zeros(oldD,int)
    for t in range(oldD):
        ids=np.flatnonzero(valid[t]&np.isfinite(f20[t])&np.isfinite(f60[t]));counts[t]=len(ids)
        if len(ids):target[t,ids]=(rankdata(f20[t,ids])-.5)/len(ids)-.5
    del f20,f60;gc.collect()
    originalfits=pd.read_csv(BASE/'h20/fit-calendar.csv');rank=np.lib.format.open_memmap(cache/'prediction-ranks.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16');fits=[];annual=[]
    # Existing component artifacts allow exact continuation without repeating completed fits.
    for year in range(2018,2027):
        boundary=int(np.searchsorted(calendar,f'{year}-01-01'));stop=purge_cutoff(boundary,60);full_mask=np.isfinite(target[:stop]);expected=int(originalfits.loc[originalfits.year.eq(year),'training_rows'].iloc[0]) if year<2026 else int(read_json(RECENT/'training.json')['training_rows'])
        assert int(full_mask.sum())==expected,(year,int(full_mask.sum()),expected)
        eligible_years=sorted(set(signal_years[:stop][counts[:stop]>0].tolist()));assert eligible_years==list(range(2016,year))
        prediction_days=np.flatnonzero(np.char.startswith(calendar,str(year)));folder=cache/f'year-{year}';folder.mkdir(parents=True,exist_ok=True);components=[]
        for omitted in eligible_years:
            begun=time.perf_counter();mask=training_mask(target,signal_years,stop,omitted);daycounts=mask.sum(axis=1);last=int(np.flatnonzero(daycounts)[-1]);assert calendar[last+61]<calendar[boundary]
            model_path=folder/f'omit-{omitted}.joblib';pred_path=folder/f'percentiles-omit-{omitted}.npy';manifest_path=folder/f'omit-{omitted}.json'
            identity={'prediction_year':year,'omitted_signal_year':omitted,'training_rows':int(mask.sum()),'training_dates':int(np.count_nonzero(daycounts)),'full_matched_training_rows':expected,'last_training_signal':calendar[last],'last_label20_exit':calendar[last+21],'last_matching60_exit':calendar[last+61],'first_prediction_day':calendar[boundary],'first_training_signal':str(calendar[np.flatnonzero(daycounts)[0]]),'prediction_day_count':len(prediction_days),'feature_count':27,'mask_hash':digest(np.packbits(mask).tolist()),'model_parameters':MODEL}
            if manifest_path.exists():
                previous=read_json(manifest_path)
                for key,value in identity.items():assert previous[key]==value,(year,omitted,key)
                assert file_hash(model_path)==previous['model_sha256'];assert file_hash(pred_path)==previous['percentile_predictions_sha256']
            else:
                X=np.asarray(cube[:stop][mask]);y=target[:stop][mask];model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(daycounts));joblib.dump(model,model_path);del X,y;gc.collect()
                prediction=np.lib.format.open_memmap(pred_path,mode='w+',dtype='float32',shape=(len(prediction_days),N));prediction[:]=np.nan
                for k,t in enumerate(prediction_days):
                    known=valid[t] if t<oldD else newvalid[t-oldD];ids=np.flatnonzero(known);xx=cube[t,ids] if t<oldD else newcube[t-oldD,ids]
                    if len(ids):prediction[k,ids]=percentiles(model.predict(xx))
                prediction.flush();del prediction,model;gc.collect()
                previous={**identity,'elapsed_seconds':time.perf_counter()-begun,'model_sha256':file_hash(model_path),'percentile_predictions_sha256':file_hash(pred_path),'seed':20261030,'registered_spec_sha256':file_hash(OUT/'frozen.json')};write_json(manifest_path,previous)
            fits.append(previous);pd.DataFrame(fits).drop(columns=['model_parameters'],errors='ignore').to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');components.append(np.load(pred_path,mmap_mode='r'))
            print('R52fit',year,'omit',omitted,'rows',identity['training_rows'],'seconds',round(time.perf_counter()-begun,1),flush=True)
        for k,t in enumerate(prediction_days):
            known=valid[t] if t<oldD else newvalid[t-oldD];ids=np.flatnonzero(known)
            if not len(ids):continue
            daily=np.stack([component[k,ids] for component in components]);seq=median_order(daily,ids);rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
        rank.flush();np.save(cache/'orders.npy',orders)
        annual.append({'year':year,'components':len(components),'all_omitted_signal_years':eligible_years,'full_matched_training_rows':expected,'first_prediction_day':calendar[boundary],'last_prediction_day':calendar[prediction_days[-1]],'aggregation':'median daily component percentiles, no selection','all_components_retained':True});write_json(OUT/'annual-progress.json',annual)
        print('R52year-complete',year,'components',len(components),flush=True)
        del components,full_mask;gc.collect()
    rank.flush();np.save(cache/'orders.npy',orders);assert len(fits)==54
    write_json(OUT/'prepared.json',{'complete':True,'annual_prediction_years':9,'component_models':54,'features':27,'matched_original_full_training_rows':True,'no2026labels':True,'all_components_retained':True,'aggregation':'daily component percentile median','rank_sha256':file_hash(cache/'prediction-ranks.npy'),'orders_sha256':file_hash(cache/'orders.npy'),'frozen_spec_sha256':file_hash(OUT/'frozen.json'),'source_code_completion_sha256':file_hash(__file__)})


def configurations():
    return [{'trial_id':i,'model':i,'name':'原27因子对照' if i==0 else '逐年删除稳健名次中位集成','cash':100000,'slots':10,'period':20,'buffer':4} for i in [0,1]]


def install_models(a):
    a['modelranks']=[a['ranks'],np.load(OUT/'cache/prediction-ranks.npy',mmap_mode='r')]
    a['modelorders']=[a['prediction_orders'],np.load(OUT/'cache/orders.npy',mmap_mode='r')]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;i=p['model']
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['modelranks'][i],a['modelorders'][i],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
