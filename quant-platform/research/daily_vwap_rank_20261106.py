"""R55: four exact daily VWAP price-pressure features, fixed as one block."""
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
from research.common import write_json,read_json,source_version
from research.factor_census import ROOT,cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import MODEL,daily_sample_weights
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.target_return_research import simulate
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/daily-vwap-rank-20261106')
FEATURES=['close_vs_daily_vwap','mean20_close_vs_daily_vwap','close_vwap_range_location','signbalance20_close_vs_daily_vwap']


def vwap_features(close,high,low,amount,volume,adjusted_open,raw_open):
    """Current/prior inputs only. Price-unit conversion preserves corporate actions."""
    close=np.asarray(close,float);amount=np.asarray(amount,float);volume=np.asarray(volume,float)
    af=np.divide(adjusted_open,raw_open,out=np.full(close.shape,np.nan),where=(adjusted_open>0)&(raw_open>0))
    rawvwap=np.divide(amount,volume,out=np.full(close.shape,np.nan),where=(amount>0)&(volume>0));vwap=rawvwap*af
    gap=np.divide(close,vwap,out=np.full(close.shape,np.nan),where=(close>0)&(vwap>0))-1
    delta=close-vwap;span=np.asarray(high,float)-np.asarray(low,float)
    location=np.divide(delta,span,out=np.full(close.shape,np.nan),where=(span>0)&np.isfinite(delta))
    values=[gap,pd.DataFrame(gap).rolling(20,min_periods=20).mean().to_numpy(),location,pd.DataFrame(np.sign(delta)).rolling(20,min_periods=20).mean().to_numpy()]
    for x in values:x[~np.isfinite(x)]=np.nan
    return values,rawvwap,af


def rank_new_features(values,valid):
    """Missing new features remain native NaNs; prediction pool never changes."""
    out=np.full((*valid.shape,len(values)),np.nan,dtype='float32')
    for t in range(len(valid)):
        for j,x in enumerate(values):
            ids=np.flatnonzero(valid[t]&np.isfinite(x[t]))
            if len(ids):out[t,ids,j]=(rankdata(x[t,ids])-.5)/len(ids)
    return out


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R55','hypothesis':'exact daily amount/share-volume VWAP locates closing pressure relative to the price actually paid during the day; a fixed persistence block may add information beyond OHLC range location and approximate minute-close VWAP',
      'prediction_before_running':'development2018..2022 all20phase candidate medianCAGR>=90%originalbaseline ANDmedianDDimprovement>=2pp;otherwise fixedhypothesis unsupported. Full2018..2025CAGR>=22.5% AND DD<=20plusallphase/cost/chronologicalchecksrequired beforeadoption;not promised.',
      'features':FEATURES,'formulas':'effectiveAF=adjustedopen/rawopen;adjustedVWAP=(amount/rawsharevol)*effectiveAF;g=adjustedclose/adjustedVWAP-1;g20=mean(g,last20 MARKETcalendarrows,min20);location=(adjclose-adjVWAP)/(adjhigh-adjlow),zero rangeNaN;signbalance20=mean(sign(adjclose-adjVWAP),last20calendarrows,min20). AllknownbyTclose.',
      'feature_transform':'eachnewfactor percentile-ranked within originalcurrentvalid27pool amongfinitefactorvalues;NaNsremainnativeNaN for HGB,no future filling;original27/features/validity unchanged. Missingnewfeatures doNOTremove prediction/training rows.',
      'data_quality_gate':'report rawamount/rawsharevol VWAP vs rawlow..rawhigh for everypositive-volume/amount/validOHLCrow, raw0.011price tolerance only; no silent rescaling or rowfilter. If >1%ofobservedrowsoutsidephysicalrange, stopbeforefitting andreportunitmismatch;thisis inputunit validation,not returnfilter.',
      'model_and_labels':'same fixedHGB parameters,originalR41rank20close target,finite20AND60traininglabels,common61purge;annualexpanding2018..2026training2016..prior;exactoriginalrowcounts asserted. Added4fixedblockfeatures31total,no model/horizon/window/grid.',
      'model_parameters':MODEL,'execution':'originaltrial16:100kcash,max10stocks,20dayrebalance,buffer4,notopup,noATR/CPPI,originalfees/T+1/capacity;2armsoriginal27vs31only',
      'novelty':'R20minutevolumeweightedbarcloseproxy andR30highlowclosinglocation failures retained; exactdailyVWAPis stillpricepressureproxy,not actualmoneyflow ornewownershipinformation.',
      'stop_this_space':'all4retained,no ablation,otherwindow/sign/threshold/aggregation/portfolio/riskoverlay rescue afteroutcome;onlyonecandidate;allhistorycontaminated,no cleanOOSclaim',
      'validation':'commonpairedframework all20developmentphaseslocksupportbeforepost2022performance,all20fullphases,cost1.5/2/3/minfee5,chronological2023..2025,fresh/carried2026noannualization,annualpast-only2021..2025selector',
      'seed':20261030,'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'defects':DEFECTS,
      'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],
      'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(OUT/'frozen.json',spec)


def prepare_features():
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);meta,m=cache_data();start=meta['start'];ready=read_json(RECENT/'daily-ready.json');oldD=len(meta['calendar'])-start;newdates=ready['dates'];calendar=np.array(meta['calendar'][start:]+newdates);N=len(meta['symbols']);lookup={s:i for i,s in enumerate(meta['symbols'])}
    warmdates=meta['calendar'][start-19:start];warmopen=np.full((19,N),np.nan,dtype='float32');warm_paths=[ROOT/(d.replace('-','')+'.parquet') for d in warmdates]
    for t,path in enumerate(warm_paths):
        f=pd.read_parquet(path,columns=['code','open']);f=f[f.code.isin(lookup)];ids=f.code.map(lookup).to_numpy(int);warmopen[t,ids]=f.open.to_numpy()
    rawold_path=Path('reports/iter-v2/target-return/cache/raw_open.npy');rawopen=np.vstack([warmopen,np.load(rawold_path,mmap_mode='r'),np.load(RECENT/'cache/raw_open.npy',mmap_mode='r')])
    newhigh=np.full((len(newdates),N),np.nan,dtype='float32');newlow=newhigh.copy();new_paths=[ROOT/(d.replace('-','')+'.parquet') for d in newdates]
    newaf=np.divide(np.load(RECENT/'cache/open.npy'),np.load(RECENT/'cache/raw_open.npy'),out=np.full((len(newdates),N),np.nan,dtype='float32'),where=np.load(RECENT/'cache/raw_open.npy')>0)
    for t,path in enumerate(new_paths):
        f=pd.read_parquet(path,columns=['code','high','low']);f=f[f.code.isin(lookup)];ids=f.code.map(lookup).to_numpy(int);newhigh[t,ids]=f.high.to_numpy()*newaf[t,ids];newlow[t,ids]=f.low.to_numpy()*newaf[t,ids]
    cl=np.vstack([m['close'][start-19:],np.load(RECENT/'cache/close.npy')]);hi=np.vstack([m['high'][start-19:],newhigh]);low=np.vstack([m['low'][start-19:],newlow]);op=np.vstack([m['open'][start-19:],np.load(RECENT/'cache/open.npy')]);amount=np.vstack([m['amount'][start-19:],np.load(RECENT/'cache/amount.npy')]);volume=np.vstack([m['vol'][start-19:],np.load(RECENT/'cache/vol.npy')])
    values,rawvwap,af=vwap_features(cl,hi,low,amount,volume,op,rawopen);rawhigh=hi/af;rawlow=low/af;observed=np.isfinite(rawvwap)&np.isfinite(rawhigh)&np.isfinite(rawlow)&(rawvwap>0)&(rawhigh>=rawlow)&(rawlow>0)
    violation=observed&((rawvwap<rawlow-.011)|(rawvwap>rawhigh+.011));audit=[];auditdates=np.array(warmdates+meta['calendar'][start:]+newdates)
    for year in sorted(set(d[:4] for d in auditdates)):
        take=np.char.startswith(auditdates,year);n=int(observed[take].sum());bad=int(violation[take].sum());audit.append({'year':year,'observed_positive_rows':n,'outside_raw_low_high_plus_0011':bad,'violation_fraction':bad/n if n else 0.})
    pd.DataFrame(audit).to_csv(OUT/'vwap-unit-consistency.csv',index=False,encoding='utf-8-sig');fraction=float(violation.sum()/max(observed.sum(),1));write_json(OUT/'vwap-unit-check.json',{'complete':True,'observed_rows':int(observed.sum()),'violations':int(violation.sum()),'violation_fraction':fraction,'fixed_tolerance_rawprice':.011,'unit_mismatch_stop_fraction':.01,'sourceunits_not_rescaled':True,'strategy_rows_filtered':False})
    if fraction>.01:raise ValueError('daily VWAP outside raw price range in more than1% observed rows; inspect unit report before any fit')
    valid=np.concatenate([np.load(LINEAR/'cache/valid.npy'),np.load(RECENT/'cache/valid.npy')]);values=[x[19:] for x in values];extra=rank_new_features(values,valid);np.save(cache/'extra-ranks.npy',extra);coverage=[]
    for t,date in enumerate(calendar):
        coverage.append({'date':date,'original_valid27':int(valid[t].sum()),**{FEATURES[j]+'_available':int((valid[t]&np.isfinite(extra[t,:,j])).sum()) for j in range(4)}})
    pd.DataFrame(coverage).to_csv(OUT/'feature-availability.csv',index=False,encoding='utf-8-sig')
    identities=[rawold_path,LINEAR/'cache/rank-features.npy',LINEAR/'cache/valid.npy',RECENT/'cache/open.npy',RECENT/'cache/close.npy',RECENT/'cache/amount.npy',RECENT/'cache/vol.npy',RECENT/'cache/raw_open.npy',RECENT/'cache/valid.npy']
    write_json(OUT/'input-identity.json',{'history_data_version':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'raw_paths_read':len(warm_paths)+len(new_paths),'raw_source_version':source_version(warm_paths+new_paths),'cached_input_versions':{str(p):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in identities},'prediction_days':len(calendar),'original_symbols':N,'newfeatures_nativeNaNs_keep_originaleligibility':True,'feature_cache_sha256':hashlib.sha256((cache/'extra-ranks.npy').read_bytes()).hexdigest()})
    write_json(OUT/'features-ready.json',{'complete':True,'newfeatures':4,'days':len(calendar),'same_original_validity':True,'unit_check_violation_fraction':fraction})
    print('R55features',len(calendar),'days','unit violations',round(fraction,6),flush=True)


def prepare():
    freeze();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.json').exists():return
    if not (OUT/'features-ready.json').exists():prepare_features()
    meta,m=cache_data();start=meta['start'];dates=np.array(meta['calendar'][start:]);oldD=len(dates);ready=read_json(RECENT/'daily-ready.json');calendar=np.r_[dates,np.array(ready['dates'])];D=len(calendar);N=len(meta['symbols'])
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');newcube=np.load(RECENT/'cache/features.npy',mmap_mode='r');newvalid=np.load(RECENT/'cache/valid.npy',mmap_mode='r');extra=np.load(cache/'extra-ranks.npy',mmap_mode='r')
    f20=labels(meta,m,20);f60=labels(meta,m,60);target=np.full(valid.shape,np.nan,dtype='float32');counts=np.zeros(oldD,int)
    for t in range(oldD):
        ids=np.flatnonzero(valid[t]&np.isfinite(f20[t])&np.isfinite(f60[t]));counts[t]=len(ids)
        if len(ids):target[t,ids]=(rankdata(f20[t,ids])-.5)/len(ids)-.5
    rank=np.lib.format.open_memmap(cache/'prediction-ranks.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16');fits=[];originalfits=pd.read_csv(BASE/'h20/fit-calendar.csv')
    for year in range(2018,2027):
        begun=time.perf_counter();boundary=int(np.searchsorted(calendar,f'{year}-01-01'));stop=purge_cutoff(boundary,60);mask=np.isfinite(target[:stop]);daycounts=counts[:stop];X=np.column_stack([np.asarray(cube[:stop][mask]),np.asarray(extra[:stop][mask])]);y=target[:stop][mask]
        expected=int(originalfits.loc[originalfits.year.eq(year),'training_rows'].iloc[0]) if year<2026 else int(read_json(RECENT/'training.json')['training_rows']);assert len(y)==expected,(year,len(y),expected)
        model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(daycounts));model_path=cache/f'model-{year}.joblib';joblib.dump(model,model_path);last=int(np.flatnonzero(daycounts)[-1]);assert calendar[last+61]<calendar[boundary]
        fits.append({'year':year,'training_rows':len(y),'last_training_signal':calendar[last],'last_label20_exit':calendar[last+21],'last_matching60_exit':calendar[last+61],'first_prediction_day':calendar[boundary],'feature_count':31,'original_trainrow_count_exact':True,'newfeature_missing_training_values':int(np.isnan(X[:,27:]).sum()),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest()});del X,y;gc.collect()
        for t in np.flatnonzero(np.char.startswith(calendar,str(year))):
            known=valid[t] if t<oldD else newvalid[t-oldD];ids=np.flatnonzero(known);xx=cube[t,ids] if t<oldD else newcube[t-oldD,ids];pred=model.predict(np.column_stack([xx,extra[t,ids]]));seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
            np.testing.assert_array_equal(rank[t]<32767,known)
        pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R55fit',year,round(time.perf_counter()-begun,1),flush=True)
    rank.flush();np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'annual_models':9,'features':31,'original_training_rows_exact':True,'original_prediction_pool_exact':True,'nativeNaNs':True,'no2026labels':True,'rank_sha256':hashlib.sha256((cache/'prediction-ranks.npy').read_bytes()).hexdigest(),'orders_sha256':hashlib.sha256((cache/'orders.npy').read_bytes()).hexdigest(),'frozen_spec_sha256':hashlib.sha256((OUT/'frozen.json').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def configurations():
    return [{'trial_id':i,'model':i,'name':'原27因子对照' if i==0 else '原27因子加4日线精确VWAP特征','cash':100000,'slots':10,'period':20,'buffer':4} for i in [0,1]]


def install_models(a):
    a['modelranks']=[a['ranks'],np.load(OUT/'cache/prediction-ranks.npy',mmap_mode='r')];a['modelorders']=[a['prediction_orders'],np.load(OUT/'cache/orders.npy',mmap_mode='r')]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;i=p['model']
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['modelranks'][i],a['modelorders'][i],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
