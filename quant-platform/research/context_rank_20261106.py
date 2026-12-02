"""R51: add known market context to the SAME frozen cross-sectional rank learner."""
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
from research.absolute_regime_research import market_states,MACROS
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.target_return_research import simulate
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/context-rank-20261106')


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    spec={'timestamp':now,'round':'R51','hypothesis':'samefactorpercentiles may representdifferent stockselectionquality acrossmarketstates;allowfixedshallowrankmodeltolearncontextinteractionsratherthanposthocstoprules',
      'prediction_before_running':'context34 relativeoriginal27 modeldevelopment2018..2022all20phase medianCAGR>=90%baseline,medianDDimprovement>=2pp;otherwisefixedhypothesisnot supported. Full2018..2025CAGR>=22.5%andDD<=20pluschronological/cost/phasechecksrequired beforeadoption;not promised.',
      'features':{'original':'unchanged27causalranks','appended_raw_market_context':MACROS,'context_transform':'rawcausalmarketstates,NOTcrosssectionranks,becausemarketfeaturesconstantacrossstocks;no subsetting/windowselection'},
      'label_and_training':'EXACTR41h20closeforwardcrosssectionrank;matchfiniteh20ANDh60labels,common61daypurge,2016..prior expandingannualfits;identicaltrainrowcounts checked toR41for2018..2025 andoriginal2026training.json;dailyunitweight;all hyperparametersunchanged',
      'model_parameters':MODEL,'execution':'EXACTtrial16:100kcash,max10stocks,20dayrebalance,buffer4,notopup,noATR/CPPI,originalfees/capacity/T+1;new34featuremodelvsoriginal27controlONLY;no portfoliospace orthresholdsearch',
      'novelty':'R12changedlabeltoabsolute10dayopenreturn,netpositivegateandtopup;thisroundchangesONLYmarketcontextonoriginalrank20learner',
      'overfit':'marketcontexteffective sampleunit=dates,notmillionsofstockrows;allhistoricalyearscontaminated. No modelsizesearch,nofeatureablation,onlyoneenhancedcandidate. 2026firstsignal uses2025fitat2025lastclose;2026fit usesno2026labels.',
      'validation':'samefixedtwoarms2018..2025 base,cost2,minfee5,all20developmentphasesandall20fullphases;developmentpassflaglockedbeforepost2022performancecalculation;chronological2023..2025continuation,fresh/carried2026,alltrades;futureperturbationtest formarketstates;yearlystrategyselection2021..2025earlierpathsonly,elsebaseline',
      'seed':20261030,'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'defects':DEFECTS,
      'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026']}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R51 · {now}\n假设：{spec["hypothesis"]}\n预测（运行前）：{spec["prediction_before_running"]}\n改动：在原27因子排名模型追加固定7市场上下文，标签／隔离／样本／费用／执行不变；仅一个新增模型。\n')


def prepare():
    freeze();cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    meta,m=cache_data();start=meta['start'];dates=np.array(meta['calendar'][start:]);oldD=len(dates);ready=read_json(RECENT/'daily-ready.json');newdates=np.array(ready['dates']);D=oldD+len(newdates);N=len(meta['symbols']);calendar=np.r_[dates,newdates]
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');newcube=np.load(RECENT/'cache/features.npy',mmap_mode='r');newvalid=np.load(RECENT/'cache/valid.npy',mmap_mode='r')
    # Rebuild causal macro series using the same historical calculation, then append known2026.
    extended={k:np.vstack([m[k],np.load(RECENT/'cache'/(k+'.npy'))]) for k in ['close','vol','amount']}
    macro=market_states(extended,start);macro.insert(0,'date',calendar);macro.to_csv(OUT/'market-states.csv',index=False,encoding='utf-8-sig');z=macro[MACROS].to_numpy(dtype='float32');assert np.isfinite(z).all()
    oldmacro=pd.read_csv('reports/iter-v2/absolute-regime/market-states.csv')[MACROS].to_numpy(dtype='float32');np.testing.assert_allclose(z[:oldD],oldmacro,rtol=1e-6,atol=1e-7);del extended;gc.collect()
    f20=labels(meta,m,20);f60=labels(meta,m,60);target=np.full(valid.shape,np.nan,dtype='float32');counts=np.zeros(oldD,int)
    for t in range(oldD):
        ids=np.flatnonzero(valid[t]&np.isfinite(f20[t])&np.isfinite(f60[t]));counts[t]=len(ids)
        if len(ids):target[t,ids]=(rankdata(f20[t,ids])-.5)/len(ids)-.5
    rank=np.lib.format.open_memmap(cache/'prediction-ranks.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16');fits=[];originalfits=pd.read_csv(BASE/'h20/fit-calendar.csv')
    for year in range(2018,2027):
        begun=time.perf_counter();boundary=int(np.searchsorted(calendar,f'{year}-01-01'));stop=purge_cutoff(boundary,60);mask=np.isfinite(target[:stop]);daycounts=counts[:stop]
        X=np.column_stack([np.asarray(cube[:stop][mask]),np.repeat(z[:stop],daycounts,axis=0)]);y=target[:stop][mask]
        expected=int(originalfits.loc[originalfits.year.eq(year),'training_rows'].iloc[0]) if year<2026 else read_json(RECENT/'training.json')['training_rows'];assert len(y)==expected,(year,len(y),expected)
        model=HistGradientBoostingRegressor(**MODEL);model.fit(X,y,sample_weight=daily_sample_weights(daycounts));joblib.dump(model,cache/f'model-{year}.joblib');last=int(np.flatnonzero(daycounts)[-1]);assert calendar[last+61]<calendar[boundary]
        fits.append({'year':year,'training_rows':len(y),'first_training_signal':calendar[0],'last_training_signal':calendar[last],'last_label20_exit':calendar[last+21],'last_matching60_exit':calendar[last+61],'first_prediction_day':calendar[boundary],'feature_count':34,'matched_original_training_rows':True})
        del X,y;gc.collect()
        for t in np.flatnonzero(np.char.startswith(calendar,str(year))):
            v=valid[t] if t<oldD else newvalid[t-oldD];ids=np.flatnonzero(v);xx=cube[t,ids] if t<oldD else newcube[t-oldD,ids];pred=model.predict(np.column_stack([xx,np.repeat(z[t][None,:],len(ids),axis=0)]));seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
        pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');print('R51fit',year,round(time.perf_counter()-begun,1),flush=True)
    rank.flush();np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'annual_models':9,'features':34,'training_rows_identical_to_baseline':True,'macro_history_matches':True,'no2026labels':True})


def configurations():
    return [{'trial_id':i,'model':i,'name':'原27因子对照' if i==0 else '原27因子加7市场上下文','cash':100000,'slots':10,'period':20,'buffer':4} for i in [0,1]]


def install_models(a):
    a['modelranks']=[a['ranks'],np.load(OUT/'cache/prediction-ranks.npy',mmap_mode='r')];a['modelorders']=[a['prediction_orders'],np.load(OUT/'cache/orders.npy',mmap_mode='r')]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;i=p['model']
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['modelranks'][i],a['modelorders'][i],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare']);args=parser.parse_args();{'freeze':freeze,'prepare':prepare}[args.stage]()
