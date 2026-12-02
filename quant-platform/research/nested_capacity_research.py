"""R18: choose model capacity strictly inside each historical training period."""
from __future__ import annotations
import argparse,gc,hashlib,itertools,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from research.common import read_json,write_json,digest
from research.factor_census import cache_data,labels
from research.regularized_factor_research import OUT as LINEAR,purge_cutoff
from research.nonlinear_factor_research import OUT as BASE,MODEL,daily_sample_weights
from research.target_return_research import load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/nested-capacity')
CAPACITIES=[(7,3),(15,4),(31,5)]


def hac_mean_se(values,lags=21):
    x=np.asarray(values,float);x=x[np.isfinite(x)];n=len(x)
    if n<2:return np.nan
    residual=x-x.mean();v=np.dot(residual,residual)/n
    for lag in range(1,min(lags,n-1)+1):
        v+=2*(1-lag/(lags+1))*np.dot(residual[lag:],residual[:-lag])/n
    return float(np.sqrt(max(v,0.)/n))


def one_se_choice(means,errors):
    means=np.asarray(means,float);errors=np.asarray(errors,float);best=int(np.nanargmax(means))
    return int(np.flatnonzero(means>=means[best]-errors[best])[0])


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat();prediction='原模型可能欠拟合；仅在过去训练期内选复杂度，可能提高排序，但更复杂也可能只增加噪声，不以同年收益选模型。'
    sources=[Path(__file__),Path('research/target_return_research.py')]
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R18','hypothesis':'original7leaf shallow trees may underfit cross-factor interactions; nested training-only capacity choice tests this without testyear tuning',
      'prediction':prediction,'features':'original27causalranks','target':'original20dayclose centeredrank,annualexpanding2016..prioryear,exitpurge21',
      'capacity_candidates':CAPACITIES,'other_hyperparameters':MODEL,
      'inner_split':'last126available signal dates before outerpurgecutoff as validation;innertraining exits strictlybefore firstvalidation signal;validation labels allbefore outertestfirstdate',
      'inner_selection':'daily validation RankIC mean,HAC21lagSE;smallestcapacity within1SE(best) ofbestmean;no outeryearreturns observed by selector;selectedcapacityrefitallpriorpurgedlabels',
      'space':'expanding7leafcontrol/nestedcapacity×N5/10/30×period5/10/20×cash100k/1m×ATRoff/3=72;buffer4,95%cashmax,target;originalfees/capacity/legacyfills',
      'configs':72,'capacity_validation_evaluations':24,'cumulative_conservative_scenarios':3868,
      'count_note':'3772 prior+72portfolio evaluations+24 innercapacity comparisons;not3868 independent strategies;DSRN10000 remains sensitivity',
      'range':['2018-01-01','2025-12-31'],'code_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
      'data_version':read_json(BASE/'frozen.json').get('data_version','inherited R1/census cache'),
      'stop':'do not change candidatecapacities/validationlength/selectionrule afteroutcomes','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R18 · {now}\n假设：原浅层模型可能欠拟合因子交互。\n预测（运行前）：{prediction}\n改动：只在训练期内部按固定7/15/31叶选择复杂度，采用一标准误规则偏向简单模型；其余不变。\n72组合行，另记24次内部模型比较，结果待运行。\n')


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;dates=np.array(meta['calendar'][meta['start']:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    cube=np.load(LINEAR/'cache/rank-features.npy',mmap_mode='r');valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');future=labels(meta,m,20)
    target=np.full((D,N),np.nan,dtype='float32');counts=np.zeros(D,int)
    for t in range(D):
        ids=np.flatnonzero(valid[t]&np.isfinite(future[t]));counts[t]=len(ids)
        if len(ids):target[t,ids]=(rankdata(future[t,ids])-.5)/len(ids)-.5
    rank=np.lib.format.open_memmap(cache/'ranks-1.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767;orders=np.full((D,60),-1,dtype='int16');fits=[];selection=[];daily=[]
    for year in range(2018,2026):
        begun=time.perf_counter();boundary=int(np.searchsorted(dates,f'{year}-01-01'));outerstop=purge_cutoff(boundary,20);valstart=outerstop-126;innerstop=purge_cutoff(valstart,20)
        mask=np.isfinite(target[:innerstop]);count=counts[:innerstop];X=np.asarray(cube[:innerstop][mask]);y=target[:innerstop][mask];sw=daily_sample_weights(count);means=[];errors=[]
        for ci,(leaves,depth) in enumerate(CAPACITIES):
            settings={**MODEL,'max_leaf_nodes':leaves,'max_depth':depth};model=HistGradientBoostingRegressor(**settings);model.fit(X,y,sample_weight=sw);ics=[]
            for t in range(valstart,outerstop):
                ids=np.flatnonzero(np.isfinite(target[t]));pred=model.predict(np.asarray(cube[t,ids]));ic=float(np.corrcoef(rankdata(pred),target[t,ids])[0,1]);ics.append(ic)
                daily.append({'prediction_year':year,'capacity':ci,'validation_date':dates[t],'IC':ic})
            means.append(float(np.nanmean(ics)));errors.append(hac_mean_se(ics));print('R18inner',year,leaves,'IC',round(means[-1],4),flush=True)
        chosen=one_se_choice(means,errors)
        for ci,(leaves,depth) in enumerate(CAPACITIES):selection.append({'year':year,'candidate':ci,'leaves':leaves,'depth':depth,'mean_IC':means[ci],'HAC21_SE':errors[ci],'selected':ci==chosen})
        del X,y,sw,model;gc.collect();mask=np.isfinite(target[:outerstop]);X=np.asarray(cube[:outerstop][mask]);y=target[:outerstop][mask];count=counts[:outerstop]
        leaves,depth=CAPACITIES[chosen];model=HistGradientBoostingRegressor(**{**MODEL,'max_leaf_nodes':leaves,'max_depth':depth});model.fit(X,y,sample_weight=daily_sample_weights(count));joblib.dump(model,cache/f'model-{year}.joblib')
        last=int(np.flatnonzero(count)[-1]);innerlast=int(np.flatnonzero(counts[:innerstop])[-1]);assert dates[innerlast+21]<dates[valstart];assert dates[last+21]<dates[boundary]
        fits.append({'year':year,'inner_last_training_exit':dates[innerlast+21],'first_validation_signal':dates[valstart],'last_validation_exit':dates[outerstop-1+21],
          'last_training_exit':dates[last+21],'first_prediction_date':dates[boundary],'chosen_leaves':leaves,'chosen_depth':depth,'training_rows':len(y),'elapsed_seconds':time.perf_counter()-begun})
        del X,y;gc.collect()
        for t in np.flatnonzero(np.char.startswith(dates,str(year))):
            ids=np.flatnonzero(valid[t]);pred=model.predict(np.asarray(cube[t,ids]));seq=ids[np.argsort(-pred,kind='stable')];rank[t,seq]=np.arange(1,len(seq)+1);orders[t,:min(60,len(seq))]=seq[:60]
        pd.DataFrame(fits).to_csv(OUT/'fit-calendar.csv',index=False,encoding='utf-8-sig');pd.DataFrame(selection).to_csv(OUT/'capacity-selection.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(daily).to_csv(OUT/'inner-validation-IC.csv',index=False,encoding='utf-8-sig');print('R18year',year,'chosen',leaves,flush=True)
    rank.flush();np.save(cache/'orders-1.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'annual_models':8,'inner_models':24})


def configurations():
    return [{'trial_id':i,'model':model,'model_name':'nested-capacity' if model else 'original7leaf-control','slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(model,n,p,c,at) in enumerate(itertools.product([0,1],[5,10,30],[5,10,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    rank=np.load(BASE/'cache/prediction-ranks.npy' if p['model']==0 else OUT/'cache/ranks-1.npy',mmap_mode='r')
    orders=np.load(BASE/'cache/orders.npy' if p['model']==0 else OUT/'cache/orders-1.npy',mmap_mode='r');atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
      p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'));dates=dates[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        for year in range(2018,2026):
            take=years==year;s=stats(r[take]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[take].sum())})
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(v>0 for v in yr),'round':'R18','params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'configs':72,'inner_model_comparisons':24,'cumulative_conservative_scenarios':3868})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
