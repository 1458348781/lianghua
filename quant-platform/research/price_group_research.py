"""R14: monthly trailing price clusters, group trend and within-group selection."""
from __future__ import annotations
import argparse
import itertools
import sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans
from research.common import read_json,write_json,digest
from research.factor_census import OUT as CENSUS,cache_data
from research.target_return_research import OUT as R1,load_execution,simulate,stats
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/price-group')
NAMES=['own20+reverse5','own60+reverse5','group20+reverse5','group60+reverse5','group20+lowvol20']


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已有登记')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R14','goal':{'netCAGR':.3,'DD':.2},
      'hypothesis':'price-coherent groups may expose persistent relative demand;stronggroup plus stockreversal/lowvol could avoid buyingweakthemes and reducecrowding',
      'prediction':'groupfeatures may improve regime selection, butclusterscanbeunstable andallgroupscanfall;no guaranteedtarget',
      'grouping':'monthly firstsignaldate,onlytrailing120adjusteddailyreturns;age250,atleast100actualquoted/positivevolsessions,activetoday;stockdemean/unitstd;MiniBatchKMeans20,batch512,n_init3,maxiter100,reassignment0,seed20261030',
      'asof':'clustersfixedwithinmonth,stocknotassignedfirstdate staysunknownuntilnextmonth;newmonthgroups onlyaffectordersnextday;not industry labels',
      'features':'currenteligiblegroupmedianindividualret20/ret60,then crosssectionalrank;signalstock reversal5orlowstd20;scoreequalaverageranks;own20/own60baselines use identicalgroup-known universe',
      'models':NAMES,'space':'5models×N5/10×period5/20×cash100k/1m×groupcapoff/2×ATRoff/3=160',
      'new_scenarios':160,'cumulative_conservative_scenarios':3364,'primary_eval':['2016-01-01','2025-12-31'],
      'execution':'samepriorclose/nextopen,rawwholelots,cash95max,historycapacity.005,feesunchanged,legacy4.8sellblock,buffer4;groupcapcheckedbeforebuyandrebalancegroupoverflowintentssellweakerranks,butblockedexitcanviolatecap',
      'risk':'actualDD20admission,notguaranteedcap;no leverage/no short;50%initialequityfloorretained',
      'validation':'pairedown/grouptrends,groupcrowdingobservations,cost2,minfee5,annualtrainonly2016..priorfor2020..2025,conditionalstatisticsandminutes;oldhistorycontaminated',
      'round_budget':'160,no extra clusterK/windows/weights afterresult','defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R14 价格群组轮动

在旧行业分类缺失的条件下，只用过去价格相关模式形成群组，不使用任何未来行业标签。每月第一个信号日，用截至当日的120日复权日收益，股票自身去均值/标准差标准化，固定20个MiniBatchKMeans群组。需要上市观察250日、120日中至少100个真实报价成交日且当前有交易；月内分组不变，不偷用月底信息。
群组不等于行业，也不是行业中性化。组别可变、全部组都可能一起下跌。群组趋势用当前有效成员ret20/60的中位数，随后横截面秩化，与个股5日反转或低20日波动等权。个股自身20/60日动量+反转为相同已分组股票池的对照，避免把新过滤当群组收益。
5评分×5/10只×5/20日调仓×10万/100万×每组最多2只或不限×ATR无/3=160。所有参数在运行前固定，不调聚类数和窗口。分组约束不仅改排名：新买前查真实持仓数，调仓时对同组超额持仓发出卖较弱排名意图；停牌/跌停/容量受阻仍可能暂时超过目标上限，必须披露。
信号收盘后可知、次日开盘交易，原费用、整手、历史容量与保守卖出不变，目标95%股票、现金不借贷。ATR、补仓、减仓照原规则。评估2016—2025，含2016/2018等弱年；无监督分组只预热过去价格，不使用未来收益训练。不能把这个与2018起的学习型结果混排成同区间冠军。
训练选择只用此前收益，风险按用户20%总回撤、正CAGR、120完整交易和每年12次验收，不附加旧年度10%限制。全部160配置保留，失败再换新机制，不事后细化参数。
''',encoding='utf-8')


def prepare():
    meta,a=load_execution();_,m=cache_data();D,N=a['open'].shape;start=meta['start'];calendar=np.array(meta['calendar'][start:]);cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True)
    close=np.asarray(m['close']);real=(close>0)&(m['vol']>0);marks=pd.DataFrame(close).ffill().to_numpy(dtype='float32');ret=np.full(marks.shape,np.nan,dtype='float32')
    np.divide(marks[1:],marks[:-1],out=ret[1:],where=(marks[1:]>0)&(marks[:-1]>0));ret[1:]-=1
    groups=np.lib.format.open_memmap(cache/'groups.npy',mode='w+',dtype='int16',shape=(D,N));groups[:]=-1
    lastmonth='';labels=np.full(N,-1,dtype='int16');fits=[]
    for t,date in enumerate(calendar):
        if date[:7]!=lastmonth:
            absolute=start+t;history=ret[absolute-119:absolute+1]
            count=real[absolute-119:absolute+1].sum(axis=0);sd=np.nanstd(history,axis=0,ddof=1)
            eligible=real[absolute]&(m['age'][absolute]>=250)&(count>=100)&np.isfinite(sd)&(sd>1e-8)
            ids=np.flatnonzero(eligible);x=np.nan_to_num(history[:,ids].T,nan=0.).astype('float32');x-=x.mean(axis=1,keepdims=True);x/=np.maximum(x.std(axis=1,keepdims=True),1e-8)
            model=MiniBatchKMeans(n_clusters=20,batch_size=512,n_init=3,max_iter=100,reassignment_ratio=0,random_state=20261030)
            labels[:]=-1;labels[ids]=model.fit_predict(x).astype('int16');lastmonth=date[:7]
            fits.append({'signal_date':date,'history_start':meta['calendar'][absolute-119],'history_end':date,'stocks':len(ids),'groups':20})
            if len(fits)%24==0:print('R14monthlyclusters',len(fits),flush=True)
        groups[t]=labels
    groups.flush();pd.DataFrame(fits).to_csv(OUT/'cluster-fit-calendar.csv',index=False,encoding='utf-8-sig')
    raw={key:np.load(CENSUS/'cache'/(key+'.npy'),mmap_mode='r') for key in ['ret_5','ret_20','ret_60','std_20']}
    allowed=np.load(R1/'cache/rank-00.npy',mmap_mode='r')<32767
    rankmaps=[np.lib.format.open_memmap(cache/f'rank-{j}.npy',mode='w+',dtype='int16',shape=(D,N)) for j in range(5)]
    for r in rankmaps:r[:]=32767
    orders=np.full((5,D,60),-1,dtype='int16')
    for t in range(D):
        valid=allowed[t]&(groups[t]>=0)
        for x in raw.values():valid&=np.isfinite(x[t])
        ids=np.flatnonzero(valid)
        if len(ids)<60:continue
        group20=np.full(len(ids),np.nan);group60=np.full(len(ids),np.nan)
        for label in range(20):
            take=groups[t,ids]==label
            if take.any():group20[take]=np.median(raw['ret_20'][t,ids[take]]);group60[take]=np.median(raw['ret_60'][t,ids[take]])
        rev=rankdata(-raw['ret_5'][t,ids]);low=rankdata(-raw['std_20'][t,ids]);r20=rankdata(raw['ret_20'][t,ids]);r60=rankdata(raw['ret_60'][t,ids])
        g20=rankdata(group20);g60=rankdata(group60)
        scores=[r20+rev,r60+rev,g20+rev,g60+rev,g20+low]
        for j,score in enumerate(scores):
            seq=ids[np.argsort(-score,kind='stable')];rankmaps[j][t,seq]=np.arange(1,len(seq)+1);orders[j,t]=seq[:60]
    for r in rankmaps:r.flush()
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'monthly_fits':len(fits),'groups':20,'causal':True})


def configurations():
    return [{'trial_id':i,'model_name':NAMES[model],'model':model,'slots':n,'period':p,'cash':c,'groupcap':cap,'atr_on':atr,'buffer':4}
       for i,(model,n,p,c,cap,atr) in enumerate(itertools.product(range(5),[5,10],[5,20],[100000,1000000],[0,2],[0,1]))]


def execute(a,p,lo=1,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;cache=OUT/'cache';model=p['model']
    rank=np.load(cache/f'rank-{model}.npy',mmap_mode='r');orders=np.load(cache/'orders.npy',mmap_mode='r')[model];groups=np.load(cache/'groups.npy',mmap_mode='r')
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.,0.,.2,False,None,None,groups,p['groupcap'])


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']+1:]);years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        for year in range(2016,2026):
            ok=years==year;s=stats(r[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),'capacity_events':int(ms[4]),
          'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(x>0 for x in yr),'round':'R14','params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
        if (p['trial_id']+1)%40==0:print('R14trials',p['trial_id']+1,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'configs':160,'cumulative_conservative_scenarios':3364})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
