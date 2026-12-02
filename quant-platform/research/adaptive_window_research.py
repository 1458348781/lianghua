"""R17: fixed three-year rolling learner versus expanding learner."""
from __future__ import annotations
import argparse,hashlib,itertools,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,read_json,digest
from research.target_return_research import load_execution,simulate,stats
from research.nonlinear_factor_research import OUT as BASE,prepare as fit
from research.multihorizon_ensemble import consensus
from research.turnover_tail_research import OUT as TAIL
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/adaptive-window')
NAMES=['expanding-control','rolling3years','equal-rank-expanding-rolling']


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已登记')
    now=datetime.now(timezone.utc).isoformat()
    prediction='滚动近3年训练可能改善结构变化后的排序，减少旧机制拖累；但训练样本减少也可能恶化，不假定达到30/20。'
    sourcefiles=[Path(__file__),Path('research/nonlinear_factor_research.py'),Path('research/target_return_research.py')]
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'R17','hypothesis':'expanding training may dilute current microstructure;fixed recent3calendar-year training may adapt without learning-window search',
      'prediction':prediction,'change':'only training history,original27rankfeatures,HGBhyperparams,20dayclose ranklabels and dailyweights unchanged',
      'training':'each2018..2025 uses max(2016,year-3)..prioryear,strict label exitpurge21sessions;first2018 uses2016/17,sameasexpanding;no within-year tuning',
      'mixes':NAMES,'ensemble':'fixed50/50rankmean,not fitted to outcomes','space':'3models×N5/10/30×period5/10/20×cash100k/1m×ATRoff/3=108;buffer4,95%,legacyfills,no leverage,original costs/capacity',
      'configs':108,'control_evaluations':36,'new_configurations':72,'cumulative_conservative_scenarios':3772,'range':['2018-01-01','2025-12-31'],
      'data_version':read_json(BASE/'frozen.json').get('data_version','inherited frozen R1/census cache'),
      'code_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sourcefiles},
      'validation':'yearly fits first/lastsignal/exits recorded;initialyear rolling/expanding predictions exactrank equality;cost2,minfee5,original21.59baseline reproduction;historycontaminated',
      'stop':'only3yearsfixed,do not testotherhistorywindows afterresult;nextmechanismseparate','defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:
        f.write(f'\n\n### R17 · {now}\n假设：旧样本稀释当前机制，近3年滚动训练可更快适应。\n预测（运行前）：{prediction}\n改动：只改训练历史；模型、标签、成本与交易约束不动；等权排序融合固定为50/50。\n配置：108行，含36行扩展训练对照。结果待运行，保留本预测原文。\n')


def prepare():
    if not (OUT/'rolling/prepared.json').exists():fit(out=OUT/'rolling',negative_control=False,training_years=3)
    sources=[np.load(BASE/'cache/prediction-ranks.npy',mmap_mode='r'),np.load(OUT/'rolling/cache/prediction-ranks.npy',mmap_mode='r')]
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);mask=np.char.startswith(calendar,'2018')
    np.testing.assert_array_equal(sources[0][mask],sources[1][mask])
    D,N=sources[0].shape;cache=OUT/'cache';cache.mkdir(exist_ok=True);orders=np.full((3,D,60),-1,dtype='int16')
    for j,components in enumerate([(0,),(1,),(0,1)]):
        rank=np.lib.format.open_memmap(cache/f'ranks-{j}.npy',mode='w+',dtype='int16',shape=(D,N));rank[:]=32767
        for t in range(D):
            ids=consensus(np.stack([x[t] for x in sources]),components);rank[t,ids]=np.arange(1,len(ids)+1);orders[j,t,:min(60,len(ids))]=ids[:60]
        rank.flush()
    np.save(cache/'orders.npy',orders);write_json(OUT/'prepared.json',{'complete':True,'rolling_models':8,'initial2018rank_difference':0})


def configurations():
    return [{'trial_id':i,'model':m,'model_name':NAMES[m],'slots':n,'period':p,'cash':c,'atr_on':at,'buffer':4}
      for i,(m,n,p,c,at) in enumerate(itertools.product(range(3),[5,10,30],[5,10,20],[100000,1000000],[0,1]))]


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;rank=np.load(OUT/f'cache/ranks-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')[p['model']]
    atr=np.load(TAIL/'cache/atr20.npy',mmap_mode='r');weights=np.full(len(a['open']),.95,dtype='float32')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],rank,orders,a['risk_on'],lo,hi,
       p['slots'],p['period'],0,4,mult,float(p['cash']),record,False,minfee,weights,True,atr,3. if p['atr_on'] else 0.)


def run():
    if not (OUT/'prepared.json').exists():prepare()
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        z=execute(a,p,lo);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        for year in range(2018,2026):
            take=years==year;s=stats(r[take]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[take].sum())})
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(v>0 for v in yr),'round':'R17','params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc));np.save(OUT/'dates.npy',dates)
    write_json(OUT/'search_status.json',{'complete':True,'configs':108,'cumulative_conservative_scenarios':3772})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','run']);args=parser.parse_args();{'freeze':freeze,'run':run}[args.stage]()
