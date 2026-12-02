"""R3 fixed slow-rotation hypothesis: medium trend excluding last20 days."""
from __future__ import annotations
import sys
import argparse
import itertools
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research.common import write_json,read_json,digest
from research.target_return_research import OUT as PRIOR,load_execution,simulate,stats
from research.factor_census import OUT as CENSUS
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/slow-rotation')
NAMES=['momentum120_ex20','momentum250_ex20','momentum120_ex20+lowvol60','momentum250_ex20+lowvol60']


def freeze():
    if (OUT/'frozen.json').exists():raise FileExistsError('已有预注册')
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R3','trial_count':144,
      'hypothesis':'medium trend excluding newest20 sessions and low volatility can retain drift with lower turnover; small cash may lessen participation capacity drag',
      'prediction':'cost drag smaller than R1/R2;40% still unlikely with robust risk and liquidity. Do not adjust after measurement.',
      'models':NAMES,'formulas':{'momentum120_ex20':'(1+ret120)/(1+ret20)-1','momentum250_ex20':'(1+ret250)/(1+ret20)-1','lowvol60':'negative std60','pairs':'equal within-day percentile ranks'},
      'slots':[5,10,30],'rebalance_sessions':[20,60,120],'market':[0,1],'initial_cash':[100000,1000000],
      'data':['2016-01-01','2025-12-31'],'score_timing':'T close rank -> T+1 open, never same-day ranking/fill',
      'execution':'same R1 cash,rawprice lots100,prior20 amount>=20m,.5% participation,opening gap-4..4%,conservative lower-limit sell,95%target,retain until rank>2N,missing>60mark0',
      'risk':'no individual7% or account10% liquidation overlay for this structural low-turnover hypothesis; keep 50%equity no-entry floor; admission maxDD10% unchanged, no risk threshold relaxation',
      'cost':{'commission_each':.0003,'stamp_sell':.001,'slippage_each':.001,'minimum_commission_baseline':0},
      'validation':'cost2,per-orderminimumcommission5 sensitivity,adjacent parameters,expanding annual selection,DSR/PBO; all history contaminated, pending future; minute audit ifpositive',
      'selection':'train prior years only;cagr>0,DD<=10,worstyear>=-10,closed>=120,minyearclosed>=12; rankSharpe, tie lower turnover/id; no eligible=>cash',
      'search_stop':'144 then stop R3; do not append parameters after result','target_confirmed':False,
      'cumulative_target_configuration_count':1464,'other_engine_runs':'240 annual R2 resets and failed implementation runs separately recorded, not unique configs',
      'data_version':read_json(PRIOR/'frozen.json')['data_version'],'defects':DEFECTS})
    (OUT/'方案.md').write_text('''# R3 长周期低换手轮动

R1多日反转组合最高年化12.04%、R2隔夜日频成本不足。本轮检验中期趋势而非追加反转阈值：过去120/250日收益剔除最新20日，分别单独或等权加入低60日波动，共4模型。
冻结4×5/10/30只×20/60/120日调仓×是否MA60市场过滤×10万/100万元=144组。保持100股整手、95%目标、历史均量/金额参与率0.5%、0.03%佣金双边+0.1%印花卖+0.1%滑点双边。保持原始证券和流动性过滤，不增加财务/行业信息。
本轮结构不设7%个股止损或10%账户触发清仓，避免机械短止损破坏长周期持仓；风险验收仍要求最大回撤<=10%，没有把允许回撤放宽。50%权益保护保留，不借款，不加杠杆。固定2倍排名保留缓冲。信号前一收盘，次日开盘，后续才能卖。
选择仍按逐年此前训练；所有144组全报，失败不删。额外对最高组合施加费用翻倍、最低每笔佣金5元敏感性（不改主成本），查小资金成本被低估的程度。至少144+原1296+隔夜24=1464目标研究配置，其他普查也构成累计检验；不能拿样本内新高宣布有效。
若有正值，抽查分钟；开盘价对上不等于有足够集合竞价量。达到40%仍需风险、容量和未来证据。144组后结束本轮，不因结果加调参。
''',encoding='utf-8')


def configurations():
    return [{'trial_id':i,'model':m,'model_name':NAMES[m],'slots':n,'period':h,'market':f,'cash':c}
        for i,(m,n,h,f,c) in enumerate(itertools.product(range(4),[5,10,30],[20,60,120],[0,1],[100000,1000000]))]


def prepare(meta,a):
    cache=OUT/'cache';cache.mkdir(parents=True,exist_ok=True);D,N=a['open'].shape
    r20=np.load(CENSUS/'cache/ret_20.npy',mmap_mode='r');r120=np.load(CENSUS/'cache/ret_120.npy',mmap_mode='r')
    r250=np.load(CENSUS/'cache/ret_250.npy',mmap_mode='r');vol=np.load(CENSUS/'cache/std_60.npy',mmap_mode='r')
    eligible=np.load(PRIOR/'cache/rank-00.npy',mmap_mode='r')<32767
    values=[(1+r120)/(1+r20)-1,(1+r250)/(1+r20)-1,-np.asarray(vol)]
    rr=[]
    for x in values:
        result=np.full((D,N),np.nan,dtype='float32')
        for t in range(D):
            ids=np.flatnonzero(eligible[t]&np.isfinite(x[t]))
            if len(ids):result[t,ids]=(rankdata(x[t,ids])-.5)/len(ids)
        rr.append(result)
    orders=np.full((4,D,60),-1,dtype='int16')
    scores=[rr[0],rr[1],(rr[0]+rr[2])/2,(rr[1]+rr[2])/2]
    for j,x in enumerate(scores):
        ranks=np.lib.format.open_memmap(cache/f'rank-{j}.npy',mode='w+',dtype='int16',shape=(D,N));ranks[:]=32767
        for t in range(D):
            ids=np.flatnonzero(np.isfinite(x[t]));sort=ids[np.argsort(-x[t,ids],kind='stable')]
            ranks[t,sort]=np.arange(1,len(sort)+1);orders[j,t,:min(60,len(sort))]=sort[:60]
        ranks.flush()
    np.save(cache/'orders.npy',orders)
    write_json(OUT/'prepared.json',{'complete':True,'models':4,'shape':[D,N]})


def execute(a,p,lo=1,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    ranks=np.load(OUT/'cache'/f'rank-{p["model"]}.npy',mmap_mode='r');orders=np.load(OUT/'cache/orders.npy',mmap_mode='r')
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],ranks,orders[p['model']],a['risk_on'],
           lo,hi,p['slots'],p['period'],p['market'],2,mult,float(p['cash']),record,False,minfee)


def run():
    meta,a=load_execution()
    if not (OUT/'prepared.json').exists():prepare(meta,a)
    dates=np.array(meta['calendar'][meta['start']+1:]);years=np.array([int(d[:4]) for d in dates]);rows=[];annual=[];rr=[];cc=[]
    for p in configurations():
        result=execute(a,p);ret,nav,ex,to,ms,_,_,_,_,closed=result;rr.append(ret);cc.append(closed);yr=[]
        for year in range(2016,2026):
            ok=years==year;s=stats(ret[ok]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[ok].sum())})
        rows.append({**p,**stats(ret),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'blocked_buys':int(ms[2]),'blocked_sells':int(ms[3]),
          'capacity_events':int(ms[4]),'write_downs':int(ms[5]),'residual':int(ms[6]),'bankrupt':bool(ms[7]),'exposure':float(ex.mean()),
          'annual_turnover':float(to.mean()*252),'worst_year':min(yr),'positive_years':sum(v>0 for v in yr),
          'round':'R3','data_version':read_json(OUT/'frozen.json')['data_version'],'params_hash':digest(p),'return_path_hash':digest(np.round(ret,12).tolist())})
        if (p['trial_id']+1)%36==0:print('R3',p['trial_id']+1,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig')
    np.save(OUT/'returns.npy',np.asarray(rr));np.save(OUT/'closed_daily.npy',np.asarray(cc))
    write_json(OUT/'search_status.json',{'complete':True,'trials':144,'cumulative_target_configurations':1464})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);args=p.parse_args()
    {'freeze':freeze,'run':run}[args.stage]()
