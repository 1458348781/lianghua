"""D39: incremental daily value of selling OLD inventory then optionally repurchasing."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from research.common import write_json
from research.target_return_research import load_execution
from research.regularized_factor_research import OUT as LINEAR
from research.dip_execution_research import DATA,CLOCK,continuous_clock_mask
from research.nested_capacity_research import hac_mean_se
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/inventory-overlay-diagnosis')


def geometry(frame,symbols,opening,pre):
    N=len(symbols);frame=frame.drop_duplicates(['code','trade_time'],keep='last');ids=pd.Index(symbols).get_indexer(frame.code);clock=pd.Index(CLOCK).get_indexer(frame.trade_time.str[-8:]);op=frame.open.to_numpy(float);hi=frame.high.to_numpy(float);low=frame.low.to_numpy(float);vol=frame.vol.to_numpy(float)
    valid=(ids>=0)&(clock>=0)&np.isfinite(op)&(op>0)&np.isfinite(low)&(low>0)&np.isfinite(vol)&(vol>=0)
    ids=ids[valid];clock=clock[valid];op=op[valid];hi=hi[valid];low=low[valid];vol=vol[valid];sort=np.lexsort((clock,ids));ids=ids[sort];clock=clock[sort];op=op[sort];hi=hi[sort];low=low[sort];vol=vol[sort]
    first=np.full(N,np.nan);atopen=clock==0;first[ids[atopen]]=op[atopen];known=np.isfinite(first)&(opening>0)&(np.abs(first-opening)<=np.maximum(.011,.001*opening))
    volume=np.zeros((len(CLOCK),N),dtype='float32');volume[clock,ids]=vol;price=np.full((2,N),np.nan,dtype='float32');times=np.full((2,N),-1,dtype='int16')
    up=known[ids]&np.isfinite(hi)&(hi>=first[ids]*1.02);trigger=np.full(N,len(ids),dtype=np.int64);np.minimum.at(trigger,ids[up],np.flatnonzero(up));stock=np.flatnonzero(trigger<len(ids)-1);sale=trigger[stock]+1
    ok=(ids[sale]==stock)&(vol[sale]>0)&continuous_clock_mask(clock[sale])&(op[sale]>pre[stock]*.952);stock=stock[ok];sale=sale[ok];price[0,stock]=op[sale];times[0,stock]=clock[sale];salerow=np.full(N,-1,dtype=np.int64);salerow[stock]=sale
    after=(salerow[ids]>=0)&(np.arange(len(ids))>=salerow[ids]);down=after&(low<=price[0,ids]*.99);trigger[:]=len(ids);np.minimum.at(trigger,ids[down],np.flatnonzero(down));stock=np.flatnonzero(trigger<len(ids)-1);buy=trigger[stock]+1
    with np.errstate(divide='ignore',invalid='ignore'):gap=op[buy]/pre[stock]-1
    ok=(ids[buy]==stock)&(vol[buy]>0)&continuous_clock_mask(clock[buy])&(gap>=-.04)&(gap<=.04);stock=stock[ok];buy=buy[ok];price[1,stock]=op[buy];times[1,stock]=clock[buy]
    return price,times,volume,known


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat()
    write_json(OUT/'frozen.json',{'timestamp':now,'round':'D39','type':'old-inventory eventlevel incremental-value gate,NOT a fullyfunded strategy',
      'hypothesis':'alreadyowned stock can be partially sold on intradayrise and boughtbackafterretreat without sellingnewlyboughtshares;netincrementover holding may supplement existingalpha',
      'prediction':'across ALL eligible stockdaysincluding no trade0,increment vs holding >=.0005 perday,entrydaymeanHAC21 t>=2,andcost2increment>0;otherwise do not implement thisoverlay',
      'rule':'onecyclemax:high>=opening*1.02 thenNEXTobservedbaropen sell100OLDshares;after sale fillbar orlater low<=rawsalequote*.99 thenNEXTobservedbaropen buyback100;no laterretries or optimizedthresholds',
      'Tplus1':'hypothetically100shares availablebeforetoday;never short/borrow;repurchasedshares cannot be resoldtoday;allfills continuousclockonly,no closingauction',
      'capacity':'previous20sameclock5%shares andprior20day .5%absolutequantity/notional;repurchase onlyifremainingdailybudgetandownnet saleproceeds can fund100shares includingfees;otherwisecash retained',
      'cashflows':'completedrebuy:net saleproceeds-minusactualbuycost;no rebuy:netsaleproceeds-minus100*dayclose mark;no sale:0;allnormalizedby100*officialpreclose',
      'sample':'originalpreviousclose27validpool,sourceopeningagreement;2018..2025primary;2016..2017capacitywarmup;missingcurrentclose labels counted not treatedasprofit',
      'costs':'originalcommission.0003each,stampsell.001,slip.001each;baseline/double/minimumcommission5sensitivity',
      'limitation':'dailygiven-old-inventory diagnosis doesNOT replenishinventoryforfree acrossdays;no annualization/CAGR;positivegatewouldstillrequirefullinventory/cashstate simulator andportfolio comparison',
      'stop':'one2%up/1%down specification only,no threshold/windowrescue ifnegative','history_contaminated':True,'defects':DEFECTS})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### D39 · {now}\n假设：卖出昨日已有库存后当日回补，可在不卖今日新股的条件下增加收益。\n预测（运行前写死）：所有合格股票日包含未交易0，相对持股增量均值≥+0.05%／日，日均HAC21 t≥2，双倍成本仍正；否则不实施该叠加。\n规则只取开盘上涨2%后次分钟卖出、卖出报价回落1%后次分钟回补；未回补的持仓机会损益必须算入。日级库存假设不能复利或年化，需后续真实库存撮合才可能成为策略。\n')


def main():
    freeze();meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);D,N=a['open'].shape;lo=int(np.searchsorted(dates,'2018-01-01'));valid=np.load(LINEAR/'cache/valid.npy',mmap_mode='r');cache=OUT/'cache';cache.mkdir(exist_ok=True)
    rawclose=np.divide(a['close']*a['raw_open'],a['open'],out=np.full_like(a['close'],np.nan),where=a['open']>0);delta=np.lib.format.open_memmap(cache/'increment.npy',mode='w+',dtype='float32',shape=(3,D,N));delta[:]=np.nan
    quotes=np.lib.format.open_memmap(cache/'quotes.npy',mode='w+',dtype='float32',shape=(2,D,N));quotes[:]=np.nan;times=np.lib.format.open_memmap(cache/'times.npy',mode='w+',dtype='int16',shape=(2,D,N));times[:]=-1;caps=np.lib.format.open_memmap(cache/'caps.npy',mode='w+',dtype='float32',shape=(2,D,N));caps[:]=0
    ring=np.zeros((20,len(CLOCK),N),dtype='float32');total=np.zeros((len(CLOCK),N));daily=[];coverage=[];begun=time.perf_counter()
    def work(t):
        date=dates[t];path=DATA/date[:4]/(date.replace('-','')+'.parquet');frame=pq.read_table(path,columns=['code','trade_time','open','high','low','vol'],use_threads=False).to_pandas(use_threads=False)
        return t,geometry(frame,meta['symbols'],a['raw_open'][t],a['pre_close'][t])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for t,(p,q,v,known) in pool.map(work,range(1,D)):
            quotes[:,t]=p;times[:,t]=q
            for side in [0,1]:
                ids=np.flatnonzero(q[side]>=0);caps[side,t,ids]=total[q[side,ids],ids]/20*.05
            eligible=valid[t-1]&known&(a['pre_close'][t]>0);observed=eligible&np.isfinite(rawclose[t])&(rawclose[t]>0)
            sale=observed&np.isfinite(p[0])&(caps[0,t]>=100)&(a['volume20'][t-1]*.005>=100)&(a['amount20'][t-1]*.005>=p[0]*100)
            for scenario,(mult,minfee) in enumerate([(1.,0.),(2.,0.),(1.,5.)]):
                comm=.0003*mult;stamp=.001*mult;slip=.001*mult;salegross=p[0]*(1-slip);salenet=salegross-np.maximum(salegross*comm,minfee/100)-salegross*stamp;buygross=p[1]*(1+slip);buycost=buygross+np.maximum(buygross*comm,minfee/100)
                buy=sale&np.isfinite(p[1])&(caps[1,t]>=100)&(a['volume20'][t-1]*.005>=200)&(a['amount20'][t-1]*.005>=100*(p[0]+buygross))&(salenet>=buycost)
                x=np.zeros(N);x[sale]=(salenet[sale]-rawclose[t,sale])/a['pre_close'][t,sale];x[buy]=(salenet[buy]-buycost[buy])/a['pre_close'][t,buy];delta[scenario,t,observed]=x[observed]
                if t>=lo:daily.append({'scenario':scenario,'date':dates[t],'n':int(observed.sum()),'sales':int(sale.sum()),'repurchases':int(buy.sum()),'missing_mark':int((eligible&~observed).sum()),'increment_mean':float(x[observed].mean()) if observed.any() else np.nan})
            total-=ring[t%20];ring[t%20]=v;total+=v;coverage.append({'date':dates[t],'eligible':int(eligible.sum()),'sale_quotes':int(np.isfinite(p[0]).sum()),'repurchase_quotes':int(np.isfinite(p[1]).sum())})
            if t%100==0:
                pd.DataFrame(daily).to_csv(OUT/'daily-means.csv',index=False,encoding='utf-8-sig');pd.DataFrame(coverage).to_csv(OUT/'source-coverage.csv',index=False,encoding='utf-8-sig');delta.flush();print('D39',t,'/',D-1,'sec',round(time.perf_counter()-begun,1),flush=True)
    for x in [delta,quotes,times,caps]:x.flush()
    df=pd.DataFrame(daily);df.to_csv(OUT/'daily-means.csv',index=False,encoding='utf-8-sig');rows=[]
    for scenario in range(3):
        y=delta[scenario,lo:];z=y[np.isfinite(y)];d=df[df.scenario==scenario].increment_mean.dropna().to_numpy();se=hac_mean_se(d);rows.append({'scenario':scenario,'n':len(z),'G':len(d),'stockday_mean':float(z.mean()),'median':float(np.median(z)),'P05':float(np.quantile(z,.05)),'P95':float(np.quantile(z,.95)),'daily_mean':float(d.mean()),'daily_HAC21_t':float(d.mean()/se) if se>0 else None,'sales':int(df[df.scenario==scenario].sales.sum()),'repurchases':int(df[df.scenario==scenario].repurchases.sum())})
    f=pd.DataFrame(rows);f.to_csv(OUT/'increment-summary.csv',index=False,encoding='utf-8-sig');p=rows[0];passed=bool(p['stockday_mean']>=.0005 and p['daily_HAC21_t']>=2 and rows[1]['stockday_mean']>0);write_json(OUT/'decision.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'predeclared_prediction_supported':passed,'may_implement_portfolio_overlay':passed,'strategy_validated':False,'no_daily_inventory_replenishment_or_annualization_claim':True,'results':rows,'defects':DEFECTS})
    (OUT/'结论.md').write_text('# 昨日库存卖出再回补：增量诊断\n\n'+f.to_markdown(index=False,floatfmt='.6f')+f'\n\n固定规则预测{"通过，可另登记真实库存组合撮合" if passed else "未通过，不用阈值细调补救此叠加"}。scenario0原成本，1双倍成本，2最低每单佣金5元。未回补也按相对继续持股的机会损益计入，未交易日为0，不只报告成功买回的价差。\n\n这只是给定昨日可卖库存的单日增量；没有假装每天免费获得100股，不能将均值年化／复利或称已实现策略。实际基线持仓、可卖股数、现金、后续库存变化、容量必须进入下一阶段才有组合证据。\n\n'+DEFECTS+'\n',encoding='utf-8');print('D39 completed',rows,'passed',passed,flush=True)


if __name__=='__main__':main()
