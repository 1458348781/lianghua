"""R57 one fixed stock/gold allocation in one funded account; no weight search."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
import numpy as np
import pandas as pd
from research.common import write_json,read_json,digest
from research.trial16_risk_review import load_data
from research.target_return_research import simulate,stats
from research.staggered_research import aggregate_capacity
from research.stage20_validation import export
from research.long_horizon_research import OUT as BASE

OUT=Path('reports/iter-v2/gold-diversification-20261106')


def configurations():
    return [{'trial_id':i,'name':n,'mode':i,'cash':100000,'period':20,'slots':10 if i<2 else 1 if i==4 else 11,'buffer':4 if i<2 else 1 if i==4 else 40/11} for i,n in enumerate(['原股票模型不补仓','股票同频再平衡对照','60%股票与40%现金对照','固定60%股票与40%黄金','黄金95%仓位再平衡对照'])]


def freeze_execution():
    if (OUT/'execution-protocol.json').exists():return
    write_json(OUT/'execution-protocol.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'single_candidate_id':3,'control_ids':[0,1,2,4],'candidate_allocation':'95%investedpart=60%stocks40%gold,same100kwallet,5%cash;individualstocktarget.95*.60/10,goldtarget.95*.40',
      'rebalance':'same20marketdaycalendar;candidateandmatchedcontrols topup/trimTrue,actualsales/buyswithfeesandwholelots. Originalnotopupcontrolkeptseparate;doNOTattributestock-topupchange toassetbenefit. Allassetsvaluedbyactualprices,notCAGRaverageorfreewealthtransfer.',
      'max_positions':'10stocks+one518880;existinggroupcap10prevents11stocks ifgoldcannotfill. Goldrank0alwaysretained,stockranksunchanged;buffer40/11and11slotskeepsstockexitthreshold EXACToriginal40. Buyqueuegoldthenoriginaltop10,no extra rankedstockfill.',
      'cash_control':'sameengine11slots/groupcap withstockfraction.06andgold0,soexactcomparabilityof60%stockcapitalwithandwithoutgold;goldorderzeroallocationneverbuys',
      'corporate_actions':'rawgoldpricesusableonlyifsameintervalno split/dividend verifiedorproperlyincorporated;anyunverifiedactionflagcarriedtoreport,notpresumedfullyverified',
      'cost':'original.0003comm/.001slipbothsides/.001selltax ALSOgold(conservativefixedcomparability,notclaimactualETFtax). Fundrunningexpensesalreadyembeddedmarketprice,notextrafeeassumedzero.',
      'development_lock':'all20startoffsets2018..2022 first,onlycandidate3eligible;precommitbeforepostperformance. EvaluateabsolutegoaldevelopmentmedianCAGR>=22.5%,DDmedian<=20and80%phasesDD20,120complete/12yearstocks;otherwisecannotclaimpriorprocesswouldadopt. Showallcontrolsregardless.',
      'full_gate':'2018..2025CAGR>=22.5%,actualDD<=20;FULL20phaseMEDIANCAGR>=22.5%,atleast80%phasesDD20,allcapacityvalid;cost2positive,post2022positive;no ratioadjustmentifmisses. Historicaldataalreadycontaminated,notcleanOOS.',
      '2026':'ifcompletedpricesavailablematchstockendOct29,freshANDcarriedcumulativereturnsonly,noannualprojection;stockcorporateactiondefectremains',
      'stop':'only60/40oneportfolio,no allocation/timing/fundsearchorhedgeleverage;controlgoldbenchmarknot acandidate'})


def install_gold(meta,a,dates,quotes):
    # quotes are raw, independently source-audited. No future filling: missing mark handled by engine.
    N=a['open'].shape[1];gold=quotes.set_index('date').reindex(dates);a['gold_index']=N
    for key,col in [('open','open'),('close','close'),('raw_open','open'),('pre_close','pre_close')]:a[key]=np.column_stack([a[key],gold[col].to_numpy(dtype='float32')])
    for key,col in [('amount20','amount_yuan'),('volume20','volume_shares')]:
        rolling=quotes.set_index('date')[col].rolling(20,min_periods=20).mean();a[key]=np.column_stack([a[key],rolling.reindex(dates).to_numpy(dtype='float32')])
    a['ranks']=np.column_stack([a['ranks'],np.zeros(len(dates),dtype='int16')]);a['mix_orders']=np.column_stack([np.full(len(dates),N,dtype='int16'),a['prediction_orders'][:,:10]])
    a['gold_orders']=np.full((len(dates),1),N,dtype='int16');groups=np.zeros(N+1,dtype='int16');groups[-1]=1;a['mix_groups']=np.broadcast_to(groups,(len(dates),N+1))
    for mode,fraction in [('cash',0.),('gold',.4)]:
        weights=np.full(N+1,.06,dtype='float32');weights[-1]=fraction;a['mix_weights_'+mode]=np.broadcast_to(weights,(len(dates),N+1))
    return {**meta,'symbols':meta['symbols']+['518880.SH']},a


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;mode=p['mode'];orders=a['prediction_orders'] if mode<2 else a['gold_orders'] if mode==4 else a['mix_orders'];weights=a['mix_weights_cash'] if mode==2 else a['mix_weights_gold'] if mode==3 else None
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],orders,a['risk_on'],lo,hi,p['slots'],20,0,p['buffer'],mult,100000.,record,False,minfee,rebalance_topup=mode!=0,stock_allocations=weights,group_ids=a['mix_groups'] if mode in [2,3] else None,max_group_positions=10 if mode in [2,3] else 0)


def main():
    freeze_execution();quotes=pd.read_csv(OUT/'data/quotes.csv',dtype={'date':str});meta,a,dates,oldD=load_data();meta,a=install_gold(meta,a,dates,quotes);lo=int(np.searchsorted(dates,'2018-01-01'));devend=int(np.searchsorted(dates,'2023-01-01'));pp=configurations();ledger=[];calls=1
    def run(p,start,end=None,mult=1.,minfee=0.,category='base'):
        nonlocal calls
        calls+=1;z=execute(a,p,start,end,mult,True,minfee);cap=aggregate_capacity(z[5],a,start,len(dates) if end is None else end)
        ledger.append({'trial_id':p['trial_id'],'category':category,'start':dates[start],'end':dates[(len(dates) if end is None else end)-1],'cost_multiple':mult,'minimum_fee':minfee,'behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'capacity_excesses':cap,'gold_source_sha256':hashlib.sha256((OUT/'data/quotes.csv').read_bytes()).hexdigest(),'seed':20261030,'parameters':json.dumps(p,ensure_ascii=False,sort_keys=True)})
        return z,cap
    phases=[];devyears=[]
    for offset in range(20):
        for p in pp:
            z,cap=run(p,lo+offset,devend,category='devphase');phases.append({'trial_id':p['trial_id'],'phase':offset,**stats(np.r_[np.zeros(offset),z[0]]),'stock_closed':int(((z[5][:,2]<0)&(z[5][:,9]==1)&(z[5][:,1]!=a['gold_index'])).sum()),'capacity_excesses':cap})
            if offset==0 and p['trial_id']==3:
                for y in range(2018,2023):devyears.append({'year':y,'stock_closed':int(((z[5][:,2]<0)&(z[5][:,9]==1)&(z[5][:,1]!=a['gold_index'])&(z[5][:,0]>=np.searchsorted(dates,f'{y}-01-01'))&(z[5][:,0]<np.searchsorted(dates,f'{y+1}-01-01'))).sum())})
    d=pd.DataFrame(phases);d.to_csv(OUT/'development-phases.csv',index=False,encoding='utf-8-sig');c=d[d.trial_id.eq(3)];passed=bool(c.cagr.median()>=.225 and c.drawdown.median()>=-.2 and (c.drawdown>=-.2).mean()>=.8 and c.stock_closed.median()>=120 and min(r['stock_closed'] for r in devyears)>=12 and c.capacity_excesses.eq(0).all());write_json(OUT/'development-decision.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'candidate_id':3,'passed':passed,'median_cagr':c.cagr.median(),'median_drawdown':c.drawdown.median(),'fractionDD20':float((c.drawdown>=-.2).mean()),'locked_before_post2022':True})
    results=[];rr=[];annual=[]
    for p in pp:
        z,tr=export(f'trial{p["trial_id"]}-continuous',p,execute,meta,a,lo,out=OUT);calls+=1;cap=aggregate_capacity(z[5],a,lo,len(dates));ledger.append({'trial_id':p['trial_id'],'category':'export-full','behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'capacity_excesses':cap})
        fresh,fcp=run(p,oldD,category='fresh2026');export(f'trial{p["trial_id"]}-fresh2026',p,execute,meta,a,oldD,out=OUT);calls+=1
        r=z[0];hist=dates[lo:]<'2026-01-01';post=(dates[lo:]>='2023-01-01')&hist;h=stats(r[hist]);v=stats(r[post]);fy=stats(fresh[0]);cy=stats(r[~hist]);rr.append(r);cost,cc=run(p,lo,mult=2.,category='cost2');minimum,mc=run(p,lo,minfee=5.,category='minfee')
        if p['mode']==0:np.testing.assert_allclose(r[hist],np.load(BASE/'returns.npy',mmap_mode='r')[16],atol=1e-12,rtol=0)
        results.append({**p,'full_cagr':h['cagr'],'full_drawdown':h['drawdown'],'post2022_cagr':v['cagr'],'cost2_cagr':stats(cost[0][hist])['cagr'],'minfee5_cagr':stats(minimum[0][hist])['cagr'],'fresh2026_return':fy['total_return'],'fresh2026_drawdown':fy['drawdown'],'carried2026_return':cy['total_return'],'carried2026_drawdown':cy['drawdown'],'capacity_excesses':cap,'mean_exposure':float(z[2].mean()),'annual_turnover':float(z[3].mean()*252),'complete_holdings':int(z[4][0])})
        for y in range(2018,2027):
            mask=np.char.startswith(dates[lo:],str(y));s=stats(r[mask]);annual.append({'trial_id':p['trial_id'],'year':y,'return':s['total_return'],'drawdown':s['drawdown'],'closed':int(z[9][mask].sum())})
        print('R57',p['name'],round(h['cagr'],4),round(h['drawdown'],4),flush=True)
    f=pd.DataFrame(results);f.to_csv(OUT/'all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig');np.save(OUT/'returns.npy',rr);np.save(OUT/'dates.npy',dates[lo:]);fullph=[]
    for offset in range(20):
        for i in [0,1,3]:
            z,cap=run(pp[i],lo+offset,oldD,category='fullphase');fullph.append({'trial_id':i,'phase':offset,**stats(np.r_[np.zeros(offset),z[0]]),'capacity_excesses':cap})
    ph=pd.DataFrame(fullph);ph.to_csv(OUT/'full-phases.csv',index=False,encoding='utf-8-sig');c=ph[ph.trial_id.eq(3)];row=f[f.trial_id.eq(3)].iloc[0];numeric=bool(row.full_cagr>=.225 and row.full_drawdown>=-.2);phasepass=bool(c.cagr.median()>=.225 and (c.drawdown>=-.2).mean()>=.8 and c.capacity_excesses.eq(0).all());pd.DataFrame(ledger).to_csv(OUT/'ledger.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'result.json',{'complete':True,'round':'R57','one_allocation_only':True,'development_passed':passed,'full_numeric_goal_passed':numeric,'full_allphase_passed':phasepass,'historical_qualified':bool(passed and numeric and phasepass and row.cost2_cagr>0 and row.post2022_cagr>0 and all(r['capacity_excesses']==0 for r in ledger)),'future_confirmed':False,'phase_median_cagr':c.cagr.median(),'phase_median_drawdown':c.drawdown.median(),'fractionDD20':float((c.drawdown>=-.2).mean()),'engine_calls':calls,'no_allocation_grid':True})
    display=f[['name','full_cagr','full_drawdown','cost2_cagr','fresh2026_return','carried2026_return']].copy();display.iloc[:,1:]*=100
    (OUT/'结论.md').write_text(f'''# 固定60%股票／40%黄金资产分散

一个固定配置，不搜比例。开发期通过={passed}，完整数值目标通过={numeric}，全部起点通过={phasepass}。未来仍未确认，历史已使用。

{display.to_markdown(index=False,floatfmt='.2f')}

数值为百分数，full为2018—2025净复合年化与实际回撤。2026为1月5日—10月29日累计，不外推年化；fresh10万元新账户，carried从2018继承。不能把股票和黄金的年化加权当作回测；所有资产使用同一真实10万元钱包，每20个交易日按目标卖出／买入，包含整手、现金、容量和每笔费用。

新组合的95%投资部分内股票60%、黄金40%，余5%现金；最多10股票+1黄金ETF。股票原排名和前40名保留不变，原不补仓对照与同频个股再平衡对照均保留，不能把改补仓带来的差异都归因于黄金。60股票／40现金对照隔离单纯降股票仓位；黄金对照不是事后候选。没有杠杆、做空、免费资金调拨或收益曲线混算。

完整20起点的新组合年化中位{c.cagr.median():.2%}、回撤中位{c.drawdown.median():.2%}，满足20%回撤的起点{(c.drawdown>=-.2).mean():.0%}。本轮按绝对收益中位22.5%检验，不能用原方案不稳健的15%起点中位数放低目标以宣布成功。

黄金只选研究开始前已经上市的518880作为现货黄金代理，不搜索ETF池。官方成立公告与公司行动核验、原始两供应商行情、量价单位和交叉校验在data目录与数据说明中。此处新增了外部公开黄金行情，原股票数据和股票池完全不改，不用当前估值接口筛历史股票。原佣金0.03%、双边滑点0.1%、卖出0.1%印花模型也保守套用黄金，未为达标降低成本；这不是声称ETF真实印花税率。管理费用已体现市场价格，不重复扣减。

原股票资料仍有退市全集、历史ST、公司行动和开盘真实容量不足，2026股票复权字段未核准；新资产行情和分红／拆分核验以data报告实际结论为准。黄金风险与股票不同也不保证任何时候负相关，固定资产分散只是一项待检验假设。本轮失败不改60/40比例、时点或ETF来救结果。
''',encoding='utf-8')


if __name__=='__main__':main()
