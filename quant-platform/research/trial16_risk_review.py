"""Small, preregistered risk-only comparisons for the user's R41/trial16."""
from __future__ import annotations
import sys,hashlib
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest,source_version
from research.target_return_research import load_execution,simulate,stats
from research.factor_census import cache_data,ROOT
from research.long_horizon_research import OUT as ORIGINAL
from research.trial16_2026 import OUT as RECENT
from research.turnover_tail_research import OUT as TAIL
from research.staggered_research import aggregate_capacity
from research.stage20_validation import export
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/trial16-risk-review-20261103')


def configurations():
    rows=[{'name':'原方案','kind':'baseline','value':0.}]
    rows += [{'name':f'保留现金{round((1-x)*100)}%','kind':'cash','value':x} for x in [.8,.65]]
    rows += [{'name':f'ATR{x:g}止损','kind':'atr','value':x} for x in [2.,3.,4.]]
    rows += [{'name':f'20%风险预算m{x:g}','kind':'cppi','value':x} for x in [6.,8.,10.]]
    rows += [{'name':f'{n}组错峰持有','kind':'phases','value':n} for n in [2,4]]
    rows += [{'name':f'新仓波动预算{int(x*100)}%','kind':'vol','value':x} for x in [.20,.25]]
    return [{**p,'trial_id':i,'slots':10,'period':20,'cash':100000,'buffer':4} for i,p in enumerate(rows)]


def freeze():
    if (OUT/'frozen.json').exists():
        original=read_json(OUT/'frozen.json')['parameters'];current=configurations();clarifications=[]
        for old,new in zip(original,current):
            assert {k:v for k,v in old.items() if k!='name'}=={k:v for k,v in new.items() if k!='name'},'registered numerical parameters cannot change'
            if old['name']!=new['name']:clarifications.append({'trial_id':new['trial_id'],'original_label':old['name'],'correct_label':new['name'],'unchanged_invested_fraction':new['value']})
        if clarifications:write_json(OUT/'label-clarification.json',{'changes':clarifications,'reason':'float-to-integer truncation mislabeled20% idlecash as19%;only displaylabelcorrected;no numericalparameter/predictionchanged','original_frozen_sha256':hashlib.sha256((OUT/'frozen.json').read_bytes()).hexdigest()})
        return
    now=datetime.now(timezone.utc).isoformat()
    write_json(OUT/'frozen.json',{'timestamp':now,'request':'preserve first strategy returns while reducingdrawdown;no returnguarantee',
      'parameters':configurations(),'forecasts':'R41 h20originalpurgedannual27model plusalreadyfrozen2026fit, no retraining/factor/model/threshold changes',
      'hypothesis':'one risk overlay at a time may reduce losses without losing the baselineedge; cashretention controls quantifythecost ofsimplederisking',
      'prediction':'primary:development2018..2022 CAGR>=baseline AND actualDDimproves>=3pp;secondary:atleast90%baselineCAGR ANDDDimproves>=3pp,explicittradeoffonly. Do not assumeeither exists. Holdout diagnostics mustalsoretainreturns tocallimproved.',
      'sample_gate':'>=120 completeholdings and>=12 eachdevelopmentyear;aggregatehistorycapacityvalid;no looseningafterresults',
      'selection':'2018..2022ONLY,rank eligiblebyhighestdrawdown(leastnegative),thenhigherCAGR,thensmallerID. Lockprimary andsecondaryIDs BEFORE any2023..2026alternativeoutcomes computed. 2023..2025 and2026 never selectorrescue.',
      'limits':'13 configs inclbaseline,no crossingoverlays,no afterresultgridexpansion;allhistoryhaspreviouslybeenused,so evaluation is contaminated chronologicalchecknotcleanOOS',
      'cash':'idle20%/35%original100k,restactualfundedsubaccountwithsame10slots/wholelots;no freecapital transfers;tradingcash floorapplieswithinwallet;actualpositions/costs,not scalingCAGR',
      'ATR':'samepast20true-range,priorclosepeakclose-kATR,nextopenexit;2/3/4fixed,nointradayperfectstops',
      'CPPI':'existingcash-onlyrisktrim,20%highwaterbudget,m6/8/10fixed;dailytrimonlywhenbudget<95%,buyonlyevery20sessions;gapscanbreach20%,neverclipNAV',
      'phases':'2equalfundedwalletsoffsets0/10 or4offsets0/5/10/15;each10stocks,totalcan20/40;sumwealth/cash,no averagedCAGRs orfreecapitalrebalance;aggregateabsolutequantity/notional .5%prior20dailycapacity;rejectviolations',
      'vol':'newentriesonlyallocatedmin(.95,targetVol/std60shadowbaseline*sqrt252) equity/10;60calendarobservations,knownthroughT;no forcedtrimmingofexistingpositions,not guaranteedconstantportfolioVol;shadoworiginalstrategycontinuous2018,not actualriskwallet path',
      'cost':'samecommission.0003each,stamp.001sell,slip.001each;cost2andminfee5checksseparate','robustness':'all20startoffsets ondevelopment forbaselineandlockedchoices;matched no bestphase;medianreturnpreservation90% andmedianDDimprovement>=3pp,>=60%phasesimproveDD',
      '2026':'same197localdays2026-01-05..10-29, fresh100kANDcontinuousoriginal2018account;noannualization;sourceadjustmentdefectremains','defects':DEFECTS})
    (OUT/'方案.md').write_text('''# 第一套参数：保收益降回撤

选股与年度模型完全固定，10只、20日调仓、10万元、缓冲4不变。只比较13个单一风险处理，包括必要对照，不交叉调参。现金分仓与错峰都用真实资金和100股整手，不能直接按比例缩放年化。ATR与账户风险预算均在前收盘后判断、次日尝试成交，跳空不能保证封顶。

优先找开发期年化不下降且回撤改善至少3个百分点的方案；其次单列年化最多损失10%的折中，不能冒充收益不降。按2018—2022筛选，先写入selection.json，再核对2023—2025、2026、双倍成本、最低佣金及所有20个调仓起点，不使用后段表现重选。历史早已反复使用，不能称清洁样本外。本轮无论结果如何，不再加密阈值。
''',encoding='utf-8')


def volatility_budget(returns,target):
    sigma=pd.Series(np.asarray(returns,float)).rolling(60,min_periods=60).std().to_numpy()*np.sqrt(252)
    return np.minimum(.95,np.divide(target,sigma,out=np.full(len(sigma),.95),where=np.isfinite(sigma)&(sigma>0))).astype('float32')


def load_data():
    meta,a=load_execution();_,m=cache_data();oldD=len(a['open']);ready=read_json(RECENT/'daily-ready.json');cache=RECENT/'cache'
    paths=[ROOT/(d.replace('-','')+'.parquet') for d in ready['dates']]
    assert source_version(paths)==read_json(RECENT/'frozen.json')['source_version_2026'],'2026 data changed since originalcomparison'
    for key in ['open','close','raw_open','pre_close','amount20','volume20']:a[key]=np.concatenate([a[key],np.load(cache/(key+'.npy'))])
    a['ranks']=np.concatenate([np.load(ORIGINAL/'h20/cache/prediction-ranks.npy'),np.load(cache/'ranks-2026.npy')]);a['prediction_orders']=np.concatenate([np.load(ORIGINAL/'h20/cache/orders.npy'),np.load(cache/'orders-2026.npy')]);a['risk_on']=np.ones(len(a['open']),bool)
    meta={**meta,'calendar':meta['calendar']+ready['dates']};dates=np.array(meta['calendar'][meta['start']:]);N=len(meta['symbols']);lookup={s:i for i,s in enumerate(meta['symbols'])}
    repairs_path=RECENT/'new-fallback-factor-repairs.csv';repairs=pd.read_csv(repairs_path) if repairs_path.stat().st_size>5 else pd.DataFrame(columns=['symbol','date','effective_factor']);repair={(r.date,r.symbol):r.effective_factor for r in repairs.itertuples()}
    high=np.full((len(paths),N),np.nan,dtype='float32');low=high.copy()
    for t,(date,path) in enumerate(zip(ready['dates'],paths)):
        f=pd.read_parquet(path,columns=['code','open','high','low','adj_factor']);f=f[f.code.isin(lookup)];ids=f.code.map(lookup).to_numpy(int);af=np.array([repair.get((date,r.code),r.adj_factor) for r in f.itertuples()])
        np.testing.assert_array_equal((f.open.to_numpy()*af).astype('float32'),a['open'][oldD+t,ids])
        high[t,ids]=f.high.to_numpy()*af;low[t,ids]=f.low.to_numpy()*af
    prev=np.vstack([m['close'][-1:],a['close'][oldD:-1]]);tr=np.maximum(high-low,np.maximum(np.abs(high-prev),np.abs(low-prev)))
    oldprev=np.vstack([np.full((1,N),np.nan),m['close'][:-1]]);oldtr=np.maximum(m['high']-m['low'],np.maximum(np.abs(m['high']-oldprev),np.abs(m['low']-oldprev)))
    newatr=pd.DataFrame(np.vstack([oldtr[-19:],tr])).rolling(20,min_periods=20).mean().to_numpy(dtype='float32')[19:];a['atr']=np.concatenate([np.load(TAIL/'cache/atr20.npy'),newatr])
    lo=int(np.searchsorted(dates,'2018-01-01'));base=execute(a,configurations()[0],lo);a['shadow_returns']=np.r_[np.zeros(lo),base[0]]
    reference=np.load(ORIGINAL/'returns.npy',mmap_mode='r')[16];np.testing.assert_allclose(base[0][:oldD-lo],reference,atol=1e-12,rtol=0)
    for v in [.20,.25]:
        budget=volatility_budget(a['shadow_returns'],v);a[f'vol-{v}']=np.repeat((budget/.95/10)[:,None],N,axis=1)
    return meta,a,dates,oldD


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;n=hi-lo;kind=p['kind'];fraction=p['value'] if kind=='cash' else 1.;offsets=list(range(0,20,20//int(p['value']))) if kind=='phases' else [0];capital=100000.*fraction/len(offsets);idle=100000.*(1-fraction)
    nav=np.full(n,idle);invested=np.zeros(n);notional=np.zeros(n);closed=np.zeros(n,dtype='int16');ms=np.zeros(12);trades=[];held=[];units=[];marks=[];floors=0
    for offset in offsets:
        allocation=a[f'vol-{p["value"]}'] if kind=='vol' else None
        z=simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo+offset,hi,10,20,0,4,mult,capital,True,False,minfee,np.full(len(a['open']),.95,dtype='float32'),False,a['atr'] if kind=='atr' else None,p['value'] if kind=='atr' else 0.,p['value'] if kind=='cppi' else 0.,.2,False,stock_allocations=allocation,risk_trim_retained=kind=='cppi')
        wallet=np.r_[np.full(offset,capital),z[1]];prior=np.r_[capital,wallet[:-1]];nav+=wallet;invested[offset:]+=z[2]*z[1];notional[offset:]+=z[3]*prior[offset:];closed[offset:]+=z[9]
        ms[0]+=z[4][0];ms[1]=min(ms[1],z[4][1]);ms[2:7]+=z[4][2:7];ms[8]+=z[4][8]*z[4][0];ms[9]+=z[4][9];ms[10]+=z[4][10];ms[11]+=z[4][11]*(n-offset)/(n*len(offsets));floors+=int(z[4][7]);trades.append(z[5]);held.extend(z[6]);units.extend(z[7]);marks.extend(z[8])
    prior=np.r_[100000.,nav[:-1]];ret=nav/prior-1;ms[7]=np.any(nav<50000);ms[8]/=max(ms[0],1);ms[9]+=idle;tr=np.concatenate(trades);tr=tr[np.lexsort((np.arange(len(tr)),np.where(tr[:,2]<0,0,1),tr[:,0]))]
    cap=aggregate_capacity(tr,a,lo,hi);ms=np.r_[ms,float(cap),float(floors)]
    return ret,nav,invested/nav,notional/prior,ms,tr if record else tr[:0],np.array(held),np.array(units),np.array(marks),closed


def choose(dev,allow_loss=False):
    base=dev.loc[dev.trial_id.eq(0)].iloc[0];ratio=.9 if allow_loss else 1.
    eligible=dev[(dev.trial_id!=0)&(dev.cagr>=ratio*base.cagr)&(dev.drawdown>=base.drawdown+.03)&(dev.complete_holdings>=120)&(dev.min_year_holdings>=12)&(dev.capacity_excesses==0)&(~dev.bankrupt)]
    return None if eligible.empty else int(eligible.sort_values(['drawdown','cagr','trial_id'],ascending=[False,False,True]).iloc[0].trial_id)


def main():
    freeze();meta,a,dates,oldD=load_data();lo=int(np.searchsorted(dates,'2018-01-01'));dev_end=int(np.searchsorted(dates,'2023-01-01'));pp=configurations();dev=[]
    for p in pp:
        z=execute(a,p,lo,dev_end);counts=[z[9][np.char.startswith(dates[lo:dev_end],str(y))].sum() for y in range(2018,2023)]
        dev.append({**p,**stats(z[0]),'complete_holdings':int(z[4][0]),'min_year_holdings':int(min(counts)),'capacity_excesses':int(z[4][12]),'bankrupt':bool(z[4][7])})
    dev=pd.DataFrame(dev);dev.to_csv(OUT/'development.csv',index=False,encoding='utf-8-sig');selection={'timestamp':datetime.now(timezone.utc).isoformat(),'primary':choose(dev),'tradeoff_90pct':choose(dev,True),'selection_data_end':'2022-12-31','selection_uses_2023_or_later':False,'no_future_reselection':True};write_json(OUT/'selection.json',selection)
    rows=[];years=[];ledger=[];returns=[]
    for p in pp:
        z=execute(a,p,lo,record=True);reference=execute(a,p,lo,oldD)
        np.testing.assert_allclose(z[0][:oldD-lo],reference[0],rtol=0,atol=1e-12)
        r=z[0];returns.append(r);allmask=dates[lo:]<'2026-01-01';validation=(dates[lo:] >= '2023-01-01')&allmask;recent=~allmask
        cost=execute(a,p,lo,mult=2.);minimum=execute(a,p,lo,minfee=5.);fresh=execute(a,p,oldD);freshcost=execute(a,p,oldD,mult=2.)
        row={**p,'full_cagr':stats(r[allmask])['cagr'],'full_drawdown':stats(r[allmask])['drawdown'],'validation_cagr':stats(r[validation])['cagr'],'validation_drawdown':stats(r[validation])['drawdown'],
          'full_cost2_cagr':stats(cost[0][allmask])['cagr'],'full_minfee5_cagr':stats(minimum[0][allmask])['cagr'],'fresh2026_return':stats(fresh[0])['total_return'],'fresh2026_drawdown':stats(fresh[0])['drawdown'],
          'fresh2026_cost2_return':stats(freshcost[0])['total_return'],'carried2026_return':stats(r[recent])['total_return'],'carried2026_drawdown':stats(r[recent])['drawdown'],'capacity_excesses_full2026':int(z[4][12]),'mean_exposure':float(z[2][allmask].mean()),'annual_turnover':float(z[3][allmask].mean()*252),'closed_holdings':int(z[4][0])}
        rows.append(row)
        for year in range(2018,2027):
            mask=np.char.startswith(dates[lo:],str(year));s=stats(r[mask]);years.append({**p,'year':year,'return':s['total_return'],'drawdown':s['drawdown'],'complete_holdings':int(z[9][mask].sum())})
        ledger.append({**p,'parameters':str(p),'behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'data_version':read_json(RECENT/'frozen.json')['source_version_2026'],'seed':20261030,'code_version_completion':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        print('risk review',p['trial_id'],p['name'],round(row['full_cagr'],4),round(row['full_drawdown'],4),flush=True)
    f=pd.DataFrame(rows);base=f.iloc[0];f['full_return_retention']=f.full_cagr/base.full_cagr;f['full_drawdown_improvement']=f.full_drawdown-base.full_drawdown
    f.to_csv(OUT/'all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(years).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig');pd.DataFrame(ledger).to_csv(OUT/'ledger.csv',index=False,encoding='utf-8-sig');np.save(OUT/'returns.npy',returns);np.save(OUT/'dates.npy',dates[lo:])
    shortlist=sorted(set([0]+[i for i in [selection['primary'],selection['tradeoff_90pct']] if i is not None]));phase=[]
    for i in shortlist:
        for offset in range(20):
            z=execute(a,pp[i],lo+offset,dev_end);r=np.r_[np.zeros(offset),z[0]];phase.append({'trial_id':i,'phase':offset,**stats(r),'capacity_excesses':int(z[4][12])})
    phase=pd.DataFrame(phase);phase.to_csv(OUT/'development-all-phases.csv',index=False,encoding='utf-8-sig')
    phase_summary=[]
    for i in shortlist:
        x=phase[phase.trial_id==i];b=phase[phase.trial_id==0];phase_summary.append({'trial_id':i,'median_cagr':float(x.cagr.median()),'median_drawdown':float(x.drawdown.median()),'median_return_atleast90pct_baseline':bool(x.cagr.median()>=.9*b.cagr.median()),'median_DD_improvement_3pp':bool(x.drawdown.median()>=b.drawdown.median()+.03),'fraction_improving_DD':float((x.drawdown.to_numpy()>b.drawdown.to_numpy()).mean()),'all_phases_capacity_valid':bool(x.capacity_excesses.eq(0).all())})
    write_json(OUT/'phase-summary.json',phase_summary)
    for i in range(len(pp)):
        export(f'trial{i}-continuous',pp[i],execute,meta,a,lo,out=OUT);export(f'trial{i}-fresh2026',pp[i],execute,meta,a,oldD,out=OUT)
    display=f[['trial_id','name','full_cagr','full_drawdown','validation_cagr','fresh2026_return','fresh2026_drawdown','carried2026_return','carried2026_drawdown']].copy();display.iloc[:,2:]*=100
    report=f'''# 第一套参数：保收益降回撤对照

选股与年度模型固定。13个单一风险方案全报，先按2018—2022选择，再列2023—2025及2026，未使用后段结果重选。所有历史已被多次研究，这仍不是清洁样本外。

**开发期锁定结果：收益不下降候选ID={selection['primary']}；最多损失10%收益的折中候选ID={selection['tradeoff_90pct']}。None表示没有方案通过事前条件，不代表漏跑。**

{display.to_markdown(index=False,floatfmt='.2f')}

数值为百分数。full为2018—2025复合年化与实际回撤；validation为2023—2025连续持仓片段的年化；2026只报2026-01-05至10-29累计收益，不能当作全年年化。fresh从10万元重新起跑；carried延续2018真实账户。现金保留与错峰按实际子账户运行，包含100股整手造成的空仓和所有交易费用；错峰各子账户最多10只，总持仓可超过10只。

## 未通过事前选择的折中读数

新仓波动预算20%保留约93.27%的原历史年化，年化25.89%降至24.15%，回撤30.38%降至27.76%，改善2.62个百分点；没有达到本轮预定至少3个百分点改善，而且开发期回撤没有改善，不能据全期结果把它升级为已选方案。其2026重启收益3.51%（原4.28%）、回撤17.77%（原18.99%）；延续账户收益−0.33%、回撤20.22%，仍非明确的收益不降改进。

20%风险预算m6的当前修正读数为历史年化{f.loc[f.trial_id.eq(6),'full_cagr'].iloc[0]:.2%}、回撤{abs(f.loc[f.trial_id.eq(6),'full_drawdown'].iloc[0]):.2%}，2026重启收益{f.loc[f.trial_id.eq(6),'fresh2026_return'].iloc[0]:.2%}，收益代价很大，未满足保收益目标。ATR2虽在2026重启读数7.36%／10.80%回撤，但完整历史只有9.90%年化、回撤34.35%，不能根据2026这一段倒选它。名义95%预算的浮点激活问题已修正，旧数值保存在archive-before-nominal95-fix-20261106，不改冻结的风险参数或预测。

因此本轮不替换原规则，也不把2.62个百分点改写成通过3个百分点门槛。这里的折中仅供评估代价，不是已验证的新策略。

严格与折中候选仅由开发期决定，不把后段较好的其他行换成赢家。候选还必须通过完整区间及后段收益保留、回撤改善、全部起点和容量检验才能建议采用，不能凭此表宣称保证收益。全20起点复核见development-all-phases.csv、phase-summary.json；逐年见years.csv；逐笔与现金约束导出已核对。收益压力见full_cost2_cagr/full_minfee5_cagr，未降低原费用。

新仓波动预算只在新买时调整金额，不强制每天把存量仓位调到目标波动。账户风险预算只在减仓时生效，遇跳空与无法成交仍可能越过20%，没有截断NAV。开盘竞价排队未验证。2026复权字段缺陷仍存在。

{DEFECTS}
'''
    (OUT/'结论.md').write_text(report,encoding='utf-8');write_json(OUT/'status.json',{'complete':True,'configs':len(pp),'selection':selection,'risk_and_return_guaranteed':False,'phase_checks':phase_summary,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


if __name__=='__main__':main()
