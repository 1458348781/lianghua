"""Seven fixed risk mechanics; rank model frozen, chronologically locked selection."""
from __future__ import annotations
import sys,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,read_json,digest
from research.trial16_risk_review import load_data,volatility_budget
from research.target_return_research import simulate,stats
from research.stage20_validation import export
from research.staggered_research import aggregate_capacity
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/risk-continuation-20261106')


def configurations():
    rows=[('原方案','base',0),('跌出前40名次日退出','rank',1),('连续5日跌出前40名退出','rank',5),
          ('波动预算20%同时减存量','vol',.2),('波动预算25%同时减存量','vol',.25),
          ('短期回撤触发半仓','brake',.5),('短期回撤触发空仓','brake',0.)]
    return [{'trial_id':i,'name':name,'kind':kind,'value':value,'cash':100000,'slots':10,'period':20,'buffer':4} for i,(name,kind,value) in enumerate(rows)]


def freeze():
    if (OUT/'frozen.json').exists():return
    spec={'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R48','request':'retain about25%netCAGR whileactualDD<=20%,overfit control',
      'configurations':configurations(),'model':'unchanged R41trial16 forecasts includingfrozen2026fit;no retrainornewfactor;10stocks,20daybuys,100k,buffer4',
      'hypotheses':'dailyexitoffailedstockranks mayprevent20dayholdlag;dailyderiskexistinginventory mayavoid priornewentry-onlyblindspot;recoverable shadowbrake avoids permanentCPPIcashlock',
      'prediction_before_running':'foratleastonefixedmechanic,development phase-medianCAGR>=90%baseline with medianDD improvement>=2pp;goal22.5%..27.5%CAGR andDD<=20 fullhistory remains empirical,not promised. Primarysuccess requires lockedchoice passing fullgoal ANDpost2022diagnostics,not any retrospectivelybestrow.',
      'rank_exit':'priorclose rank>40 for1or5consecutiveheldcloses ->sellnextopen;rank<=40resetscounter;originalscheduled20dayrankexitstillactiveforallarms,no earliernewentry/refill',
      'vol':'samecausal60daystdshadowbaseline returns, targets20/25%annualvol,capped95%;newchange=applybudgettostockssalreadyhelddaily aswell asnewentries;equal10slotcaps,integerpartiallots,costpaid;no risk-on topups,only original20daynewstockbuys',
      'brake':'shadoworiginalwealth<90%rolling60closepeak triggersriskstate;exit riskstate when shadowwealth>=rolling20closeMA ANDcurrentdrawdown> -10%;statecanrestartwithoutactualNAVrecovering. Riskstatecapsstockexposure50%or0%,dailyinventorytrim. Shadowwealth usesonlycompletedactualdailybaselineprices,neverfuturelabels;no additionalthresholdgrid.',
      'selection':'computeALL20startoffsetsONLY2018..2022 with actualcash/fees;baselineownphase shadowpaths matched tophase. EligiblemedianCAGR>=.9baseline,medianDD>=baseline+2pp,>=60%pairedphasesDDimproves,median120completeholds,12eachyearphase0,allcapacityvalid;rankmedianDDthenmedianCAGRthenID. Save selection.json BEFOREalternative2023..2026outcomes. No candidate=>noadoption,reportallfailurepaths.',
      'validation':'all7baseandcost2/minfee5,full2018..2025,continuous2023..2025,freshANDcarried2026;all20fullstartphasesforbaselineandlockedchoice;neighborhoodsareprelistedmechanicsnotnewfinegrid;frozenchoice neverrescuedonpostdata',
      'annual_walk':'each2021..2025 fold reselectfromsame7usingearlieryearsphase0,>=90%baselineCAGR,DD<=20,min120holdsand12eachyear,leastDD;nocandidatebaseline;fixedrules. Cashrestart disclosed,notcontinuouslivewallet.',
      'overfit':'allhistoricalyearsusedrepeatedlyincluding2026,notcleanOOS;7newconfigs inclcontrol,repeatedphasecalls/coststresscountedseparately. No7roundsafterresultthresholdtweaks. PBOconditionalnotpipeline,DSRN10000sensitivityonly.',
      'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'realism':'T+1,cash,100sharebuylots,prior.5%dailysharesANDnotionalgrosscapacityaudited;marketquotequeueunverified;noNAVclipping,20%cannotbeguaranteed',
      'defects':DEFECTS,'seed':20261030,'source2026':read_json(RECENT/'frozen.json')['source_version_2026']}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R48 · {spec["timestamp"]}\n假设：{spec["hypotheses"]}\n预测（运行前）：{spec["prediction_before_running"]}\n改动：仅7种固定风险机制，模型不变，完整开发期20起点决定候选后再复核后段，含全部失败项。\n')


def brake_budget(returns,fraction):
    shadow=pd.Series(np.cumprod(1+np.asarray(returns,float)));peak=shadow.rolling(60,min_periods=60).max();ma=shadow.rolling(20,min_periods=20).mean();risk=False;out=np.full(len(shadow),.95,dtype='float32')
    for t in range(len(out)):
        drawdown=shadow.iloc[t]/peak.iloc[t]-1 if np.isfinite(peak.iloc[t]) else 0.
        if drawdown<=-.10:risk=True
        elif risk and shadow.iloc[t]>=ma.iloc[t]:risk=False
        if risk:out[t]=fraction
    return out


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi;budget=None
    if p['kind']=='vol':budget=a['budget'][(lo,'vol',p['value'])]
    if p['kind']=='brake':budget=a['budget'][(lo,'brake',p['value'])]
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,budget,False,
      external_risk_trim=p['kind'] in ['vol','brake'],daily_rank_exit_days=int(p['value']) if p['kind']=='rank' else 0)


def ensure_budget(a,lo):
    if (lo,'vol',.2) in a['budget']:return
    # Single causal shadow for each startphase. Trailing signals never change if laterpriceschange.
    z=execute(a,configurations()[0],lo);r=np.r_[np.zeros(lo),z[0]]
    for target in [.2,.25]:a['budget'][(lo,'vol',target)]=volatility_budget(r,target)
    for fraction in [.5,0.]:a['budget'][(lo,'brake',fraction)]=brake_budget(r,fraction)


def choose(phases,years):
    summary=[];base=phases[phases.trial_id==0].sort_values('phase')
    for i,g in phases.groupby('trial_id'):
        g=g.sort_values('phase');all_year=years[years.trial_id==i];med=float(g.cagr.median());dd=float(g.drawdown.median());improve=float((g.drawdown.to_numpy()>base.drawdown.to_numpy()).mean())
        eligible=i!=0 and med>=.9*base.cagr.median() and dd>=base.drawdown.median()+.02 and improve>=.6 and g.complete_holdings.median()>=120 and all_year.complete_holdings.min()>=12 and g.capacity_excesses.eq(0).all() and not g.bankrupt.any()
        summary.append({'trial_id':i,'phase_median_cagr':med,'phase_median_drawdown':dd,'paired_DD_improve_fraction':improve,'eligible':eligible})
    s=pd.DataFrame(summary);good=s[s.eligible];pick=None if good.empty else int(good.sort_values(['phase_median_drawdown','phase_median_cagr','trial_id'],ascending=[False,False,True]).iloc[0].trial_id)
    return pick,s


def main():
    freeze();meta,a,dates,oldD=load_data();a['budget']={};lo=int(np.searchsorted(dates,'2018-01-01'));devend=int(np.searchsorted(dates,'2023-01-01'));pp=configurations();phase=[];devyears=[]
    for offset in range(20):
        start=lo+offset;ensure_budget(a,start)
        for p in pp:
            z=execute(a,p,start,devend,record=True);r=np.r_[np.zeros(offset),z[0]];phase.append({'trial_id':p['trial_id'],'phase':offset,**stats(r),'complete_holdings':int(z[4][0]),'capacity_excesses':aggregate_capacity(z[5],a,start,devend),'bankrupt':bool(z[4][7])})
            if offset==0:
                for year in range(2018,2023):devyears.append({'trial_id':p['trial_id'],'year':year,'complete_holdings':int(z[9][np.char.startswith(dates[start:devend],str(year))].sum())})
        print('R48devphase',offset,flush=True)
    phase=pd.DataFrame(phase);phase.to_csv(OUT/'development-phases.csv',index=False,encoding='utf-8-sig');pick,summary=choose(phase,pd.DataFrame(devyears));summary.to_csv(OUT/'development-summary.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'selection.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'selected_id':pick,'development_end':'2022-12-31','selected_before_post2022_evaluation':True,'never_select_using2026':True})
    rows=[];years=[];ledger=[];returns=[];closes=[];ensure_budget(a,oldD)
    for p in pp:
        z,tr=export(f'trial{p["trial_id"]}-continuous',p,execute,meta,a,lo,out=OUT);fresh,_=export(f'trial{p["trial_id"]}-fresh2026',p,execute,meta,a,oldD,out=OUT);r=z[0];hist=dates[lo:]<'2026-01-01';post=(dates[lo:] >= '2023-01-01')&hist
        cost=execute(a,p,lo,mult=2.);minimum=execute(a,p,lo,minfee=5.);hf=stats(r[hist]);pv=stats(r[post]);fy=stats(fresh[0]);cy=stats(r[~hist]);cap=aggregate_capacity(z[5],a,lo,len(dates));returns.append(r);closes.append(z[9])
        if p['trial_id']==0:
            ref=np.load(BASE/'returns.npy',mmap_mode='r')[16];np.testing.assert_allclose(r[hist],ref,rtol=0,atol=1e-12)
        completed=z[5][(z[5][:,2]<0)&(z[5][:,9]==1),7];loss=completed[completed<0];win=completed[completed>0]
        row={**p,'full_cagr':hf['cagr'],'full_drawdown':hf['drawdown'],'post2022_cagr':pv['cagr'],'post2022_drawdown':pv['drawdown'],
          'cost2_cagr':stats(cost[0][hist])['cagr'],'minfee5_cagr':stats(minimum[0][hist])['cagr'],'fresh2026_return':fy['total_return'],'fresh2026_drawdown':fy['drawdown'],'carried2026_return':cy['total_return'],'carried2026_drawdown':cy['drawdown'],
          'all_period_capacity_excesses':cap,'complete_holdings':len(completed),'trade_mean':float(completed.mean()),'trade_median':float(np.median(completed)),'trade_p05':float(np.quantile(completed,.05)),'trade_p95':float(np.quantile(completed,.95)),
          'winrate':float((completed>0).mean()),'payoff':float(win.mean()/-loss.mean()) if len(win) and len(loss) else None,'annual_complete_holdings':len(completed)/len(r)*252,'mean_exposure':float(z[2].mean()),'slot_occupancy':float(z[4][11]),'skipped_no_slot':int(z[4][10]),'annual_oneway_turnover':float(z[3].mean()*252)};rows.append(row)
        for year in range(2018,2027):
            mask=np.char.startswith(dates[lo:],str(year));s=stats(r[mask]);years.append({'trial_id':p['trial_id'],'year':year,'return':s['total_return'],'drawdown':s['drawdown'],'closed':int(z[9][mask].sum())})
        ledger.append({**p,'round':'R48','direction':p['kind'],'parameters':json.dumps(p,ensure_ascii=False,sort_keys=True),'behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'seed':20261030,'data_version_daily_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],
          'data_version_2026':read_json(RECENT/'frozen.json')['source_version_2026'],'code_version_completion':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'engine_sha256':hashlib.sha256(Path('research/target_return_research.py').read_bytes()).hexdigest()})
        print('R48result',p['name'],round(hf['cagr'],4),round(hf['drawdown'],4),flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(years).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig');pd.DataFrame(ledger).to_csv(OUT/'ledger.csv',index=False,encoding='utf-8-sig');np.save(OUT/'returns.npy',returns);np.save(OUT/'closed.npy',closes);np.save(OUT/'dates.npy',dates[lo:])
    checks=[]
    for offset in range(20):
        start=lo+offset;mask=dates[start:]<'2026-01-01'
        for i in sorted(set([0]+([pick] if pick is not None else []))):
            z=execute(a,pp[i],start,record=True);checks.append({'trial_id':i,'phase':offset,**stats(np.r_[np.zeros(offset),z[0][mask]]),'capacity_excesses':aggregate_capacity(z[5],a,start,len(dates))})
    pd.DataFrame(checks).to_csv(OUT/'locked-full-phases.csv',index=False,encoding='utf-8-sig')
    # The old architecture and all years are already contaminated; these diagnostics cannot restore a holdout.
    from research.target_return_validation import pbo,dsr
    matrix=np.asarray(returns)[:,dates[lo:]<'2026-01-01'];prob,detail=pbo(matrix);detail.to_csv(OUT/'conditional-pbo.csv',index=False)
    result={'complete':True,'configs':len(pp),'development_selection':pick,'conditional_PBO_not_refitted':prob,'DSR_baseline_N10000_sensitivity':dsr(matrix[0],matrix,10000),'numeric_goal_rows':int(((f.full_cagr>=.225)&(f.full_drawdown>=-.2)&(f.all_period_capacity_excesses==0)).sum()),'not_clean_out_of_sample':True,'goal_confirmed':False}
    write_json(OUT/'result.json',result)
    display=f[['trial_id','name','full_cagr','full_drawdown','post2022_cagr','fresh2026_return','fresh2026_drawdown','carried2026_return','carried2026_drawdown']].copy();display.iloc[:,2:]*=100
    (OUT/'结论.md').write_text(f'''# 保住约25%年化、降低回撤：R48固定风险机制

7组全部保留。原选股模型和年度训练保持原样，首日10万元、10只、20日买入周期、前40名保留边界不变。只有风险机制分别变化。先跑2018—2022全部20起点，锁定候选ID={pick}，才计算后段候选收益；None表示无符合事前条件的候选，不能用全期好结果补选。

{display.to_markdown(index=False,floatfmt='.2f')}

数值均为百分数。full=2018—2025复合年化／实际回撤，post2022=2023—2025连续持仓收益片段的复合年化。2026只报1月5日—10月29日累计收益，不外推全年；fresh重新以10万元起跑，carried延续2018持仓、实际资金与原调仓日。所有方案均含真实减仓成本及整手、T+1、容量限制，不能保证未来收益或回撤封顶。

全20起点开发统计在development-summary.csv，固定候选与原方案完整历史起点在locked-full-phases.csv。原2018—2025逐日收益完全复现。全部逐笔成交、权益、年度和频次／收益分布／成本翻倍／最低佣金结果保留。不根据2024或2026单年反挑规则。所有历史已被反复使用，按时间复核也不能视为清洁样本外；PBO是固定收益路径诊断，未完整重训研究流程，DSR的N=10000仅敏感性，不是已知独立搜索数。

存量减波动与回撤刹车只在下一开盘减仓，恢复风险后也不自动给原持仓补仓，只在既定20日买入日换新股；因此可能损失反弹收益。刹车使用每个起点对应原策略影子账户已实现的收盘路径，避免把最佳历史调仓起点给其他起点。没有把账户权益裁剪到任何回撤线。每日退出前40名失效股可能增加空仓，少做交易不等于收益改进。

{DEFECTS}

历史退市全集不完整，开盘真实队列容量未核验，公司行动仅复权数量近似，2026给定复权字段有缺陷。结果仅是当前资料下可复现研究估计。
''',encoding='utf-8')


if __name__=='__main__':main()
