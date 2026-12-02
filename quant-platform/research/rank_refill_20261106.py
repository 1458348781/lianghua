"""R50: diagnose empty-wallet waiting after a failed-rank exit, with matched arms."""
from __future__ import annotations
import sys,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json,read_json,digest
from research.trial16_risk_review import load_data
from research.target_return_research import simulate,stats
from research.staggered_research import aggregate_capacity
from research.stage20_validation import export
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.risk_continuation_20261106 import choose

OUT=Path('reports/iter-v2/rank-refill-20261106')


def configurations():
    return [{'trial_id':i,'name':name,'days':days,'daily_refill':refill,'slots':10,'period':20,'cash':100000,'buffer':4} for i,(name,days,refill) in enumerate([
      ('原方案',0,False),('1日失效退出、等20日补仓对照',1,False),('5日失效退出、等20日补仓对照',5,False),('1日失效退出、空槽每日补仓',1,True),('5日失效退出、空槽每日补仓',5,True)])]


def freeze():
    if (OUT/'frozen.json').exists():return
    from research.p0_constants import DEFECTS
    spec={'timestamp':datetime.now(timezone.utc).isoformat(),'round':'R50','hypothesis':'R48fastrankexits mayloseexpectedreturnbecausevacantcapitalwaits up20days;allow originaltop10 modeltofillonlyempty slotsdaily ratherthanassertingrankalphaabsent',
      'prediction_before_running':'dailyrefill versus same1/5dayexit-with20daywait medianpairedCAGRimprovement>=3pp in2018..2022phasegrid;notassumedprofitable. Adoptionstillrequires>=90%originalbaselinephase-medianreturn,>=2ppDDmedianimprovementand>=60%phasesimproveDD,120complete,12eachyear,capacityvalid. Fullgoal22.5%CAGR/DD20 remains separate.',
      'configs':configurations(),'independent_new_mechanics':2,'repeated_controls':3,
      'rule':'fixedR41h20model,priorclose rank>40for1/5completedheldcloses ->nextopenexit;rank<=40resets;T+1selloldposition,100sharebuynew,maynotresellsamedaynew. ONLYchangevsR48=empty slotsmayfill onanyday frompriorcloseoriginaltop10nonownedknownquote candidates. Noforceddaytrade, no winnertrim, no topup, buffer4.',
      'selection':'sameR48all20phases2018..2022robustcriteria;lockselectionbeforepost2022returns;eligibleIDs3/4ONLY,newrules;baselineandwaitcontrolsreportednotallowedtobeclaimednewresult;nofuture rescue;leastmedianDD thenCAGRthenID.',
      'validation':'all5base/cost2/minfee5,freshandcarried2026,full20phasechecksforbaselineandlocked;annual2021..2025pastonlyreselectionfromnewIDs3/4 otherwisebaseline,120complete12yearDD20retain90%baseline;yearlycashrestartdisclosed',
      'cost':'originalcommission.0003each,stamp.001sell,slip.001each;dailyrefillturnoverfullycharged','stop':'no1/2/3dayconfirmationsearch,onlyprior1/5andmatchedrefilldiagnosis;no followupafterresultparameterrescue','history_contaminated':True,'defects':DEFECTS,'seed':20261030}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R50 · {spec["timestamp"]}\n假设：{spec["hypothesis"]}\n预测（运行前）：{spec["prediction_before_running"]}\n改动：只改变空槽补入时点，原模型／40名边界／1和5日失效确认保持；两新增、三重复对照，全报成本与过拟合复核。\n')


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False,daily_rank_exit_days=p['days'],fill_free_slots_daily=p['daily_refill'])


def main():
    freeze();meta,a,dates,oldD=load_data();lo=int(np.searchsorted(dates,'2018-01-01'));devend=int(np.searchsorted(dates,'2023-01-01'));pp=configurations();phase=[];yrs=[]
    for offset in range(20):
        for p in pp:
            z=execute(a,p,lo+offset,devend,record=True);r=np.r_[np.zeros(offset),z[0]];phase.append({'trial_id':p['trial_id'],'phase':offset,**stats(r),'complete_holdings':int(z[4][0]),'capacity_excesses':aggregate_capacity(z[5],a,lo+offset,devend),'bankrupt':bool(z[4][7])})
            if offset==0:
                for y in range(2018,2023):yrs.append({'trial_id':p['trial_id'],'year':y,'complete_holdings':int(z[9][np.char.startswith(dates[lo:devend],str(y))].sum())})
    phase=pd.DataFrame(phase);phase.to_csv(OUT/'development-phases.csv',index=False,encoding='utf-8-sig');_,summary=choose(phase,pd.DataFrame(yrs));summary.loc[summary.trial_id.isin([1,2]),'eligible']=False;good=summary[summary.eligible];pick=None if good.empty else int(good.sort_values(['phase_median_drawdown','phase_median_cagr','trial_id'],ascending=[False,False,True]).iloc[0].trial_id);summary.to_csv(OUT/'development-summary.csv',index=False,encoding='utf-8-sig');write_json(OUT/'selection.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'selected_id':pick,'eligible_configIDs':[3,4],'development_end':'2022-12-31','selected_before_post2022_evaluation':True})
    pairs=[]
    for new,old in [(3,1),(4,2)]:
        n=phase[phase.trial_id==new].sort_values('phase');b=phase[phase.trial_id==old].sort_values('phase');pairs.append({'new_id':new,'control_id':old,'phase_median_paired_CAGR_improvement':float(np.median(n.cagr.to_numpy()-b.cagr.to_numpy())),'prediction_passes_3pp':bool(np.median(n.cagr.to_numpy()-b.cagr.to_numpy())>=.03)})
    write_json(OUT/'paired-mechanism-result.json',pairs);rows=[];years=[];ledger=[];rr=[];cc=[]
    for p in pp:
        z,tr=export(f'trial{p["trial_id"]}-continuous',p,execute,meta,a,lo,out=OUT);fresh,_=export(f'trial{p["trial_id"]}-fresh2026',p,execute,meta,a,oldD,out=OUT);r=z[0];hist=dates[lo:]<'2026-01-01';post=(dates[lo:] >= '2023-01-01')&hist;cost=execute(a,p,lo,mult=2.);minimum=execute(a,p,lo,minfee=5.);hf=stats(r[hist]);pv=stats(r[post]);fy=stats(fresh[0]);cy=stats(r[~hist]);rr.append(r);cc.append(z[9])
        if p['trial_id']==0:np.testing.assert_allclose(r[hist],np.load(BASE/'returns.npy',mmap_mode='r')[16],rtol=0,atol=1e-12)
        if p['trial_id'] in [1,2]:np.testing.assert_allclose(r,np.load('reports/iter-v2/risk-continuation-20261106/returns.npy',mmap_mode='r')[p['trial_id']],atol=1e-12,rtol=0)
        completed=z[5][(z[5][:,2]<0)&(z[5][:,9]==1),7];win=completed[completed>0];loss=completed[completed<0]
        rows.append({**p,'full_cagr':hf['cagr'],'full_drawdown':hf['drawdown'],'post2022_cagr':pv['cagr'],'post2022_drawdown':pv['drawdown'],'cost2_cagr':stats(cost[0][hist])['cagr'],'minfee5_cagr':stats(minimum[0][hist])['cagr'],'fresh2026_return':fy['total_return'],'fresh2026_drawdown':fy['drawdown'],'carried2026_return':cy['total_return'],'carried2026_drawdown':cy['drawdown'],'all_period_capacity_excesses':aggregate_capacity(z[5],a,lo,len(dates)),
          'complete_holdings':len(completed),'trade_mean':float(completed.mean()),'trade_median':float(np.median(completed)),'trade_p05':float(np.quantile(completed,.05)),'trade_p95':float(np.quantile(completed,.95)),'winrate':float((completed>0).mean()),'payoff':float(win.mean()/-loss.mean()) if len(win) and len(loss) else None,'annual_complete_holdings':len(completed)/len(r)*252,'mean_exposure':z[2].mean(),'slot_occupancy':z[4][11],'skipped_no_slot':int(z[4][10]),'annual_oneway_turnover':z[3].mean()*252})
        for y in range(2018,2027):
            mask=np.char.startswith(dates[lo:],str(y));s=stats(r[mask]);years.append({'trial_id':p['trial_id'],'year':y,'return':s['total_return'],'drawdown':s['drawdown'],'closed':int(z[9][mask].sum())})
        ledger.append({**p,'round':'R50','direction':'empty-slot-refill','parameters':json.dumps(p,ensure_ascii=False,sort_keys=True),'behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'seed':20261030,'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],'code_version_completion':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'engine_sha256':hashlib.sha256(Path('research/target_return_research.py').read_bytes()).hexdigest()})
        print('R50',p['name'],round(hf['cagr'],4),round(hf['drawdown'],4),flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(years).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig');pd.DataFrame(ledger).to_csv(OUT/'ledger.csv',index=False,encoding='utf-8-sig');np.save(OUT/'returns.npy',rr);np.save(OUT/'closed.npy',cc);np.save(OUT/'dates.npy',dates[lo:]);checks=[]
    for offset in range(20):
        for i in sorted(set([0]+([pick] if pick is not None else []))):
            z=execute(a,pp[i],lo+offset,oldD);checks.append({'trial_id':i,'phase':offset,**stats(np.r_[np.zeros(offset),z[0]])})
    pd.DataFrame(checks).to_csv(OUT/'locked-full-phases.csv',index=False,encoding='utf-8-sig');write_json(OUT/'result.json',{'complete':True,'configs':5,'independent_new_mechanics':2,'development_selection':pick,'numeric_goal_rows':int(((f.full_cagr>=.225)&(f.full_drawdown>=-.2)&(f.all_period_capacity_excesses==0)).sum()),'goal_confirmed':False,'not_clean_out_of_sample':True})


if __name__=='__main__':main()
