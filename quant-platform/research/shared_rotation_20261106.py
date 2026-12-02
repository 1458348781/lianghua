"""R49: stagger slot reviews inside ONE real cash account, not subaccount blends."""
from __future__ import annotations
import sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.trial16_risk_review import load_data
from research.target_return_research import simulate,stats
from research.stage20_validation import export
from research.staggered_research import aggregate_capacity
from research.long_horizon_research import OUT as BASE
from research.trial16_2026 import OUT as RECENT
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/shared-rotation-20261106')


def configurations():
    return [{'trial_id':i,'groups':g,'name':'原20日整批调仓' if not g else f'{g}批持仓共用资金轮换','slots':10,'period':20,'cash':100000,'buffer':4} for i,g in enumerate([0,2,5,10])]


def freeze():
    if (OUT/'frozen.json').exists():return
    now=datetime.now(timezone.utc).isoformat();spec={'timestamp':now,'round':'R49','hypothesis':'simultaneous reentrycanconcentrate time risk;review slots onstaggeredscheduleswithonecashwallet avoids duplicatedcapital andsubwalletlotconstraints',
      'prediction_before_running':'staggeredallocationdevelopment2018..2022all20phase medianDDimproves>=2pp vsbaselinewith>=90%baselinephase-medianCAGR and>=60%phasesimproveDD;otherwise noadoption;full2018..2025goalCAGR22.5%..27.5%andDD<=20stillunproven',
      'configs':configurations(),'entry':'unchangedannualR41h20ranks/top10candidatequeue,T-1closesignal,nextopen;one100kcashwallet,no margin;max10stocks,95%intendedtotal,eachslotmax9.5%ofknowncurrentaccountvalue;no topups',
      'schedule':'10slotsindexedj;slotdue when(t-start)%20==(j%groups)*(20//groups),groups2/5/10;review5slots/10days,2slots/4days,1slot/2days;eachslot20daycycle. Onlydueslotcanexitforrank>40andacceptreplacement;retainedstocksstay;no forced20dayexitofgoodrank. Emptydue candidatescanonlycomefromoriginaltop10nonowned,firstfillableinrankorder,nofuturebestreplacement.',
      'attribution':'this changes entryschedulingandsharedcashportfolio structure;not pureexitoverlay;allotherparametersfixed. Gradualinitialbuild andcashidleremainmeasured,notremovedorleveraged.',
      'selection':'sameR48developmentall20phases,andcomplete>=120/phase-median,12/yearphase0,allcapacityvalid;rankleastmedianDDthenCAGRthenID. Lockselectionbeforepost2022candidateevaluation,nofuture rescue;nocandidate=>noadoption',
      'validation':'all4full2018..2025,cost2/minfee5,fresh/carried2026,all20fullphasesbaselineandlockedchoice;annual2021..2025past-onlyreselection,120complete12/yearDD20return90%baseline,otherwisebaseline;yearlycashrestartdisclosed',
      'cost':{'commission_each_side':.0003,'stamp_sell':.001,'slippage_each_side':.001},'realism':'100sharebuys,T+1,cashnonnegative,unchangedpriorcapacityandlegacyquoteblocks;allgrossordersaggregateddaystock. Nooptimisticnewfillassumptions.',
      'stop':'only4rows,do not testothergroups/symbolpriorities/overlays afteroutcome;allhistoricalyearscontaminated,notcleanoos','defects':DEFECTS,'seed':20261030}
    write_json(OUT/'frozen.json',spec)
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf-8') as f:f.write(f'\n\n### R49 · {now}\n假设：{spec["hypothesis"]}\n预测（运行前）：{spec["prediction_before_running"]}\n改动：单钱包最多10只，分批复查／到期换入；4组全跑、不拼风险叠加，先开发20起点锁定后才复核后段。\n')


def execute(a,p,lo,hi=None,mult=1.,record=False,minfee=0.):
    hi=len(a['open']) if hi is None else hi
    return simulate(a['open'],a['close'],a['raw_open'],a['pre_close'],a['amount20'],a['volume20'],a['ranks'],a['prediction_orders'],a['risk_on'],lo,hi,10,20,0,4,mult,100000.,record,False,minfee,rebalance_topup=False,staggered_slot_groups=p['groups'])


def main():
    freeze();meta,a,dates,oldD=load_data();lo=int(np.searchsorted(dates,'2018-01-01'));devend=int(np.searchsorted(dates,'2023-01-01'));pp=configurations();phases=[];yrs=[]
    from research.risk_continuation_20261106 import choose
    for offset in range(20):
        for p in pp:
            z=execute(a,p,lo+offset,devend,record=True);r=np.r_[np.zeros(offset),z[0]];phases.append({'trial_id':p['trial_id'],'phase':offset,**stats(r),'complete_holdings':int(z[4][0]),'capacity_excesses':aggregate_capacity(z[5],a,lo+offset,devend),'bankrupt':bool(z[4][7])})
            if offset==0:
                for y in range(2018,2023):yrs.append({'trial_id':p['trial_id'],'year':y,'complete_holdings':int(z[9][np.char.startswith(dates[lo:devend],str(y))].sum())})
    phase=pd.DataFrame(phases);phase.to_csv(OUT/'development-phases.csv',index=False,encoding='utf-8-sig');pick,summary=choose(phase,pd.DataFrame(yrs));summary.to_csv(OUT/'development-summary.csv',index=False,encoding='utf-8-sig');write_json(OUT/'selection.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'selected_id':pick,'development_end':'2022-12-31','selected_before_post2022_evaluation':True})
    rows=[];annual=[];ledger=[];rr=[];cc=[]
    for p in pp:
        z,tr=export(f'trial{p["trial_id"]}-continuous',p,execute,meta,a,lo,out=OUT);fresh,_=export(f'trial{p["trial_id"]}-fresh2026',p,execute,meta,a,oldD,out=OUT);r=z[0];hist=dates[lo:]<'2026-01-01';post=(dates[lo:] >= '2023-01-01')&hist;cost=execute(a,p,lo,mult=2.);minimum=execute(a,p,lo,minfee=5.);h=stats(r[hist]);v=stats(r[post]);fy=stats(fresh[0]);cy=stats(r[~hist]);rr.append(r);cc.append(z[9])
        if not p['groups']:np.testing.assert_allclose(r[hist],np.load(BASE/'returns.npy',mmap_mode='r')[16],atol=1e-12,rtol=0)
        completed=z[5][(z[5][:,2]<0)&(z[5][:,9]==1),7];win=completed[completed>0];loss=completed[completed<0]
        rows.append({**p,'full_cagr':h['cagr'],'full_drawdown':h['drawdown'],'post2022_cagr':v['cagr'],'post2022_drawdown':v['drawdown'],'cost2_cagr':stats(cost[0][hist])['cagr'],'minfee5_cagr':stats(minimum[0][hist])['cagr'],
          'fresh2026_return':fy['total_return'],'fresh2026_drawdown':fy['drawdown'],'carried2026_return':cy['total_return'],'carried2026_drawdown':cy['drawdown'],'all_period_capacity_excesses':aggregate_capacity(z[5],a,lo,len(dates)),
          'complete_holdings':len(completed),'trade_mean':float(completed.mean()),'trade_median':float(np.median(completed)),'trade_p05':float(np.quantile(completed,.05)),'trade_p95':float(np.quantile(completed,.95)),'winrate':float((completed>0).mean()),'payoff':float(win.mean()/-loss.mean()) if len(win) and len(loss) else None,'annual_complete_holdings':len(completed)/len(r)*252,'slot_occupancy':z[4][11],'skipped_no_slot':int(z[4][10]),'mean_exposure':z[2].mean(),'annual_oneway_turnover':z[3].mean()*252})
        for y in range(2018,2027):
            mask=np.char.startswith(dates[lo:],str(y));s=stats(r[mask]);annual.append({'trial_id':p['trial_id'],'year':y,'return':s['total_return'],'drawdown':s['drawdown'],'closed':int(z[9][mask].sum())})
        ledger.append({**p,'round':'R49','direction':'sharedcash-slotstagger','behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'parameters':json.dumps(p,ensure_ascii=False,sort_keys=True),'seed':20261030,'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json(RECENT/'frozen.json')['source_version_2026'],'code_version_completion':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'engine_sha256':hashlib.sha256(Path('research/target_return_research.py').read_bytes()).hexdigest()})
        print('R49',p['name'],round(h['cagr'],4),round(h['drawdown'],4),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(OUT/'years.csv',index=False,encoding='utf-8-sig');pd.DataFrame(ledger).to_csv(OUT/'ledger.csv',index=False,encoding='utf-8-sig');np.save(OUT/'returns.npy',rr);np.save(OUT/'closed.npy',cc);np.save(OUT/'dates.npy',dates[lo:]);checks=[]
    for offset in range(20):
        for i in sorted(set([0]+([pick] if pick is not None else []))):
            z=execute(a,pp[i],lo+offset,oldD);checks.append({'trial_id':i,'phase':offset,**stats(np.r_[np.zeros(offset),z[0]])})
    pd.DataFrame(checks).to_csv(OUT/'locked-full-phases.csv',index=False,encoding='utf-8-sig');f=pd.DataFrame(rows);write_json(OUT/'result.json',{'complete':True,'configs':4,'development_selection':pick,'numeric_goal_rows':int(((f.full_cagr>=.225)&(f.full_drawdown>=-.2)&(f.all_period_capacity_excesses==0)).sum()),'goal_confirmed':False,'not_clean_out_of_sample':True})


if __name__=='__main__':main()
