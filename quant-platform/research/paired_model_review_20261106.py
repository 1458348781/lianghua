"""One-candidate validation shared by newly registered fixed model directions."""
from __future__ import annotations
import argparse,hashlib,importlib,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.trial16_risk_review import load_data
from research.target_return_research import stats
from research.stage20_validation import export
from research.staggered_research import aggregate_capacity
from research.long_horizon_research import OUT as BASE
from research.risk_followup_validation_20261106 import select_from_training
from research.p0_constants import DEFECTS


def protocol(mod):
    path=mod.OUT/'validation-protocol.json'
    if path.exists():return
    round_=read_json(mod.OUT/'frozen.json')['round'];dd_improvement=.03 if round_=='R59' else .02
    write_json(path,{'timestamp':datetime.now(timezone.utc).isoformat(),'round':read_json(mod.OUT/'frozen.json')['round'],
      'two_models':'baseline0vsonefixedcandidate1;noportfolio/hyperparametergrid','development':f'2018..2022ALL20offsets;medianCAGR>=90%baseline,medianDDimproves>={dd_improvement*100:g}pp,atleast60%pairedphasesDDimproves,120closedmedian,12eachyearphase0,allcapacityvalid;lockpassedflagbeforepost2022returns',
      'additional_absolute_full_phase_cagr_min':.225 if round_ in ['R59','R60'] else None,
      'criteria_source':'R59/R60 stricter absolute phase requirement and R59 3pp development prediction were frozen before their candidate outcomes; earlier completed directions retain their original protocols',
      'full_history_goal':'2018..2025candidateCAGR>=22.5% AND DD<=20 ANDnoequity50%floor;noNAVclip;25%targetapprox,22.5operational90%toleranceexplicit',
      'robustness':'all20fullhistoryphases;medianCAGR>=.9baselinemedian,medianDDimprovement>=2pp,>=80%phasesDD<=20;allcapacityvalid;cost2positive;2023..2025positive;yearlyselectionworkflow2021..2025>=22.5CAGR/DD20;prospectivepaperstillpending',
      'annual_choice':'each2021..2025 use2018..priorpathsONLY;candidateeligibilityCAGR>=.9baseline,DD<=20,120closedand12eachprior-year,capacityvalid;otherwisebaseline;writeIDbeforetest;eachyearcashrestart100k,notseamlesswealth',
      'cost_pressure':'base/cost1.5/2/3/minfee5;no changesoriginalfees','recent2026':'fresh100kANDcarriedfrom2018;reportJan5..Oct29cumulativenotannual;notusedtoselectthresholds/models;sourceadjustmentdefectremains',
      'reporting':'allreturns,alltrades,sample n/mean/median/P05/P95/win/payoff/frequency/occupancy/skipped,annual,PBOconditional/DSR10000sensitivity,actualenginecalls/hash/datafingerprints;allhistorycontaminated;notcleanoutofsample',
      'stop_this_space':'onefixedcandidate;failuremeansanotherdistinctregisteredmechanism,notnewwindow/weights/thresholdrescue','defects':DEFECTS})


def fingerprint(mod):
    paths=[Path(mod.__file__),Path(__file__),Path('research/target_return_research.py'),mod.OUT/'frozen.json',mod.OUT/'validation-protocol.json']
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def evaluate(name):
    mod=importlib.import_module('research.'+name);folder=mod.OUT;assert read_json(folder/'prepared.json')['complete'];protocol(mod);fp=fingerprint(mod);spec=read_json(folder/'frozen.json');round_=spec['round'];pp=mod.configurations();assert len(pp)==2
    meta,a,dates,oldD=load_data()
    if hasattr(mod,'install_context'):meta,a=mod.install_context(meta,a,dates)
    else:mod.install_models(a)
    lo=int(np.searchsorted(dates,'2018-01-01'));devend=int(np.searchsorted(dates,'2023-01-01'));calls={'load_baseline_setup':1,'devphase':0,'fullphase':0,'full_base':0,'cost_pressure':0,'fresh2026':0,'walk_train':0,'walk_test_and_control':0};ledger=[]
    def run(p,start,end=None,mult=1.,minfee=0.,category='full_base'):
        calls[category]+=1;z=mod.execute(a,p,start,end,mult,True,minfee);cap=aggregate_capacity(z[5],a,start,len(dates) if end is None else end)
        ledger.append({'round':round_,'direction':name,'trial_id':p['trial_id'],'category':category,'start':dates[start],'end':dates[(len(dates) if end is None else end)-1],'cost_multiple':mult,'minimum_commission':minfee,
          'parameters':json.dumps(p,ensure_ascii=False,sort_keys=True),'behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],
          'data_version2026':read_json('reports/iter-v2/long-horizon-2026-trial16/frozen.json')['source_version_2026'],'seed':20261030,'capacity_excesses':cap,'code_version_completion':fp[str(Path(mod.__file__))]})
        return z,cap
    def save(z,label,start,end=None):
        end=len(dates) if end is None else end
        pd.DataFrame({'date':dates[start:end],'return':z[0],'equity':z[1],'exposure':z[2],'closed':z[9]}).to_csv(folder/(label+'-equity.csv'),index=False,encoding='utf-8-sig')
        tr=pd.DataFrame(z[5],columns=['day_index','symbol_index','side','quantity','price','cashflow','fee','closed_return','age_days','complete']);tr['date']=tr.day_index.map(lambda i:dates[int(i)]);tr['symbol']=tr.symbol_index.map(lambda i:meta['symbols'][int(i)]);tr.to_csv(folder/(label+'-trades.csv'),index=False,encoding='utf-8-sig')
        assert (tr.loc[tr.side<0,'age_days']>=1).all();assert(tr.loc[tr.side>0,'quantity']%100==0).all();assert(100000+tr.cashflow.cumsum()).min()>=-1e-6
        for row in tr[tr.side>0].itertuples():
            t,s=int(row.day_index),int(row.symbol_index);assert row.quantity<=a['volume20'][t-1,s]*.005+.01;assert row.quantity*row.price<=a['amount20'][t-1,s]*.005+.01
    dev=[];devyears=[]
    for offset in range(20):
        for p in pp:
            z,cap=run(p,lo+offset,devend,category='devphase');dev.append({'trial_id':p['trial_id'],'phase':offset,**stats(np.r_[np.zeros(offset),z[0]]),'capacity_excesses':cap,'closed':int(z[4][0]),'bankrupt':bool(z[4][7])})
            if offset==0:
                for y in range(2018,2023):devyears.append({'trial_id':p['trial_id'],'year':y,'closed':int(z[9][np.char.startswith(dates[lo:devend],str(y))].sum())})
    dev=pd.DataFrame(dev);dev.to_csv(folder/'development-phases.csv',index=False,encoding='utf-8-sig');dv=pd.DataFrame(devyears);dv.to_csv(folder/'development-years-count.csv',index=False);b=dev[dev.trial_id==0].sort_values('phase');n=dev[dev.trial_id==1].sort_values('phase')
    dd_improvement=.03 if round_=='R59' else .02
    passed=bool(n.cagr.median()>=.9*b.cagr.median() and n.drawdown.median()>=b.drawdown.median()+dd_improvement and (n.drawdown.to_numpy()>b.drawdown.to_numpy()).mean()>=.6 and n.closed.median()>=120 and dv[dv.trial_id==1].closed.min()>=12 and n.capacity_excesses.eq(0).all() and not n.bankrupt.any())
    write_json(folder/'development-decision.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'candidate_id':1,'passed':passed,'baseline_phase_median_cagr':b.cagr.median(),'candidate_phase_median_cagr':n.cagr.median(),'baseline_phase_median_drawdown':b.drawdown.median(),'candidate_phase_median_drawdown':n.drawdown.median(),'paired_DD_improve_fraction':float((n.drawdown.to_numpy()>b.drawdown.to_numpy()).mean()),'no_post2022_outcomes_used':True,'never_rescue_on2026':True})
    results=[];years=[];returns=[];closed=[]
    for p in pp:
        z,cap=run(p,lo);save(z,f'trial{p["trial_id"]}-continuous',lo);fresh,fcap=run(p,oldD,category='fresh2026');save(fresh,f'trial{p["trial_id"]}-fresh2026',oldD);hist=dates[lo:]<'2026-01-01';post=(dates[lo:]>='2023-01-01')&hist;h=stats(z[0][hist]);v=stats(z[0][post]);fy=stats(fresh[0]);cy=stats(z[0][~hist]);returns.append(z[0]);closed.append(z[9]);stress=[]
        if p['trial_id']==0:np.testing.assert_allclose(z[0][hist],np.load(BASE/'returns.npy',mmap_mode='r')[16],rtol=0,atol=1e-12)
        for multiple,minfee in [(1.5,0.),(2.,0.),(3.,0.),(1.,5.)]:
            s,scap=run(p,lo,mult=multiple,minfee=minfee,category='cost_pressure');save(s,f'trial{p["trial_id"]}-cost{multiple}-minfee{minfee}',lo);stress.append({'trial_id':p['trial_id'],'cost_multiple':multiple,'minfee':minfee,'capacity_excesses':scap,**stats(s[0][hist])})
        pd.DataFrame(stress).to_csv(folder/f'trial{p["trial_id"]}-costs.csv',index=False,encoding='utf-8-sig')
        comp=z[5][(z[5][:,2]<0)&(z[5][:,9]==1),7];win=comp[comp>0];loss=comp[comp<0]
        results.append({**p,'full_cagr':h['cagr'],'full_drawdown':h['drawdown'],'post2022_cagr':v['cagr'],'post2022_drawdown':v['drawdown'],'cost2_cagr':next(x['cagr'] for x in stress if x['cost_multiple']==2.),'minfee5_cagr':next(x['cagr'] for x in stress if x['minfee']==5.),
          'fresh2026_return':fy['total_return'],'fresh2026_drawdown':fy['drawdown'],'carried2026_return':cy['total_return'],'carried2026_drawdown':cy['drawdown'],'capacity_excesses':cap,'fresh2026_capacity_excesses':fcap,'bankrupt':bool(z[4][7]),'complete_holdings':len(comp),'trade_mean':float(comp.mean()),'trade_median':float(np.median(comp)),'trade_p05':float(np.quantile(comp,.05)),'trade_p95':float(np.quantile(comp,.95)),'winrate':float((comp>0).mean()),'payoff':float(win.mean()/-loss.mean()) if len(win) and len(loss) else None,'annual_complete_holdings':len(comp)/len(z[0])*252,'slot_occupancy':z[4][11],'skipped_no_slot':int(z[4][10]),'annual_oneway_turnover':float(z[3].mean()*252),'mean_exposure':z[2].mean()})
        for y in range(2018,2027):
            mask=np.char.startswith(dates[lo:],str(y));s=stats(z[0][mask]);years.append({'trial_id':p['trial_id'],'year':y,'return':s['total_return'],'drawdown':s['drawdown'],'closed':int(z[9][mask].sum())})
        print(round_,p['name'],round(h['cagr'],4),round(h['drawdown'],4),flush=True)
    f=pd.DataFrame(results);f.to_csv(folder/'all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(years).to_csv(folder/'years.csv',index=False,encoding='utf-8-sig');np.save(folder/'returns.npy',returns);np.save(folder/'closed.npy',closed);np.save(folder/'dates.npy',dates[lo:]);ph=[]
    for offset in range(20):
        for p in pp:
            z,cap=run(p,lo+offset,oldD,category='fullphase');ph.append({'trial_id':p['trial_id'],'phase':offset,**stats(np.r_[np.zeros(offset),z[0]]),'capacity_excesses':cap})
    ph=pd.DataFrame(ph);ph.to_csv(folder/'full-phases.csv',index=False,encoding='utf-8-sig');b=ph[ph.trial_id==0].sort_values('phase');n=ph[ph.trial_id==1].sort_values('phase');absolute_phase_pass=bool(n.cagr.median()>=.225) if round_ in ['R59','R60'] else True;phasepass=bool(n.cagr.median()>=.9*b.cagr.median() and n.drawdown.median()>=b.drawdown.median()+.02 and (n.drawdown>=-.2).mean()>=.8 and n.capacity_excesses.eq(0).all() and absolute_phase_pass)
    walk=[];wr=[]
    for y in range(2021,2026):
        begin=int(np.searchsorted(dates,f'{y}-01-01'));end=int(np.searchsorted(dates,f'{y+1}-01-01'));train=[]
        for p in pp:
            z,cap=run(p,lo,begin,category='walk_train');train.append({'trial_id':p['trial_id'],**stats(z[0]),'complete_holdings':int(z[4][0]),'min_year_holdings':min(int(z[9][np.char.startswith(dates[lo:begin],str(yr))].sum()) for yr in range(2018,y)),'capacity_excesses':cap,'bankrupt':bool(z[4][7])})
        selected,reason=select_from_training(train,{1});record={'test_year':y,'selected_id':selected,'reason':reason,'training_end':dates[begin-1],'first_test_date':dates[begin],'locked_at':datetime.now(timezone.utc).isoformat()};walk.append(record);pd.DataFrame(walk).to_csv(folder/'walkforward-selections.csv',index=False,encoding='utf-8-sig');pd.DataFrame(train).to_csv(folder/f'walkforward-train-{y}.csv',index=False,encoding='utf-8-sig')
        w,c=run(pp[selected],begin,end,category='walk_test_and_control');save(w,f'walkforward-{y}-base',begin,end);record.update({'return':stats(w[0])['total_return'],'drawdown':stats(w[0])['drawdown'],'capacity_excesses':c})
        for j,day in enumerate(dates[begin:end]):wr.append({'date':day,'return':w[0][j],'selected_id':selected})
        for multiple,minfee in [(2.,0.),(1.,5.)]:
            w,_=run(pp[selected],begin,end,mult=multiple,minfee=minfee,category='walk_test_and_control');save(w,f'walkforward-{y}-cost{multiple}-minfee{minfee}',begin,end)
    pd.DataFrame(walk).to_csv(folder/'walkforward-years.csv',index=False,encoding='utf-8-sig');pd.DataFrame(wr).to_csv(folder/'walkforward-equity.csv',index=False,encoding='utf-8-sig');ws=stats(pd.DataFrame(wr)['return'])
    from research.target_return_validation import pbo,dsr
    hist=dates[lo:]<'2026-01-01';matrix=np.asarray(returns)[:,hist];prob,detail=pbo(matrix);detail.to_csv(folder/'conditional-pbo.csv',index=False);candidate=f[f.trial_id==1].iloc[0];goal=bool(candidate.full_cagr>=.225 and candidate.full_drawdown>=-.2 and not candidate.bankrupt and candidate.capacity_excesses==0)
    all_capacity_valid=all(row['capacity_excesses']==0 for row in ledger)
    if 'asset_contexts' in a:calls['phase_specific_original_shadow_setup']=len(a['asset_contexts'])
    final={'timestamp':datetime.now(timezone.utc).isoformat(),'complete':True,'round':round_,'one_new_candidate':True,'development_passed':passed,'full_numeric_goal_passed':goal,'full_allphase_passed':phasepass,'walkforward_restarted':ws,'all_scenarios_capacity_valid':all_capacity_valid,
      'candidate_full_phase_median_cagr':n.cagr.median(),'candidate_full_phase_median_drawdown':n.drawdown.median(),'full_phase_fraction_DD20':float((n.drawdown>=-.2).mean()),'additional_absolute_full_phase_gate_passed':absolute_phase_pass,'conditional_PBO_not_refitted_pipeline':prob,'DSR_candidate_N10000_sensitivity':dsr(matrix[1],matrix,10000),
      'historical_qualified':bool(passed and goal and phasepass and all_capacity_valid and candidate.cost2_cagr>0 and candidate.post2022_cagr>0 and ws['cagr']>=.225 and ws['drawdown']>=-.2),'future_confirmed':False,'historical_contaminated':True,
      'actual_engine_calls':calls,'actual_engine_calls_total':sum(calls.values()),'future_annualization2026':False,'source_fingerprints_before':fp,'source_fingerprints_after':fingerprint(mod)}
    assert final['source_fingerprints_before']==final['source_fingerprints_after'];write_json(folder/'result.json',final);pd.DataFrame(ledger).to_csv(folder/'ledger.csv',index=False,encoding='utf-8-sig')
    display=f[['name','full_cagr','full_drawdown','post2022_cagr','cost2_cagr','fresh2026_return','fresh2026_drawdown','carried2026_return','carried2026_drawdown']].copy();display.iloc[:,1:]*=100
    (folder/'结论.md').write_text(f'''# {round_} 单候选模型对照

开发期全部20起点：通过={passed}，原预测未改。完整2018—2025目标通过={goal}，全部起点稳健门槛通过={phasepass}，综合历史验证通过={final['historical_qualified']}。未来仍未确认，历史已反复研究。

{display.to_markdown(index=False,floatfmt='.2f')}

数字为百分数。full=2018—2025复合年化／实际回撤；post2022=2023—2025连续持仓片段年化；2026只报1月5日—10月29日累计收益，无全年年化。fresh10万元重新起跑，carried原2018账户延续。两者并列，不选较好的口径。原基线逐日收益精确复现，未改变成本／执行／持仓参数。

新增模型完整20起点年化中位{n.cagr.median():.2%}、回撤中位{n.drawdown.median():.2%}；满足20%回撤的起点占{(n.drawdown>=-.2).mean():.0%}。开发阶段通过也不自动作为采用依据。

2021—2025每年先按此前收益锁定规则、再执行测试；连接现金重启收益年化{ws['cagr']:.2%}、回撤{ws['drawdown']:.2%}。每年都重新10万元现金并清空持仓，非可无缝执行的跨年财富轨迹；参数选择流程只复用已年度训练的预测，不重新搜索因子模型。选择文件在测试前落盘，后段亏损不换规则。

所有成本1.5／2／3、最低佣金、逐笔、年度、频次、收益分布、容量和实际成交hash保留。条件PBO={prob:.3f}仅是固定收益矩阵诊断，不是每折重训全流程；DSR累计N=10000只是敏感性，不是确切独立检验数。新增候选仅1个，实际引擎调用{sum(calls.values())}次包括相位、压力、重复控制和年度重启，不等于独立假设数。没有根据结果改特征、窗口或阈值。

开盘排队容量仍未证实，历史退市全集缺失，公司行动仅复权数量近似。2026给定复权字段缺陷使近期收益只能视为当前资料下的估计。样本末日禁止新买是旧引擎边界，未声称所有截短片段与延长片段在末日成本完全一致。

{DEFECTS}
''',encoding='utf-8')
    print(round_,'validated','qualified',final['historical_qualified'],'walk',round(ws['cagr'],4),round(ws['drawdown'],4),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('module');args=parser.parse_args();evaluate(args.module)
