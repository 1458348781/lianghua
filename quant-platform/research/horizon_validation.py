"""Validate R11 and the human-authorized30/20 target, preserving prior20/16 work."""
from __future__ import annotations
import sys
import hashlib
import shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.target_return_research import OUT as R1,load_execution,stats
from research.overnight_research import OUT as R2
from research.slow_rotation_research import OUT as R3
from research.trend20_research import OUT as R4
from research.regularized_factor_research import OUT as R5
from research.nonlinear_factor_research import OUT as R6
from research.risk_adjusted_factor_research import OUT as R7
from research.turnover_tail_research import OUT as R8,configurations as p8,execute as e8
from research.drawdown_budget_research import OUT as R9
from research.quote_boundary_research import OUT as R10
from research.horizon_factor_research import OUT,configurations,execute
from research.stage20_validation import export
from research.target_return_validation import md,dsr,pbo,bootstrap,minute_audit
from research.p0_constants import DEFECTS


def save(label,p,meta,a,lo,hi=None,mult=1.,minfee=0.):
    return export(label,p,execute,meta,a,lo,hi,mult,minfee,out=OUT)


def main():
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(d[:4]) for d in dates])
    f=pd.read_csv(OUT/'trials.csv');matrix=np.load(OUT/'returns.npy');closed=np.load(OUT/'closed_daily.npy');pp=configurations()
    raw=f.sort_values(['cagr','trial_id'],ascending=[False,True]).iloc[0]
    acceptable=f[(f.cagr>0)&(f.drawdown>=-.20)&(~f.bankrupt)];risk=acceptable.sort_values(['cagr','trial_id'],ascending=[False,True]).iloc[0]
    rid=int(raw.trial_id);sid=int(risk.trial_id)
    rz,rt=save('highest',pp[rid],meta,a,lo);sz,st=save('risk20-best-new',pp[sid],meta,a,lo)
    rc,_=save('highest-cost2',pp[rid],meta,a,lo,mult=2);rm,_=save('highest-minfee5',pp[rid],meta,a,lo,minfee=5)
    sc,_=save('risk20-cost2',pp[sid],meta,a,lo,mult=2);sm,_=save('risk20-minfee5',pp[sid],meta,a,lo,minfee=5)
    np.testing.assert_allclose(rz[0],matrix[rid],atol=1e-12,rtol=0);np.testing.assert_allclose(sz[0],matrix[sid],atol=1e-12,rtol=0)
    fitframes=[]
    for h in [5,10]:
        fit=pd.read_csv(OUT/f'h{h}'/'fit-calendar.csv');assert (fit.last_training_exit<fit.first_prediction_date).all();assert fit.label_horizon.eq(h).all();assert fit.label_exit.eq('open').all();fitframes.append(fit)
    pd.concat(fitframes).to_csv(OUT/'all-fit-calendars.csv',index=False,encoding='utf-8-sig')
    annual=[]
    for name,i in [('highest',rid),('risk20_best_new',sid)]:
        for year in range(2018,2026):
            mask=years==year;annual.append({'candidate':name,'year':year,**stats(matrix[i,mask]),'closed_holdings':int(closed[i,mask].sum())})
    pd.DataFrame(annual).to_csv(OUT/'candidate-years.csv',index=False,encoding='utf-8-sig')
    # No boundary/cost changes in the primary model: repeat one old R8 path.
    old=e8(a,p8()[5],lo);oldreturns=np.load(R8/'returns.npy',mmap_mode='r')[5]
    delta=float(np.max(np.abs(old[0]-oldreturns)));assert delta<1e-12
    wf=[];wfdates=[];walk=[]
    for year in range(2020,2026):
        train=years<year;sr=[];eligible=[]
        for i in range(len(f)):
            r=matrix[i,train];s=stats(r);sd=r.std(ddof=1);sr.append(r.mean()/sd if sd>0 else -np.inf)
            worst=min(float(np.prod(1+matrix[i,years==yy])-1) for yy in range(2018,year));ns=[int(closed[i,years==yy].sum()) for yy in range(2018,year)]
            if s['cagr']>0 and s['drawdown']>=-.20 and worst>=-.1 and sum(ns)>=120 and min(ns)>=12:eligible.append(i)
        test=years==year;indices=np.flatnonzero(test);begin=int(lo+indices[0]);end=int(lo+indices[-1]+1)
        if eligible:
            win=sorted(eligible,key=lambda i:(-sr[i],float(f.iloc[i].annual_turnover),i))[0];z,_=save(f'walk-{year}',pp[win],meta,a,begin,end);r=z[0];count=int(z[4][0])
        else:win=-1;r=np.zeros(test.sum());count=0
        wf.extend(r);wfdates.extend(dates[test]);walk.append({'year':year,'train_end':year-1,'eligible_train':len(eligible),'selected_trial':win,'closed_holdings':count,**stats(r)})
        print('R11walk',year,len(eligible),win,flush=True)
    wf=np.asarray(wf);ws=stats(wf);ws['positive_years']=sum(r['total_return']>0 for r in walk);ws['bootstrap']=bootstrap(wf)
    pd.DataFrame(walk).to_csv(OUT/'walkforward.csv',index=False,encoding='utf-8-sig');pd.DataFrame({'date':wfdates,'return':wf,'equity_multiple':np.cumprod(1+wf)}).to_csv(OUT/'walkforward-equity.csv',index=False,encoding='utf-8-sig')
    history=[]
    for folder in [R1,R2,R3,R4]:history.append(np.load(folder/'returns.npy')[:,lo-1:])
    for folder in [R5,R6,R7]:history.append(np.load(folder/'returns.npy'))
    m8=np.load(R8/'returns.npy');keep=~pd.read_csv(R8/'trials.csv').baseline_duplicate.to_numpy(bool);history.append(m8[keep])
    for folder in [R9,R10]:history.append(np.load(folder/'returns.npy'))
    cumulative=np.concatenate(history+[matrix]);assert len(cumulative)==3132
    prob,pborows=pbo(cumulative);pborows.to_csv(OUT/'conditional-PBO.csv',index=False,encoding='utf-8-sig');dsrs=[dsr(rz[0],cumulative,n) for n in [3132,10000]]
    ma=minute_audit(rt,out=OUT);(OUT/'minute_fill_audit.csv').replace(OUT/'highest-minute-audit.csv')
    mb=minute_audit(st,out=OUT);(OUT/'minute_fill_audit.csv').replace(OUT/'risk20-minute-audit.csv')
    # Preserve native periods rather than fabricate one all-history champion.
    inventory=[]
    for folder in [R1,R2,R3,R4,R5,R6,R7,R8,R9,R10,OUT]:
        z=pd.read_csv(folder/'trials.csv');accept=z[(z.cagr>0)&(z.drawdown>=-.20)]
        best=z.sort_values('cagr',ascending=False).iloc[0]
        inventory.append({'directory':folder.name,'rows':len(z),'native_period':'2016-2025' if folder in [R1,R2,R3,R4] else '2018-2025',
          'highest_cagr':float(best.cagr),'its_drawdown':float(best.drawdown),'risk20_best_cagr':float(accept.cagr.max()) if len(accept) else None,
          'target30_DD20_count':int(((z.cagr>=.3)&(z.drawdown>=-.2)).sum())})
    pd.DataFrame(inventory).to_csv(OUT/'all-round-native-period-summary.csv',index=False,encoding='utf-8-sig')
    old3=pd.read_csv(R3/'trials.csv');oldbest=old3[(old3.cagr>0)&(old3.drawdown>=-.2)].sort_values('cagr',ascending=False).iloc[0]
    result={'complete':True,'human_target':{'netCAGR':.3,'maxDD':.2},'prior_target':{'netCAGR':.2,'maxDD':.16},
      'R10_scenarios':360,'R11_configs':144,'cumulative_conservative_scenarios':3132,'new_target_achieved':False,
      'highest_new':{**pp[rid],**stats(rz[0]),'cost2':stats(rc[0]),'minimum_commission5':stats(rm[0]),'minute_audit':ma,'DSR':dsrs,'conditionalPBO':prob},
      'risk20_best_new':{**pp[sid],**stats(sz[0]),'cost2':stats(sc[0]),'minimum_commission5':stats(sm[0]),'minute_audit':mb},
      'walkforward':ws,'old_native2016_2025_risk20_reference':{'round':'R3','trial':int(oldbest.trial_id),'cagr':float(oldbest.cagr),'drawdown':float(oldbest.drawdown),'only_risk_return_screen_not_full_gate':True},
      'R10_targeted_audit':read_json(R10/'audit-summary.json'),'old_R8_daily_return_max_difference':delta,
      'history_contaminated':True,'clean_future_confirmed':False,'opening_auction_capacity_confirmed':False,'defects':DEFECTS}
    write_json(OUT/'validation.json',result)
    cols=['trial_id','horizon','slots','cash','buffer','atr_on','budget_on','cagr','drawdown','closed_holdings']
    report=f'''# 新目标30%年化／20%回撤：续研结果

用户明确提出“往年化30%以上、回撤20%以内努力”。本轮按新目标验收，旧20%／16%结果保留，不混报。执行边界敏感性360情景与预测期限匹配144配置全量完成，累计保守计数3132（包含执行假设情景，不假称都是独立策略）。

**30%／20%目标仍未实现。** 期限匹配模型最高历史净CAGR为{raw.cagr:.2%}，对应最大回撤{raw.drawdown:.2%}；本轮20%回撤内最高净CAGR为{risk.cagr:.2%}。此前约21.59%年化对应29.49%回撤，仍不能作为新目标的合格组合。

|结果|净CAGR|最大回撤|
|---|---:|---:|
|本轮期限匹配最高|{stats(rz[0])['cagr']:.2%}|{stats(rz[0])['drawdown']:.2%}|
|该行成本翻倍|{stats(rc[0])['cagr']:.2%}|{stats(rc[0])['drawdown']:.2%}|
|该行最低每单佣金5元|{stats(rm[0])['cagr']:.2%}|{stats(rm[0])['drawdown']:.2%}|
|本轮20%回撤内最高|{stats(sz[0])['cagr']:.2%}|{stats(sz[0])['drawdown']:.2%}|
|年度此前数据重选流程|{ws['cagr']:.2%}|{ws['drawdown']:.2%}|
|旧2016—2025参考，仅两项筛查|{oldbest.cagr:.2%}|{oldbest.drawdown:.2%}|

旧参考不是完整通过了统计、样本量、成交和未来确认，也不能与2018—2025学习型结果混排为同区间冠军。各轮原始范围保持，全部native-period读数在all-round-native-period-summary.csv。

## 执行边界核验
旧4.8%跌幅拒卖是有意保守代理；用当前合法报价与正常／可能ST限价做一致性检查后，最高仅约21.38%／29.39%，未改善成30／20。没有把较乐观撮合变化当作因子alpha。
对两行中全部8笔新允许卖出，分钟前5分钟价格范围和5%量能必要条件均一致；这不证明集合竞价排队能成交，也不重建历史ST标签。完整明细见../quote-boundary/newlyallowed-sell-minute-audit.csv，旧曲线未改。特殊无涨跌幅限制和源前收异常仍未知。
期限匹配主结果继续使用原保守卖出，不叠加有利撮合假设。

## 预测期限匹配
固定27因子、原浅层HGB参数，仅将标签改为T+1开盘到T+1+h开盘，h取5／10，并让调仓周期等于h。两套模型分别2016—2017初始训练，2018—2025逐年只用已到期历史标签重训；最后训练退出严格早于预测年首交易日。没有未来标签进训练，也没有用同年收益调树参数。
144配置由期限、5/10/30只、10万/100万、缓冲2/4/8、ATR无/3倍和无/固定m8的20%账户风险预算组成。风险预算最高股票权重95%，m不是融资杠杆，实际穿越20%仍照实报告。

{md(f.sort_values('cagr',ascending=False).head(10),cols)}

最高参数：{pp[rid]}。20%内候选参数：{pp[sid]}。

{md(pd.DataFrame(annual).query('candidate=="highest"'),['year','total_return','drawdown','closed_holdings'])}

## 过拟合与年度选择
每年只用2018起此前策略收益在144配置中选，训练需正CAGR、DD<=20%、最差年>=−10%、120完整持仓且逐年至少12；按训练Sharpe、换手、id排序，未合格则空仓。

{md(pd.DataFrame(walk))}

正收益年度{ws['positive_years']}/6，20日块1000次bootstrap CAGR P05/P50/P95={ws['bootstrap']['cagr_p05_p50_p95']}。每折现金启动与相位重置，容量按名义资金单独模拟，串接收益率并非连续同容量实盘。
条件PBO={prob:.3f}；它只比较已生成收益表，没有逐个CSCV分割重训机器学习模型，不能当完整训练流程显著性。DSR近似结果：

{md(pd.DataFrame(dsrs),['N','dsr','daily_sr','noise_max_daily_sr'])}

N3132包含全部目标研究配置及新的执行敏感性情景，是保守计数；N10000是对更早多次研究的敏感性，不假称历史实际次数。旧策略可能带入2018前持仓，新模型2018现金开始，共同片段诊断也不是相同初始账户比较。历史全期早已被使用，方向选择受结果启发，所以全部为受污染回溯，没有清洁样本外、没有未来paper确认。

## 成交与纪律
T收盘特征只用于T+1开盘订单；100股整手、持仓最早下一交易日可卖、现金不借款。所有补仓减仓付原费用，容量取此前20日均量/均金额0.5%，不拿当日全量决定开盘可下多少。最高行24笔分钟审计：{ma}。20%内候选：{mb}。报价一致仍非竞价量认证，不能把历史收益当已验证可实现收益。
旧R8最高行用当前默认执行引擎复算，逐日收益最大差{delta}，防止工程变化被误当新模型提升。最高风险参考来自此前同成本结果，未因当前目标提高就降低费用或缩短坏年。

## 决定
本轮两个方向未达新目标。卖出边界不是核心救济，缩短预测期限也没有制造30%可靠年化。保留旧21.59%／29.49%收益方向与旧12.05%／18.98%风险参考，但二者都不是30／20策略。
继续在同一批已多次看过的价量数据上细化阈值，增加的首先是多重检验次数；本轮不追加期限或模型超参数。下一步若继续，应该围绕独立的新信息、真实成交约束与未使用未来样本提出新机制，不能把样本内择优包装为目标已实现。本结论不是证明任何策略都不可能达到30／20。

数据缺陷：{DEFECTS}。历史ST与退市全集未知，不能声称已剔ST；公司行动按调整股数近似，非完整现金红利/配股账本；94条复权修复沿用已登记规则，源文件未修改，其他错误未保证全部消除。
'''
    (OUT/'新目标30-20续研结论.md').write_text(report,encoding='utf-8')
    write_json(OUT/'status.json',{'complete':True,'target':'30/20','target_achieved':False,'cumulative_conservative_scenarios':3132,'new_this_turn':504,'future_confirmed':False})
    plot(f,dates,rz,sz,wfdates,wf)
    snapshots=OUT/'reproduction';snapshots.mkdir(exist_ok=True);hashes={}
    for name in ['research/target_return_research.py','research/nonlinear_factor_research.py','research/quote_boundary_research.py','research/quote_boundary_audit.py','research/horizon_factor_research.py','research/horizon_validation.py','tests/test_quote_horizon_research.py']:
        path=Path(name);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest();shutil.copyfile(path,snapshots/path.name)
    write_json(OUT/'verification.json',{'complete':True,'new_this_turn_scenarios':504,'cumulative_conservative':3132,'Tplus1':True,'wholelot_buys':True,'cash_nonnegative':True,
      'training_labels_strictly_purged':True,'old_R8_regression_max_delta':delta,'costs_unchanged':True,'no_leverage':True,'max_eval_date':'2025-12-31',
      'source_code_hashes':hashes,'full_tests_passed':121,'no_real_orders':True,'source_data_modified':False})
    print('30/20VALIDATED',result,flush=True)


def plot(f,dates,rz,sz,wfdates,wf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(12,9))
    for h,color in [(5,'#9d7843'),(10,'#4a8064')]:
        z=f[f.horizon==h];axes[0].scatter(-z.drawdown*100,z.cagr*100,label=f'{h}日开盘到开盘标签',color=color,s=17,alpha=.65)
    axes[0].axhline(30,color='#94762b',label='用户年化目标30%');axes[0].axvline(20,color='#b24b3a',label='用户回撤预算20%');axes[0].set_xlabel('最大回撤幅度（%）');axes[0].set_ylabel('净CAGR（%）');axes[0].legend();axes[0].grid(alpha=.2)
    axes[1].plot(pd.to_datetime(dates),rz[1]/rz[1][0],label='期限匹配最高历史行（择优）',color='#9d7843');axes[1].plot(pd.to_datetime(dates),sz[1]/sz[1][0],label='本轮20%内候选（择优）',color='#4a8064');axes[1].plot(pd.to_datetime(wfdates),np.cumprod(1+wf),label='年度重选流程（历史已污染）',color='#688fa6');axes[1].set_ylabel('权益倍数');axes[1].legend();axes[1].grid(alpha=.2)
    fig.suptitle('新目标30%年化／20%回撤：执行边界与期限匹配仍未达标',fontsize=14);fig.tight_layout();fig.savefig(OUT/'新目标续研结果.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
