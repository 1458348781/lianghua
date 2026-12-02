"""Evidence and costs for continued, bounded rounds; no success by reporting alone."""
from __future__ import annotations
import importlib,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.target_return_research import load_execution,stats
from research.stage20_validation import export
from research.target_return_validation import dsr,pbo,bootstrap,minute_audit,md
from research.p0_constants import DEFECTS

MODULES=['absolute_regime_research','correlation_diversification','price_group_research','multihorizon_ensemble','risk_target_research','adaptive_window_research','nested_capacity_research','stock_trend_research','minute_feature_research','stock_cooldown_research','capacity_universe_research','inverse_vol_research','liquidity_neutral_research','absolute_features_research','market_gate_research','concentration_research','bagged_tree_research','flow_features_research','dip_execution_research','no_topup_research','dip_queue_research','dip_budget_research','conditional_order_research','trigger_context_research','staggered_research']
OUT=Path('reports/iter-v2/continuation-30-20')
MODULES.append('beta_residual_research')
MODULES.append('long_horizon_research')
MODULES.append('window_agreement_research')
MODULES.append('matured_quality_research')
MODULES.append('lower_quantile_research')
MODULES.append('hierarchical_budget_research')
MODULES.append('market_relative_research')


def main():
    OUT.mkdir(parents=True,exist_ok=True);meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);inventory=[]
    timestamp=datetime.now(timezone.utc).isoformat();codefiles=[Path(__file__),Path('research/target_return_research.py')];completed_scenarios=3132
    phase_status=OUT/'phase-audit/status.json'
    if phase_status.exists():completed_scenarios+=read_json(phase_status)['execution_scenarios']
    followup_status=OUT/'phase-followup/status.json'
    if followup_status.exists():completed_scenarios+=read_json(followup_status)['execution_scenarios']
    latest_phase=OUT/'phase-confirmation/status.json'
    if latest_phase.exists():completed_scenarios+=read_json(latest_phase)['execution_scenarios']
    for name in MODULES:
        mod=importlib.import_module('research.'+name);folder=mod.OUT
        if not (folder/'search_status.json').exists():continue
        status=read_json(folder/'search_status.json')
        f=pd.read_csv(folder/'trials.csv');matrix=np.load(folder/'returns.npy');dates=np.load(folder/'dates.npy');params=mod.configurations();lo=int(np.searchsorted(calendar,dates[0]))
        completed_scenarios+=len(f)+status.get('inner_model_comparisons',0)
        if (folder/'all-cost2.csv').exists():completed_scenarios+=len(pd.read_csv(folder/'all-cost2.csv'))
        variants=f.sort_values(['cagr','trial_id'],ascending=[False,True]).groupby('model_name',sort=False).head(1)
        variants.to_csv(folder/'variant-best-diagnostic.csv',index=False,encoding='utf-8-sig')
        capacity_ok=f.aggregate_capacity_valid if 'aggregate_capacity_valid' in f else pd.Series(True,index=f.index)
        tradable=f[capacity_ok];raw=(tradable if len(tradable) else f).sort_values(['cagr','trial_id'],ascending=[False,True]).iloc[0];rid=int(raw.trial_id)
        z,tr=export('highest',params[rid],mod.execute,meta,a,lo,out=folder)
        np.testing.assert_allclose(z[0],matrix[rid],rtol=0,atol=1e-12)
        cost,_=export('highest-cost2',params[rid],mod.execute,meta,a,lo,mult=2.,out=folder)
        minimum,_=export('highest-minfee5',params[rid],mod.execute,meta,a,lo,minfee=5.,out=folder)
        cost_curve=[{'cost_multiple':1.,**stats(z[0])},{'cost_multiple':2.,**stats(cost[0])}]
        for multiple in [1.5,3.]:
            stress,_=export('highest-cost'+str(multiple),params[rid],mod.execute,meta,a,lo,mult=multiple,out=folder)
            cost_curve.append({'cost_multiple':multiple,**stats(stress[0])})
        pd.DataFrame(cost_curve).sort_values('cost_multiple').to_csv(folder/'highest-cost-curve.csv',index=False,encoding='utf-8-sig')
        risk=f[capacity_ok&(f.cagr>0)&(f.drawdown>=-.2)&(~f.bankrupt)].sort_values(['cagr','trial_id'],ascending=[False,True])
        acceptable=None
        if len(risk):
            sid=int(risk.iloc[0].trial_id);rz,rtr=export('risk20-best',params[sid],mod.execute,meta,a,lo,out=folder)
            rc,_=export('risk20-cost2',params[sid],mod.execute,meta,a,lo,mult=2,out=folder)
            rm,_=export('risk20-minfee5',params[sid],mod.execute,meta,a,lo,minfee=5,out=folder)
            acceptable={**params[sid],**stats(rz[0]),'cost2':stats(rc[0]),'minfee5':stats(rm[0])}
        completed=tr[(tr.side<0)&(tr.complete==1)].closed_return.to_numpy();win=completed[completed>0];loss=completed[completed<0]
        distribution={'n':len(completed),'mean':float(completed.mean()) if len(completed) else None,
          'median':float(np.median(completed)) if len(completed) else None,'P05':float(np.quantile(completed,.05)) if len(completed) else None,
          'P95':float(np.quantile(completed,.95)) if len(completed) else None,'winrate':float(np.mean(completed>0)) if len(completed) else None,
          'payoff':float(win.mean()/-loss.mean()) if len(win) and len(loss) else None}
        # This PBO compares already fitted return paths; it never claims refitted pipeline validation.
        probability,details=pbo(matrix);details.to_csv(folder/'conditional-pbo.csv',index=False,encoding='utf-8-sig')
        audit=mod.audit(tr,params[rid],a,folder) if hasattr(mod,'audit') else minute_audit(tr,out=folder)
        result={'timestamp':timestamp,'range':[str(dates[0]),str(dates[-1])],'configs':len(f),'target':{'net_cagr':.3,'maxDD':.2},
          'numeric_target_rows':int((capacity_ok&(f.cagr>=.3)&(f.drawdown>=-.2)&(~f.bankrupt)).sum()),'aggregate_capacity_invalid_rows':int((~capacity_ok).sum()),'target_confirmed':False,
          'highest':{**params[rid],**stats(z[0]),'cost2':stats(cost[0]),'minfee5':stats(minimum[0]),'distribution':distribution,
            'annual_turnover':float(raw.annual_turnover),'mean_equity_exposure':float(z[2].mean()),'annual_complete_holdings':float(len(completed)/len(dates)*252),
            'signals_skipped_no_free_slot':int(z[4][10]),'position_slot_occupancy':float(z[4][11]),
            'skipped_signal_definition':'plannedtopN candidate rejected for lackoffreeslot before checking laterquote/capacityrules;not confirmed executableopportunity','cost_curve':cost_curve},
          'risk20_best_risk_return_screen_only':acceptable,'conditional_PBO_not_refitted_pipeline':probability,
          'DSR_N10000_conservative_sensitivity_not_exact_historical_N':dsr(z[0],matrix,10000),'block_bootstrap':bootstrap(z[0]),
          'minute_audit':audit,'auction_capacity_confirmed':False,'history_contaminated':True,'defects':DEFECTS,
          'other_defects':'退市全集不全；上市日期用首次观测代理；公司行动为复权数量近似；旧4.8%跌幅拒卖保持；实际跳空可越过风险预算；本轮未修改成本或收益曲线。'}
        write_json(folder/'validation.json',result)
        report=f'''# {folder.name}：续研结果

目标：费用后年化至少30%，最大回撤不超过20%。本轮{len(f)}行全报，区间{dates[0]}—{dates[-1]}。历史已多次使用，不能称清洁样本外。

|读数|费用后年化|最大回撤|
|---|---:|---:|
|全样本排序最高，仅供诊断|{raw.cagr:.2%}|{raw.drawdown:.2%}|
|该行成本翻倍|{stats(cost[0])['cagr']:.2%}|{stats(cost[0])['drawdown']:.2%}|
|该行最低每单佣金5元|{stats(minimum[0])['cagr']:.2%}|{stats(minimum[0])['drawdown']:.2%}|

本轮同时达到30%／20%的行数：{result['numeric_target_rows']}。20%回撤内最高（仅两项筛查，非完整通过）：{('年化'+format(acceptable['cagr'],'.2%')+'、回撤'+format(acceptable['drawdown'],'.2%')) if acceptable else '无正收益行'}。
各模型／规则分支分别的最高行见variant-best-diagnostic.csv；保留对照，不能把对照的最高收益冒充新增机制的收益。
最高行完整持仓{len(completed)}笔，均值{distribution['mean']:.2%}、中位数{distribution['median']:.2%}、P05 {distribution['P05']:.2%}、P95 {distribution['P95']:.2%}、胜率{distribution['winrate']:.2%}；盈亏比见validation.json。年完整笔数约{result['highest']['annual_complete_holdings']:.1f}，持仓槽位占用率{z[4][11]:.2%}，因无空槽跳过{int(z[4][10])}个计划候选（未再检查后续报价和容量，不等于已确认可成交机会）；平均权益持股比例{z[2].mean():.2%}，年单边等效换手{raw.annual_turnover:.2%}。未对按笔收益声称独立显著性。

## 验证边界
逐笔现金、整手买入、T+1卖出、历史成交额／股数参与率已核对。分钟抽查只是必要条件，不能证明竞价排队与开盘量能。条件PBO={probability:.3f}，是固定已拟合收益矩阵的重排，不是每折重训模型的流程PBO；DSR用N=10000作保守敏感性，不伪称已知全部历史独立试验数。模型训练截止见fit-calendar.csv（如适用）；原先预测保存在frozen.json，没有按结果改写。

## 数据缺陷
{DEFECTS}
退市全集不全、公司行动用复权数量近似、首次观测代理上市日，均限制真实可交易结论。对未达目标的行不降低成本、不删亏损年份、不更改回撤验收阈值。失败结果保留，下一轮另登记机制。
'''
        (folder/'结论.md').write_text(report,encoding='utf-8')
        journal=Path('reports/iter-v2/journal/journal.md');tag=f'### {f.iloc[0]["round"]} 结果补记'
        if tag not in journal.read_text(encoding='utf-8-sig'):
            frozen=read_json(folder/'frozen.json')
            with journal.open('a',encoding='utf-8') as log:
                log.write(f'\n\n{tag} · {timestamp}\n本条是完成后的结果记录，运行前预测保存在{folder}/frozen.json，登记时间{frozen["timestamp"]}；未改写该预测。\n'
                  f'原预测：{frozen["prediction"]}\n结果：{len(f)}行，最高净年化{raw.cagr:.2%}、回撤{raw.drawdown:.2%}；成本翻倍年化{stats(cost[0])["cagr"]:.2%}；数值联合达标{result["numeric_target_rows"]}行。\n'
                  f'分布：n={len(completed)}、均值{distribution["mean"]:.2%}、中位{distribution["median"]:.2%}、P05={distribution["P05"]:.2%}、P95={distribution["P95"]:.2%}、胜率{distribution["winrate"]:.2%}。\n'
                  '偏差：各轮对照和逐年结果保留；全样本最高不能代表可前推优势；条件PBO未重训，历史已污染。\n决定：未取得合格30/20结果；不改本轮空间与费用，转入另行登记的新机制；不宣称该机制在所有定义下无效。\n')
        inventory.append({'round':str(f.iloc[0]['round']),'folder':str(folder),'start':str(dates[0]),'end':str(dates[-1]),'configs':len(f),
          'highest_cagr':float(raw.cagr),'highest_drawdown':float(raw.drawdown),'highest_cost2_cagr':stats(cost[0])['cagr'],
          'risk20_best_cagr':acceptable['cagr'] if acceptable else None,'numeric_target_rows':result['numeric_target_rows']})
        codefiles.append(Path('research')/(name+'.py'))
        print('validated',name,flush=True)
    table=pd.DataFrame(inventory);table.to_csv(OUT/'round-summary.csv',index=False,encoding='utf-8-sig')
    fingerprints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in codefiles}
    write_json(OUT/'completion-code-fingerprints.json',{'timestamp':timestamp,'scope':'completion evidence, not a retrospective pre-run registration','sha256':fingerprints})
    (OUT/'进展.md').write_text('# 30%年化／20%回撤：持续优化进展\n\n以下保留各轮原生区间，不能跨区间混排为同一冠军。\n\n'+md(table)+'\n\n尚未达到30%／20%，继续单独登记下一种机制。原21.59%年化对应29.49%回撤，不能宣称合格。原生2016—2025与2018—2025结果区间不同，全部历史受污染。\n\n'+DEFECTS+'\n',encoding='utf-8')
    goal=read_json('reports/iter-v2/最新研究目标.json');goal.update({'latest_report':str(OUT/'进展.md'),'latest_goal_achieved':False,'latest_conservative_scenarios':completed_scenarios,'status':'持续研究；尚未达到目标'})
    write_json('reports/iter-v2/最新研究目标.json',goal)


if __name__=='__main__':main()
