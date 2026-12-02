"""Readable consolidated evidence, including phase sensitivity and rejected mechanisms."""
import importlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.common import read_json,write_json
from research.continuation_validation import MODULES,OUT
from research.p0_constants import DEFECTS


def main():
    frames=[];hypotheses=[];now=datetime.now(timezone.utc).isoformat()
    for name in MODULES:
        mod=importlib.import_module('research.'+name);folder=mod.OUT
        if not (folder/'search_status.json').exists():continue
        f=pd.read_csv(folder/'trials.csv');dates=np.load(folder/'dates.npy');spec=read_json(folder/'frozen.json');f['folder']=str(folder);f['start']=str(dates[0]);f['end']=str(dates[-1]);frames.append(f)
        best=f.sort_values('cagr',ascending=False).iloc[0]
        hypotheses.append({'round':str(best['round']),'preregistered_at':spec['timestamp'],'hypothesis':spec['hypothesis'],'goal_result':'当前固定实现未达标' if not ((f.cagr>=.3)&(f.drawdown>=-.2)).any() else '待完整验证',
          'highest_cagr':float(best.cagr),'corresponding_drawdown':float(best.drawdown),'source':str(folder/'frozen.json')})
    all_=pd.concat(frames,ignore_index=True);all_.to_csv(OUT/'all-continuation-trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(hypotheses).to_csv(OUT/'hypothesis-outcomes.csv',index=False,encoding='utf-8-sig')
    common=all_[all_.start.eq('2018-01-02')].copy()
    if 'aggregate_capacity_valid' in common:common=common[common.aggregate_capacity_valid.fillna(True)]
    common['risk']=-common.drawdown
    frontier=[];best=-np.inf
    for i,r in common.sort_values(['risk','cagr'],ascending=[True,False]).iterrows():
        if r.cagr>best+1e-12:frontier.append(i);best=r.cagr
    pareto=common.loc[frontier];pareto.to_csv(OUT/'pareto-native2018-2025.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(9,5.5),dpi=150);ax.scatter(common.risk*100,common.cagr*100,s=9,alpha=.25,color='#436e96',label='All completed portfolio evaluations, 2018–2025')
    ax.plot(pareto.risk*100,pareto.cagr*100,color='#cf6b32',marker='o',markersize=3,label='Retrospective risk/return frontier')
    ax.axvline(20,color='#8e3b46',linestyle='--');ax.axhline(30,color='#8e3b46',linestyle='--');ax.fill_between([0,20],[30,30],[65,65],color='#4d9769',alpha=.12,label='Requested ≥30% CAGR, ≤20% drawdown')
    ax.set(xlabel='Maximum drawdown (%)',ylabel='Net annualized compound return (%)',xlim=(0,min(100,common.risk.max()*100+2)),ylim=(max(-60,common.cagr.min()*100-2),65));ax.grid(alpha=.15);ax.legend(fontsize=8,loc='lower left');fig.tight_layout();fig.savefig(OUT/'risk-return-frontier.png');plt.close(fig)
    best=common.sort_values('cagr',ascending=False).iloc[0];risk=common[(common.drawdown>=-.2)&(common.cagr>0)].sort_values('cagr',ascending=False).iloc[0]
    walk=pd.read_csv(OUT/'walkforward-summary.csv');phase=pd.read_csv(OUT/'phase-audit/summary.csv');ledger=read_json(OUT/'ledger-summary.json')
    table=all_.sort_values('cagr',ascending=False).groupby('round',sort=False).head(1)[['round','start','cagr','drawdown']].copy();table[['cagr','drawdown']]*=100
    goal=read_json('reports/iter-v2/最新研究目标.json')
    report=f'''# 30%年化／20%回撤：持续研究证据

**截至{now}，目标尚未达到。** 本次续研已完成{len(all_)}个组合评估行（含重复对照），行为台账中有{ledger['distinct_action_hashes_this_continuation']}种实际成交序列。重复对照、成本压力和内部模型比较分别记账，不能把它们称为相同数量的独立alpha。

同为2018—2025区间，本批固定基准起点的网格中最高历史净年化{best.cagr:.2%}，对应最大回撤{best.drawdown:.2%}（{best['round']}，{best.model_name}，trial {int(best.trial_id)}）；20%回撤内最高历史净年化{risk.cagr:.2%}、回撤{risk.drawdown:.2%}（{risk['round']}，trial {int(risk.trial_id)}）。两项都只是受污染历史中事后排序，不是合格策略或未来承诺。额外起点审计可见39.54%年化，但对应29.36%回撤；没有把最好起点改成策略参数。

![全部组合与风险收益前沿](risk-return-frontier.png)

## 调仓日暴露出的不稳定性
原约21.59%组合，5种调仓起点的年化中位数约12.40%；滚动训练原约21.95%组合，中位数约18.79%。全部起点都保留，没有把最好起点当新参数。完整85个起点×基准／双倍成本的170次执行在phase-audit。慢轮动原生区间2016—2025的12.05%参考，移到共同2018—2025并测试60起点后，中位数约3.22%；不能跨区间或跨起点混报。

## 每轮仍然保留失败
{table.to_markdown(index=False,floatfmt='.2f')}

本表数值为百分数；R14起始2016，R43起始2019，其余2018，不能混排为同区间冠军。各分支最高行、全部参数、逐年、逐笔、成本×1.5／2／3、最低佣金和分钟抽查分别在每轮目录。全年缺样本和低仓位不会被删掉。
本批部分运行前预测只写了方向与可能风险，没有可证伪的数值幅度；不能事后补写成严格预注册统计标准，也不能把“未达30/20”冒充对整个机制的统计否定。hypothesis-outcomes.csv只登记当前固定实现是否达标。

逐年只按此前策略记录重选的读数见walkforward-summary.csv；最高事后曲线往往不能被选择流程重现。选择规则为此前净CAGR>0、实际DD≤20%、完整持仓≥120、此前每年≥12，按训练Sharpe、小ID排序，无候选则空仓；逐年重启名义资金的限制明确记录。此处没有每折重新发明因子，也没有清洁样本外确认。

## 下一步依据
不能以“达到年化数字”为理由继续细化已失败参数。本轮可复用的信息增量按预登记逐项检验，记录否定项。回落成交检验将量能与价差影响拆开；若新增机制仍失败，需要新的可核验信息或不同投资范围，不能把历史最优值当作未来保证。

## 数据与统计限制
{DEFECTS}
历史退市全集不全，上市年龄以首次观测代理；公司行动按复权数量近似；开盘／分钟排队量能未获完整证明。条件PBO只重排已拟合收益路径，不是重训流程PBO；DSR的N=10000仅为累计选择的保守敏感性，非精确独立检验数；历史已经多次使用。风险保险不能保证跳空下封顶，所有权益按实际价格记录，没有回撤截断。
'''
    latest_phase=OUT/'phase-confirmation/summary.csv'
    if latest_phase.exists():
        phase_latest=pd.read_csv(latest_phase)
        report+='\n## 最新候选的全部调仓起点复核\n\n'+phase_latest.to_markdown(index=False,floatfmt='.4f')+'\n\nCAGR与回撤为小数。每个候选完整跑遍20种起点及双倍成本，没有选择最好起点作为新规则；R41使用2018—2025，R43使用2019—2025，不能混排。三者都未达到起点中位年化保留原值80%的预定要求，两条回撤20%候选都仅35%起点仍达风险线。\n'
    recent=[]
    for name in MODULES:
        mod=importlib.import_module('research.'+name)
        if not (mod.OUT/'prediction-result.json').exists():continue
        spec=read_json(mod.OUT/'frozen.json')
        if spec['round'] not in ['R40','R41','R42','R43','R44','R45','R46']:continue
        result=read_json(mod.OUT/'prediction-result.json')
        recent.append({'轮次':spec['round'],'方向':mod.OUT.name,'原预测相对改善是否达到':bool(result['prediction_supported']),'基准行数':len(pd.read_csv(mod.OUT/'trials.csv'))})
    if recent:
        report+='\n## 2026-11-02续研批次\n\n'+pd.DataFrame(recent).to_markdown(index=False)+'\n\n这7个方向共720条基准、720条逐组双倍成本财富路径；部分行是必要的重复对照，不是720个独立因子。R44支持下四分位收益预测的相对风控改善，但其最高年化仅约7.32%，不等于达到收益目标。R41较高曲线来自匹配后的20日标签对照，不是60日标签的成功；不能把匹配池变化带来的对照收益提高冒充新机制有效。R43虽然出现超过30%的年化，但未满足20%回撤，且起始2019年，不能借此省略2018年的压力。\n'
    (OUT/'研究证据汇总.md').write_text(report,encoding='utf-8')
    write_json(OUT/'current-evidence.json',{'timestamp':now,'completed_portfolio_rows':len(all_),'distinct_action_paths':ledger['distinct_action_hashes_this_continuation'],
      'native2018_best':{'round':best['round'],'trial':int(best.trial_id),'cagr':float(best.cagr),'drawdown':float(best.drawdown)},
      'native2018_risk20_best':{'round':risk['round'],'trial':int(risk.trial_id),'cagr':float(risk.cagr),'drawdown':float(risk.drawdown)},
      'target_achieved':False,'clean_future_confirmed':False,'definitions_registered_before_running':True,'some_predictions_lack_quantified_falsifiable_boundary':True})


if __name__=='__main__':main()
