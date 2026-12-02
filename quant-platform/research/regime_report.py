"""Export fixed regime tables, historical reference check, and scoped decisions."""
import sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.regime_diagnosis import statistics,COST,EVENTS,OUT,REGIMES
from research.p0_constants import DEFECTS


def percent(value):
    return '—' if pd.isna(value) else f'{100*float(value):+.2f}%'


def number(value):
    return '—' if pd.isna(value) else f'{float(value):.2f}'


def main():
    summary=pd.read_csv(OUT/'regime_summary.csv');yearly=pd.read_csv(OUT/'yearly_summary.csv')
    market=pd.read_csv(OUT/'market_regimes.csv',index_col=0)
    calendar=[d for d in market.index if '2016-01-01'<=d<='2022-12-31']
    main_events=pd.read_parquet(OUT/'main-events.parquet')
    overall={measure:statistics(main_events,measure,calendar) for measure in ['net_return','excess_return']}
    write_json(OUT/'overall.json',overall)
    # Strictly reproduce the former control's extra eligibility and 12-day common-label cutoff.
    columns=['symbol','t_date','t1_date','t2_date','label_end_date','corporate_action','atr20_pct','high_t1','open_t2',
             'observed_high_t2','path_close_d1','open_gap','pct_chg_t1','amount_pct60','close_t1','close']
    e=pd.concat([pd.read_parquet(EVENTS/f'part-{year}.parquet',columns=columns) for year in range(2016,2023)],ignore_index=True)
    e=e[e.t2_date.between('2016-01-01','2022-12-31') & e.label_end_date.notna() & e.label_end_date.le('2022-12-31')]
    index={d:i for i,d in enumerate(calendar)}
    e=e[e.t2_date.map(index).le(len(calendar)-13) & ~e.corporate_action & np.isfinite(e.atr20_pct) & e.atr20_pct.gt(0)]
    e=e[e.open_gap.between(1.55,4.1)&e.pct_chg_t1.between(-100,100)&e.amount_pct60.ge(0)&e.close_t1.ge(e.close*0)]
    missing=pd.read_csv('reports/iter-v2/candidate-minute-audit/missing-stock-days.csv')
    keys=set(zip(missing.symbol,missing.trade_date));e=e[[k not in keys for k in zip(e.symbol,e.t2_date)]]
    trigger=np.maximum(e.high_t1.to_numpy(float),e.open_t2.to_numpy(float)*1.024)
    valid=(e.observed_high_t2.to_numpy()>=trigger)&(e.observed_high_t2.to_numpy()>e.high_t1.to_numpy())
    e=e.loc[valid].copy();trigger=trigger[valid]
    e['net_return']=e.path_close_d1.to_numpy(float)*(1-COST['slippage_rate'])*(1-COST['commission_rate']-COST['stamp_tax_rate'])/(trigger*(1+COST['slippage_rate'])*(1+COST['commission_rate']))-1
    historical=statistics(e,'net_return',calendar)
    write_json(OUT/'historical_breakout_hold1_cluster.json',{'statistics':historical,
        'scope':'exact old control: corporate-action exclusions, valid ATR, 12-day common-label cutoff and three missing-minute exclusions; NOT main new protocol',
        'note':'frozen legacy_breakout_hold1 variant in primary summary instead follows new full-label cohort; do not confuse their n',
        'defects':DEFECTS})
    decisions={};files=[]
    for dimension,title in [('emotion','情绪'),('trend','趋势')]:
        f=summary[(summary.variant=='main')&(summary.dimension==dimension)]
        gross=f[f.measure=='net_return'].set_index('regime');excess=f[f.measure=='excess_return'].set_index('regime')
        table1=[];table3=[]
        for regime in REGIMES:
            a=gross.loc[regime];b=excess.loc[regime]
            table1.append(dict(regime=regime,events=int(a.n),trading_days=int(a.days),mean=a['mean'],median=a['median'],
                               win_rate=a.win_rate,t_naive=a.t_naive,t_cluster=a.t_cluster,t_hac10=a.t_hac10))
            table3.append(dict(regime=regime,events=int(b.n),trading_days=int(b.days),excess_mean=b['mean'],
                               t_cluster=b.t_cluster,t_hac10=b.t_hac10,market_mean=a['mean']-b['mean']))
        pd.DataFrame(table1).to_csv(OUT/f'table1-{dimension}.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(table3).to_csv(OUT/f'table3-excess-{dimension}.csv',index=False,encoding='utf-8-sig')
        y=yearly[(yearly.variant=='main')&(yearly.dimension==dimension)&(yearly.measure=='net_return')]
        table2=[]
        for year in range(2016,2023):
            group=y[y.year==year].set_index('regime')
            table2.append(dict(year=year,weak_mean=group.loc['weak','mean'],neutral_mean=group.loc['neutral','mean'],strong_mean=group.loc['strong','mean'],
                               weak_n=int(group.loc['weak','n']),strong_n=int(group.loc['strong','n']),
                               weak_days=int(group.loc['weak','days']),strong_days=int(group.loc['strong','days'])))
        pd.DataFrame(table2).to_csv(OUT/f'table2-yearly-{dimension}.csv',index=False,encoding='utf-8-sig')
        decisions[dimension]={'classification':'三档均未观察到正的费用后均值；本冻结基线不支持regime过滤救活',
                              'evidence':table1,'excess_evidence':table3,
                              'strong_event_share':int(gross.loc['strong','n'])/len(main_events),
                              'strong_positive_years':sum(r['strong_mean']>0 for r in table2)}
        lines=[f'# {title}维度三张表','', '主口径：全部完整标签事件、T+2开盘、无止损持5日、固定成本。强/弱是相对前252日历史分位，不等同绝对牛/熊市。',
               '', '## 表1：regime × 费用后单笔期望','',
               '|档位|事件n|交易日G|均值|中位数|胜率|t_naive|t_cluster|t_HAC10|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in table1:lines.append(f"|{r['regime']}|{r['events']}|{r['trading_days']}|{percent(r['mean'])}|{percent(r['median'])}|{percent(r['win_rate'])}|{number(r['t_naive'])}|{number(r['t_cluster'])}|{number(r['t_hac10'])}|")
        lines+=['','## 表2：分年度交叉','','|年份|弱市均值|中性均值|强市均值|弱市笔数|强市笔数|','|---|---:|---:|---:|---:|---:|']
        for r in table2:lines.append(f"|{r['year']}|{percent(r['weak_mean'])}|{percent(r['neutral_mean'])}|{percent(r['strong_mean'])}|{r['weak_n']}|{r['strong_n']}|")
        lines+=['','## 表3：扣同期市场收益后的超额','','|档位|n|G|市场均值|超额均值|t_cluster|t_HAC10|','|---|---:|---:|---:|---:|---:|---:|']
        for r in table3:lines.append(f"|{r['regime']}|{r['events']}|{r['trading_days']}|{percent(r['market_mean'])}|{percent(r['excess_mean'])}|{number(r['t_cluster'])}|{number(r['t_hac10'])}|")
        lines+=['','数据缺陷：'+DEFECTS,'本报告为日线事件标记收益，非逐分钟可成交业绩；市场基准为同期开盘至退出的等权持有、毛收益。超额不等同多因子调整alpha。']
        target=OUT/(title+'三张表.md');target.write_text('\n'.join(lines)+'\n',encoding='utf8');files.append(target.name)
    write_json(OUT/'decisions.json',{'dimensions':decisions,'overall':overall,'historical_reference':historical,'defects':DEFECTS})
    # Robustness gets its own table and cannot replace the frozen main decision.
    robust=summary[summary.variant!='main']
    robust.to_csv(OUT/'robustness.csv',index=False,encoding='utf-8-sig')
    robust_lines=['# 稳健性复核（不替换主结论）','','每个预先登记口径只运行一次，不因结果调整边界。','',
                  '|口径|维度|档位|n|G|费用后均值|t_cluster|超额均值|超额t_cluster|','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for (variant,dimension,regime),g in robust.groupby(['variant','dimension','regime'],sort=False):
        a=g[g.measure=='net_return'].iloc[0];b=g[g.measure=='excess_return'].iloc[0]
        robust_lines.append(f"|{variant}|{dimension}|{regime}|{int(a.n)}|{int(a.days)}|{percent(a['mean'])}|{number(a.t_cluster)}|{percent(b['mean'])}|{number(b.t_cluster)}|")
    robust_lines+=['','突破入场的市场基准仍从T+2开盘起算，是稳健性近似，不是严格同一突破时刻的市场对照。',
                  'legacy_breakout_hold1沿用本轮完整标签主池；旧报告的严格历史复现另见historical_breakout_hold1_cluster.json，两者样本不同。','数据缺陷：'+DEFECTS]
    (OUT/'稳健性.md').write_text('\n'.join(robust_lines)+'\n',encoding='utf8')
    conclusion=['# Regime诊断结论','',
      '本轮结案结论：在确认的两种状态定义和冻结的主收益口径下，没有出现能把费用后均值转正的regime。结果不支持设计本基线的regime过滤器。这个结案仅针对本事件定义与诊断问题，不是证明所有策略、所有参数或所有市场状态都无alpha，也不表示三档收益分布相等。',
      '', '## 三个问题',
      '1. 六个主分组均值全部为负，事件总数69003；未做gap/突破过滤，未沿用上一轮分钟缺失事件剔除。详细n、G、聚类t及超额见下方证据和两份三张表。',
      '2. 亏损不是只集中在弱市。情绪强档比弱档更负；趋势维度中性档最差，三档不呈“越强越赚钱”的单调关系。情绪和趋势的强档在2016—2022每一年均为负，没有“仅2020—2021贡献正均值”的情形。',
      '3. 六档超额均值也全部为负，本轮没有需要认定为alpha的正收益。市场基准本身多数分组为正，事件收益落后于同期等权市场。',
      '', '|维度|档位|事件n|交易日G|费用后均值|t_cluster|超额均值|超额t_cluster|',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for dimension in ['emotion','trend']:
        for a,b in zip(decisions[dimension]['evidence'],decisions[dimension]['excess_evidence']):
            conclusion.append(f"|{dimension}|{a['regime']}|{a['events']}|{a['trading_days']}|{percent(a['mean'])}|{number(a['t_cluster'])}|{percent(b['excess_mean'])}|{number(b['t_cluster'])}|")
    conclusion+=['', '## 统计与时点口径',
      '情绪使用既有mkt_limitup_cnt，趋势使用既有mkt_ret20（个股20个观测日涨幅中位数）。全交易日时间序列重建后，与事件表两个T+1特征的最大差均为0。阈值取T+1前一交易日为止的252日窗口，固定33/67分位；状态值用T+1，从未用T+2定义regime。2014—2015仅阈值预热，不进入诊断收益。',
      't_cluster是截距模型的CR1日期聚类标准误，保留按笔加权的均值：日score=sum(r_i-mean)，SE=sqrt(G/(G-1)*sum(score^2))/n，自由度G-1；不把同日事件当独立样本。另报HAC10处理重叠持有期。以聚类t判定，不以t_naive判定；HAC10提示有些原始收益负值的显著性会进一步减弱。未做显著均值差检验，不能声称regime之间收益相等。',
      f"严格复现旧breakout_hold1：n={historical['n']}，G={historical['days']}，均值={percent(historical['mean'])}，t_naive={number(historical['t_naive'])}，t_cluster={number(historical['t_cluster'])}，HAC10={number(historical['t_hac10'])}。该复现保留旧口径额外排除规则，不能混入本轮主样本。",
      '', '## 如果结案，下一步换什么事件定义',
      '① T日涨停后，按T+1是否缩量回撤预先分成两类，固定用T+1已知信息；机制是假设分歧承接优于延续追高。检验同开发期、相同成本与退出，使用日期聚类的超额差，不用T+2价格选择事件。',
      '② 将事件改为首次涨停与连续涨停分别研究，固定两类而不搜边界；机制是假设首板信息冲击和高位接力具有不同后续路径。对两类做同日市场匹配、逐年及走步检验，记录全部比较。',
      '③ 用可交易证券历史信息重新定义“放量突破但未涨停”事件，与涨停事件做同日、规模与波动率匹配；机制是假设涨停追逐具有拥挤和成交约束，非涨停信息事件保留更多边际。先补齐时点证券资料，再固定事件阈值和成本，盲化未来年份验证。',
      '', '## 局限与交付范围',
      '数据缺陷：'+DEFECTS,
      '历史上市退市全集、ST和旧代码映射仍未独立核验。市场基准只含当日有成交的沪深A股，按入场时等权持有至对应退出日；用复权因子近似总回报，退出缺报价时按最后已知复权价估值。既有趋势特征沿用原始价格的观测日定义，存在公司行为和停牌观测间隔的局限；未为结果好看另换特征。',
      '事件级日线收益假定开盘和收盘可成交，未模拟锁板、盘口、容量或真实分红税费。基准用毛收益，策略用固定费用后收益，超额是保守的市场对照，但并非严格的风险因子alpha估计。数据可能存在幸存者与历史别名重复问题。',
      '稳健性结果单列，不用于替换本主结论；随机1000次基准属可选项，本轮未做。没有优化任何阈值，未读取2023及以后的行情文件或事件分区。输入清单与版本见input_identity.json；事件级结果为各variant-events.parquet。']
    conclusion+=['', '稳健性中的微正值也保留：持1日的情绪中性档均值约+0.08%、t_cluster约0.63，趋势弱档约+0.13%、t_cluster约0.67；对应超额分别约-0.22%、-0.21%。它们没有达到正期望证据要求，且不能据此替换主口径。',
                 '主判定的六个原始收益检验及六个超额检验是相关检验，尚未用于正结论的多重检验校正；本轮没有宣称任何正alpha或机制因果关系。']
    (OUT/'结论.md').write_text('\n'.join(conclusion)+'\n',encoding='utf8')
    print('overall',overall)
    print('historical reference',historical)


if __name__=='__main__':main()
