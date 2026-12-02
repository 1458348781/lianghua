"""Corrected R48-R50 evidence; read current audited values rather than old prose."""
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from research.common import read_json,write_json
from research.p0_constants import DEFECTS

ROOT=Path('reports/iter-v2');OUT=ROOT/'risk-continuation-20261106'


def main():
    frames=[];walk=[];phases=[]
    for tag,folder in [('R48','risk-continuation-20261106'),('R49','shared-rotation-20261106'),('R50','rank-refill-20261106')]:
        p=ROOT/folder;f=pd.read_csv(p/'all-results.csv');f['round']=tag;frames.append(f)
        j=read_json(p/'walkforward-result.json');walk.append({'round':tag,**j['linked_restarted_returns'],'cost2_cagr':j['linked_cost2_restarted_returns']['cagr']})
        g=pd.read_csv(p/'locked-full-phases.csv')
        for i,s in g.groupby('trial_id'):phases.append({'round':tag,'trial':i,'median_cagr':s.cagr.median(),'median_drawdown':s.drawdown.median(),'fraction_DD20':float((s.drawdown>=-.2).mean())})
    f=pd.concat(frames,ignore_index=True);f.to_csv(OUT/'three-rounds-all-results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(walk).to_csv(OUT/'three-rounds-walkforward.csv',index=False,encoding='utf-8-sig');pd.DataFrame(phases).to_csv(OUT/'three-rounds-locked-phases.csv',index=False,encoding='utf-8-sig')
    table=f[['round','trial_id','name','full_cagr','full_drawdown','cost2_cagr','fresh2026_return','fresh2026_drawdown','carried2026_return','carried2026_drawdown']].copy();table.iloc[:,3:]*=100
    best=f[(f['round']=='R48')&f.trial_id.eq(3)].iloc[0];w=pd.DataFrame(walk)[['round','cagr','drawdown','cost2_cagr']].copy();w.iloc[:,1:]*=100
    (OUT/'本轮结论.md').write_text(f'''# R48—R50风险续研：数值修正后版本

**尚未达到约25%年化／20%以内回撤，不替换原方案。** 原25.89%／30.38%不变；存量20%波动预算修正后为年化{best.full_cagr:.2%}、回撤{abs(best.full_drawdown):.2%}。此前23.61%／26.01%仅属于旧实现，不应继续引用。

## 为什么更正

2026-11-06独立审计发现float32的95%预算与旧减仓比较容差存在约1.2e-8差异，会在“正常95%”时错误启用风险减仓。现在按数值容差识别名义95%，不改实际风险阈值、成本、模型、预测或冻结的验收条件。旧结果与原预测保存在archive-before-nominal95-fix-20261106；新交易曲线已重跑，完整原方案逐日不变。另8轮保存预测的风险路径也已经归档并重跑，详见 ../nominal95-repair-20261106/修正审计结论.md。修正不算新增alpha。

## 当前完整结果

{table.to_markdown(index=False,floatfmt='.2f')}

所有数值为百分数。full为2018—2025共同区间费用后复合年化与实际最大回撤。2026只报本地1月5日至10月29日累计收益；fresh是10万元重新起跑，carried是原2018账户延续。不用部分年份的高收益倒选参数。未核准2026分红复权和开盘排队，结果仅是当前源数据估计。

R48保留原排序，分别检验排名恶化退出、存量减波动和可恢复影子刹车；R49共用单一资金账户分批到期复查；R50允许排名失效后空槽每日补新。所有失败项保留，不追加窗口、阈值或交叉叠加。

开发期均按2018—2022全部20起点锁定，再算后段。锁定与完整起点统计见selection.json和locked-full-phases.csv。原固定起点25.89%不代表不同起点都能复现。开发期通过不等于完整历史通过，更不能恢复清洁样本外。

## 逐年只按过去重选

{w.to_markdown(index=False,floatfmt='.2f')}

年度表为2021—2025连接收益指数，数值也是百分数。每年重新以10万元现金起跑、清空持仓并重置起点，非连续实盘财富。R49/R50若退回基线，其收益不能称新增规则成功。每年先落盘选择再计算测试收益，费用翻倍／最低佣金和全部逐笔均保存。

## 交易和证据边界

T+1、整手买入、现金非负、历史股数／金额参与率与原佣金印花滑点保持；跳空及卖出受阻可越过20%，没有截断NAV。独立审计发现最大回撤窗口损失分散在多只股票，不是单个股票或报价拒卖可解释。交易集合、资金与收益分布／频次在all-results.csv和各轮逐笔中，不把执行次数当作独立因子数。

所有历史已反复研究；条件PBO不是每折重训全流程，DSR累计试验数仅敏感性，不能凭这些统计称未来有效。下一批模型方向见 ../research-continuation-20261106/进展.md，本报告不以新结果覆盖旧冻结预测。

{DEFECTS}
''',encoding='utf-8')
    write_json(OUT/'corrected-report-status.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'nominal95_semantics_repaired':True,'original_baseline_changed':False,'goal_achieved':False,'current_risk20_cagr':best.full_cagr,'current_risk20_drawdown':best.full_drawdown})


if __name__=='__main__':main()
