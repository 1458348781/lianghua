"""Report the already completed, fixed R57 account without selecting a new ratio."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.gold_mix_20261106 import OUT
from research.p0_constants import DEFECTS


def main():
    rows=pd.read_csv(OUT/'all-results.csv');years=pd.read_csv(OUT/'years.csv');ph=pd.read_csv(OUT/'full-phases.csv');result=read_json(OUT/'result.json');daily=np.load(OUT/'dates.npy');details=[]
    for p in rows.itertuples():
        tr=pd.read_csv(OUT/f'trial{p.trial_id}-continuous-trades.csv');eq=pd.read_csv(OUT/f'trial{p.trial_id}-continuous-equity.csv');hist=eq.date.lt('2026-01-01');x=tr[tr.date.lt('2026-01-01')&tr.side.lt(0)&tr.complete.eq(1)].closed_return.to_numpy();win=x[x>0];loss=x[x<0]
        details.append({'trial_id':p.trial_id,'period':'2018-2025 only','closed_n':len(x),'mean':float(np.mean(x)) if len(x) else None,'median':float(np.median(x)) if len(x) else None,'P05':float(np.quantile(x,.05)) if len(x) else None,'P95':float(np.quantile(x,.95)) if len(x) else None,'winrate':float(np.mean(x>0)) if len(x) else None,'payoff':float(win.mean()/-loss.mean()) if len(win) and len(loss) else None,'annual_closed':len(x)/int(hist.sum())*252,'mean_exposure':float(eq.loc[hist,'exposure'].mean()),'annual_oneway_turnover':float(eq.loc[hist,'turnover'].mean()*252),'note':'gold partial rebalances are not full closed holdings; trade t not claimed'})
    pd.DataFrame(details).to_csv(OUT/'closed-distribution.csv',index=False,encoding='utf-8-sig')
    codes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['research/gold_mix_20261106.py','research/target_return_research.py']}
    identities={'data_version_history':read_json('reports/iter-v2/target-return/frozen.json')['data_version'],'data_version2026':read_json('reports/iter-v2/long-horizon-2026-trial16/frozen.json')['source_version_2026'],'gold_source_sha256':hashlib.sha256((OUT/'data/quotes.csv').read_bytes()).hexdigest()}
    ledger=pd.read_csv(OUT/'ledger.csv');ledger['round']='R57';ledger['direction']='fixed_stock_gold';ledger['code_version_recorded_after_execution']=json.dumps(codes,sort_keys=True)
    for k,v in identities.items():ledger[k]=v
    ledger.to_csv(OUT/'ledger-enriched.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'accounting.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'one_new_candidate':1,'controls':4,'engine_calls':186,'trade_hash_ledger_rows':len(ledger),'categories':ledger.category.value_counts().to_dict(),'other_calls':{'setup_baseline_not_recorded_trades':1,'duplicate_fresh2026_export_with_same_parameters':5},'source_hash_timing':'recorded after execution by reporting pass, not claimed pre-run source freeze',**identities,'code_hashes':codes})
    display=rows[['name','full_cagr','full_drawdown','cost2_cagr','fresh2026_return','carried2026_return']].copy();display.iloc[:,1:]*=100
    annual=years[years.trial_id.eq(3)][['year','return','drawdown']].copy();annual.iloc[:,1:]*=100
    candidate=rows[rows.trial_id.eq(3)].iloc[0];phase=ph[ph.trial_id.eq(3)];cash=rows[rows.trial_id.eq(2)].iloc[0]
    text=f'''# 固定60%股票／40%黄金：改善固定账户回撤，未通过稳健门槛

唯一新候选没有达成约25%年化／20%回撤的完整要求。固定起点2018—2025费用后年化{candidate.full_cagr:.2%}、最大回撤{abs(candidate.full_drawdown):.2%}；全部20个起点年化中位{phase.cagr.median():.2%}、回撤中位{abs(phase.drawdown.median()):.2%}，只有{(phase.drawdown>=-.2).mean():.0%}的起点满足20%回撤。2026连续账户累计{candidate.carried2026_return:.2%}、回撤{abs(candidate.carried2026_drawdown):.2%}。不能把一条较好历史曲线称为已经保住25%。

{display.to_markdown(index=False,floatfmt='.2f')}

表中均为百分数；full=2018—2025净复合年化／实际最大回撤；cost2=费用翻倍年化；2026仅1月5日至10月29日累计，fresh为10万元新账户，carried为原2018账户连续继承，不外推全年。

开发期2018—2022的100次起点对照先完成，并写入development-decision，才计算后段替代组合结果；唯一候选ID3未通过开发期绝对收益要求。全部20起点绝对年化中位须≥22.5%，这是研究报告中对约25%的90%操作性比较线，不能称用户承诺接受的下限。未通过后不调整比例、时点或ETF。

## 年度收益：固定候选

{annual.to_markdown(index=False,floatfmt='.2f')}

## 资金、执行与归因

同一真实10万元钱包，投资部分股票60%、黄金40%，总目标投资95%，余5%现金，最多10股票加1黄金；20交易日再平衡，全体成交都扣费用、受整手、现金、T+1和历史容量约束。不是把两条年化曲线平均，也没有虚拟资金转移。股票原排名及前40名保留界线不变；同频股票再平衡对照保留，不能将补仓变化归功黄金。

60%股票／40%现金对照为{cash.full_cagr:.2%}年化／{abs(cash.full_drawdown):.2%}回撤；加黄金相对同等股票资本提高了历史收益，却没有稳健达成年化25%。这是这一个固定配置的事实，不能推断其他比例会通过。

黄金ETF518880的身份、2013年拆分以及2016—2025现金分配核对见[data/数据审计.md](data/数据审计.md)；2,871个原始行情日已做两供应商交叉核对。2026仅当前历史表未列分配，不称完整年度公司行动审计。此处新增公开黄金日线，原股票来源和池不变。黄金卖出也保守应用原0.1%印花模型，双边佣金0.03%、滑点0.1%未降低；这不是声称ETF实际印花税率。基金费用已经体现在市场价格中，不重复扣除。

5个模式包括4个对照，只有1个新增投资候选。186次引擎调用含100开发起点、60完整历史起点、各模式连续／近期／成本和重复导出；180条成交hash记录之外的6次调用为一次原模型载入及5次近期相同参数重复导出，详见accounting.json。元数据补记与源代码hash是在运行后保存，不能冒充运行前代码冻结。完整年度、逐笔、费用、权益与全部起点均保留；closed-distribution.csv的分布只用2018—2025完整平仓，不把黄金尚持有头寸混成已平仓样本。

独立审阅目录audit记录资金与持仓重建、原基线逐日一致、缺行情和未来扰动检查。历史股票样本已反复使用，黄金资产假设亦受已知历史启发，不是清洁样本外；原股票开盘量能仍需严格压力复核，黄金负相关和未来收益不保证。

{DEFECTS}

原资料还存在退市全集不全、复权数量近似和2026公司行动未核准。结论：保留为低回撤折中对照，不能采用为已经达标的替换方案。
'''
    (OUT/'结论.md').write_text(text,encoding='utf-8')
    journal=Path('reports/iter-v2/journal');tag='### R57 固定黄金分散结果补记'
    body=f'时间：{datetime.now(timezone.utc).isoformat()}。原价格获取前冻结{read_json(OUT/"frozen.json")["timestamp"]}，预测未改；本条明确是运行后的结果补记。唯一60/40候选固定历史年化{candidate.full_cagr:.2%}／回撤{abs(candidate.full_drawdown):.2%}，20起点年化中位{phase.cagr.median():.2%}且仅{(phase.drawdown>=-.2).mean():.0%}满足20%回撤，开发与稳健性均未通过。决定：不改比例、ETF或交易时点救结果；保留低回撤折中读数。'
    for name in ['journal.md','hypotheses.md','decisions.md']:
        path=journal/name
        if tag not in path.read_text(encoding='utf-8-sig'):
            with path.open('a',encoding='utf-8') as f:f.write('\n\n'+tag+'\n'+body+'\n')


if __name__=='__main__':main()
