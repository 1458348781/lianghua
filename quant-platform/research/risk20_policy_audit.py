"""Report both inherited annual-loss gate and requested total-DD20 gate."""
from __future__ import annotations
import sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_json,write_json
from research.horizon_factor_research import OUT,configurations,execute
from research.target_return_research import load_execution,stats
from research.stage20_validation import export
from research.target_return_validation import md,bootstrap


def main():
    write_json(OUT/'risk-policy-alignment.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'human_source':'user目标年化30%以上、回撤20%以内',
      'observation':'inherited train-worst-year>=-10 gate eliminates all trainpositive DD20 candidates;user did not state this extra annual restriction',
      'policy':'preserve old gate report,add currentrequested-DD20-only evaluation;CAGRpositive,120closed,12annualclosed retained,no costs/params/model changes',
      'counterfactual_only':'not independentOOS confirmation;both protocolscount as researcherchoices,allhistoryalreadyused','actual_configs_unchanged':144})
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];years=np.array([int(d[:4]) for d in dates])
    f=pd.read_csv(OUT/'trials.csv');matrix=np.load(OUT/'returns.npy');closed=np.load(OUT/'closed_daily.npy');pp=configurations();wf=[];wfd=[];rows=[]
    for year in range(2020,2026):
        train=years<year;sr=[];eligible=[]
        for i in range(len(f)):
            r=matrix[i,train];s=stats(r);sd=r.std(ddof=1);sr.append(r.mean()/sd if sd>0 else -np.inf)
            nn=[int(closed[i,years==y].sum()) for y in range(2018,year)]
            if s['cagr']>0 and s['drawdown']>=-.20 and sum(nn)>=120 and min(nn)>=12:eligible.append(i)
        test=years==year;ids=np.flatnonzero(test)
        if eligible:
            win=sorted(eligible,key=lambda i:(-sr[i],float(f.iloc[i].annual_turnover),i))[0]
            z,_=export(f'aligned-risk20-walk-{year}',pp[win],execute,meta,a,int(lo+ids[0]),int(lo+ids[-1]+1),out=OUT);r=z[0];n=int(z[4][0])
        else:win=-1;r=np.zeros(test.sum());n=0
        wf.extend(r);wfd.extend(dates[test]);rows.append({'year':year,'eligible_train':len(eligible),'selected_trial':win,'closed_holdings':n,**stats(r)})
    wf=np.asarray(wf);s=stats(wf);s['positive_years']=sum(r['total_return']>0 for r in rows);s['bootstrap']=bootstrap(wf)
    pd.DataFrame(rows).to_csv(OUT/'walkforward-aligned-risk20.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'date':wfd,'return':wf,'equity_multiple':np.cumprod(1+wf)}).to_csv(OUT/'walkforward-aligned-risk20-equity.csv',index=False,encoding='utf-8-sig')
    write_json(OUT/'risk-policy-audit-result.json',{'inherited_extraannual10':read_json(OUT/'validation.json')['walkforward'],'requested_DD20only':s,
      'target30_DD20_met':bool(s['cagr']>=.3 and s['drawdown']>=-.2),'new_strategy_configs':0,'selection_protocols_reported':2,'not_clean_OOS':True})
    (OUT/'风险验收口径对照.md').write_text(f'''# 风险口径对照：两种都保留

原预注册训练门槛额外限制“单年不得亏超过10%”，导致六折全部空仓。用户的新明确风险预算是最大回撤20%，未提出额外年度10%限制。为了按用户目标评估，新增仅按DD20验收的流程，模型与交易参数、成本、120次/每年至少12次完整平仓要求均不改。
这项协议调整发生在已看过历史之后，所以不能当新增独立样本外证据；两版都报告，不只挑结果好的一版。参数配置仍144，选择协议按两条记录。

|口径|净CAGR|最大回撤|解释|
|---|---:|---:|---|
|原年度10%额外约束|0.00%|0.00%|所有年份无合格训练候选，空仓，不能当作成功控风险|
|按用户总回撤20%约束|{s['cagr']:.2%}|{s['drawdown']:.2%}|历史流程，仍待未来确认|

{md(pd.DataFrame(rows))}

20日块bootstrap CAGR P05/P50/P95={s['bootstrap']['cagr_p05_p50_p95']}。所有年度模型训练退出严格早于预测年，元选择只用此前收益；但架构/口径已经受看过历史启发，不宣称清洁样本外。各折名义现金和相位重启，非连续同容量账户。若实际回撤超过20%，照实记失败，不将权益裁剪到风险底线。
''',encoding='utf-8')
    path=OUT/'新目标30-20续研结论.md';text=path.read_text(encoding='utf-8');text+='\n\n## 风险验收口径补充\n原流程六折全部空仓主要被额外“单年不得亏超10%”挡住；0%是拒绝交易，不是可交易策略。按用户仅明确提出的总回撤20%要求另算，年化'+f'{s["cagr"]:.2%}'+'、最大回撤'+f'{s["drawdown"]:.2%}'+'。两版均保留，详见风险验收口径对照.md；没有改成本、样本量或交易参数，也不把后加协议当作独立前推确认。\n';path.write_text(text,encoding='utf-8')
    import shutil
    from research.horizon_validation import plot
    original=OUT/'新目标续研结果-原额外年度限制.png'
    if not original.exists():shutil.copyfile(OUT/'新目标续研结果.png',original)
    high=pd.read_csv(OUT/'highest-equity.csv');risk=pd.read_csv(OUT/'risk20-best-new-equity.csv')
    plot(f,dates,[None,high.equity.to_numpy()],[None,risk.equity.to_numpy()],wfd,wf)
    print('RISK POLICY AUDIT',s,flush=True)


if __name__=='__main__':main()
