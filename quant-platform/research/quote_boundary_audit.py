"""Targeted minute checks for new quote-boundary sells; no outcome-based selection."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import write_json
from research.quote_boundary_research import OUT,configurations,execute
from research.target_return_research import load_execution,stats
from research.stage20_validation import export
from research.target_return_validation import md


def audit():
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,'2018-01-01'))
    f=pd.read_csv(OUT/'trials.csv');raw=f.sort_values('cagr',ascending=False).iloc[0]
    eligible=f[(f.cagr>0)&(f.drawdown>=-.20)];risk=eligible.sort_values('cagr',ascending=False).iloc[0]
    pp=configurations();auditrows=[];summaries=[]
    for label,row in [('highest',raw),('risk20',risk)]:
        p=pp[int(row.trial_id)];z,tr=export(label,p,execute,meta,a,lo,out=OUT)
        new=[]
        for x in tr[tr.side<0].itertuples():
            t,s=int(x.day_index),int(x.symbol_index)
            if a['raw_open'][t,s]<=a['pre_close'][t,s]*.952:
                new.append({'candidate':label,'date':x.date,'symbol':x.symbol,'quantity':x.quantity,'raw_open':float(a['raw_open'][t,s]),'pre_close':float(a['pre_close'][t,s])})
        # Every newly-permitted sell, never select by eventual PnL.
        for number,r in enumerate(new):
            path=Path('D:/BaiduNetdiskDownload/lianghua')/r['date'][:4]/(r['date'].replace('-','')+'.parquet')
            if not path.exists():r['status']='missingminute';auditrows.append(r);continue
            bars=pd.read_parquet(path,columns=['code','trade_time','open','high','low','close','vol'],filters=[('code','==',r['symbol'])]).sort_values('trade_time')
            if bars.empty:r['status']='missingstock';auditrows.append(r);continue
            times=bars.trade_time.astype(str).str[11:16];early=bars[(times>='09:30')&(times<='09:35')]
            if early.empty:r['status']='noearlyminutes';auditrows.append(r);continue
            vol=float(early.vol.sum());low=float(early.low.min());high=float(early.high.max())
            r.update(first_time=str(early.iloc[0].trade_time),minute_bars=len(early),first5_volume=vol,first5_low=low,first5_high=high,
                price_within_first5_range=bool(low-.005<=r['raw_open']<=high+.005),order_below5pct_first5vol=bool(vol>0 and r['quantity']<=vol*.05),
                status='price/volume consistency only; auction queue notverified')
            auditrows.append(r)
            if (number+1)%25==0:print('R10targeted',label,number+1,len(new),flush=True)
        summaries.append({'candidate':label,'trial':int(row.trial_id),'cagr':float(row.cagr),'DD':float(row.drawdown),'legacy_cagr':float(row.legacy_cagr),
          'legacy_DD':float(row.legacy_drawdown),'newlyallowed_sells':len(new)})
    audits=pd.DataFrame(auditrows);audits.to_csv(OUT/'newlyallowed-sell-minute-audit.csv',index=False,encoding='utf-8-sig')
    result={'complete':True,'summaries':summaries,'targeted_audit_rows':len(audits),'price_consistent':int(audits.price_within_first5_range.eq(True).sum()) if 'price_within_first5_range' in audits else 0,
      'volume5pct_consistent':int(audits.order_below5pct_first5vol.eq(True).sum()) if 'order_below5pct_first5vol' in audits else 0,
      'historical_ST_labels_created':False,'auction_fills_certified':False,'target30_DD20_met':False}
    write_json(OUT/'audit-summary.json',result)
    (OUT/'结论.md').write_text(f'''# R10执行边界敏感性：没有改善为30/20

360组执行情景全量完成，模型/交易参数/费用未变；并不把卖出假设变化当因子alpha。用户新目标30%年化、20%最大回撤，旧20/16结果保留。

{md(pd.DataFrame(summaries))}

最高情景约21.38%/29.39%，与旧21.59%/29.49%接近、收益略低。允许更多卖出不必然有利，有时较早卖低后错过反弹，不能为改善结果只保留有利情景。
对两行中所有旧规则会挡住、新规则允许的卖出，逐笔查分钟，不按未来盈利挑选：{result}。第一5分钟价格/量匹配只是必要一致性，不是竞价排队成交认证；没有声称剔除或重建历史ST。
新规则只用已知前收、日历板块和当前开盘报价做执行匹配。只有在源pre_close/open有效时，低于可能5%限价而高于正常限价才与“5%锁板”矛盾；特殊无涨跌幅限制或源错误仍未知。股票进入ST的历史标签依然缺失。
决定：保留为配对敏感性，不用它宣称收益改进。下一轮期限匹配继续采用旧保守卖出情景，不叠加有利撮合。
''',encoding='utf-8')
    write_json(OUT/'status.json',{'complete':True,'scenarios':360,'target30_DD20_met':False,'auction_fills_certified':False})
    print('R10AUDIT COMPLETE',result,flush=True)


if __name__=='__main__':audit()
