"""Preregistered space-stratified 2022 calibration. No strategy selection."""
import sys
import json
from pathlib import Path
from datetime import datetime,timezone
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import spearmanr,pearsonr
from quant_platform.metrics import closed_positions
from research.common import config,read_events,select_split,write_json,code_version,digest
from research.minute_eval import execution_parameters,evaluate_minute
from research.fast_proxy import FastProxy
from research.ledger import Ledger
from research.p0_constants import DEFECTS


def matched_returns(run):
    # No partial exits in this calibration; match complete round trips by symbol and entry day.
    active,keys={},[]
    for t in run['trades']:
        symbol=t['symbol']
        if t['side']=='buy': active[symbol]=(t['trade_date'],float(t['quantity']))
        elif t['side']=='corporate_action':
            day,q=active[symbol];active[symbol]=(day,q+float(t['quantity']))
        elif t['side']=='sell':
            day,q=active[symbol];q-=float(t['quantity'])
            if abs(q)<1e-6:
                keys.append((symbol,day));del active[symbol]
            else: active[symbol]=(day,q)
    values=closed_positions(run['trades'])
    if len(keys)!=len(values) or len(set(keys))!=len(keys):
        raise ValueError('逐笔配对主键重复或持仓结算数不一致')
    return {key:item['pnl_pct'] for key,item in zip(keys,values)}


def correlation(a,b,rank=False):
    if len(a)<3 or np.std(a)==0 or np.std(b)==0:return None
    return float((spearmanr if rank else pearsonr)(a,b).statistic)


def main():
    out=Path('reports/iter-v2/rank-calibration-2022')
    if (out/'frozen.json').exists():raise ValueError('冻结记录已存在，不覆盖')
    # Cover endpoints and middle without examining development returns.
    configurations=[
      ('高频高仓位宽过滤',6,1,0.,100.,0.,5.,1.,1.),
      ('低频低仓位窄过滤',1,10,.6,3.,1.55,2.5,3.5,3.),
      ('中位配置',3,5,.3,6.,1.,3.5,2.4,2.),
      ('低仓位短持有',2,3,0.,9.1,0.,4.1,1.5,1.5),
      ('高仓位长持有',4,8,.6,6.,1.,4.1,2.4,2.5)]
    params=[dict(max_positions=n,hold_days=h,amount_pct60_min=a,day2_max_pct_chg=d,
                 entry_min_open_gap_pct_chg=lo,entry_max_open_gap_pct_chg=hi,
                 entry_min_high_from_open_pct_chg=b,stop_atr_k=k) for _,n,h,a,d,lo,hi,b,k in configurations]
    frozen={'timestamp':datetime.now(timezone.utc).isoformat(),'configurations':configurations,'params':params,
            'method':'deterministic stratified coverage, no development-profit ranking; five points are not Cartesian coverage',
            'bias_definition':'minute mean complete-position return minus proxy mean complete-position return',
            'pairing':'symbol and entry trade date, complete positions, exit dates may differ',
            'ranking':'costed mean complete-position return', 'equity_floor':.5,'defects':DEFECTS,
            'year':2022,'purpose':'engine calibration only, not parameter selection','W3_note':'2022曾用于引擎校准，仅对照，不参与选参',
            'code_version':code_version(),'config_version':digest(config())}
    write_json(out/'frozen.json',frozen)
    journal=Path('reports/iter-v2/journal/journal.md')
    with journal.open('a',encoding='utf8') as f:f.write('\n## P0空间分层排序校准 · '+frozen['timestamp']+'\n预测：五组在高低频、仓位和过滤强度上提供不同覆盖；不预测收益方向。验收：每组笔数偏差<10%，配对逐笔Spearman>0.8，五组按单笔均值排名相关≥0.8，收益偏差与仓位及持有期的Pearson绝对值<0.3。年化只报告。参数在查看本批结果前冻结。\n')
    e,m=read_events('reports/exploration-20261029/events')
    s={**config(),'splits':{**config()['splits'],'dev':{'start':'2022-01-01','end':'2022-12-31'}}}
    e=select_split(e,'dev',s);calendar=[d for d in m['calendar'] if '2022-01-01'<=d<='2022-12-31']
    fast=FastProxy(e,calendar);fast.prepare(sorted({p['entry_min_high_from_open_pct_chg'] for p in params}),sorted({p['stop_atr_k'] for p in params}))
    ledger=Ledger(out/'ledger.sqlite');rows=[];paired_a=[];paired_b=[]
    def aligned(*args,**kwargs):return {**execution_parameters(*args,**kwargs),'research_fixed_hold_exit':True}
    for i,p in enumerate(params,1):
        a=fast.run(p,diagnostic=True,equity_floor=.5)
        with patch('research.minute_eval.config',return_value=s),patch('research.minute_eval.execution_parameters',side_effect=aligned):
            b=evaluate_minute(e,p,m,'dev',diagnostic=True,equity_floor=.5)
        for engine,result in [('proxy',a),('minute',b)]:
            write_json(out/f'{i}-{engine}.json',result)
            ledger.record(p,'calibration_2022','P0-rank-'+engine,m['data_version'],digest(s),result,
                          diagnostics={'direction':'D1','round':'P0','not_selection':True,'W3_note':frozen['W3_note'],'defects':DEFECTS})
        x,y=matched_returns(a),matched_returns(b);common=sorted(set(x)&set(y))
        aa=[x[k] for k in common];bb=[y[k] for k in common];paired_a.extend(aa);paired_b.extend(bb)
        row={'number':i,'label':configurations[i-1][0],'params':p,'proxy_n':len(x),'minute_n':len(y),'matched_n':len(common),
             'proxy_match_coverage':len(common)/max(len(x),1),'minute_match_coverage':len(common)/max(len(y),1),
             'count_relative_error':abs(len(x)-len(y))/max(len(y),1),'paired_spearman':correlation(aa,bb,True),
             'proxy_mean':float(np.mean(list(x.values()))) if x else None,'minute_mean':float(np.mean(list(y.values()))) if y else None,
             'proxy_annual':a['metrics']['annual_return'],'minute_annual':b['metrics']['annual_return'],'proxy_bankrupt':a['bankrupt']}
        if row['proxy_mean'] is None or row['minute_mean'] is None:raise ValueError('空成交样本，校准不可判定')
        row['bias']=row['minute_mean']-row['proxy_mean'];rows.append(row)
        write_json(out/'progress.json',{'rows':rows,'defects':DEFECTS})
        print(i,row,flush=True)
    rank=correlation([r['proxy_mean'] for r in rows],[r['minute_mean'] for r in rows],True)
    bias=[r['bias'] for r in rows]
    pos=correlation(bias,[p['max_positions'] for p in params]);hold=correlation(bias,[p['hold_days'] for p in params])
    checks={'count':all(r['count_relative_error']<.1 for r in rows),
            'paired_returns':all(r['paired_spearman'] is not None and r['paired_spearman']>.8 for r in rows),
            'rank':rank is not None and rank>=.8,'bias_positions':pos is not None and abs(pos)<.3,
            'bias_hold':hold is not None and abs(hold)<.3}
    write_json(out/'report.json',{'rows':rows,'group_rank_spearman':rank,'pooled_pair_spearman':correlation(paired_a,paired_b,True),
               'bias_positions_pearson':pos,'bias_hold_pearson':hold,'checks':checks,'passed':all(checks.values()),
               'note':'仅5组的偏差相关性不稳定，配对不是全部交易；不能据此单独证明因果','defects':DEFECTS,'W3_note':frozen['W3_note']})
    print('checks',checks,'rank',rank,'bias_correlations',pos,hold,flush=True)


if __name__=='__main__':main()
