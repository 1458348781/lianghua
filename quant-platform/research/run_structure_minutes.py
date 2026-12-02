"""Full 5x6 preregistered structure comparison using actual minute execution."""
import sys
import argparse
import time
import json
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from quant_platform.metrics import closed_positions
from research.common import read_events,select_split,config,digest,code_version,write_json,read_json
from research.eval_fast import select_events
from research.minute_eval import evaluate_minute
from research.minute_subset_cache import MinuteSubsetCache
from research.ledger import Ledger,behavior_hash
from research.p0_constants import DEFECTS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='reports/iter-v2/phase1-minute-structure')
    parser.add_argument('--coverage-audit')
    parser.add_argument('--only-index',type=int)
    args=parser.parse_args()
    out=Path(args.out)
    if (out/'frozen.json').exists():raise ValueError('已存在冻结研究，不覆盖')
    entries=['t2_open','t2_breakout','t2_close','t3_open','t2_t4_breakout']
    exits=[(1,0),(3,0),(5,0),(10,0),(10,1.5),(10,3)]
    settings=config()
    fixed=dict(max_positions=3,amount_pct60_min=0,day2_min_pct_chg=-100,day2_max_pct_chg=100,
               entry_min_open_gap_pct_chg=1.55,entry_max_open_gap_pct_chg=4.1,
               entry_min_high_from_open_pct_chg=2.4)
    write_json(out/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'entries':entries,'exits':exits,
        'fixed':fixed,'prediction':'开盘结构相对突破降低入场溢价；无止损10日相对ATR退出用于区分退出损耗。无收益方向调参。',
        'selection':'共同T+2事件池和开盘带宽，10日标签完整；T3/延迟窗口另剔除末尾不足12日事件，所有30组共用此池',
        'mode':'首个可成交分钟开盘/15:00收盘；延迟突破最多一次入场，未成交可在下一日重试。',
        'limits':'现金、容量、锁板约束保持；到期遇无报价可延后，超缓存范围报错；双源无报价的既有持仓按最后已知价估值且禁止交易，记为未核实而非已证实停牌；equity_floor=0.5',
        'coverage_exclusions':args.coverage_audit,'defects':DEFECTS,'code_version':code_version(),'config_version':digest(settings)})
    with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf8') as f:
        f.write('\n## D1-R-a 分钟结构扫描 · '+datetime.now(timezone.utc).isoformat()+'\n假设：突破溢价或退出止损消耗边际。预测：开盘费用后期望高于突破；无止损10日期望用于对照ATR1.5/3。结果前冻结30组，不根据收益调整档位。统一最多3仓，固定成本和T+2高开带宽；数据缺陷见frozen.json。\n')
    events,manifest=read_events('reports/exploration-20261029/events')
    events=select_split(events,'dev')
    calendar=[d for d in manifest['calendar'] if '2016-01-01'<=d<='2022-12-31']
    indices={d:i for i,d in enumerate(calendar)}
    events=events[events['t2_date'].map(indices).le(len(calendar)-13)]
    pool=select_events(events,fixed,diagnostic=True)
    if args.coverage_audit:
        missing=pd.read_csv(args.coverage_audit)
        keys=set(zip(missing['symbol'],missing['trade_date']))
        pool=pool[[key not in keys for key in zip(pool['symbol'],pool['t2_date'])]]
        write_json(out/'common_cohort.json',{'excluded_keys':sorted(keys),'reason':'minute coverage unavailable, no profit-based exclusion',
                   'rows_remaining':len(pool),'scope':'results conditional on common minute-covered cohort, not all original events','defects':DEFECTS})
    cache=MinuteSubsetCache('reports/iter-v2/minute-cache-dev-2016-2022')
    identity={'event_data_version':manifest['data_version'],
              'minute_source_version':cache.manifest['source_version'],
              'cache_revision':cache.manifest.get('cache_revision'),
              'common_cohort_keys':sorted(keys) if args.coverage_audit else []}
    manifest={**manifest,'data_version':digest(identity)}
    write_json(out/'input_identity.json',identity)
    ledger=Ledger(out/'ledger.sqlite');rows=[]
    raw_daily={}
    def day_prices(day):
        if day not in raw_daily:
            path=cache.path/(day+'-daily.parquet')
            frame=pd.read_parquet(path,columns=['code','open','pre_close','adj_factor'])
            raw_daily[day]={r['code']:r for r in frame.to_dict('records')}
        return raw_daily[day]
    for entry in entries:
        scheduled=[]
        shifts=[0,1,2] if entry=='t2_t4_breakout' else [1] if entry=='t3_open' else [0]
        for shift in shifts:
            candidate=pool.copy()
            for column in ['open_t2','close_t1','high_t1']:
                candidate[column]=candidate[column].astype(float)
            if shift:
                candidate['t2_date']=candidate[f'path_date_d{shift}']
                valid=[]
                for idx,r in candidate.iterrows():
                    actual=day_prices(r['t2_date']).get(r['symbol'])
                    base=day_prices(pool.loc[idx,'t2_date']).get(r['symbol'])
                    if actual is None or base is None:
                        continue  # No quote on this scheduled day: no entry, no fabricated bar.
                    ratio=float(base['adj_factor'])/float(actual['adj_factor'])
                    candidate.at[idx,'open_t2']=actual['open']
                    candidate.at[idx,'close_t1']=actual['pre_close']
                    candidate.at[idx,'high_t1']=r['high_t1']*ratio
                    valid.append(idx)
                candidate=candidate.loc[valid]
            scheduled.append(candidate)
        candidates=pd.concat(scheduled,ignore_index=True)
        # Deterministic first setup if multiple delayed events target the same symbol/day.
        candidates=candidates.sort_values(['t2_date','symbol','t_date']).drop_duplicates(['t2_date','symbol'])
        for hold,k in exits:
            structure_index=entries.index(entry)*len(exits)+exits.index((hold,k))+1
            if args.only_index is not None and structure_index!=args.only_index:
                continue
            params={**fixed,'hold_days':hold,'stop_atr_k':k}
            options={'research_fixed_hold_exit':True,'research_entry_mode':'close' if entry=='t2_close' else 'open' if entry in ('t2_open','t3_open') else 'breakout',
                     'research_disable_stop':k==0,'research_collect_frequency':True}
            row={'structure_index':structure_index,'round':'R-a','direction':'D1','entry':entry,'hold_days':hold,'stop_atr_k':k,'data_version':manifest['data_version'],'code_version':code_version()}
            started=time.perf_counter()
            try:
                result=evaluate_minute(events,params,manifest,'dev',candidate_override=candidates,
                    diagnostic=True,equity_floor=.5,minute_cache=cache,research_options=options)
                closed=closed_positions(result['trades']);returns=np.asarray([x['pnl_pct'] for x in closed])
                yearly={y:sum(x['exit_date'].startswith(y) for x in closed) for y in map(str,range(2016,2023))}
                winners=returns[returns>0];losers=returns[returns<=0]
                row.update(n=len(returns),mean=float(returns.mean()) if len(returns) else None,
                           median=float(np.median(returns)) if len(returns) else None,p05=float(np.quantile(returns,.05)) if len(returns) else None,
                           p95=float(np.quantile(returns,.95)) if len(returns) else None,
                           win_rate=float((returns>0).mean()) if len(returns) else None,
                           payoff_ratio=float(winners.mean()/abs(losers.mean())) if len(winners) and len(losers) and losers.mean()!=0 else None,
                           t=float(returns.mean()/returns.std(ddof=1)*np.sqrt(len(returns))) if len(returns)>1 and returns.std(ddof=1)>0 else None,
                           t_method='uncorrected trade mean; not DSR/HAC confirmation',bankrupt=result['bankrupt'],
                           annual_trades=len(returns)/7,yearly_counts=json.dumps(yearly),min_year_trades=min(yearly.values()),
                           worst_trade=float(returns.min()) if len(returns) else None,
                           occupancy=result['occupied_position_days']/(len(calendar)*3),skipped_no_slots=result['skipped_no_slots'],
                           valuation_uncertainty_days=len(result['valuation_uncertainties']),open_positions=len(result['open_positions']),
                           daily_trigger_counts=json.dumps(result['daily_trigger_counts']),
                           annual_return=result['metrics']['annual_return'],max_drawdown=result['metrics']['max_drawdown'])
                row['L0']=row['n']>=120 and row['min_year_trades']>=12 and row['worst_trade']>=-.12 and not row['bankrupt']
                row['L1']=row['L0'] and row['mean']>0 and row['t'] is not None and row['t']>=1
                row['L2']='not_evaluated'
                artifact=out/f'{entry}-h{hold}-k{k}.json'
                write_json(artifact,{**result,'research_options':options,'defects':DEFECTS})
                row['behavior_hash']=behavior_hash(result['trades'])
                row['trial_id']=ledger.record({**params,**options,'entry_schedule':entry},'dev','structure',manifest['data_version'],digest(settings),result,
                                              score=row['mean'],passed=row['L1'],diagnostics=row,artifact=artifact)
            except ValueError as e:
                row.update(error=str(e),L0=False,L1=False,L2='not_evaluated')
                row['trial_id']=ledger.record({**params,**options,'entry_schedule':entry},'dev','structure',manifest['data_version'],digest(settings),{},diagnostics=row)
            row['seconds']=time.perf_counter()-started
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/'phase1_structure.csv',index=False,encoding='utf-8-sig')
            write_json(out/'progress.json',{'completed':len(rows),'total':30,'rows':rows,'defects':DEFECTS})
            print(len(rows),entry,hold,k,row.get('mean'),row.get('n'),row.get('error'),flush=True)
    write_json(out/'status.json',{'completed':len(rows),'successful':sum('error' not in r for r in rows),'L1_passed':sum(r['L1'] for r in rows),'defects':DEFECTS})


if __name__=='__main__':main()
