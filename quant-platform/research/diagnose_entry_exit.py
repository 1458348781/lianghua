"""Fixed event-level entry/exit controls, separate from actual portfolio ranking."""
import sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.common import read_events,select_split,config,write_json
from research.eval_fast import event_outcomes,select_events
from research.p0_constants import DEFECTS

out=Path('reports/iter-v2/entry-exit-controls')
write_json(out/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),
 'prediction':'若开盘事件均值为正而组合破产，则不能只归因为入场无边际；若无止损10日正且ATR10日负，则支持退出损耗。均值及n用于反证，不用于反选阈值。',
 'controls':['breakout_hold1','breakout_hold5','breakout_atr1_hold5','open_hold5','breakout_hold10','breakout_atr1.5_hold10','breakout_atr3_hold10'],
 'scope':'full-label development events, costs fixed, common available minute cohort; event outcomes are daily approximations, not minute portfolio trades',
 'defects':DEFECTS})
with Path('reports/iter-v2/journal/journal.md').open('a',encoding='utf8') as f:
 f.write('\n## 入场退出诊断补充 · '+datetime.now(timezone.utc).isoformat()+'\n假设：破产截断可能掩盖事件本身的分布。预测：开盘事件均值若为正，则否定“仅凭组合破产推断入场无边际”；无止损10日若正而ATR10日负才支持退出损耗。固定七组，非选参。\n')
events,manifest=read_events('reports/exploration-20261029/events');events=select_split(events,'dev')
calendar=[d for d in manifest['calendar'] if '2016-01-01'<=d<='2022-12-31'];idx={d:i for i,d in enumerate(calendar)}
events=events[events.t2_date.map(idx).le(len(calendar)-13)]
missing=pd.read_csv('reports/iter-v2/candidate-minute-audit/missing-stock-days.csv');bad=set(zip(missing.symbol,missing.trade_date))
events=events[[key not in bad for key in zip(events.symbol,events.t2_date)]]
p=dict(amount_pct60_min=0,day2_min_pct_chg=-100,day2_max_pct_chg=100,entry_min_open_gap_pct_chg=1.55,
       entry_max_open_gap_pct_chg=4.1,entry_min_high_from_open_pct_chg=2.4)
c=config()['cost'];pool=select_events(events,p,diagnostic=True);rows=[]
for name,hold,k,mode in [('breakout_hold1',1,0,'breakout'),('breakout_hold5',5,0,'breakout'),
 ('breakout_atr1_hold5',5,1,'breakout'),('open_hold5',5,0,'open'),('breakout_hold10',10,0,'breakout'),
 ('breakout_atr1.5_hold10',10,1.5,'breakout'),('breakout_atr3_hold10',10,3,'breakout')]:
 a=pool.copy();trigger=np.maximum(a.high_t1.to_numpy(float),a.open_t2.to_numpy(float)*1.024)
 if mode=='breakout':
  keep=(a.observed_high_t2.to_numpy()>=trigger)&(a.observed_high_t2.to_numpy()>a.high_t1.to_numpy())
  a=a.loc[keep];trigger=trigger[keep]
 else:trigger=a.open_t2.to_numpy(float)
 entry=trigger*(1+c['slippage_rate']);exit_price=a[f'path_close_d{hold}'].to_numpy(float).copy()
 if k:
  stop=entry*(1-np.minimum(.95,np.maximum(.001,a.atr20_pct.to_numpy(float)*k)));pending=np.ones(len(a),bool)
  for d in range(1,hold+1):
   hit=pending&(a[f'path_low_d{d}'].to_numpy()<=stop)&(a[f'path_volume_d{d}'].to_numpy()>0)
   exit_price[hit]=np.minimum(a[f'path_open_d{d}'].to_numpy()[hit],stop[hit]);pending[hit]=False
 r=exit_price*(1-c['slippage_rate'])*(1-c['commission_rate']-c['stamp_tax_rate'])/(entry*(1+c['commission_rate']))-1
 r=r[np.isfinite(r)];wins=r[r>0];losses=r[r<=0]
 row=dict(control=name,n=len(r),mean=float(r.mean()),median=float(np.median(r)),p05=float(np.quantile(r,.05)),
          p95=float(np.quantile(r,.95)),win_rate=float((r>0).mean()),
          payoff_ratio=float(wins.mean()/abs(losses.mean())) if len(wins) and len(losses) else None,
          t=float(r.mean()/r.std(ddof=1)*np.sqrt(len(r))),t_note='naive t, overlapping events, not selection-adjusted')
 rows.append(row);print(row,flush=True)
write_json(out/'report.json',{'rows':rows,'defects':DEFECTS,'not_portfolio_results':True,'not_optimization_trials':True})
