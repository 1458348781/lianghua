"""Audit every rebalance starting phase; never choose the luckiest phase."""
import importlib,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from research.common import write_json,read_json,digest
from research.target_return_research import load_execution,stats
from research.p0_constants import DEFECTS

OUT=Path('reports/iter-v2/continuation-30-20/phase-audit')
CASES=[('research.turnover_tail_research',5),('research.adaptive_window_research',48),('research.multihorizon_ensemble',115),('research.minute_feature_research',2),('research.slow_rotation_research',115)]
START_FROM_SOURCE=False


def freeze():
    if (OUT/'frozen.json').exists():return
    count=sum(importlib.import_module(name).configurations()[trial]['period'] for name,trial in CASES)
    write_json(OUT/'frozen.json',{'timestamp':datetime.now(timezone.utc).isoformat(),'round':'A47' if START_FROM_SOURCE else 'A26','type':'robustness diagnostic,not additional strategy optimization',
      'hypothesis':'wholeportfolio everyhdayrebalancing may contain an arbitrary startphase lottery;returnadvantage shouldnot dependonsinglephase',
      'prediction':('each case medianCAGR>=80% ofphase0;forrisk20cases at least80%phases retainDD20;no luckyphase selection' if START_FROM_SOURCE else 'phasevariance may materiallylower typical returns;allphasesreported without selectingbest or changingperiod'),
      'cases':CASES,'rule':('eachcaseown recordednativefirstday;2018forR41,2019forR43;neveromit2018toimproveR41' if START_FROM_SOURCE else 'common2018firstday')+';allintegeroffsets0..period-1;startingcashsame,end2025same;prependinitialcash days;baselinecost andcost2 allphases',
      'phase_count':count,'execution_scenarios':count*2,'never_use':'no phase optimization;do notcall a luckyphase new alpha','history_contaminated':True,'defects':DEFECTS})


def main():
    freeze();meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(calendar,'2018-01-01'));dates=calendar[lo:];rows=[];summary=[]
    previous=pd.read_csv(OUT/'all-phases.csv') if (OUT/'all-phases.csv').exists() else None
    data_version=read_json('reports/iter-v2/target-return/frozen.json')['data_version']
    for name,trial in CASES:
        mod=importlib.import_module(name);p=mod.configurations()[trial]
        paths=[Path(mod.__file__),Path(__file__),Path('research/target_return_research.py')]
        code_version=digest([(str(path),hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths])
        if START_FROM_SOURCE:
            first=str(np.load(mod.OUT/'dates.npy')[0]);lo=int(np.searchsorted(calendar,first));dates=calendar[lo:]
        for phase in range(p['period']):
            for cost in [1.,2.]:
                z=mod.execute(a,p,lo+phase,mult=cost,record=True);ret=np.r_[np.zeros(phase),z[0]]
                rows.append({'source':name,'trial':trial,'start':str(dates[0]),'phase':phase,'period':p['period'],'cost_multiple':cost,'closed':int(z[4][0]),'bankrupt':bool(z[4][7]),
                  'audit_scope':OUT.name,'round':'A47' if START_FROM_SOURCE else 'A26','seed':20261030,'parameters':json.dumps(p,sort_keys=True),
                  'data_version':json.dumps(data_version,sort_keys=True),'code_version_completion':code_version,'behavior_hash':digest(np.round(z[5][:,:7],8).tolist()),**stats(ret)})
        f=pd.DataFrame([x for x in rows if x['source']==name and x['trial']==trial]);base=f[f.cost_multiple==1];double=f[f.cost_multiple==2]
        summary.append({'source':name,'trial':trial,'start':str(dates[0]),'phases':p['period'],'min_cagr':float(base.cagr.min()),'median_cagr':float(base.cagr.median()),'max_cagr':float(base.cagr.max()),
          'median_drawdown':float(base.drawdown.median()),'worst_drawdown':float(base.drawdown.min()),'risk20_phase_fraction':float((base.drawdown>=-.2).mean()),
          'numeric30_20_phase_count':int(((base.cagr>=.3)&(base.drawdown>=-.2)).sum()),'median_cost2_cagr':float(double.cagr.median()),
          'median_retains_80pct_phase0':bool(base.cagr.median()>=.8*base[base.phase==0].cagr.iloc[0]),'risk20_retained_80pct_phases':bool((base.drawdown>=-.2).mean()>=.8)})
        print('phaseaudit',name,'median',round(base.cagr.median(),4),flush=True)
    result=pd.DataFrame(rows)
    if previous is not None:
        keys=['source','trial','phase','cost_multiple'];check=previous.merge(result,on=keys,suffixes=('_old','_new'),validate='one_to_one')
        assert len(check)==len(previous)==len(result)
        delta=float(np.max(np.abs(check.cagr_old-check.cagr_new)))
        np.testing.assert_allclose(check.cagr_old,check.cagr_new,rtol=0,atol=1e-12);np.testing.assert_allclose(check.drawdown_old,check.drawdown_new,rtol=0,atol=1e-12)
        write_json(OUT/'action-hash-reproduction.json',{'rows':len(result),'max_cagr_difference':delta,'actual_order_hashes_added':True,'new_hypotheses':0})
    result.to_csv(OUT/'all-phases.csv',index=False,encoding='utf-8-sig');pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    if START_FROM_SOURCE and read_json(OUT/'frozen.json')['round']!='A47':
        write_json(OUT/'round-identifier-clarification.json',{'original_round_label':read_json(OUT/'frozen.json')['round'],'scope':OUT.name,'current_audit_id':'A47','reason':'shared audit helper originally reused A26 label; separate scope and120executions were already registered; predictionunchanged','original_frozen_sha256':hashlib.sha256((OUT/'frozen.json').read_bytes()).hexdigest()})
    write_json(OUT/'status.json',{'complete':True,'execution_scenarios':len(rows),'unique_phases':len(rows)//2,'phase_selected':False})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--followup',action='store_true');parser.add_argument('--latest',action='store_true');args=parser.parse_args()
    if args.followup:
        OUT=Path('reports/iter-v2/continuation-30-20/phase-followup')
        CASES=[('research.no_topup_research',10),('research.concentration_research',184)]
    if args.latest:
        OUT=Path('reports/iter-v2/continuation-30-20/phase-confirmation');START_FROM_SOURCE=True
        CASES=[('research.long_horizon_research',16),('research.long_horizon_research',22),('research.matured_quality_research',23)]
    main()
