"""Actual action hashes across continued rounds; repeats remain visible."""
import hashlib,importlib,json,sqlite3
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from research.common import read_json,write_json,digest
from research.target_return_research import load_execution
from research.continuation_validation import MODULES,OUT


def main():
    OUT.mkdir(parents=True,exist_ok=True);meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);rows=[]
    data=read_json('reports/iter-v2/target-return/frozen.json')['data_version'];timestamp=datetime.now(timezone.utc).isoformat()
    for name in MODULES:
        mod=importlib.import_module('research.'+name);folder=mod.OUT
        if not (folder/'search_status.json').exists():continue
        first=np.load(folder/'dates.npy')[0];lo=int(np.searchsorted(dates,first));reference=np.load(folder/'returns.npy',mmap_mode='r');results=pd.read_csv(folder/'trials.csv')
        source=[Path('research')/(name+'.py'),Path('research/target_return_research.py'),Path('research/nonlinear_factor_research.py')]
        version=digest([(str(p),hashlib.sha256(p.read_bytes()).hexdigest()) for p in source])
        extra=hashlib.sha256((folder/'minute-source-coverage.csv').read_bytes()).hexdigest() if (folder/'minute-source-coverage.csv').exists() else None
        manifests={}
        for path in [folder/'frozen.json',folder/'prepared.json',folder/'source-coverage.csv',folder/'context-coverage.csv',
                     Path('reports/iter-v2/dip-execution/continuous-cache/repair.json') if name in {
                         'dip_execution_research','dip_queue_research','dip_budget_research','conditional_order_research','trigger_context_research'} else folder/'extracted.json']:
            if path.is_file():manifests[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for p in mod.configurations():
            z=mod.execute(a,p,lo,record=True);i=p['trial_id'];np.testing.assert_allclose(z[0],reference[i],rtol=0,atol=1e-12)
            behavior=digest(np.round(z[5][:,:7],8).tolist())
            rows.append({'round':str(results.iloc[i]['round']),'direction':folder.name,'trial_id':i,'parameters':json.dumps(p,ensure_ascii=False,sort_keys=True),
              'behavior_hash':behavior,'return_path_hash':digest(np.round(z[0],12).tolist()),'data_version':data,'minute_source_manifest_hash':extra,
              'code_version_completion':version,'seed':20261030,'recorded_at':timestamp,'code_version_note':'completion fingerprint;pre-run fingerprints if available in frozen.json',
              'input_manifest_hashes_completion':json.dumps(manifests,sort_keys=True),'aggregate_capacity_valid':bool(len(z[4])<=12 or z[4][12]==0),
              'cagr':results.iloc[i].cagr,'drawdown':results.iloc[i].drawdown,'trades':len(z[5]),'completed_holdings':int(z[4][0]),
              'annual_complete_holdings':float(z[4][0]/len(z[0])*252),'signals_skipped_no_free_slot':int(z[4][10]),'position_slot_occupancy':float(z[4][11])})
        print('ledger',name,len(results),flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'trial-ledger.csv',index=False,encoding='utf-8-sig')
    with sqlite3.connect(OUT/'ledger.sqlite') as con:f.to_sql('trials',con,if_exists='replace',index=False)
    write_json(OUT/'ledger-summary.json',{'timestamp':timestamp,'completed_portfolio_evaluations':len(f),'distinct_action_hashes_this_continuation':int(f.behavior_hash.nunique()),
      'note':'actual ordered executed fills include cashflow andfees;repeatedcontrols retained;not the total historical independent hypothesis count;no truncation of adverse paths'})


if __name__=='__main__':main()
