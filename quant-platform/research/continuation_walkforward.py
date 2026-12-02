"""Annual past-only portfolio selection, including explicit cash when no candidate."""
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from research.common import write_json
from research.target_return_research import load_execution,stats
from research.continuation_validation import MODULES,OUT


def choose(matrix,closed,dates,turnover,year,capacity_daily=None):
    """Use only returns and complete exits dated strictly before requested year."""
    years=np.array([int(x[:4]) for x in dates]);train=years<year;past=sorted(set(years[train]));eligible=[]
    for i in range(len(matrix)):
        if capacity_daily is not None and np.any(capacity_daily[i,train]>0):continue
        r=matrix[i,train];s=stats(r)
        if s['cagr']<=0 or s['drawdown']<-.2 or closed[i,train].sum()<120:continue
        if any(closed[i,years==y].sum()<12 for y in past):continue
        # Turnover tie break must also be training-only; fullsample turnover prohibited.
        eligible.append((s['sharpe'],float(turnover[i]),-i,i))
    return max(eligible)[-1] if eligible else None


def main():
    meta,a=load_execution();calendar=np.array(meta['calendar'][meta['start']:]);summary=[]
    for name in MODULES:
        mod=importlib.import_module('research.'+name);folder=mod.OUT
        if not (folder/'search_status.json').exists():continue
        matrix=np.load(folder/'returns.npy');closed=np.load(folder/'closed_daily.npy');dates=np.load(folder/'dates.npy');years=np.array([int(x[:4]) for x in dates]);pp=mod.configurations()
        capacity_daily=np.load(folder/'capacity_daily.npy') if (folder/'capacity_daily.npy').exists() else None
        selections=[];equity=[];test=[];cost2=[];minfee=[]
        for year in range(2020,2026):
            prior=years<year
            # A deterministic ID tie break avoids using future turnover without re-running every train configuration.
            selected=choose(matrix,closed,dates,np.zeros(len(pp)),year,capacity_daily)
            ok=years==year;td=dates[ok];lo=int(np.searchsorted(calendar,str(td[0])));hi=int(np.searchsorted(calendar,str(td[-1])))+1
            if selected is None:
                r=np.zeros(len(td));c=r.copy();m=r.copy();n=0;capacity_valid=True
            else:
                z=mod.execute(a,pp[selected],lo,hi);r=z[0];n=int(z[4][0]);capacity_valid=len(z[4])<=12 or z[4][12]==0;c=mod.execute(a,pp[selected],lo,hi,mult=2.)[0];m=mod.execute(a,pp[selected],lo,hi,minfee=5.)[0]
            selections.append({'year':year,'selected_trial':selected,'train_end':str(dates[prior][-1]),'complete_holdings_test':n,'aggregate_capacity_valid_test':capacity_valid,**stats(r),
              'same_parameters_cost2_cagr':stats(c)['cagr'],'same_parameters_minfee5_cagr':stats(m)['cagr']})
            test.extend(r);cost2.extend(c);minfee.extend(m);equity.extend(td)
        pd.DataFrame(selections).to_csv(folder/'walkforward-selection.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame({'date':equity,'return':test,'cost2_return':cost2,'minfee5_return':minfee,'equity':np.cumprod(1+np.array(test))}).to_csv(folder/'walkforward-equity.csv',index=False,encoding='utf-8-sig')
        result={'round':folder.name,**stats(test),'cost2':stats(cost2),'minfee5':stats(minfee),'selection':'2020..2025 each uses only earlier years fromnativepredictionstart;trainCAGR>0,DD<=20,120closed,12peryear;ranktrainSharpe,tie smallerID;no candidatecash',
          'selection_protocol_version':'continuation-v1-sharpe-id,no futureturnover tie break','cash_years':sum(x['selected_trial'] is None for x in selections),
          'annual_restart':'eachyearrestarts100k/1m chosenconfiguration,cashnotinherited;terminalresidualmarkcarriedonlytoyearend;not seamless livewealthplan',
          'return_path_gate_not_refitted_pipeline':True,'all_selected_test_years_capacity_valid':all(x['aggregate_capacity_valid_test'] for x in selections),'history_contaminated':True,'clean_future_confirmed':False}
        write_json(folder/'walkforward.json',result);summary.append({'round':folder.name,**stats(test),'cash_years':result['cash_years'],'cost2_cagr':stats(cost2)['cagr']})
        print('walkforward',folder.name,round(result['cagr'],4),round(result['drawdown'],4),flush=True)
    pd.DataFrame(summary).to_csv(OUT/'walkforward-summary.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':main()
