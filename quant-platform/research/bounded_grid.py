"""Shared evidence writer for explicitly preregistered finite research grids."""
import numpy as np
import pandas as pd
from research.common import write_json,digest
from research.target_return_research import load_execution,stats


def run_grid(folder,parameters,execute,round_name,cumulative,start='2018-01-01'):
    meta,a=load_execution();dates=np.array(meta['calendar'][meta['start']:]);lo=int(np.searchsorted(dates,start));dates=dates[lo:];years=np.array([int(x[:4]) for x in dates]);rows=[];annual=[];rr=[];cc=[];capacity_daily=[]
    for p in parameters:
        z=execute(a,p,lo);r,nav,exp,to,ms,_,_,_,_,closed=z;rr.append(r);cc.append(closed);yr=[]
        assert np.isfinite(r).all() and (nav>=0).all() and (exp<=1+1e-8).all()
        for year in np.unique(years):
            take=years==year;s=stats(r[take]);yr.append(s['total_return']);annual.append({**p,'year':year,**s,'closed_holdings':int(closed[take].sum())})
            if len(ms)>14:annual[-1]['aggregate_capacity_excesses']=int(ms[14:][take].sum())
        rows.append({**p,**stats(r),'closed_holdings':int(ms[0]),'worst_trade':ms[1],'bankrupt':bool(ms[7]),'exposure':float(exp.mean()),'annual_turnover':float(to.mean()*252),
          'worst_year':min(yr),'positive_years':sum(v>0 for v in yr),'round':round_name,'params_hash':digest(p),'return_path_hash':digest(np.round(r,12).tolist())})
        if len(ms)>12:rows[-1].update({'aggregate_capacity_valid':bool(ms[12]==0),'aggregate_capacity_excesses':int(ms[12]),'sleeve_trading_floors':int(ms[13])})
        if len(ms)>14:capacity_daily.append(ms[14:].astype('int16'))
    pd.DataFrame(rows).to_csv(folder/'trials.csv',index=False,encoding='utf-8-sig');pd.DataFrame(annual).to_csv(folder/'years.csv',index=False,encoding='utf-8-sig')
    np.save(folder/'returns.npy',np.asarray(rr));np.save(folder/'closed_daily.npy',np.asarray(cc));np.save(folder/'dates.npy',dates)
    if capacity_daily:np.save(folder/'capacity_daily.npy',np.asarray(capacity_daily))
    write_json(folder/'search_status.json',{'complete':True,'configs':len(parameters),'cumulative_conservative_scenarios':cumulative})
