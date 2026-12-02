"""Load the first 30 minutes for every stock the frozen model might order."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from research.common import read_json, write_json
from research.opening_slices_20261124 import ORIG,OUT,read_bars
from research.target_return_research import load_execution


WALLET=OUT/"wallet"


def prepare():
    read_json(WALLET/"frozen.json")
    meta,_=load_execution()
    dates=np.array(meta["calendar"][meta["start"]:])
    start=int(np.searchsorted(dates,"2018-01-01"))
    end=int(np.searchsorted(dates,"2023-01-01"))
    orders=np.load(ORIG/"orders.npy",mmap_mode="r")
    symbols=np.array(meta["symbols"])
    requests={}
    for t in range(start,end):
        ids=orders[t-1,:10]
        candidates=set(symbols[ids[ids>=0]])
        for d in range(t-20,t+1):
            requests.setdefault(d,set()).update(candidates)
    jobs=[d for d in sorted(requests) if requests[d]]
    prices=np.full((end,10,30),np.nan,dtype=np.float64)
    prints=np.zeros_like(prices,dtype=bool)
    caps=np.zeros_like(prices,dtype=np.int32)
    history={}
    source=[]
    def work(d):
        return read_bars(d,dates[d],requests[d])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,(d,names,price,vol,info) in enumerate(pool.map(work,jobs)):
            lookup={name:i for i,name in enumerate(names)}
            if d>=start:
                for j,sid in enumerate(orders[d-1,:10]):
                    if sid<0:continue
                    sym=symbols[sid]
                    i=lookup[sym]
                    past=np.stack([history[k][sym] for k in range(d-20,d)])
                    caps[d,j]=np.floor(past.sum(axis=0)/40000).astype(int)
                    prices[d,j]=price[i]
                    prints[d,j]=vol[i]>0
            history[d]={s:vol[i] for i,s in enumerate(names)}
            history.pop(d-20,None)
            source.append(info)
            if n%250==0:print("loaded",n+1,"/",len(jobs),flush=True)
    np.savez(WALLET/"minute-cache.npz",prices=prices,prints=prints,caps=caps)
    pd.DataFrame(source).to_csv(WALLET/"minute-sources.csv",index=False)
    write_json(WALLET/"cache.json",{"end":dates[end-1],"files":len(jobs),"start":dates[jobs[0]],
        "columns":["minute opening print","positive-volume evidence","prior20 same-minute cap in board lots"],
        "previous_or_current_missing_bars":"missing history counted zero; current missing blocks fill",
        "num_planned_candidate_days":int((orders[start-1:end-1,:10]>=0).sum())})


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["actual-volume"]:
        physical=WALLET/"physical"
        read_json(physical/"protocol.json")
        meta,_=load_execution()
        dates=np.array(meta["calendar"][meta["start"]:])
        lo=int(np.searchsorted(dates,"2018-01-01"))
        end=int(np.searchsorted(dates,"2023-01-01"))
        orders=np.load(ORIG/"orders.npy",mmap_mode="r")
        symbols=np.array(meta["symbols"])
        volumes=np.zeros((end,10,30),dtype=np.float64)
        old=np.load(WALLET/"minute-cache.npz")
        old_prices,old_exists=old["prices"],old["prints"]
        def fetch(d):
            row=orders[d-1,:10]
            names=set(symbols[row[row>=0]])
            if names:return read_bars(d,dates[d],names)
            return d,[],None,None,None
        with ThreadPoolExecutor(max_workers=4) as pool:
            for d,names,prices,vol,_ in pool.map(fetch,range(lo,end)):
                lookup={sym:i for i,sym in enumerate(names)}
                for j,sid in enumerate(orders[d-1,:10]):
                    if sid<0:continue
                    i=lookup[symbols[sid]]
                    np.testing.assert_array_equal(old_prices[d,j],prices[i])
                    np.testing.assert_array_equal(old_exists[d,j],vol[i]>0)
                    volumes[d,j]=vol[i]
        target=physical/"actual-shares.npy"
        np.save(target,volumes)
        write_json(physical/"actual-cache.json",{"sha256":sha256(target.read_bytes()).hexdigest(),
            "identical_original_price_and_positive_volume_flags":True,"end":dates[end-1],
            "raw_actual_volume_for_matching_only":True})
    else:
        prepare()
