"""Extend the November 6 fixed-allocation account, with its original cash and holdings."""
from pathlib import Path
import numpy as np
import pandas as pd

from research.common import write_json
from research.forward_account_20261124 import build_inputs, OUT
from research.gold_mix_20261106 import configurations, execute, OUT as OLD
from research.staggered_research import aggregate_capacity


def interval(returns):
    wealth = np.r_[1., np.cumprod(1 + returns)]
    return {'days': len(returns), 'return': wealth[-1]-1,
            'drawdown_magnitude': float(-np.min(wealth / np.maximum.accumulate(wealth)-1))}


def main():
    meta, arrays, dates, seam, start, days = build_inputs()
    z = execute(arrays, configurations()[3], start, record=True)
    ret, nav, exposure = z[:3]; trades = z[5]
    cutoff = seam - start
    np.testing.assert_array_equal(ret[:cutoff], np.load(OLD/'returns.npy')[3])
    prior_trades = pd.read_csv(OLD/'trial3-continuous-trades.csv').iloc[:,:10].to_numpy()
    np.testing.assert_allclose(trades[trades[:,0]<seam], prior_trades, atol=1e-8,rtol=1e-13)
    assert aggregate_capacity(trades, arrays, start, len(dates)) == 0
    assert np.min(100000 + np.cumsum(trades[:,5])) >= -1e-5
    extra = trades[trades[:,0]>=seam]
    frame = pd.DataFrame(extra,columns=['day','sid','side','quantity','price','cashflow','fee','closed_return','age','complete'])
    frame['date']=dates[frame.day.astype(int)];frame['code']=np.array(meta['symbols'])[frame.sid.astype(int)]
    assert frame.date.eq('2026-11-02').all()
    assert (frame.loc[frame.side<0,'age']>=1).all() and (frame.loc[frame.side>0,'quantity']%100==0).all()
    window = pd.DataFrame({'date':days, 'nav':nav[cutoff:], 'return':ret[cutoff:], 'exposure':exposure[cutoff:]})
    window.to_csv(OUT/'fixed-mix-equity.csv',index=False);frame.to_csv(OUT/'fixed-mix-trades.csv',index=False)
    all_dates = dates[start:]
    summary={k:interval(ret[mask]) for k,mask in {'before_freeze_bridge':(all_dates>'2026-10-29')&(all_dates<='2026-11-06'),'after_freeze':all_dates>'2026-11-06','2026_continuous':all_dates>='2026-01-01','2018_to_1123':np.ones(len(ret),bool)}.items()}
    summary.update(prefix_daily_exact=True,capital_from_2018=True,source_account='R57 trial3',last=days[-1],extension_transactions=len(frame),trades_after_freeze=int(frame.date.gt('2026-11-06').sum()),capacity_excesses=0,corporate_action_convention='price account, reported fixed recent adjustment field',latest_nav=nav[-1])
    write_json(OUT/'fixed-mix-status.json',summary);print(summary)


if __name__=='__main__':main()
