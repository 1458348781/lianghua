"""Replay the three frozen price accounts through the historical 11/30 review."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research import asset_momentum_20261106 as momentum
from research import forward_account_20261124 as anchor
from research import gold_mix_20261106 as fixed
from research.fixed_mix_forward_20261124 import interval
from research.gold_data_20261106 import parse_eastmoney, parse_tencent, validate_quotes
from research.staggered_research import aggregate_capacity
from research.opt_20261202_r79 import OUT

CHECK = OUT.parent/'opt-20261202/forward-check'
EXTRA = CHECK/'data'
SIGNAL = CHECK/'signals/2026-11-27'
COLS = ['day_index','symbol_index','side','quantity','price','cashflow','fee',
        'closed_return','age_days','complete']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def checked_gold(prior, days):
    em = parse_eastmoney(read(OUT/'gold-eastmoney-20261201.json'))
    tx = parse_tencent(read(OUT/'gold-tencent-20261201.json'))
    validate_quotes(em)
    cols = ['date','open','high','low','close','volume_shares']
    pd.testing.assert_frame_equal(em[cols],tx[cols],check_exact=True)
    pd.testing.assert_series_equal(em.iloc[0],prior.iloc[-1],check_names=False)
    np.testing.assert_array_equal(em.date.iloc[1:],days)
    return pd.concat([prior,em.iloc[1:]],ignore_index=True), dict(
        sources=['Eastmoney unadjusted','Tencent unadjusted'], rows=len(em),
        exact_ohlc_and_volume=True, close_20261201=float(em.iloc[-1].close))


def extended(meta, a, dates, quotes, days, receipt):
    lookup = {s:i for i,s in enumerate(meta['symbols'])}
    keys = ['open','close','raw_open','pre_close','amount','vol']
    history = sorted(anchor.OUT.glob('2026*.parquet'))[-19:]
    paths = history+[EXTRA/(day.replace('-','')+'.parquet') for day in days]
    arrays = {k:np.full((len(paths),len(lookup)),np.nan,np.float32) for k in keys}
    for t,path in enumerate(paths):
        f = pd.read_parquet(path)
        ids = f.code.map(lookup).to_numpy(int)
        factor = f.adj_factor.to_numpy(float)
        for k,col in zip(keys,['open','close','open','pre_close','amount','vol']):
            arrays[k][t,ids] = f[col].to_numpy(float)*(factor if k in ['open','close'] else 1.)
    x = {**a}
    n = len(days)
    for k in keys[:4]:
        x[k] = np.vstack([a[k],arrays[k][-n:]])
    for k,col in [('amount20','amount'),('volume20','vol')]:
        raw = arrays[col]
        if len(history)<19:
            prior = np.load(anchor.RECENT/'cache'/(col+'.npy'),mmap_mode='r')
            raw = np.vstack([prior[-(19-len(history)):],raw])
        mean = pd.DataFrame(raw).rolling(20,min_periods=20).mean().to_numpy('float32')
        x[k] = np.vstack([a[k],mean[-n:]])
    ranks = np.full((n,len(lookup)),32767,'int16')
    orders = np.full((n,a['prediction_orders'].shape[1]),-1,'int16')
    j = list(days).index(receipt['signal_close'])
    for name, dest in [('ranks.npy',ranks),('orders.npy',orders)]:
        p = SIGNAL/name
        assert digest(p) == receipt['output_sha256'][name]
        dest[j] = np.load(p).reshape(-1)[:dest.shape[1]]
    x['ranks'] = np.vstack([a['ranks'],ranks])
    x['prediction_orders'] = np.vstack([a['prediction_orders'],orders])
    x['risk_on'] = np.ones(len(dates)+n,bool)
    return {**meta,'calendar':meta['calendar']+list(days)},x,np.r_[dates,days]


def frozen_compare(z, info, archive, prefix, index, lo, dates, symbols):
    early = pd.read_csv(archive/'equity.csv',float_precision='round_trip')
    late = pd.read_csv(anchor.OUT/(prefix+'-equity.csv'),float_precision='round_trip')
    np.testing.assert_array_equal(np.r_[early.date,late.date],dates[lo:index+1])
    np.testing.assert_array_equal(np.r_[early.equity,late.nav],z[1])
    np.testing.assert_array_equal(np.r_[early['return'],late['return']],z[0])
    old_trades = np.vstack([pd.read_csv(archive/'trades.csv',float_precision='round_trip').iloc[:,:10],
                           pd.read_csv(anchor.OUT/(prefix+'-trades.csv'),float_precision='round_trip').iloc[:,:10]])
    np.testing.assert_allclose(old_trades,z[5],rtol=1e-13,atol=1e-8)
    np.testing.assert_array_equal(old_trades[:,:3],z[5][:,:3])
    held = {symbols[s]:float(u) for s,u in zip(z[6],z[7]) if s>=0}
    book = {x['code']:x['engine_adjusted_units'] for x in info['holdings']}
    assert set(held)==set(book)
    dif = max(abs(held[k]-book[k]) for k in held) if held else 0.
    assert dif <= 1e-9
    cashdiff = abs(z[4][9]-info['cash_price_account_CNY'])
    navdiff = abs(z[1][-1]-info['close_NAV_price_account_CNY'])
    assert cashdiff<=.01 and navdiff<=.01
    return dict(days=len(z[0]),trades=len(z[5]),exact_nav=True,exact_returns=True,
                exact_trade_fields=bool(np.array_equal(old_trades,z[5])),
                max_trade_field_difference=float(np.max(abs(old_trades-z[5]))),
                max_adjusted_units_difference=dif,rounded_share_difference=0,
                cash_difference=float(cashdiff),nav_difference=float(navdiff),
                seam_nav=float(z[1][-1]),seam_cash=float(z[4][9]))


def main():
    checklist = read(next(anchor.OUT.glob('*-20261124.json')))
    receipt = read(SIGNAL/'sealed.json')
    meta, a, dates, _, lo, _, quotes = anchor.extended_inputs()
    days = np.array(['2026-11-24','2026-11-25','2026-11-26','2026-11-27','2026-11-30','2026-12-01'])
    gold, gold_check = checked_gold(quotes,days)
    cutoff = len(dates)
    ext_meta,x,all_dates = extended(meta,a,dates,gold,days,receipt)
    review = int(np.searchsorted(all_dates,'2026-11-30'))
    assert (review-lo)%20==0 and all_dates[review-1]==receipt['signal_close']
    meta,a = momentum.install_context(meta,a,dates,quotes=quotes)
    ext_meta,x = momentum.install_context(ext_meta,x,all_dates,quotes=gold)
    rec, exported = {}, []
    for name, module, configuration, prefix, old_dir in [
        ('original',momentum,momentum.configurations()[0],'account-0','trial0'),
        ('R57',fixed,fixed.configurations()[3],'fixed-mix','trial3'),
        ('R59',momentum,momentum.configurations()[1],'account-1','trial1')]:
        z = module.execute(a,configuration,lo,record=True)
        # The original equity and trade archives precede the per-account frozen extension.
        base = module.OUT/(old_dir+'-continuous')
        class Archive:
            def __truediv__(self, name):
                return base.with_name(base.name+'-'+name)
        check = frozen_compare(z,checklist['accounts'][name],Archive(),prefix,cutoff-1,lo,dates,meta['symbols'])
        tail = module.execute(x,configuration,lo,record=True)
        np.testing.assert_array_equal(z[1],tail[1][:cutoff-lo])
        np.testing.assert_array_equal(z[5],tail[5][tail[5][:,0]<cutoff])
        tr = tail[5][tail[5][:,0]>=cutoff]
        assert np.all(tr[:,0]==review) and aggregate_capacity(tail[5],x,lo,len(all_dates))==0
        frame = pd.DataFrame(tr,columns=COLS)
        frame['date'] = all_dates[frame.day_index.to_numpy(int)]
        frame['code'] = np.asarray(ext_meta['symbols'])[frame.symbol_index.to_numpy(int)]
        frame['account'] = name
        exported.append(frame)
        rec[name] = dict(seam=check, extension_prefix_exact_fills=True,
                         buys=int((tr[:,2]>0).sum()),sells=int((tr[:,2]<0).sum()),
                         nav_20261201=float(tail[1][-1]),cash_20261201=float(tail[4][9]),
                         extension=interval(tail[0][cutoff-lo:]),
                         ytd=interval(tail[0][all_dates[lo:]>='2026-01-01']),
                         daily_nav=dict(zip(days,map(float,tail[1][cutoff-lo:]))))
        print(name,rec[name],flush=True)
    context = momentum.ensure_context(x,lo)
    receipt_engine = read(CHECK.parent/'forward_check.json')
    engine = Path('research/target_return_research.py')
    with engine.open(encoding='utf-8') as f:
        lines = {str(i):line.strip() for i,line in enumerate(f,1) if any(token in line for token in
                 ('allow_final_open','carry_rank_exit','pending_rank_exit','staggered_slot_groups'))}
    engine_info = dict(frozen_sha256=checklist['anchor_files_sha256'][engine.as_posix()],
                       current_sha256=digest(engine),current_lines=lines,
                       phase0_default_paths_frozen_ledger_reconciled=True,
                       historical_source_exact_archive_found=False)
    assert engine_info['current_sha256']==receipt_engine['current_engine_sha256']
    exported = pd.concat(exported,ignore_index=True)
    exported.to_csv(OUT/'forward-trades-20261130.csv',index=False,encoding='utf-8-sig')
    write(OUT/'forward-reconciliation-20261201.json',dict(
        classification='historical reseal replay; no contemporaneous order or live forward test',
        signal_close=receipt['signal_close'],sealed_at=receipt['sealed_at'],
        end=days[-1],gold=gold_check,accounts=rec,engine=engine_info,
        r59_signal=dict(stock=float(context['stock_momentum'][review-1]),
                        gold=float(context['gold_momentum'][review-1]),
                        choice=int(context['choice'][review-1]))))


if __name__ == '__main__':
    main()
