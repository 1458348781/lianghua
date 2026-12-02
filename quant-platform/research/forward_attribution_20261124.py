"""Attribute the 11 post-registration marks for the three previously frozen accounts."""
import numpy as np
import pandas as pd

from research.forward_account_20261124 import OUT, build_inputs
from research import gold_mix_20261106 as mix, asset_momentum_20261106 as rotation
from research.fixed_mix_forward_20261124 import interval


def reconcile_known_dividend():
    """Apply the one verified gross dividend to continuous NAV, leaving source ledgers intact."""
    dividends = pd.read_csv(OUT/'verified-cash-dividend-sensitivity.csv').set_index('mode')
    check = pd.read_csv(OUT/'three-forward-accounts.csv').set_index('scheme')
    plans = [
        ('original', '原股票模型', 'asset-momentum-20261106', 0, 'account-0-equity.csv'),
        ('R57', '固定60/40', 'gold-diversification-20261106', 3, 'fixed-mix-equity.csv'),
        ('R59', '股票黄金轮换', 'asset-momentum-20261106', 1, 'account-1-equity.csv'),
    ]
    rows = []
    for code, name, source, trial, filename in plans:
        old = pd.read_csv(OUT.parent/source/f'trial{trial}-continuous-equity.csv').set_index('date').equity
        new = pd.read_csv(OUT/filename).set_index('date').nav
        assert old.index[-1] == '2026-10-29' and new.index[0] == '2026-10-30'
        assert np.isclose(old.iloc[-1] * (1 + pd.read_csv(OUT/filename)['return'].iloc[0]), new.iloc[0])
        nav = pd.concat([old, new])
        assert nav.index.is_unique and nav.index.is_monotonic_increasing
        div = dividends.loc[code]
        assert nav.index[-1] == div.enddate and not div.reinvested
        cash_adjusted = nav + (nav.index >= '2026-11-06') * div.gross_cash_dividend
        for tag, series in [('price', nav), ('known_gross_dividend', cash_adjusted)]:
            def period(first):
                marks = series.loc[first:]
                return marks.iloc[-1] / marks.iloc[0] - 1, (1 - marks / marks.cummax()).max()
            ytd = period('2025-12-31')
            forward = period('2026-11-06')
            if tag == 'price':
                np.testing.assert_allclose([*ytd, *forward], check.loc[name, [
                    'ytd_return', 'ytd_drawdown', 'forward_return', 'forward_drawdown'
                ]].astype(float), rtol=0, atol=1e-10)
            else:
                np.testing.assert_allclose(forward, [div.fwd_cumulative, div.fwd_maxdd], rtol=0, atol=1e-10)
            rows.append(dict(account=name, ledger=tag, nav=series.iloc[-1], ytd_net=ytd[0],
                             ytd_maxdd=ytd[1], after_freeze_net=forward[0], after_freeze_maxdd=forward[1]))
    pd.DataFrame(rows).to_csv(OUT/'continuous-dividend-reconciliation.csv', index=False, encoding='utf-8-sig')


def main():
    meta, arrays, dates, _, start, _ = build_inputs()
    base_day = int(np.searchsorted(dates, '2026-11-06'))
    assert dates[base_day] == '2026-11-06'
    plans = [('原股票模型', rotation, 0), ('固定60/40', mix, 3), ('股票黄金轮换', rotation, 1)]
    rows = []; summaries = []
    for name, module, idx in plans:
        z = module.execute(arrays, module.configurations()[idx],start,record=True)
        returns, equity, transactions = z[0], z[1], z[5]
        assert not (transactions[:,0] > base_day).any()
        initial_nav = equity[base_day-start]; final_nav = equity[-1]; pnl = 0.
        for sid, units, mark in zip(*z[6:9]):
            if sid < 0: continue
            history = arrays['close'][:base_day+1,sid]; finite = np.flatnonzero(np.isfinite(history) & (history>0)); assert len(history)-finite[-1]<=60
            start_value = float(units) * float(history[finite[-1]])
            end_value = float(units) * float(mark)
            pnl += end_value-start_value
            rows.append({'scheme':name,'symbol':meta['symbols'][sid],'asset':'黄金' if sid==arrays['gold_index'] else '股票','value_1106':start_value,'value_1123':end_value,'starting_weight':start_value/initial_nav,'contribution':(end_value-start_value)/initial_nav})
        np.testing.assert_allclose(pnl, final_nav-initial_nav, atol=1e-5,rtol=0)
        mask = dates[start:]>='2026-01-01'
        ytd = interval(returns[mask]); post=interval(returns[base_day-start+1:]); history=interval(returns)
        summaries.append({'scheme':name,'forward_days':post['days'],'forward_return':post['return'],'forward_drawdown':post['drawdown_magnitude'],'ytd_return':ytd['return'],'ytd_drawdown':ytd['drawdown_magnitude'],'continuous_drawdown_since2018':history['drawdown_magnitude'],'post_freeze_trades':0,'nov06_nav':initial_nav,'nov23_nav':final_nav})
    df=pd.DataFrame(rows);df.to_csv(OUT/'after-freeze-contributions.csv',index=False,encoding='utf-8-sig')
    print(df.groupby(['scheme','asset']).contribution.sum());print(pd.DataFrame(summaries).to_string(index=False));pd.DataFrame(summaries).to_csv(OUT/'three-forward-accounts.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':main()
