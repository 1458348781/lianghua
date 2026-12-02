import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from research.fast_proxy import FastProxy
from research.eval_fast import evaluate


class FastProxyTests(unittest.TestCase):
    def fixture(self):
        calendar = pd.bdate_range('2022-01-03', periods=25).strftime('%Y-%m-%d').tolist()
        rows=[]
        for index, symbol in [(0,'000001.SZ'),(7,'000002.SZ')]:
            row=dict(symbol=symbol,t2_date=calendar[index],corporate_action=False,eligible_strict=False,
                     open_gap=2.,pct_chg_t1=0.,amount_pct60=.7,close_t1=10.,close=10.,
                     atr20_pct=.3,high_t1=10.,open_t2=10.,observed_high_t2=11.,observed_close_t2=4.)
            for day in range(1,11):
                row.update({f'path_date_d{day}':calendar[index+day], f'path_open_d{day}':4.,
                            f'path_high_d{day}':4.2,f'path_low_d{day}':3.8,
                            f'path_close_d{day}':4.,f'path_volume_d{day}':10000.})
            rows.append(row)
        return pd.DataFrame(rows),calendar

    def test_reference_trades_and_curve_identical(self):
        events,calendar=self.fixture()
        params={'stop_atr_k':3.,'hold_days':5,'max_positions':1}
        fast=FastProxy(events,calendar);fast.prepare([2.4],[3.])
        expected=evaluate(events,params,calendar,diagnostic=True)
        actual=fast.run(params,diagnostic=True,equity_floor=None)
        self.assertEqual(expected['trades'],actual['trades'])
        self.assertEqual(expected['equity_curve'],actual['equity_curve'])

    def test_floor_prevents_new_entries_and_marks_bankruptcy(self):
        events,calendar=self.fixture()
        fast=FastProxy(events,calendar);fast.prepare([2.4],[3.])
        result=fast.run({'stop_atr_k':3.,'hold_days':5,'max_positions':1},diagnostic=True)
        self.assertTrue(result['bankrupt'])
        self.assertEqual(sum(t['side']=='buy' for t in result['trades']),1)
        self.assertIn('n',result['distribution'])
        self.assertIn('position_utilization',result['frequency'])


if __name__=='__main__':
    unittest.main()
