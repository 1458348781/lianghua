from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import pandas as pd

from quant_platform.price_limits import limit_ratio, limit_price, locked_bar
from quant_platform.execution import Position, dynamic_stop_price, process_intraday_events
from quant_platform.strategy import DivergenceStrategy
from quant_platform.metrics import calculate_metrics
from quant_platform.storage import MarketDatabase
from quant_platform.data_sources import SampleSource
from research.build_event_table import build_events
from research.common import require_gates
from research.factor_stats import bh_fdr
from research.ledger import Ledger, canonical_params
from research.reproduce_baseline import compare
from research.robust import block_bootstrap_sharpe
from research.validate import pbo, validate_paper


def daily_frame(st_known=False):
    dates = pd.bdate_range('2020-01-01', periods=90)
    close = np.full(90, 10.0)
    close[65:] = 11.0
    close[66] = 10.9
    previous = np.r_[10.0, close[:-1]]
    data = pd.DataFrame(dict(symbol='000001.SZ', trade_date=dates, open=close, high=close + .1, low=close - .2, close=close, pre_close=previous, volume=100.0, amount=1000.0, adj_factor=1.0, pct_chg=(close / previous - 1) * 100))
    data.loc[65, ['open', 'high', 'low', 'close']] = [10.1, 11, 10.1, 11]
    data.loc[67, ['open', 'high', 'low', 'close']] = [11.1, 11.6, 11, 11]
    if st_known:
        data['is_st'] = 0
    return data


class EventTests(unittest.TestCase):
    def test_unknown_st_is_not_assumed_non_st(self):
        events, _ = build_events(daily_frame(), '2020-01-01', '2020-12-31', 'v1')
        self.assertGreater(len(events), 0)
        self.assertFalse(events['eligible_strict'].any())
        self.assertTrue(events['is_st_t'].isna().all())

    def test_unfilled_event_retained_and_labeled(self):
        data = daily_frame(True)
        data.loc[67, 'high'] = 11.2
        events, _ = build_events(data, '2020-01-01', '2020-12-31', 'v1')
        event = events.iloc[0]
        self.assertFalse(event['filled_proxy'])
        self.assertIsNone(event['filled'])
        self.assertTrue(event['eligible_strict'])
        self.assertIn('path_low_d10', event)
        self.assertIsNotNone(event['label_end_date'])

    def test_future_prices_do_not_change_factor_features(self):
        data = daily_frame(True)
        events, _ = build_events(data, '2020-01-01', '2020-12-31', 'v1')
        data.loc[70, ['close', 'high']] = [12, 12.5]
        changed, _ = build_events(data, '2020-01-01', '2020-12-31', 'v1')
        first = events.iloc[0]
        second = changed[changed['t_date'] == first['t_date']].iloc[0]
        for col in ['amount_pct60', 'atr20_pct', 'board_count', 'volume_ratio5', 'open_gap', 'mkt_ret20']:
            self.assertAlmostEqual(first[col], second[col])
        self.assertNotEqual(first['ret_high_d3'], second['ret_high_d3'])


class StatisticalTests(unittest.TestCase):
    def test_bh_multiple_testing(self):
        np.testing.assert_allclose(bh_fdr([.01, .04, .2]), [.03, .06, .2])

    def test_bootstrap_is_seeded(self):
        r = np.random.default_rng(4).normal(.0003, .01, 252)
        np.testing.assert_array_equal(block_bootstrap_sharpe(r, 20, 5, 7), block_bootstrap_sharpe(r, 20, 5, 7))

    def test_pbo_uses_252_splits_and_distinguishes_stable_winner(self):
        rng = np.random.default_rng(3)
        matrix = np.column_stack([rng.normal(.005, .001, 200), rng.normal(-.001, .001, 200)])
        result = pbo(matrix)
        self.assertEqual(result['splits'], 252)
        self.assertEqual(result['pbo'], 0)

    def test_missing_paper_never_passes_oos(self):
        self.assertFalse(validate_paper(None, {}, 1)['passed'])

    def test_summary_cannot_pass_baseline(self):
        report = compare({'metrics': {'win_rate': .728}}, {'metrics': {'win_rate': .728}})
        self.assertFalse(report['passed'])

    def test_missing_gates_block_search(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            require_gates(tmp, ['G0', 'G0.5'], 'v1')

    def test_robust_score_needs_full_curve(self):
        from optimize_divergence2_params import score_metrics
        with self.assertRaises(ValueError):
            score_metrics({}, 60, score_mode='robust_v2')

    def test_short_period_has_no_annualized_return(self):
        metrics = calculate_metrics([dict(total_value=101, daily_return=.01)] * 44, [])
        self.assertIsNone(metrics['annual_return'])
        self.assertFalse(metrics['annualization_valid'])


class ExecutionPolicyTests(unittest.TestCase):
    def test_historical_chinext_limit_transition(self):
        self.assertEqual(limit_ratio('300001.SZ', '2020-08-21'), .1)
        self.assertEqual(limit_ratio('300001.SZ', '2020-08-24'), .2)
        self.assertEqual(limit_price(10.05, .1), 11.06)

    def test_locked_limit_bar_is_not_fillable(self):
        row = dict(symbol='000001.SZ', trade_time='2026-01-06 10:00:00', high=11, low=11, close=11)
        self.assertTrue(locked_bar(row, 10, 'buy'))
        self.assertFalse(locked_bar(row, 10, 'sell'))
        row.update(high=9, low=9, close=9)
        self.assertTrue(locked_bar(row, 10, 'sell'))

    def test_atr_stop_is_frozen_per_position(self):
        position = Position('A', '2026-01-01', '', 10, 1000, 100, stop_fraction=.06)
        params = dict(DivergenceStrategy().params, profit_protect_trigger=0)
        stop, _, _ = dynamic_stop_price(position, params, 10)
        self.assertAlmostEqual(stop, 9.4)

    def test_snapshot_filters_do_not_remove_historical_st_or_delisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = MarketDatabase(Path(tmp) / 'market.sqlite')
            db.upsert_basic([dict(symbol='000001.SZ', name='退市ST测试', status='0', is_st=1, float_mv=999999999999)])
            db.upsert_daily(SampleSource().fetch_daily('000001.SZ', '2020-01-01', '2020-12-31'))
            self.assertEqual(db.list_backtest_symbols('2020-01-01', '2020-12-31')[0]['symbol'], '000001.SZ')


class LedgerTests(unittest.TestCase):
    def test_disabled_branches_have_same_parameter_identity(self):
        a = canonical_params(dict(trailing_stop_trigger=0, trailing_stop_drawdown=.1))
        b = canonical_params(dict(trailing_stop_trigger=0, trailing_stop_drawdown=.2))
        self.assertEqual(a, b)

    def test_behavior_equivalent_trials_count_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / 'ledger.sqlite')
            result = {'metrics': {}, 'trades': [dict(symbol='A', side='buy', trade_date='2023-01-01', quantity=100, price=10)]}
            ledger.record({'x': 1}, 'valid', 'B', 'data1', 'config1', result)
            ledger.record({'x': 2}, 'valid', 'B', 'data1', 'config1', result)
            self.assertEqual(ledger.effective_trials('valid', 'B', 'data1'), 1)
            ledger.record({'x': 1}, 'test', 'B', 'data1', 'config1', result)
            ledger.record({'x': 2}, 'test', 'B', 'data1', 'config1', result)
            self.assertEqual(ledger.rows('test')[-1]['n_used_on_test'], 2)


if __name__ == '__main__':
    unittest.main()
