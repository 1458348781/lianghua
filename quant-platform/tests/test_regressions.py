from __future__ import annotations

import json
import sys
import tempfile
import unittest
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT.parent / 'deep_learing'))

from quant_platform.metrics import calculate_metrics, monthly_returns, equity_with_drawdown
from quant_platform.execution import Position, process_intraday_events, dynamic_stop_price
from quant_platform.minute_backtest import DivergenceMinuteBacktestEngine
from quant_platform.strategy import DivergenceStrategy
from quant_platform.candidate_features import setup_feature_ok
from quant_platform import position_store
from quant_platform.storage import MarketDatabase
from quant_platform.minute_data import require_coverage
from feature_utils import extract_features


def append_record(path, number):
    with position_store.transaction(Path(path)):
        data = position_store.load(Path(path))
        data['closed_positions'].append({'number': number})
        position_store.save(Path(path), data)


def bar(symbol, time, open_=10.2, high=10.6, low=10.2, close=10.5):
    return dict(symbol=symbol, trade_time='2026-01-06 ' + time, open=open_, high=high, low=low, close=close)


class MetricsTests(unittest.TestCase):
    def test_fees_turn_small_price_gain_into_loss(self):
        trades = [dict(symbol='A', side='buy', quantity=100, price=10, commission=1), dict(symbol='A', side='sell', quantity=100, price=10.001, commission=1)]
        metrics = calculate_metrics([dict(total_value=1000, daily_return=0)], trades)
        self.assertEqual(metrics['win_rate'], 0)
        self.assertLess(metrics['avg_trade_return'], 0)

    def test_partial_exits_count_as_one_position(self):
        trades = [dict(symbol='A', side='buy', quantity=200, price=10), dict(symbol='A', side='sell', quantity=100, price=12), dict(symbol='A', side='sell', quantity=100, price=7)]
        metrics = calculate_metrics([dict(total_value=1900, daily_return=-.05)], trades)
        self.assertEqual(metrics['trade_count'], 1)
        self.assertEqual(metrics['order_count'], 3)
        self.assertEqual(metrics['win_rate'], 0)
        self.assertAlmostEqual(metrics['avg_trade_return'], -.05)

    def test_month_boundary_and_single_day_month(self):
        curve = [dict(trade_date='2026-01-30', total_value=100, daily_return=0), dict(trade_date='2026-02-02', total_value=110, daily_return=.1)]
        self.assertEqual(len(monthly_returns(curve)), 2)
        self.assertAlmostEqual(monthly_returns(curve)[1]['return'], .1)

    def test_first_day_loss_is_in_return_and_drawdown(self):
        curve = [dict(total_value=99, daily_return=-.01)]
        metrics = calculate_metrics(curve, [])
        self.assertAlmostEqual(metrics['cumulative_return'], -.01)
        self.assertAlmostEqual(metrics['max_drawdown'], -.01)
        self.assertAlmostEqual(equity_with_drawdown(curve)[0]['net_value'], .99)


class ExecutionTests(unittest.TestCase):
    def test_no_stop_structure_keeps_position_through_intraday_drop(self):
        rows=[bar('A','10:00:00',8,8,7,7)]
        _,with_stop=self.run_events(rows,{'A':Position('A','2026-01-05','',10,1000,100)})
        positions={'A':Position('A','2026-01-05','',10,1000,100)}
        _,without_stop=self.run_events(rows,positions,params={'research_disable_stop':True})
        self.assertEqual(len(with_stop),1)
        self.assertEqual(without_stop,[])
        self.assertIn('A',positions)

    def test_research_open_entry_does_not_require_breakout(self):
        rows=[bar('000001.SZ','09:31:00',10.2,10.3,10.15,10.25)]
        candidate={'000001.SZ':{'previous_row':{'close':10,'high':10.5}}}
        _,baseline=self.run_events(rows,{},candidate,cash=10000)
        _,opened=self.run_events(rows,{},candidate,params={'research_entry_mode':'open'},cash=10000)
        self.assertEqual(baseline,[])
        self.assertEqual(len(opened),1)
        self.assertEqual(opened[0]['price'],10.2)

    def test_research_close_entry_waits_for_close(self):
        candidate={'000001.SZ':{'previous_row':{'close':10,'high':10.5}}}
        rows=[bar('000001.SZ','14:55:00'),bar('000001.SZ','15:00:00')]
        _,trades=self.run_events(rows,{},candidate,params={'research_entry_mode':'close'},cash=10000)
        self.assertEqual(len(trades),1)
        self.assertTrue(trades[0]['trade_time'].endswith('15:00:00'))

    def test_fixed_nominal_calibration_does_not_shrink_entry_with_cash(self):
        quantities=[]
        for cash in [100,1000]:
            balance,trades=self.run_events([bar('000001.SZ','10:00:00')],{},
                {'000001.SZ':{'previous_row':{'close':10,'high':10.1}}},
                params={'research_nominal_capital':10000},cash=cash)
            self.assertEqual(len(trades),1)
            quantities.append(trades[0]['quantity'])
            self.assertLess(balance,0)
        self.assertEqual(quantities[0],quantities[1])

    def run_events(self, rows, positions, candidates=None, params=None, cash=0):
        strategy = DivergenceStrategy(**(params or {}))
        trades = []
        state = {'cooldown_until_index': -1, 'peak_equity': 1000}
        result = process_intraday_events(rows, candidates or {}, positions, trades, '2026-01-06', {}, strategy, strategy.params, {'2026-01-05': 0, '2026-01-06': 1}, 1, state, 10, 1, cash, 0, 0, 0)
        return result, trades

    def test_same_minute_sell_before_buy_regardless_of_symbol_order(self):
        rows = [bar('000001.SZ', '10:00:00'), bar('600001.SH', '10:00:00', 9.7, 9.8, 9.5, 9.6)]
        for ordered in (rows, list(reversed(rows))):
            positions = {'600001.SH': Position('600001.SH', '2026-01-05', '', 10, 2000, 200)}
            _, trades = self.run_events(ordered, positions, {'000001.SZ': {'previous_row': {'close': 10, 'high': 10.1}}})
            self.assertEqual([t['side'] for t in trades], ['sell', 'buy'])
            self.assertIn('000001.SZ', positions)

    def test_entry_day_cannot_sell(self):
        pos = {'A': Position('A', '2026-01-06', '', 10, 1000, 100)}
        _, trades = self.run_events([bar('A', '10:00:00', 8, 8, 7, 7)], pos)
        self.assertEqual(trades, [])
        self.assertIn('A', pos)

    def test_gap_stop_uses_open(self):
        pos = {'A': Position('A', '2026-01-05', '', 10, 1000, 100)}
        _, trades = self.run_events([bar('A', '09:31:00', 9, 9.2, 8.8, 9)], pos)
        self.assertEqual(trades[0]['price'], 9)
        self.assertEqual(trades[0]['reason'], 'stop_open')

    def test_profit_protect_and_trailing_share_rule(self):
        pos = Position('A', '2026-01-05', '', 10, 1000, 100)
        stop, reason, _ = dynamic_stop_price(pos, DivergenceStrategy().params, 11)
        self.assertEqual(reason, 'profit_protect')
        self.assertAlmostEqual(stop, 10.2)

    def test_web_and_optimizer_use_same_execution(self):
        import optimize_divergence2_minute as optimizer
        self.assertIs(optimizer.process_intraday_events, process_intraday_events)
        rows = [bar('000001.SZ', '10:00:00')]
        candidates = {'000001.SZ': {'previous_row': {'close': 10, 'high': 10.1}}}
        expected_cash, expected_trades = self.run_events(rows, {}, candidates, cash=1000)
        engine = DivergenceMinuteBacktestEngine.__new__(DivergenceMinuteBacktestEngine)
        engine.strategy = DivergenceStrategy()
        engine.config = {'calendar_index': {'2026-01-05': 0, '2026-01-06': 1}}
        engine.symbol_names = {}
        actual = []
        cash = engine._process_intraday_events(rows, candidates, {}, actual, '2026-01-06', 1, {'cooldown_until_index': -1, 'peak_equity': 1000}, {}, 10, 1, 1000, 0, 0, 0)
        self.assertEqual(cash, expected_cash)
        self.assertEqual([{k: v for k, v in t.items() if k != 'name'} for t in actual], expected_trades)


class TurnoverAndImportTests(unittest.TestCase):
    def test_turnover_no_longer_filters_either_signal_path(self):
        strategy = DivergenceStrategy(min_turnover=99, max_turnover=100, range_min_amplitude_30=0,
                                      range_min_return_20=-1, day2_min_close_position=0,
                                      day2_max_upper_shadow=1, day2_min_close_vs_day1_close=0)
        t = dict(close=10, high=11, low=9, pre_close=10, volume=100, is_st=0)
        t1 = dict(t, pct_chg=0)
        history = [dict(t) for _ in range(35)]
        feature = dict(close=10, day1_volume_ratio=1, range_amplitude_30=.5, range_return_20=0,
                       day2_pct_chg=0, day1_volume=100, day2_volume=100,
                       day2_close_position=.5, day2_upper_shadow=.1, day2_close=10)
        with patch.object(strategy, '_is_limit_up', return_value=True), patch.object(strategy, '_is_one_price_board', return_value=False):
            for value in [0, 5, float('nan')]:
                self.assertTrue(strategy._setup_ok('000001.SZ', {**t, 'turnover': value}, t1, history))
                self.assertTrue(setup_feature_ok({**feature, 'turnover': value}, strategy.params))

    def test_incremental_daily_import_preserves_existing_turnover(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'daily'
            source.mkdir()
            db = MarketDatabase(root / 'market.sqlite')
            with db.connect() as conn:
                conn.execute("insert into stock_daily(symbol,trade_date,open,high,low,close,pre_close,volume,amount,turnover,pct_chg,source) values('000001.SZ','2026-03-13',10,11,9,10,10,100,1000,7.7,0,'existing')")
            for day, close in [('20260313', 10), ('20260316', 11)]:
                pd.DataFrame([dict(code='000001.SZ', date=day, open=10, high=11, low=9, close=close, pre_close=10, vol=100, amount=1000, pct_chg=(close / 10 - 1))]).to_parquet(source / f'{day}.parquet', index=False)
            subprocess.run([sys.executable, str(ROOT / 'scripts' / 'import_daily_parquet.py'), '--root', str(source), '--db', str(db.path), '--start-date', '2026-03-14'], check=True, capture_output=True, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
            with db.connect() as conn:
                values = [tuple(row) for row in conn.execute('select trade_date, turnover, pct_chg from stock_daily order by trade_date')]
            self.assertEqual(values[0], ('2026-03-13', 7.7, 0))
            self.assertEqual(values[1][0], '2026-03-16')
            self.assertAlmostEqual(values[1][2], 10)


class PositionTests(unittest.TestCase):
    def test_processes_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'positions.json'
            with ProcessPoolExecutor(max_workers=3) as pool:
                list(pool.map(append_record, [str(path)] * 12, range(12)))
            data = position_store.load(path)
            self.assertEqual(sorted(item['number'] for item in data['closed_positions']), list(range(12)))

    def test_import_keeps_original_json_and_rejects_stale_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'positions.json'
            original = json.dumps({'positions': [{'symbol': 'A'}]})
            path.write_text(original)
            first, stale = position_store.load(path), position_store.load(path)
            position_store.save(path, first)
            with self.assertRaises(RuntimeError):
                position_store.save(path, stale)
            self.assertEqual(path.read_text(), original)

    def test_corrupt_json_is_not_empty_portfolio(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'positions.json'
            path.write_text('{bad')
            with self.assertRaises(json.JSONDecodeError):
                position_store.load(path)


class ModelTests(unittest.TestCase):
    def test_features_ignore_entry_day_future_prices_and_volume(self):
        rows = [dict(open=10, high=11, low=9, close=10, pre_close=10, volume=100, turnover=5) for _ in range(40)]
        before = extract_features('000001.SZ', rows, 39)
        rows[-1].update(high=999, low=1, close=999, volume=999999, turnover=99)
        self.assertEqual(before, extract_features('000001.SZ', rows, 39))

    def test_split_keeps_dates_together_and_purges_labels(self):
        import pandas as pd
        from validation import split_by_date
        dates = pd.bdate_range('2026-01-01', periods=25).strftime('%Y-%m-%d')
        data = pd.DataFrame([dict(trade_date=dates[i], label_end_date=dates[i+3]) for i in range(22) for _ in range(2)])
        train, test = split_by_date(data)
        self.assertLess(train['label_end_date'].max(), test['trade_date'].min())
        self.assertFalse(set(train['trade_date']) & set(test['trade_date']))


class IntegrationTests(unittest.TestCase):
    def test_coverage_rejects_partially_missing_symbols(self):
        with self.assertRaisesRegex(ValueError, '分钟数据'):
            require_coverage([bar('A', '10:00:00')], ['A', 'B'], '2026-01-06')

    def test_recent_query_retains_each_symbols_last_rows_in_order(self):
        from quant_platform.data_sources import SampleSource
        with tempfile.TemporaryDirectory() as tmp:
            db = MarketDatabase(Path(tmp) / 'market.sqlite')
            for symbol in ['000001.SZ', '600001.SH']:
                db.upsert_daily(SampleSource().fetch_daily(symbol, '2026-01-01', '2026-01-31'))
            history = db.query_recent_before(['000001.SZ', '600001.SH'], '2026-01-20', 5)
            self.assertEqual(set(history), {'000001.SZ', '600001.SH'})
            for rows in history.values():
                self.assertEqual(len(rows), 5)
                self.assertEqual([r['trade_date'] for r in rows], sorted(r['trade_date'] for r in rows))
                self.assertLess(rows[-1]['trade_date'], '2026-01-20')

    def test_realtime_profit_protection_persists_peak(self):
        import wechat_signal_alert as alerts
        db = unittest.mock.Mock()
        db.get_calendar.return_value = ['2026-01-05', '2026-01-06']
        position = dict(entry_price=10, entry_date='2026-01-05', high_watermark=11)
        quote = dict(price=10.1, open=10.5, high=10.7, low=10.1, pre_close=10.5, quote_time='10:00:00')
        result = alerts.strategy_exit_alerts('000001.SZ', position, quote, '2026-01-06', db, {}, 0)
        self.assertEqual(result[0][0], 'profit_protect')
        self.assertEqual(position['high_watermark'], 11)

    def test_cross_year_account_holds_position_instead_of_resetting(self):
        import optimize_divergence2_minute as optimizer
        daily1 = dict(trade_date='2025-12-31', close=10.5, volume=100)
        daily2 = dict(trade_date='2026-01-05', close=9, volume=100)
        data = optimizer.YearData('continuous', '2025-12-31', '2026-01-05', ['000001.SZ'], {'000001.SZ': [daily1, daily2]}, ['2025-12-31', '2026-01-05'])
        candidates = {'2025-12-31': {'000001.SZ': {'previous_row': {'close': 10, 'high': 10.1}}}}
        def minutes(args, year, day, symbols):
            row = bar('000001.SZ', '09:31:00') if year == '2025' else bar('000001.SZ', '09:31:00', 9, 9.2, 8.8, 9)
            row['trade_time'] = day + ' 09:31:00'
            return [row]
        with tempfile.TemporaryDirectory() as tmp, patch.object(optimizer, 'build_candidates_by_date', return_value=candidates), patch.object(optimizer, 'query_minutes', side_effect=minutes), patch.object(optimizer, 'require_coverage'):
            result = optimizer.run_year_minute_backtest(data, DivergenceStrategy().params, {'initial_cash': 2000, 'minute_parquet_root': tmp})
        self.assertEqual([t['side'] for t in result['trades']], ['buy', 'sell'])
        self.assertEqual(result['metrics']['trade_count'], 1)
        self.assertLess(result['metrics']['cumulative_return'], 0)

    def test_http_strategy_and_position_endpoints(self):
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        with tempfile.TemporaryDirectory() as tmp:
            db = MarketDatabase(Path(tmp) / 'market.sqlite')
            with patch('quant_platform.storage.MarketDatabase', return_value=db):
                from quant_platform import server
            with patch.object(server.ApiHandler, 'db', db), patch.object(server, 'POSITION_FILE', Path(tmp) / 'positions.json'):
                httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.ApiHandler)
                thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                thread.start()
                base = 'http://127.0.0.1:' + str(httpd.server_port)
                try:
                    with urllib.request.urlopen(base + '/api/strategies') as response:
                        catalog = json.load(response)
                    default = next(s for s in catalog['strategies'] if s['name'] == 'divergence_tactic')
                    self.assertEqual(default['params'], DivergenceStrategy().params)
                    body = json.dumps(dict(symbol='000001.SZ', entry_price=10, quantity=100)).encode()
                    request = urllib.request.Request(base + '/api/positions', data=body, headers={'Content-Type': 'application/json'})
                    with patch.object(server, 'fetch_sina_realtime', return_value={}):
                        with urllib.request.urlopen(request) as response:
                            positions = json.load(response)
                    self.assertEqual(positions['positions'][0]['symbol'], '000001.SZ')
                finally:
                    httpd.shutdown()
                    thread.join()
                    httpd.server_close()


if __name__ == '__main__':
    unittest.main()
