from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.common import code_version, config, digest, read_json
from research.eval_fast import evaluate, select_events
from research.ledger import Ledger, behavior_hash
from research.minute_eval import execution_parameters, evaluate_minute
from research.robust import score_result
from research.search import expand_stage_b, sample_params, validate_space
from research.validate import conservative_capacity_passed, gate_outcomes, screening_evidence, validate_candidate
import research.search as search_module
from quant_platform.execution import Position, dynamic_stop_price, process_intraday_events
from quant_platform.strategy import DivergenceStrategy


class ResearchRepairTests(unittest.TestCase):
    def test_synthetic_action_preserves_cost_basis_and_round_trip(self):
        from quant_platform.metrics import closed_positions
        trades = [dict(symbol='A', side='buy', quantity=100, price=100, amount=10000),
                  dict(symbol='A', side='corporate_action', quantity=100, price=0, amount=0),
                  dict(symbol='A', side='sell', quantity=200, price=50, amount=10000)]
        closed = closed_positions(trades)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]['pnl'], 0)

    def setUp(self):
        self.space = read_json(ROOT / 'research' / 'params_v2.yaml')
        self.bounds = read_json(ROOT / 'research' / 'factor_bounds_space.json')

    def test_g3_not_blocked_by_missing_paper(self):
        checks = {'bootstrap': True, 'dsr': True, 'pbo': True, 'prospective_oos': False}
        self.assertEqual(gate_outcomes(checks, True, {'passed': False}), (True, False))
        self.assertEqual(gate_outcomes(checks, True, {'passed': True}), (True, True))
        self.assertEqual(gate_outcomes(checks, False, {'passed': True}), (True, False))

    def test_dsr_uses_stage_a_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / 'trials.sqlite')
            rng = np.random.default_rng(7)
            for i in range(3):
                curve = [{'trade_date': str(day.date()), 'daily_return': float(x)} for day, x in zip(pd.bdate_range('2020-01-01', periods=160), rng.normal(.001, .01, 160))]
                result = {'metrics': {'sharpe': i + .5}, 'equity_curve': curve, 'trades': [{'symbol': str(i), 'side': 'buy'}]}
                artifact = Path(tmp) / f'{i}.json'
                artifact.write_text(json.dumps(result), encoding='utf8')
                ledger.record({'x': i}, 'dev', 'A', 'data', digest(config()), result, artifact=artifact)
            scope = screening_evidence(ledger, 'data')
            self.assertEqual(scope['n'], 3)
            self.assertEqual(len(scope['sharpes']), 3)
            self.assertIsNotNone(scope['pbo'])
            (Path(tmp) / '1.json').unlink()
            scope = screening_evidence(ledger, 'data')
            self.assertIsNone(scope['pbo'])
            self.assertTrue(scope['missing_artifacts'])

    def test_candidate_dsr_uses_all_stage_a_trials(self):
        result = {'equity_curve': [{'daily_return': .01}] * 150, 'trades': [], 'metrics': {'sharpe': 1}}
        screening = {'n': 6561, 'sharpes': [1.0] * 6561, 'pbo': {'pbo': .1}, 'missing_artifacts': [], 'reason': ''}
        run = {'metrics': {'sharpe': 1, 'annual_return': .1}}
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / 'ledger.sqlite')
            with patch('research.validate.select_split', return_value=pd.DataFrame()), patch('research.validate.evaluate_minute', return_value=run), patch('research.validate.event_outcomes', return_value=pd.DataFrame({'net_return': []})), patch('research.validate.sensitivity', return_value={'x': {'passed': True}}), patch('research.validate.block_bootstrap_sharpe', return_value=np.array([1.])), patch('research.validate.dsr', side_effect=lambda returns, sharpes, n: n / 10000):
                report = validate_candidate(result, [], ledger, pd.DataFrame(), {'data_version': 'v1'}, {}, {}, screening=screening, run_minute_random=False)
        self.assertEqual(report['screening_effective_trials'], 6561)
        self.assertEqual(report['dsr_unconditional'], .6561)
        self.assertEqual(report['screening_coverage'], 0)

    def test_partial_not_in_stage_a(self):
        self.assertNotIn('partial_atr_k', self.space['space'])
        choices = validate_space(self.space, ['amount_pct60'], self.bounds)
        parents = list(sample_params(self.space, 5, 123, choices))
        self.assertTrue(parents)
        self.assertTrue(all('partial_atr_k' not in p for p in parents))
        self.assertEqual([p['partial_atr_k'] for p, _ in expand_stage_b([(parents[0], 'x')], self.space['stage_b_expansion'])], [1, 2, 3])

    def test_search_rejects_replication_profile(self):
        process = subprocess.run([sys.executable, str(ROOT / 'research' / 'search.py'), '--events', 'missing', '--space', str(ROOT / 'research' / 'params_replication.yaml')], capture_output=True, text=True, encoding='utf8', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        self.assertNotEqual(process.returncode, 0)
        self.assertIn('研究 profile', process.stderr)

    def test_factor_bounds_flow_into_search(self):
        space = dict(self.space)
        space['space'] = {key: value for key, value in self.space['space'].items() if key != 'amount_pct60_min'}
        settings = {**config(), 'decisions': {**config()['decisions'], 'search_space_digest': digest(space)}}
        with patch('research.search.config', return_value=settings):
            choices = validate_space(space, ['board_count'], self.bounds)
        params = next(sample_params(space, 1, 12, choices))
        self.assertIn(params['factor_bounds']['board_count'], [[1, 2], [3, 99]])
        rows = pd.DataFrame([dict(symbol='A', board_count=1), dict(symbol='B', board_count=3)]).assign(corporate_action=False, eligible_strict=True, open_gap=2, pct_chg_t1=0, amount_pct60=.7, close_t1=10, close=10)
        a = select_events(rows, {'factor_bounds': {'board_count': [1, 2]}})
        b = select_events(rows, {'factor_bounds': {'board_count': [3, 99]}})
        self.assertNotEqual(a.symbol.tolist(), b.symbol.tolist())
        self.assertNotEqual(behavior_hash([{'symbol': a.symbol.iloc[0], 'side': 'buy'}]), behavior_hash([{'symbol': b.symbol.iloc[0], 'side': 'buy'}]))

    def test_diagnostic_selection_does_not_relax_formal_selection(self):
        rows = pd.DataFrame([dict(symbol='A', eligible_strict=False, corporate_action=False),
                             dict(symbol='B', eligible_strict=False, corporate_action=True)]).assign(
                                 open_gap=2, pct_chg_t1=0, amount_pct60=.7, close_t1=10, close=10)
        self.assertTrue(select_events(rows, {}).empty)
        self.assertEqual(select_events(rows, {}, diagnostic=True).symbol.tolist(), ['A'])

    def test_exploratory_evaluation_explicitly_uses_diagnostic_mode(self):
        with patch('research.eval_fast.event_outcomes', return_value=pd.DataFrame(columns=['t2_date'])) as outcomes:
            evaluate(pd.DataFrame(), {}, ['2022-01-04'], diagnostic=True)
        self.assertTrue(outcomes.call_args.kwargs['diagnostic'])

    def test_stage_a_to_b_carries_frozen_factor_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = {'data_version': 'test', 'calendar': []}
            (path / 'gates.json').write_text(json.dumps({'G1': {'evidence': {'selected': ['amount_pct60', 'board_count', 'days_since_last_limit_up']}}}), encoding='utf8')
            (path / 'feasibility.json').write_text(json.dumps({'data_version': 'test', 'config_version': digest(config()), 'code_version': code_version(), 'trade_count_threshold': 160, 'scenarios': {'3': {'completed_positions': 160}}}), encoding='utf8')
            out_a, out_b, ledger = path / 'a', path / 'b', path / 'ledger.sqlite'
            def fake_result(events, params, *args, **kwargs):
                return {'engine': 'event_proxy', 'metrics': {'sharpe': 1}, 'equity_curve': [], 'trades': [{'symbol': json.dumps(params.get('factor_bounds', {}), sort_keys=True), 'side': 'buy', 'quantity': 100, 'price': 10}]}
            def fake_minute(events, params, *args, **kwargs):
                return {**fake_result(events, params), 'engine': 'minute'}
            score = (1.0, {'constraints_ok': True, 'calibration_ok': True})
            common = ['search.py', '--events', str(path), '--ledger', str(ledger)]
            with patch.object(search_module, 'read_events', return_value=(pd.DataFrame(), manifest)), patch.object(search_module, 'require_gates'), patch.object(search_module, 'select_split', return_value=pd.DataFrame()), patch.object(search_module, 'evaluate', side_effect=fake_result), patch.object(search_module, 'evaluate_minute', side_effect=fake_minute), patch.object(search_module, 'score_result', return_value=score):
                with patch.object(sys, 'argv', common + ['--out', str(out_a), '--trials', '4']):
                    search_module.main()
                a = pd.read_csv(out_a / 'trials.csv')
                self.assertTrue(all('factor_bounds' in json.loads(value) for value in a['params']))
                parents = a['behavior_hash'].nunique()
                with patch.object(sys, 'argv', common + ['--engine', 'minute', '--candidates', str(out_a / 'trials.csv'), '--out', str(out_b)]):
                    search_module.main()
                b = pd.read_csv(out_b / 'trials.csv')
                self.assertEqual(len(b), parents * 3)
                self.assertEqual({json.loads(p)['partial_atr_k'] for p in b['params']}, {1, 2, 3})

    def test_structural_params_do_not_require_g1(self):
        self.assertTrue(validate_space(self.space, ['amount_pct60'], self.bounds))
        bad = {**self.space, 'space': {**self.space['space'], 'unregistered': [1]}}
        with self.assertRaises(ValueError):
            validate_space(bad, ['amount_pct60'], self.bounds)

    def test_tie_break_independent_of_input_order(self):
        rows = pd.DataFrame([{'symbol': s, 't2_date': '2023-01-02', 'proxy_exit_date': '2023-01-03', 'proxy_entry_price': 10, 'proxy_exit_price': 11, 'observed_close_t2': 10, **{f'path_date_d{d}': None for d in range(1, 11)}, **{f'path_close_d{d}': None for d in range(1, 11)}} for s in ['000001.SZ', '000002.SZ', '600001.SH']])
        with patch('research.eval_fast.event_outcomes', side_effect=lambda events, params, cost: events):
            a = evaluate(rows, {'max_positions': 1}, ['2023-01-02', '2023-01-03'])
            b = evaluate(rows.iloc[::-1], {'max_positions': 1}, ['2023-01-02', '2023-01-03'])
        self.assertEqual(a['trades'], b['trades'])

    def test_nan_atr_skipped_not_corrupted(self):
        strategy = DivergenceStrategy(stop_atr_k=1)
        state = {'cooldown_until_index': -1, 'peak_equity': 10000}
        rows = [dict(symbol='000001.SZ', trade_time='2026-01-06 10:00:00', open=10.2, high=10.6, low=10.2, close=10.5)]
        candidates = {'000001.SZ': {'previous_row': {'close': 10, 'high': 10.1}, 'atr20_pct': float('nan')}}
        trades, positions = [], {}
        cash = process_intraday_events(rows, candidates, positions, trades, '2026-01-06', {}, strategy, strategy.params, {'2026-01-06': 0}, 0, state, 5, 1, 10000, 0, 0, 0)
        self.assertEqual((cash, trades, positions, state['skipped_bad_atr']), (10000, [], {}, 1))
        stop, _, _ = dynamic_stop_price(Position('A', '2026-01-05', '', 10, 1000, 100, stop_fraction=float('nan')), {'stop_loss': -.02}, 10)
        self.assertAlmostEqual(stop, 9.8)

    def test_unknown_strategy_param_rejected(self):
        with self.assertRaises(ValueError):
            execution_parameters({'profit_protect_trigger': .1})
        params = execution_parameters({'stop_atr_k': 2})
        self.assertEqual(params['stop_atr_k'], 2)
        self.assertEqual(params['profit_protect_trigger'], 0)

    def test_minute_records_parameters_actually_used(self):
        seen = []
        def execute(*args):
            seen.append(args[7].copy())
            return args[13]
        with patch('research.minute_eval.select_events', return_value=pd.DataFrame()), patch('research.minute_eval.process_intraday_events', side_effect=execute):
            result = evaluate_minute(pd.DataFrame(), {'stop_atr_k': 2, 'max_positions': 2}, {'calendar': ['2023-01-03', '2023-01-04'], 'data_version': 'v1', 'root': '.'}, 'valid')
        self.assertTrue(seen)
        self.assertEqual(seen[0], result['execution_parameters'])
        self.assertEqual(digest(seen[0]), result['execution_parameters_hash'])

    def test_partial_variants_can_change_execution(self):
        outcomes = []
        for k in [1, 3]:
            strategy = DivergenceStrategy(partial_atr_k=k, profit_protect_trigger=0, stop_loss=-.02)
            positions = {'000001.SZ': Position('000001.SZ', '2026-01-05', '', 10, 3000, 300, atr20_pct=.04)}
            rows = [dict(symbol='000001.SZ', trade_time='2026-01-06 10:00:00', open=10.2, high=10.5, low=10.1, close=10.4)]
            trades = []
            process_intraday_events(rows, {}, positions, trades, '2026-01-06', {}, strategy, strategy.params, {'2026-01-05': 0, '2026-01-06': 1}, 1, {'peak_equity': 3000}, 5, 1, 0, 0, 0, 0)
            outcomes.append(behavior_hash(trades))
        self.assertNotEqual(*outcomes)

    def test_capacity_uses_most_conservative_scenario(self):
        scenarios = [{'multiple': 3, 'impact_coefficient': .2, 'metrics': {'annual_return': .1}}, {'multiple': 3, 'impact_coefficient': .5, 'metrics': {'annual_return': -.01}}]
        self.assertFalse(conservative_capacity_passed(scenarios))
        scenarios[-1]['metrics']['annual_return'] = .01
        self.assertTrue(conservative_capacity_passed(scenarios))

    def test_constraints_and_calibration_split(self):
        curve = [{'trade_date': str(day.date()), 'daily_return': .001} for day in pd.bdate_range('2023-01-02', periods=200)]
        trades = []
        for _ in range(160):
            trades.extend([dict(symbol='A', side='buy', quantity=100, price=10, trade_date='2023-01-02'), dict(symbol='A', side='sell', quantity=100, price=11, trade_date='2023-01-03')])
        result = {'engine': 'event_proxy', 'equity_curve': curve, 'trades': trades, 'metrics': {'trade_count': 160, 'max_drawdown': 0, 'worst_trade_return': .1}}
        _, diagnostics = score_result(result, {'metrics': {'annual_return': .1}}, 7, False)
        self.assertTrue(diagnostics['constraints_ok'])
        self.assertFalse(diagnostics['calibration_ok'])
        self.assertEqual(diagnostics['trade_count_threshold'], 160)


if __name__ == '__main__':
    unittest.main()
