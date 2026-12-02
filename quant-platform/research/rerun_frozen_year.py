"""Repeat frozen 2023 comparison with explicit synthetic reinvestment accounting."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.common import read_events, read_json, select_split, write_json, code_version
from research.minute_eval import evaluate_minute

root = Path('reports/exploration-20261029')
out = root / 'comparison-year-adjusted'
frozen = read_json(root / 'comparison/frozen.json')
events, manifest = read_events(root / 'events')
sample = select_split(events, 'valid')
rows = []
for i, candidate in enumerate(frozen['candidates'], 1):
    row = {'number': i, 'dev_trial_id': candidate['trial_id'], 'params': candidate['params']}
    try:
        result = evaluate_minute(sample, candidate['params'], manifest, 'valid', diagnostic=True)
        result.update(diagnostic=True, universe_rule='exploratory_ST_unverified',
                      corporate_action_method='synthetic total-return units; fractional shares; no actual dividends or distribution tax',
                      code_version=code_version())
        write_json(out / f'{i}-minute.json', result)
        row.update(metrics=result['metrics'], open_positions=result['open_positions'],
                   actions=[t for t in result['trades'] if t['side']=='corporate_action'])
    except ValueError as error:
        row['error'] = str(error)
    rows.append(row)
    write_json(out / 'comparison.json', {'diagnostic': True, 'code_version':code_version(), 'rows':rows})
    print(row, flush=True)
