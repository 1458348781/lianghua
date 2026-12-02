"""Q1 diagnostic comparison after full-year corporate-action failure."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.common import config, read_events, read_json, select_split, write_json
from research.eval_fast import evaluate
from research.minute_eval import evaluate_minute

root = Path('reports/exploration-20261029')
settings = {**config(), 'splits': {**config()['splits'], 'valid': {'start': '2023-01-01', 'end': '2023-03-31'}}}
events, manifest = read_events(root / 'events')
sample = select_split(events, 'valid', settings)
calendar = [d for d in manifest['calendar'] if '2023-01-01' <= d <= '2023-03-31']
frozen = read_json(root / 'comparison/frozen.json')
out = root / 'comparison-q1'
write_json(out / 'scope.json', {'diagnostic': True, 'chosen_after_year_failure': True,
           'note': '全年除权记账中止后补充的Q1共同区间对照，存在事后区间选择限制，不能代替全年验证。',
           'source': 'comparison/frozen.json', 'settings': settings})
rows = []
for i, candidate in enumerate(frozen['candidates'], 1):
    params = candidate['params']
    proxy = evaluate(sample, params, calendar, diagnostic=True)
    row = {'number': i, 'dev_trial_id': candidate['trial_id'], 'proxy': proxy['metrics']}
    try:
        with patch('research.minute_eval.config', return_value=settings):
            minute = evaluate_minute(sample, params, manifest, 'valid', diagnostic=True)
        minute.update(diagnostic=True, universe_rule='exploratory_ST_unverified')
        write_json(out / f'{i}-minute.json', minute)
        row['minute'] = minute['metrics']
        row['open_positions'] = minute['open_positions']
    except ValueError as error:
        row['error'] = str(error)
    write_json(out / f'{i}-proxy.json', proxy)
    rows.append(row)
    write_json(out / 'comparison.json', rows)
    print(row, flush=True)
