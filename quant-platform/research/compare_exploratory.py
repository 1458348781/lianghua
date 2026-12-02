"""Frozen development candidates compared on 2023; diagnostic use only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.common import read_json, write_json, read_events, select_split, config, code_version, digest
from research.eval_fast import evaluate
from research.minute_eval import evaluate_minute


def main():
    root = Path('reports/exploration-20261029')
    out = root / 'comparison'
    source = read_json(root / 'screen/exploratory_trials.json')
    candidates = source['trials'][:5]
    if (out / 'frozen.json').exists():
        raise ValueError('已有冻结记录，请勿覆盖或反复使用验证期选参')
    write_json(out / 'frozen.json', {'source': 'dev proxy Sharpe top5, frozen before observing 2023',
               'code_version': code_version(), 'candidates': candidates, 'diagnostic': True})
    events, manifest = read_events(root / 'events')
    sample = select_split(events, 'valid')
    spec = config()['splits']['valid']
    calendar = [d for d in manifest['calendar'] if spec['start'] <= d <= spec['end']]
    rows = []
    for i, candidate in enumerate(candidates, 1):
        params = candidate['params']
        proxy = evaluate(sample, params, calendar, diagnostic=True)
        write_json(out / f'{i}-proxy.json', proxy)
        row = {'number': i, 'dev_trial_id': candidate['trial_id'], 'params': params,
               'proxy': proxy['metrics'], 'diagnostic': True}
        try:
            minute = evaluate_minute(sample, params, manifest, 'valid', diagnostic=True)
            minute['diagnostic'] = True
            minute['universe_rule'] = 'exploratory_historical_observed_without_ST_verification'
            write_json(out / f'{i}-minute.json', minute)
            row['minute'] = minute['metrics']
            row['open_positions'] = minute['open_positions']
        except ValueError as error:
            row['minute_error'] = str(error)
        rows.append(row)
        write_json(out / 'comparison.json', {'diagnostic': True, 'split': spec,
                   'data_version': manifest['data_version'], 'rows': rows,
                   'note': '历史ST未核实；2023已用于比较，不得再称未查看的留出期；不放行正式门禁。'})
        print(f'完成对比 {i}/5: {row}', flush=True)


if __name__ == '__main__':
    main()
