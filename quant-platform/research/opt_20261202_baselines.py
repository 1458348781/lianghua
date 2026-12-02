"""Fixed R77 original-model baselines; reads frozen registration before replay."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.target_return_research import load_execution, simulate, stats
from research.staggered_research import aggregate_capacity

OUT = Path('reports/iter-v2/opt-20261202')
ORIGINAL = Path('reports/iter-v2/long-horizon/h20/cache')


def main():
    frozen = json.loads((OUT / 'frozen.json').read_text(encoding='utf-8'))
    meta, full = load_execution()
    dates = np.array(meta['calendar'][meta['start']:])
    end = int(np.searchsorted(dates, '2023-01-01'))
    start = int(np.searchsorted(dates, frozen['development_start']))
    a = {k: v[:end] for k, v in full.items() if k in
         ('open', 'close', 'raw_open', 'pre_close', 'amount20', 'volume20', 'risk_on')}
    ranks = np.load(ORIGINAL / 'prediction-ranks.npy', mmap_mode='r')[:end]
    orders = np.load(ORIGINAL / 'orders.npy', mmap_mode='r')[:end]
    reference = np.load('reports/iter-v2/long-horizon/returns.npy', mmap_mode='r')[16]
    rows, audits = [], []
    for name, slots, groups in [('B0_orig_10', 10, 0), ('B0_orig_12', 12, 0),
                                 ('R77_A1_stagger4', 12, 4)]:
        for mult in frozen['cost_multipliers']:
            for phase in frozen['offsets']:
                lo = start + phase
                z = simulate(a['open'], a['close'], a['raw_open'], a['pre_close'],
                             a['amount20'], a['volume20'], ranks, orders, a['risk_on'],
                             lo, end, slots, 20, 0, 4, mult, 100000., True, False,
                             staggered_slot_groups=groups, enforce_daily_capacity=True)
                trades = z[5]
                cap = aggregate_capacity(trades, a, lo, end)
                cash_path = 100000. + np.cumsum(trades[:, 5])
                mincash = float(min(100000., cash_path.min())) if len(cash_path) else 100000.
                lots = bool(np.allclose(trades[:, 3] / 100, np.round(trades[:, 3] / 100), atol=1e-5, rtol=0))
                tplus = bool(np.all(trades[trades[:, 2] < 0, 8] >= 1))
                match = None
                if name == 'B0_orig_10' and phase == 0 and mult == 1.0:
                    match = bool(np.array_equal(z[0], reference[:end-start]))
                rows.append({'scheme': name, 'cost_mult': mult, 'phase': phase,
                             **stats(np.r_[np.zeros(phase), z[0]]),
                             'mean_exposure': float(np.mean(z[2])),
                             'annual_turnover': float(np.mean(z[3])*252)})
                audits.append({'scheme': name, 'cost_mult': mult, 'phase': phase,
                               'capacity_excesses': int(cap), 'minimum_cash': mincash,
                               'round_lot': lots, 't_plus_1': tplus,
                               'original_archive_exact_returns': match})
            print(name, 'cost', mult, 'complete', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'baseline-phases.csv', index=False, encoding='utf-8-sig')
    (OUT / 'baseline-audit.json').write_text(json.dumps(audits, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
