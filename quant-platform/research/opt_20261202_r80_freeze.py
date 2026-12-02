"""Register the approved R80 experiment before any account is replayed."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path('reports/iter-v2/opt-20261202-r80')
BASE = OUT.parent
H20 = BASE / 'long-horizon/h20'
CENSUS = BASE / 'factor-census'
EXECUTION = BASE / 'target-return/cache'
VALID = BASE / 'regularized-factor/cache/valid.npy'
GOLD = BASE / 'gold-diversification-20261106/data/quotes.csv'
ARMS = ('F475_K12', 'F475_Kdyn', 'VT12_K12', 'VT12_Kdyn')
KEYS = ('open', 'close', 'raw_open', 'pre_close', 'amount20', 'volume20')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'frozen.json'
    if path.exists():
        raise FileExistsError(path)
    files = [*sorted((H20 / 'cache').iterdir()), H20 / 'fit-calendar.csv', H20 / 'prepared.json',
             CENSUS / 'input_identity.json', *(CENSUS / 'cache' / (k + '.npy') for k in ('open', 'close', 'vol')),
             *(EXECUTION / (k + '.npy') for k in (*KEYS[2:], 'rank-00')), VALID, GOLD,
             *(Path('research') / x for x in ('target_return_research.py', 'opt_20261202_r79_engine.py',
                                              'gold_mix_20261106.py', 'opt_20261202_r78.py',
                                              'opt_20261202_r80_freeze.py'))]
    identity = json.loads((CENSUS / 'input_identity.json').read_text(encoding='utf-8'))
    calendar = json.dumps(identity['calendar'], separators=(',', ':')).encode()
    spec = dict(
        specification='Approved R80 preregistration', timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python=r'D:\anconda3\python.exe', initial_cash=100000, phases=list(range(20)), fees=[1, 2],
        calendar_sha256=hashlib.sha256(calendar).hexdigest(),
        sha256={p.as_posix(): sha256(p) for p in files},
        arms={ARMS[0]: ['fixed', '12'], ARMS[1]: ['fixed', 'floor(12*w/0.85)=6'],
              ARMS[2]: ['VT12', '12'], ARMS[3]: ['VT12', 'floor(12*accepted_w/0.85)']},
        shadow=dict(stock_gold_cash=[.95, 0, .05], slots=12, costs=[0, 0, 0],
                    rule='same engine and execution limits; independent from each phase start; no overlay'),
        signal=dict(initial_stock_gold_cash=[.475, .475, .05], phase_review_days=20, lookback=60,
                    first_completed_day='phase start, open cash to first close', lag='through prior close',
                    ddof=1, annualization=252, target_vol=.12, floor_vol=.0001, stock_clip=[.30, .85],
                    minimum_change=.05, insufficient_or_nonfinite='hold prior target',
                    accepted='stock=u; gold=.95-u; cash=.05; shared across both costs'),
        execution=dict(engine='run_r80_engine', order=['stock sell', 'gold sell', 'gold buy', 'stock buy'],
                       phase_schedule='(t-start)%20 == (j%4)*5', budget='previous close NAV * stock / K',
                       tolerance=.02, limit='independent inclusive stock/gold bands for routine adjustment',
                       forced_exits='j>=K descending, retry every day until empty even if K later rises; full odd-lot exits',
                       active_trims='when target down and outside band or actual prior stock > w+0.02; retain floor(budget/raw_open/100) lots; zero target clears',
                       reviews='sell due ranks >48; retain ranks <=48; only due low-weight slots top up by lot; empty due slots assigned from A1 top 12 excluding held/assigned names; failed buys do not advance the same slot; total held count gates new slots as in run_candidate',
                       gold='518880.SH, same conservative fees as stock, original rolling capacity',
                       quote='run_candidate adjusted and raw open, previous close finite and positive; buy gap within ±4%, sell raw open greater than 95.2% of reference; first-open fill',
                       other='T+1, buys in 100-share lots, previous 20-day average volume and amount at 0.5% per symbol/day, 5% prior NAV cash reserve, last-day buys allowed, close marks with original >60 missing days zero rule',
                       commission=.0003, sell_tax=.001, slippage=.001),
        intervals={'development': ['2018-01-01', '2022-12-31'], 'full': ['2018-01-01', '2025-12-31'],
                   'carried': ['2023-01-01', '2025-12-31'], 'annual': list(range(2018, 2026)), 'stress': '2024-02'},
        metrics='original stats, 252 sessions/year and start NAV included in drawdown; cash/zero returns before phased entry; period drawdown resets at prior close; carried positions from full account',
        pairs={ARMS[1]: 'overlay', ARMS[2]: 'dynamic slots', ARMS[0]: 'total'},
        promotion=dict(arm=ARMS[3], cost=2, cagr_min=.12, max_drawdown_magnitude=.15, phases_min=16,
                       require_all_three_intervals=True),
        audit=dict(accounts=320, cash_conservation_atol_strict=.0001, prefix_inclusive='2021-06-30',
                   prefix_phase=0, prefix_cost=1, prefix_arms=list(ARMS),
                   labels='recompute H20/H60 common training mask counts and maturity on locked calendar',
                   pool='verify order/rank, original eligible pool and T-1 stock buy membership',
                   tests='pytest -q tests/ (217 expected)'),
    )
    with path.open('x', encoding='utf-8') as stream:
        json.dump(spec, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(f'{path} {sha256(path)}', flush=True)


if __name__ == '__main__':
    main()
