"""Register the R83 experiment before replaying any accounts."""
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from research import opt_20261202_r81 as prior

OUT = Path('reports/iter-v2/opt-20261202-r83')
R82 = OUT.with_name('opt-20261202-r82')
BASE = R82 / 'cache/A_OMT'
MINUTE_ROOT = Path('D:/BaiduNetdiskDownload/lianghua')
THRESHOLDS = {
    'period': '2018–2025', 'cost_mult': 2, 'paired_starts': 20,
    'A': {'cagr_retention_min': .8, 'crisis_mdd_narrowing_min': .02, 'lowest_weight_delta_lt': 0},
    'B': {'cagr_delta_min': .02, 'cagr_wins_min': 15, 'drawdown_depth_delta_max': 0,
          'crisis_mdd_narrowing_min': .01},
}
LIMITS = {'reproduction_max_error': 0, 'violations': 0, 'cash_absolute_error_lt': .0001,
          'pnl_absolute_error_lt': .0001, 'prefix_cutoff': prior.CUTOFF,
          'regression': 'pytest -q tests/'}


def freeze():
    from research.factor_census import FACTORS
    from research.opt_20261202_r82_experiment import read_json

    inherited = read_json(R82 / 'frozen.json')
    census = prior.CENSUS / 'cache'
    direct = [
        R82 / 'frozen.json', R82 / 'prefix-model-audit.json', BASE / 'replay-a.json',
        *(BASE / f'{kind}-{year}.{suffix}' for year in prior.YEARS
          for kind, suffix in [('prediction', 'npz'), ('model', 'joblib')]),
        census / 'log_amount_20.npy', Path('research/minute_feature_research.py'),
    ]
    shared = [
        prior.CENSUS / 'input_identity.json', census / 'open.npy', census / 'close.npy',
        census / 'vol.npy',
        *(prior.EXECUTION / f'{key}.npy' for key in prior.EXEC_KEYS),
        *(prior.LINEAR / f'{key}.npy' for key in ('valid', 'rank-features')),
        *(prior.CACHE / f'minute-{j}.npy' for j in range(6)),
        prior.CACHE / 'targets.npz',
        *(prior.PREFIX / f'minute-{j}.npy' for j in range(6)),
        *(Path('research') / f'{name}.py' for name in (
            'target_return_research', 'opt_20261202_r81', 'opt_20261202_r82_experiment',
            'opt_20261202_r82_models', 'opt_20261202_r78', 'factor_census')),
    ]
    identity = {}
    for path in direct + shared:
        name = path.as_posix()
        stat = path.stat()
        identity[name] = [stat.st_size, stat.st_mtime_ns]
        if path in shared and identity[name] != inherited['identity'][name]:
            raise RuntimeError(f'R82 frozen input changed: {name}')
    path = OUT / 'frozen.json'
    if path.exists():
        spec = read_json(path)
        if identity != spec['cache_identity']:
            raise RuntimeError('R83 cache input identity changed')
        return spec
    hashes = {p.as_posix(): prior.hash_file(p) for p in direct}
    hashes.update({p.as_posix(): inherited['sha256'][p.as_posix()] for p in shared})
    meta = read_json(prior.CENSUS / 'input_identity.json')
    inventory = hashlib.sha256()
    missing = []
    days = [d for d in meta['calendar'] if '2016-01-01' <= d <= '2025-12-31']
    for day in days:
        stamp = day.replace('-', '')
        for folder in (day[:4], '1d_price'):
            source = MINUTE_ROOT / folder / f'{stamp}.parquet'
            try:
                stat = source.stat()
                entry = f'{folder}/{stamp}.parquet {stat.st_size} {stat.st_mtime_ns}'
            except FileNotFoundError:
                entry = f'{folder}/{stamp}.parquet MISSING'
                missing.append(source.as_posix())
            inventory.update((entry + '\n').encode('ascii'))
    spec = dict(
        round='R83', registered_utc=datetime.now(timezone.utc).isoformat(),
        python=r'D:\anconda3\python.exe', cache_sha256=hashes, cache_identity=identity,
        cache_hash_provenance='Direct artifacts hashed in R83. Shared immutable cache hashes inherited from R82 after size/mtime validation.',
        starts=list(range(20)), fees=prior.FEES, periods=prior.PERIODS,
        period_accounts='Independent cash resets, including continuation at 2023 anchor plus k, and k leading zero returns, exactly as R82 module A.',
        original_features=FACTORS, model_class='HistGradientBoostingRegressor',
        model=prior.MODEL, model_threads=2, model_years=list(prior.YEARS),
        training='Expanding annual window starts 2016. Exclusive train stop = first prediction index minus 21. Last training endpoint strictly before first prediction.',
        label='R81 frozen TailVol rank. Adjusted T+1 open to T+21 close return / trailing 20 close-to-close std ddof=1 floored at same-day eligible p10. TailVol centered rank. Weight 3 if abs(rank)>=.35 else 1, equal daily mass and overall mean 1.',
        execution=dict(**prior.TRADE, signal='T close for T+1 open', lot=100,
                       commission=.0003, sell_tax=.001, slippage=.001, stock_target=.95,
                       buy_open_gap_abs_max=.04, sell_open_reference_min_exclusive=.952,
                       max_daily_amount_and_shares=.005, no_final_open_buy=True,
                       prefix_allows_final_open=True, valid_pool='Frozen R82/R81'),
        O=dict(source=BASE.as_posix(), features='Orig27 + Min6', dimensions=33,
               refits=0, retention_rank=48, reproduction='Exact dates and six R82 replay metrics, 120 accounts. Halt on any mismatch.'),
        A=dict(refits=0, score='O exact daily ordering; descending HGB score then ascending symbol index',
               groups='Split T-day R82 eligible pool via numpy.array_split into five contiguous equal-count groups ordered by ascending log_amount_20 then ascending symbol index. Only finite liquidity values may be grouped.',
               review='Independent account clock. Calendar batch b=(opening index - first trading index)//5, zero based, advances even on missed fills. Due slots j have j%4=b%4. In due slot order i=0,1,2, target=(3*b+i)%5.',
               retain='At each due review retain only if the T-day holding is in the newly assigned quintile and its within-quintile O rank is <=10. Review sells occur before buys. A blocked or partial sale continues occupying its slot and is reconsidered on its next due review.',
               entry='For each empty due slot, attempt qualifying candidates from the assigned quintile in O order. Skip held and unfillable names. Leave slot cash if no candidate fills; never borrow from another quintile.'),
        B=dict(features='Orig27 + Min6 + AdvMin6', dimensions=39, refits=8,
               execution='Same as O; no quintile quota',
               paths=str(MINUTE_ROOT.as_posix())+'/{year}/{YYYYMMDD}.parquet',
               raw_daily_close=str(MINUTE_ROOT.as_posix())+'/1d_price/{YYYYMMDD}.parquet',
               source_sessions=len(days), source_missing=missing, source_inventory_sha256=inventory.hexdigest(),
               inventory_method='SHA-256 of calendar-ordered folder/date, size and mtime_ns lines; full raw content digests are to be recorded upon extraction.',
               cache='cache/advmin-{year}.npy, 2016–2025; aligned to frozen calendar and symbol index',
               filter='Same-day 09:30:00 through 15:00:00 inclusive; finite positive open, close, high, low, vol and amount. Keep at least 200 valid bars. R20 raw daily close validation abs(last_close-raw_daily_close)<=max(0.011,0.001*raw_daily_close). Failed symbol-days all NaN. r=ln(close/open), v=vol in shares, a=amount in yuan; no returns across breaks or days. Suspensions are missing, valid one-price bars are retained.',
               formulas={
                   'smart_money_spread': 'Sort abs(r)/sqrt(v) descending then minute time ascending; integrate first 0.20*sum(v), prorating boundary v and a by the same fraction. (sum(a_sub)/sum(v_sub))/(sum(a)/sum(v))-1.',
                   'downside_rv_share': 'sum(r^2 for r<0)/sum(r^2); denominator<=0 is NaN.',
                   'intraday_skew': 'mean((r-mean(r))^3)/std(r,ddof=0)^3; std<=1e-12 is NaN.',
                   'intraday_max_dd': 'max_t(1-close_t/max_{s<=t}(close_s)).',
                   'corr_pv_ret': 'Pearson corr(r,ln(v)); either population std<=1e-12 is NaN.',
                   'minute_amihud': 'mean(abs(r)/a).'},
               transform='Trailing 20 trading sessions including T, at least 10 finite values per stock/feature. Rank finite means within same-day eligible pool with average ties, centered (rank-.5)/N-.5. Fill missing with 0.0; no backfill or stock exclusion.'),
        attribution='Daily close holdings marked using engine convention, divided by NAV and averaged over period including k initial all-cash days. Group by contemporaneous liquidity, with out-of-pool holdings explicit. February P&L categories use previous close group; market P&L of previous holdings, same-day entry P&L, opening slippage and explicit trading fees are accounted separately. Cash balance and movement reported; no interest. Crisis MDD includes January month-end close as initial peak.',
        interpretation='Historical point-in-time float market cap unavailable; static stock_basic.float_mv cannot support historical or micro-cap attribution.',
        decisions=THRESHOLDS,
        decision_aggregation='Compute 2x full-period per-start pairs first and take medians. A retention=median(A CAGR/O CAGR); B wins use strictly positive paired CAGR difference. MDD depths are positive and narrowing is O depth minus arm depth.',
        audit=LIMITS,
    )
    prior.write_json(path, spec)
    return spec
