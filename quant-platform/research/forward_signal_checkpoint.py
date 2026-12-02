"""Freeze the existing R41 model's stock rankings at a completed signal close."""
import argparse
from datetime import date, datetime, time
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from research import trial16_2026 as original
from research.common import read_json, source_version, write_json
from research.factor_census import ROOT, OUT as CENSUS
from research.forward_predictions_20261124 import CACHE, MODEL, forecast

ANCHOR = date(2026, 10, 29)
AUDIT = Path('reports/iter-v2/forward-data-20261124/predictions')
CALENDAR_SOURCE = 'https://www.sse.com.cn/disclosure/announcement/general/c/c_20251222_10802507.shtml'
COLUMNS = ['date', 'code', 'open', 'high', 'low', 'close', 'pre_close', 'adj_factor', 'vol', 'amount']


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validated_inputs(input_dir, as_of, symbols):
    if not ANCHOR < as_of <= date(2026, 12, 31):
        raise ValueError('冻结模型及已核交易日历只覆盖2026-10-30至2026-12-31')
    requested_file = input_dir / f'{as_of:%Y%m%d}.parquet'
    if not requested_file.is_file():
        raise FileNotFoundError(f'缺少请求信号日 {as_of} 的完整行情 {requested_file}，未生成该日名单')
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    if as_of > now.date() or (as_of == now.date() and now.time() < time(15, 0)):
        raise ValueError('请求日尚未收盘')
    # SSE 2026 holiday notice lists no scheduled weekday closures in this specific interval.
    days = pd.bdate_range(start='2026-10-30', end=as_of).strftime('%Y%m%d').tolist()
    if days[-1] != as_of.strftime('%Y%m%d'):
        raise ValueError('指定日期不在已核2026年第四季度交易日历中')
    coverage = read_json(input_dir/'coverage.json')
    providers = pd.read_csv(input_dir/'provider-coverage.csv')
    frozen = set(symbols)
    if (set(providers.code) != frozen or providers.code.duplicated().any()
            or coverage['frozen_universe'] != len(frozen) or coverage['provider_errors'] != 0
            or providers.error.fillna('').ne('').any() or coverage['unanchored_count'] != 0):
        raise ValueError('冻结股票池逐代码查询的覆盖记录不完整')
    # Validate the exact symbol set, including legitimate suspensions, against provider rows.
    expected = {day: {} for day in days}
    queried = set()
    for batch in sorted((input_dir/'batches').glob('*.json')):
        for code, _, _, bars, error in read_json(batch):
            if code in queried or error:
                raise ValueError(f'原始响应中有重复或失败的证券 {code}')
            queried.add(code)
            for bar in bars:
                day = bar['date'][:10].replace('-', '')
                if day in expected:
                    if code in expected[day]:
                        raise ValueError(f'原始行情中出现重复记录 {day} {code}')
                    expected[day][code] = [bar[col] for col in ('open','high','low','close','volume','amount')]
    if queried != frozen:
        raise ValueError('逐代码原始响应与冻结证券池不符')
    # This forecast intentionally continues the frozen price account's adjustment convention.
    missing_anchors = set().union(*(bars.keys() for bars in expected.values()))
    prior_close = {}
    adjustment = {}
    base_days = read_json(original.OUT/'daily-ready.json')['dates']
    if base_days[-1] != ANCHOR.isoformat():
        raise ValueError('冻结原始行情截止日不符')
    for iso in reversed(base_days):
        if not missing_anchors:
            break
        base = pd.read_parquet(ROOT/(iso.replace('-','')+'.parquet'),columns=['code','close','adj_factor'])
        for row in base[base.code.isin(missing_anchors)].itertuples():
            prior_close[row.code] = row.close
            adjustment[row.code] = row.adj_factor
            missing_anchors.remove(row.code)
    if missing_anchors:
        raise ValueError(f'{len(missing_anchors)} 只股票在冻结历史中缺少价格或复权锚点')
    paths = []
    for day in days:
        path = input_dir / (day+'.parquet')
        if not path.is_file():
            raise FileNotFoundError(f'交易日中间缺片 {path}')
        raw = pd.read_parquet(path, columns=COLUMNS)
        if (set(raw.code) != set(expected[day]) or len(raw) != coverage['rows_by_day'].get(day)
                or raw.empty or raw.code.duplicated().any() or not raw.date.astype(str).eq(day).all()):
            raise ValueError(f'{day} 日期或当日股票覆盖与原始行情不一致')
        from_source = np.asarray([expected[day][code] for code in raw.code], dtype=float)
        from_file = raw[['open','high','low','close','vol','amount']].to_numpy(float)
        if not np.array_equal(from_file,from_source):
            raise ValueError(f'{day} 价格成交量额与原始源响应不一致')
        if (not np.array_equal(raw.pre_close,raw.code.map(prior_close))
                or not np.array_equal(raw.adj_factor,raw.code.map(adjustment))):
            raise ValueError(f'{day} 昨收或复权系数不符合冻结价格账户口径')
        prior_close.update(zip(raw.code,raw.close))
        values = raw[COLUMNS[2:]].to_numpy(float)
        if not np.isfinite(values).all() or (values[:, :6] <= 0).any() or (values[:, 6:] < 0).any():
            raise ValueError(f'{day} 价格、复权或成交字段无效')
        paths.append(path)
    return paths


def checkpoint(as_of, input_dir, output_dir):
    meta = read_json(CENSUS/'input_identity.json')
    symbols = meta['symbols']
    paths = validated_inputs(input_dir, as_of, symbols)
    evidence = read_json(AUDIT/'replay-and-forward-1030.json')
    if file_hash(MODEL) != evidence['model_sha256'] or file_hash(paths[0]) != evidence['raw_snapshot_sha256']:
        raise ValueError('冻结模型或10月30日原始样本版本不一致')
    new_hashes = {path.name: file_hash(path) for path in paths}
    for path in paths:
        archived = AUDIT.parent/path.name
        if path.stem <= '20261123' and new_hashes[path.name] != file_hash(archived):
            raise ValueError(f'{path.name} 与此前截至11月23日封存的原始截面不一致，未生成名单')
    target = output_dir/as_of.isoformat()
    if target.exists():
        previous = read_json(target/'sealed.json')
        if (previous['new_daily_sha256'] == new_hashes and previous['model_sha256'] == file_hash(MODEL)
                and all(file_hash(target/name) == h for name, h in previous['output_sha256'].items())):
            print('已封存且哈希一致，保留原件', target)
            return
        raise ValueError(f'已有封存与此次输入或原件哈希不符，未覆盖 {target}')
    base_days = read_json(original.OUT/'daily-ready.json')['dates']
    original_paths = [ROOT/(day.replace('-', '')+'.parquet') for day in base_days]
    if base_days[-1] != ANCHOR.isoformat() or source_version(original_paths) != read_json(original.OUT/'frozen.json')['source_version_2026']:
        raise ValueError('10月29日及以前2026行情与冻结来源版本不一致')
    if source_version([Path(p) for p in meta['files']]) != meta['data_version']:
        raise ValueError('2010—2025预热历史与冻结版本不一致')
    output_dir.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output_dir,prefix='.pending-') as temporary:
        work = Path(temporary)
        scratch = work/'feature-build'
        with patch.object(original,'OUT',scratch):
            original.prepare_daily(original_paths+paths)
        cache = scratch/'cache'
        x = np.load(cache/'features.npy',mmap_mode='r')
        v = np.load(cache/'valid.npy',mmap_mode='r')
        anchor_index = len(base_days)-1
        np.testing.assert_array_equal(x[anchor_index], np.load(CACHE/'features.npy',mmap_mode='r')[-1])
        np.testing.assert_array_equal(v[anchor_index], np.load(CACHE/'valid.npy',mmap_mode='r')[-1])
        model = joblib.load(MODEL)
        control_ranks, control_orders = forecast(model, x[anchor_index+1], v[anchor_index+1])
        np.testing.assert_array_equal(control_ranks,np.load(AUDIT/'ranks-20261030.npy'))
        np.testing.assert_array_equal(control_orders,np.load(AUDIT/'orders-20261030.npy'))
        ranks, orders = forecast(model,x[-1],v[-1])
        valid_count = int(v[-1].sum())
        del x,v
        stage = work/'result'
        stage.mkdir()
        np.save(stage/'ranks.npy',ranks)
        np.save(stage/'orders.npy',orders)
        pd.DataFrame({'rank':np.arange(1,len(orders)+1),'symbol_index':orders,
                      'code':[symbols[i] for i in orders]}).to_csv(stage/'top60.csv',index=False,encoding='utf-8-sig')
        write_json(stage/'sealed.json',{'signal_close':as_of.isoformat(),'sealed_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                   'use':'冻结2026原股票模型的收盘后候选名单；交易前需另行核验所持账户和开盘成交条件。',
                   'model_sha256':evidence['model_sha256'],'calendar_reference':CALENDAR_SOURCE,
                   'warmup_data_version':meta['data_version'],'anchor_2026_version':source_version(original_paths),
                   'new_daily_sha256':new_hashes,'universe_count':len(symbols),'eligible_count':valid_count,
                   'prior_1029_27_features_exact':True,'control_1030_all_ranks_and_orders_exact':True,
                   'rank_encoding':'ranks.npy按原冻结symbols顺序排列，不可选=32767；orders.npy为前60只的零基序号',
                   'shares_and_actions':'沿用冻结源价格账户；分红复核见独立现金账。',
                   'output_sha256':{name:file_hash(stage/name) for name in ['ranks.npy','orders.npy','top60.csv']}})
        # Publish all outputs together on the same volume; an existing nonempty directory wins.
        stage.rename(target)
    print('已封存',target,'有效池',valid_count)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of',required=True,type=date.fromisoformat)
    parser.add_argument('--input-dir',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args()
    try:
        checkpoint(args.as_of,args.input_dir,args.output_dir)
    except (ValueError,FileNotFoundError,FileExistsError) as exc:
        parser.exit(2,str(exc)+'\n')
