"""Replay the frozen 2026 predictor and calculate a cross section for 2026-10-30."""
import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from research import trial16_2026
from research.common import read_json, source_version, write_json
from research.factor_census import OUT as CENSUS, ROOT

FORWARD = Path('reports/iter-v2/forward-data-20261124')
OUT = FORWARD/'predictions'
BASE = trial16_2026.OUT
CACHE = BASE/'cache'
MODEL = CACHE/'model-2026.joblib'
RAW = FORWARD/'20261030.parquet'


def forecast(model, features, valid):
    ids = np.flatnonzero(valid)
    scores = model.predict(features[ids])
    order = ids[np.argsort(-scores, kind='stable')]
    ranks = np.full(len(valid), 32767, np.int16)
    ranks[order] = np.arange(1, len(order)+1)
    return ranks, order[:60].astype(np.int16)


def replay():
    model = joblib.load(MODEL)
    valid = np.load(CACHE/'valid.npy', mmap_mode='r')[-1]
    features = np.load(CACHE/'features.npy', mmap_mode='r')[-1]
    ranks, order = forecast(model, features, valid)
    np.testing.assert_array_equal(ranks, np.load(CACHE/'ranks-2026.npy', mmap_mode='r')[-1])
    np.testing.assert_array_equal(order, np.load(CACHE/'orders-2026.npy', mmap_mode='r')[-1])
    source_date = read_json(BASE/'daily-ready.json')['dates'][-1]
    assert source_date == '2026-10-29'
    write_json(OUT/'model-replay-1029.json', {'date':source_date,'valid_symbols':len(np.flatnonzero(valid)),
        'original_features_input':True,'all_symbol_ranks_exact':True,'first60_order_exact':True,
        'model_sha256':sha256(MODEL.read_bytes()).hexdigest(),'model_refitted':False})


def extend():
    replay()
    if not RAW.is_file():
        raise FileNotFoundError(RAW)
    dates = read_json(BASE/'daily-ready.json')['dates']
    old_paths = [ROOT/(day.replace('-', '')+'.parquet') for day in dates]
    assert source_version(old_paths) == read_json(BASE/'frozen.json')['source_version_2026']
    train = read_json(BASE/'training.json')
    assert train['new_year_targets_in_training'] == 0
    # Redirect only the original pure feature build's output to the isolated replay cache.
    with patch.object(trial16_2026, 'OUT', OUT/'full-history-rebuild'):
        trial16_2026.prepare_daily(old_paths+[RAW])
    rebuilt = OUT/'full-history-rebuild/cache'
    features = np.load(rebuilt/'features.npy', mmap_mode='r')
    valid = np.load(rebuilt/'valid.npy', mmap_mode='r')
    np.testing.assert_array_equal(features[-2], np.load(CACHE/'features.npy', mmap_mode='r')[-1])
    np.testing.assert_array_equal(valid[-2], np.load(CACHE/'valid.npy', mmap_mode='r')[-1])
    model = joblib.load(MODEL)
    ranks, order = forecast(model, features[-1], valid[-1])
    symbols = read_json(CENSUS/'input_identity.json')['symbols']
    pd.DataFrame({'rank':np.arange(1,len(order)+1),'symbol_index':order,
                  'code':[symbols[i] for i in order]}).to_csv(OUT/'top60-20261030.csv', index=False)
    np.save(OUT/'ranks-20261030.npy',ranks)
    np.save(OUT/'orders-20261030.npy',order)
    write_json(OUT/'replay-and-forward-1030.json', {'date':'2026-10-30','previous_date':dates[-1],
        'raw_snapshot_sha256':sha256(RAW.read_bytes()).hexdigest(),'full_history_raw_rebuild':True,
        'prior_day_27_feature_values_and_eligibility_bitwise_equal':True,
        'forecast_rule':'原冻结年度模型，横截面秩与并列规则沿用旧实现',
        'model_sha256':sha256(MODEL.read_bytes()).hexdigest(),'model_refitted':False,
        'source_through':'2026-10-30','symbols':len(symbols),'eligible':int(valid[-1].sum()),
        'output_shape':{'ranks':list(ranks.shape),'orders':list(order.shape)},
        'universe':'沿用原冻结5432代码集合，数据提供方覆盖不足可能影响横截面位置。'})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['replay','extend'])
    if parser.parse_args().stage=='replay':
        replay()
    else:
        extend()
