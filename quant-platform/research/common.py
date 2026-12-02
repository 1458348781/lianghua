from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
FEATURE_VERSION = 'event-pit-v2'
CONFIG_PATH = Path(__file__).with_name('config.json')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


@lru_cache(maxsize=1)
def config():
    return read_json(CONFIG_PATH)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def source_version(paths):
    return digest([(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths])


@lru_cache(maxsize=1)
def code_version():
    files = sorted(Path(__file__).parent.glob('*.py')) + sorted((PROJECT / 'quant_platform').glob('*.py'))
    return digest([(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])


def read_events(path):
    path = Path(path)
    manifest = read_json(path / 'manifest.json')
    if manifest['feature_version'] != FEATURE_VERSION:
        raise ValueError('事件表版本不匹配，请重新构建')
    legacy_trigger = {'open_gap_min_pct': 1.55, 'open_gap_max_pct': 4.1, 'high_from_open_pct': 2.4}
    if manifest.get('diagnostic_trigger', legacy_trigger) != config()['diagnostic_trigger']:
        raise ValueError('事件表诊断触发条件与配置不一致，请重新构建')
    files = [path / name for name in manifest['partitions']]
    frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True) if files else pd.DataFrame()
    if not frame.empty and (frame.duplicated(['symbol', 't_date']).any() or not frame['data_version'].eq(manifest['data_version']).all()):
        raise ValueError('事件主键重复或数据版本混用')
    return frame, manifest


def select_split(events, split, settings=None, require_labels=True):
    spec = (settings or config())['splits'][split]
    result = events[events['t2_date'].between(spec['start'], spec['end'])].copy()
    if require_labels:
        result = result[result['label_end_date'].notna() & (result['label_end_date'] <= spec['end'])]
    return result


def update_gate(directory, gate, passed, reasons, evidence=None):
    path = Path(directory) / 'gates.json'
    state = read_json(path) if path.exists() else {}
    identity = {'config_version': digest(config()), 'code_version': code_version(), **(evidence or {})}
    state[gate] = {'passed': bool(passed), 'reasons': reasons, 'evidence': identity, 'updated_at': datetime.now(timezone.utc).isoformat()}
    write_json(path, state)
    return state[gate]


def require_gates(directory, names, data_version):
    path = Path(directory) / 'gates.json'
    state = read_json(path) if path.exists() else {}
    failed = [name for name in names if not state.get(name, {}).get('passed') or state[name].get('evidence', {}).get('data_version') != data_version or state[name].get('evidence', {}).get('config_version') != digest(config()) or state[name].get('evidence', {}).get('code_version') != code_version()]
    if failed:
        raise ValueError('研究门禁未通过或证据版本不符: ' + ', '.join(failed) + '。先修复证据，不运行参数搜索。')


def archived_search_cli():
    raise SystemExit('旧36维搜索入口已归档，保留函数仅用于兼容/复现。请使用 research/search.py；先通过G0、G0.5、G1，不得继续用历史收益目标自动调参。')


def load_daily(root, start, end, symbols=None):
    root = Path(root)
    files = [p for p in sorted((root / '1d_price').glob('*.parquet')) if start.replace('-', '') <= p.stem <= end.replace('-', '')]
    if not files:
        raise ValueError('未找到指定区间的日线文件')
    frames = []
    for p in files:
        f = pd.read_parquet(p)
        if symbols:
            f = f[f['code'].isin(symbols)]
        f = f.rename(columns={'code': 'symbol', 'vol': 'volume'})
        f['trade_date'] = pd.Timestamp(p.stem)
        f['pct_chg'] = f['pct_chg'] * 100
        columns = ['symbol', 'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 'volume', 'amount', 'pct_chg', 'adj_factor']
        for col in columns[2:]:
            f[col] = pd.to_numeric(f[col], errors='raise').astype('float32')
        for extra in ['is_st', 'turnover', 'list_date', 'delist_date']:
            if extra in f:
                columns.append(extra)
        frames.append(f[columns])
    frame = pd.concat(frames, ignore_index=True)
    frame['symbol'] = frame['symbol'].astype('category')
    frame = frame.sort_values(['symbol', 'trade_date']).reset_index(drop=True)
    if frame.duplicated(['symbol', 'trade_date']).any():
        raise ValueError('日线中存在重复代码/日期')
    return frame, files
