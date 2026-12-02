from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from research.common import clean, code_version, digest


def canonical_params(params):
    p = dict(params)
    for trigger, companions in [('trailing_stop_trigger', ['trailing_stop_drawdown']), ('account_stop_drawdown', ['account_stop_cooldown_days']), ('entry_confirm_bars', ['entry_confirm_pullback']), ('partial_take_profit_trigger', ['partial_take_profit_ratio']), ('partial_take_profit2_trigger', ['partial_take_profit2_ratio'])]:
        if (trigger in p or any(key in p for key in companions)) and not p.get(trigger):
            p[trigger] = 0
            for key in companions:
                p[key] = 0
    p.pop('entry_day_stop_loss', None)
    return p


def behavior_hash(trades):
    return digest([{key: t.get(key) for key in ['symbol', 'trade_date', 'trade_time', 'side', 'quantity', 'price']} for t in trades])


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn, conn:
            conn.execute('''create table if not exists trials (
                trial_id integer primary key, params_hash text not null, behavior_hash text,
                params text not null, split text not null, stage text not null,
                data_version text not null, code_version text not null,
                config_version text not null, score real, passed integer not null,
                metrics text not null, diagnostics text not null, artifact text,
                n_used_on_test integer not null, created_at text default current_timestamp)''')

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def record(self, params, split, stage, data_version, config_version, result, score=None, passed=False, diagnostics=None, artifact=None):
        with closing(self.connect()) as conn, conn:
            conn.execute('begin immediate')
            used = conn.execute("select count(*) from trials where split='test' and data_version=?", (data_version,)).fetchone()[0] + int(split == 'test')
            cursor = conn.execute('''insert into trials
                (params_hash, behavior_hash, params, split, stage, data_version, code_version, config_version, score, passed, metrics, diagnostics, artifact, n_used_on_test)
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', (
                digest(canonical_params(params)), behavior_hash(result.get('trades', [])) if 'trades' in result else None,
                json.dumps(clean(params), sort_keys=True), split, stage, data_version, code_version(), config_version,
                score, int(passed), json.dumps(clean(result.get('metrics', {}))), json.dumps(clean(diagnostics or {})), str(artifact) if artifact else None, used if split == 'test' else 0))
            return cursor.lastrowid

    def rows(self, split=None, stage=None):
        with closing(self.connect()) as conn:
            return [dict(row) for row in conn.execute('select * from trials order by trial_id') if (split is None or row['split'] == split) and (stage is None or row['stage'] == stage)]

    def effective_trials(self, split, stage, data_version):
        with closing(self.connect()) as conn:
            return conn.execute('select count(distinct behavior_hash) from trials where split=? and stage=? and data_version=? and behavior_hash is not null', (split, stage, data_version)).fetchone()[0]
