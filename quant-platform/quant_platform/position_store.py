"""Transactional local simulation state; imports legacy JSON once, never overwrites it."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

_local = threading.local()


def validate(payload):
    if isinstance(payload, list):
        payload = {"positions": payload}
    if not isinstance(payload, dict):
        raise ValueError("持仓文件必须是对象或持仓数组")
    for key in ("positions", "closed_positions"):
        payload.setdefault(key, [])
        if not isinstance(payload[key], list):
            raise ValueError(f"持仓字段必须是数组: {key}")
    return payload


@contextmanager
def transaction(position_file: Path):
    path = Path(position_file).absolute().with_suffix('.sqlite')
    connections = getattr(_local, 'connections', {})
    if path in connections:
        yield connections[path]
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    _local.connections = {**connections, path: conn}
    try:
        conn.execute('begin immediate')
        conn.execute('create table if not exists simulation_state (id integer primary key check(id=1), payload text not null, revision integer not null)')
        if not conn.execute('select 1 from simulation_state where id=1').fetchone():
            payload = json.loads(Path(position_file).read_text(encoding='utf-8-sig')) if Path(position_file).exists() else {}
            conn.execute('insert into simulation_state values (1, ?, 0)', (json.dumps(validate(payload), ensure_ascii=False),))
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()
        _local.connections = connections


def load(position_file: Path) -> dict:
    with transaction(position_file) as conn:
        text, revision = conn.execute('select payload, revision from simulation_state where id=1').fetchone()
        return {**validate(json.loads(text)), '_revision': revision}


def save(position_file: Path, payload: dict) -> None:
    with transaction(position_file) as conn:
        data = dict(validate(payload))
        revision = data.pop('_revision', None)
        if revision is None:
            raise ValueError('持仓修改必须先读取当前版本')
        cursor = conn.execute('update simulation_state set payload=?, revision=revision+1 where id=1 and revision=?', (json.dumps(data, ensure_ascii=False), revision))
        if cursor.rowcount != 1:
            raise RuntimeError('持仓已被其他进程修改，请重新读取')
        payload['_revision'] = revision + 1


def transactional(path_for_call):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with transaction(path_for_call(*args, **kwargs)):
                return fn(*args, **kwargs)
        return wrapped
    return decorate
