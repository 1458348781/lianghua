"""Record the outcome of the isolated forward-data and signal check."""
import json
from pathlib import Path
from datetime import datetime

OUT = Path('reports/iter-v2/opt-20261202')
data = OUT/'forward-check/data/coverage.json'
sealed = OUT/'forward-check/signals/2026-11-27/sealed.json'
coverage = json.loads(data.read_text(encoding='utf-8')) if data.exists() else None
result = {'checked_at':datetime.now().astimezone().isoformat(),
          'data_coverage':coverage,
          'signal_sealed':sealed.exists(),
          'signal_receipt':str(sealed) if sealed.exists() else None,
          'checkpoint_process_exit_code':1,
          'checkpoint_exit_reason':'Windows PermissionError while removing mapped features.npy from temporary build directory after publishing sealed result; isolated .pending directory remains',
          'timing':'retrospective check, not a contemporaneous 2026-11-27 seal or actual order',
          'source_adjustment':'fixed frozen factor anchor; not a verified total-return account',
          'frozen_checklist_engine_sha256':'b24bc608b8a4c49baca08d08768869eaa33a34bef142770f8a6be3ee040aa66a',
          'current_engine_sha256':'91854e45cb74c83d360f6921ec1566091b5061a02e4e5c33088a392557134ca3',
          'engine_hash_mismatch':'current engine differs from frozen checklist; no full forward account replay verified'}
(OUT/'forward_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
