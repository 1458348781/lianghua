import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_DIR = DATA_DIR / "database"
DATABASE_PATH = Path(os.environ.get("QUANT_DB", str(DATABASE_DIR / "market.sqlite")))
WEB_DIR = PROJECT_ROOT / "web"
MINUTE_PARQUET_ROOT = Path(os.environ.get("QUANT_MINUTE_ROOT", str(DATA_DIR / "minute")))
RESULT_DIR = Path(os.environ.get("QUANT_RESULT_DIR", str(PROJECT_ROOT.parent / "result")))

DEFAULT_SYMBOLS = ["000001.SZ", "600519.SH", "000300.SH"]


def ensure_directories() -> None:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
