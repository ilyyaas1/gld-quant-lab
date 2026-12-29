import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf8"))
DEMO = ROOT / "data/demo/GLD_daily.csv"
LIVE = ROOT / "data/validated/GLD_daily.csv"
ART = ROOT / "artifacts"
REPORTS = ROOT / "reports"
for folder in (LIVE.parent, ART, REPORTS, ROOT / "data/raw", ROOT / "data/quarantine"):
    folder.mkdir(exist_ok=True, parents=True)


def key(value):
    return sha256(json.dumps(value, default=str, sort_keys=True).encode()).hexdigest()[:20]


def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data if isinstance(data, bytes) else data.encode("utf8"))
    try:
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def save_json(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False))


def read_json(path, fallback=None):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else fallback
