"""تنظیمات مرکزی. همه مسیرها و seed اینجا هستند."""
from pathlib import Path
import os
import random

ROOT = Path(os.environ.get("MEETLENS_HOME", Path.cwd()))
DATA_DIR = ROOT / "data"
JSON_DIR = ROOT / "results" / "json"
FIG_DIR = ROOT / "results" / "figures"
PARQUET_DIR = ROOT / "results" / "parquet"
MANIFEST_PATH = PARQUET_DIR / "manifest.parquet"
SEED = 42
WHISPER_SIZE = "small"
SUMMARY_MODEL = "csebuetnlp/mT5_multilingual_XLSum"
SBERT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DIAR_MODEL = "pyannote/speaker-diarization-3.1"
CONF_THRESHOLD = 0.75  # آستانه تأیید خودکار (قابل تنظیم)

for d in (DATA_DIR, JSON_DIR, FIG_DIR, PARQUET_DIR):
    d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(name: str, obj):
    import json
    p = JSON_DIR / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def env_info() -> dict:
    """نسخه کتابخانه‌ها و سخت‌افزار، برای تکرارپذیری."""
    import platform, importlib.metadata as md
    info = {"python": platform.python_version()}
    for pkg in ["torch", "faster-whisper", "jiwer", "ray", "pyarrow", "duckdb", "pandas", "transformers", "pyannote.audio"]:
        try:
            info[pkg] = md.version(pkg)
        except Exception:
            info[pkg] = None
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["gpu"] = None
    return info
