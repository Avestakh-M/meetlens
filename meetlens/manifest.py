"""لایه ۱ — Ingestion: ساخت manifest (جدول متادیتای کل پیکره) به‌صورت Parquet.
هر ردیف یک فایل صوتی است: گوینده، جنسیت، مدت، حجم، متن مرجع."""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_DIR, MANIFEST_PATH, SEED


def _read_speakers(root: Path) -> dict:
    """SPEAKERS.TXT:  ID | SEX | SUBSET | MINUTES | NAME"""
    f = root / "SPEAKERS.TXT"
    out = {}
    if f.exists():
        for line in f.read_text(errors="ignore").splitlines():
            if line.startswith(";") or "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2 and parts[0].isdigit():
                out[parts[0]] = parts[1]
    return out


def build_manifest(subset="test-clean") -> pd.DataFrame:
    import soundfile as sf
    base = DATA_DIR / "LibriSpeech"
    files = sorted(glob.glob(str(base / subset / "*" / "*" / "*.flac")))
    if not files:
        raise FileNotFoundError(f"فایل flac در {base/subset} پیدا نشد؛ ابتدا دانلود کنید.")
    genders = _read_speakers(base)
    refs = {}
    for t in glob.glob(str(base / subset / "*" / "*" / "*.trans.txt")):
        for line in Path(t).read_text().splitlines():
            fid, txt = line.split(" ", 1)
            refs[fid] = txt
    rows = []
    for p in files:
        fid = Path(p).stem
        spk, chap, _ = fid.split("-")
        info = sf.info(p)
        ref = refs.get(fid, "")
        rows.append({"file_id": fid, "path": p, "rel_path": str(Path(p).relative_to(DATA_DIR)), "speaker": spk, "chapter": chap,
                     "gender": genders.get(spk, "?"), "duration_sec": info.duration,
                     "sample_rate": info.samplerate, "size_bytes": Path(p).stat().st_size,
                     "ref": ref, "n_ref_words": len(ref.split())})
    df = pd.DataFrame(rows)
    df.to_parquet(MANIFEST_PATH, index=False)
    return df


def load_manifest() -> pd.DataFrame:
    """مسیر فایل‌ها هر بار از DATA_DIR ساخته می‌شود تا manifest ذخیره‌شده روی Drive بعد از ریست نشست هم معتبر بماند."""
    df = pd.read_parquet(MANIFEST_PATH)
    if "rel_path" in df.columns:
        df["path"] = [str(DATA_DIR / r) for r in df["rel_path"]]
    return df


def sample_hours(df: pd.DataFrame, hours: float, seed: int = SEED) -> pd.DataFrame:
    """زیرمجموعه تصادفی (قابل تکرار) با مجموع مدت ≈ hours ساعت."""
    if hours is None:
        return df
    idx = np.random.default_rng(seed).permutation(len(df))
    cum = df.duration_sec.to_numpy()[idx].cumsum()
    k = int(np.searchsorted(cum, hours * 3600)) + 1
    return df.iloc[idx[:k]].sort_values("file_id").reset_index(drop=True)


def ensure_manifest() -> pd.DataFrame:
    """هر مرحله‌ای که manifest لازم دارد، خودش آن را آماده می‌کند: دیتاست (از کش یا دانلود) و در صورت نبودن، manifest."""
    from . import data
    data.download_librispeech()
    if not MANIFEST_PATH.exists():
        print("manifest پیدا نشد؛ ساخته می‌شود.")
        return build_manifest()
    return load_manifest()
