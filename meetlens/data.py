"""دانلود LibriSpeech test-clean و خواندن متن مرجع."""
import glob, shutil, subprocess, tarfile
from pathlib import Path
from .config import DATA_DIR, CACHE_DIR

URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"


def download_librispeech():
    """دانلود/استخراج ایمن: با نشانگر «کامل» (استخراج نیمه‌کاره دوباره انجام می‌شود) و کش اختیاری tar روی Drive."""
    base = DATA_DIR / "LibriSpeech"
    root = base / "test-clean"
    marker = base / ".test-clean.complete"
    if root.exists() and marker.exists():
        return root
    if base.exists():                                   # استخراج ناقص مانده بود
        shutil.rmtree(base)
    tgz = (CACHE_DIR / "test-clean.tar.gz") if CACHE_DIR else (DATA_DIR / "test-clean.tar.gz")
    tgz.parent.mkdir(parents=True, exist_ok=True)
    if not tgz.exists():
        part = tgz.with_suffix(".part")
        subprocess.run(["wget", "-q", URL, "-O", str(part)], check=True)
        part.rename(tgz)
    try:
        with tarfile.open(tgz) as t:
            t.extractall(DATA_DIR)
    except (tarfile.TarError, EOFError) as e:
        tgz.unlink(missing_ok=True)
        shutil.rmtree(base, ignore_errors=True)
        raise RuntimeError(f"فایل tar خراب بود و پاک شد؛ دوباره اجرا کنید. ({e})")
    marker.touch()
    if not CACHE_DIR:
        tgz.unlink()
    return root


def list_audio(n=None):
    files = sorted(glob.glob(str(DATA_DIR / "LibriSpeech/test-clean/*/*/*.flac")))
    return files[:n] if n else files


def read_reference(audio_path: str):
    stem = Path(audio_path).stem            # 1089-134686-0000
    spk, chap, _ = stem.split("-")
    trans = Path(audio_path).parent / f"{spk}-{chap}.trans.txt"
    for line in trans.read_text().splitlines():
        if line.startswith(stem + " "):
            return line.split(" ", 1)[1].strip()
    return None
