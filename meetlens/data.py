"""دانلود LibriSpeech test-clean و خواندن متن مرجع."""
import glob, subprocess, tarfile
from pathlib import Path
from .config import DATA_DIR

URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"


def download_librispeech():
    root = DATA_DIR / "LibriSpeech" / "test-clean"
    if root.exists():
        return root
    tgz = DATA_DIR / "test-clean.tar.gz"
    subprocess.run(["wget", "-q", URL, "-O", str(tgz)], check=True)
    with tarfile.open(tgz) as t:
        t.extractall(DATA_DIR)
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
