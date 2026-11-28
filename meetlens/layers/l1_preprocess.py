"""L1 — پیش‌پردازش: دیکد به تک‌کانال ۱۶kHz و تشخیص فعالیت صوتی (Silero VAD داخل faster-whisper).
دیکد را خودمان انجام می‌دهیم (soundfile، و در صورت نیاز ffmpeg) تا به نسخه PyAV وابسته نباشیم."""
from math import gcd
import numpy as np


def to_mono_resampled(wav, fs, sr=16000):
    """wav: آرایه (n,) یا (n, کانال). خروجی: float32 تک‌کانال با نرخ نمونه sr."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if int(fs) != sr:
        from scipy.signal import resample_poly
        g = gcd(int(fs), sr)
        wav = resample_poly(wav, sr // g, int(fs) // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def load_audio(path, sr=16000):
    try:
        import soundfile as sf
        wav, fs = sf.read(str(path), dtype="float32", always_2d=True)
        return to_mono_resampled(wav, fs, sr)
    except Exception:                                    # mp3/m4a/... → ffmpeg
        import subprocess
        out = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                              "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(out, dtype=np.float32).copy()


def preprocess(path, sr=16000, min_silence_ms=500):
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    wav = load_audio(path, sr)
    ts = get_speech_timestamps(wav, VadOptions(min_silence_duration_ms=min_silence_ms))
    speech = sum(t["end"] - t["start"] for t in ts)
    n = len(wav)
    return {"waveform": wav, "sr": sr, "duration_sec": n / sr, "speech_sec": speech / sr,
            "speech_ratio": (speech / n) if n else 0.0, "n_speech_segments": len(ts)}
