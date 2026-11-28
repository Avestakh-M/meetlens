"""L1 — پیش‌پردازش: دیکد به تک‌کانال ۱۶kHz و تشخیص فعالیت صوتی (Silero VAD داخل faster-whisper)."""


def preprocess(path, sr=16000, min_silence_ms=500):
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    wav = decode_audio(path, sampling_rate=sr)
    ts = get_speech_timestamps(wav, VadOptions(min_silence_duration_ms=min_silence_ms))
    speech = sum(t["end"] - t["start"] for t in ts)
    n = len(wav)
    return {"waveform": wav, "sr": sr, "duration_sec": n / sr, "speech_sec": speech / sr,
            "speech_ratio": (speech / n) if n else 0.0, "n_speech_segments": len(ts)}
