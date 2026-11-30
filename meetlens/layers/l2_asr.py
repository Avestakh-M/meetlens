"""L2 — بازشناسی گفتار (حالت آفلاین) با faster-whisper و زمان‌بندی در سطح کلمه."""
import math
from ..config import WHISPER_SIZE


def load_model(size=WHISPER_SIZE):
    from ..cuda_fix import ensure_cuda_libs
    ensure_cuda_libs()
    from faster_whisper import WhisperModel
    try:
        return WhisperModel(size, device="cuda", compute_type="float16"), "GPU"
    except Exception as e:
        print(f"GPU در دسترس نیست ({e}); CPU")
        return WhisperModel(size, device="cpu", compute_type="int8"), "CPU"


def transcribe(model, wav, language=None, word_timestamps=True):
    segs, info = model.transcribe(wav, beam_size=5, vad_filter=True, language=language,
                                  word_timestamps=word_timestamps)
    segments, words = [], []
    for s in segs:                                     # مصرف کامل generator
        segments.append({"start": s.start, "end": s.end, "text": s.text.strip(), "avg_logprob": s.avg_logprob})
        for w in (s.words or []):
            words.append({"word": w.word.strip(), "start": w.start, "end": w.end, "prob": w.probability})
    lp = [x["avg_logprob"] for x in segments]
    return {"text": " ".join(x["text"] for x in segments), "segments": segments, "words": words,
            "language": info.language, "language_probability": info.language_probability,
            "asr_confidence": math.exp(sum(lp) / len(lp)) if lp else None}
