"""L3 — تفکیک گوینده (pyannote 3.1) و انتساب کلمات ASR به گویندگان."""


def load_pipeline(hf_token, model="pyannote/speaker-diarization-3.1"):
    import torch
    from pyannote.audio import Pipeline
    try:
        pipe = Pipeline.from_pretrained(model, token=hf_token)
    except TypeError:                                    # نسخه‌های قدیمی‌تر
        pipe = Pipeline.from_pretrained(model, use_auth_token=hf_token)
    pipe.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return pipe


def diarize(pipe, wav, sr=16000):
    import torch
    out = pipe({"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": sr})
    ann = getattr(out, "speaker_diarization", out)
    return [(float(t.start), float(t.end), str(spk)) for t, _, spk in ann.itertracks(yield_label=True)]


def assign_speakers(words, turns):
    """هر کلمه به گوینده‌ای با بیشترین هم‌پوشانی زمانی؛ در نبود هم‌پوشانی، نزدیک‌ترین نوبت."""
    out = []
    for w in words:
        best, best_ov = None, 0.0
        for s, e, spk in turns:
            ov = min(w["end"], e) - max(w["start"], s)
            if ov > best_ov:
                best, best_ov = spk, ov
        if best is None and turns:
            mid = (w["start"] + w["end"]) / 2
            best = min(turns, key=lambda t: 0 if t[0] <= mid <= t[1] else min(abs(mid - t[0]), abs(mid - t[1])))[2]
        out.append({**w, "speaker": best or "UNK"})
    return out


def to_speaker_segments(words):
    segs = []
    for w in words:
        if segs and segs[-1]["speaker"] == w["speaker"]:
            segs[-1]["end"] = w["end"]; segs[-1]["text"] += " " + w["word"]
        else:
            segs.append({"speaker": w["speaker"], "start": w["start"], "end": w["end"], "text": w["word"]})
    return segs


def der_against(ref_turns, hyp_turns, collar=0.25):
    """DER با pyannote.metrics؛ ref/hyp لیست (start, end, speaker)."""
    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate
    def ann(turns):
        a = Annotation()
        for s, e, spk in turns:
            a[Segment(s, e)] = spk
        return a
    return float(DiarizationErrorRate(collar=collar)(ann(ref_turns), ann(hyp_turns)) * 100)
