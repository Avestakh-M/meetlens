"""تست منطق خالص لایه‌ها با داده ساختگی (بدون مدل/GPU)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
from meetlens.layers.l3_diarization import assign_speakers, to_speaker_segments
from meetlens.layers.l4_summarization import chunk_words, summarize_long
from meetlens.layers.l5_explainability import evidence_trace, split_sentences
from meetlens.synthetic_meeting import concat_turns


def test_assign_speakers_by_overlap_and_fallback():
    turns = [(0.0, 2.0, "A"), (2.0, 4.0, "B")]
    words = [{"word": "hi", "start": 0.1, "end": 0.5}, {"word": "yo", "start": 1.8, "end": 2.4},
             {"word": "ok", "start": 3.0, "end": 3.5}, {"word": "late", "start": 4.5, "end": 4.8}]
    got = [w["speaker"] for w in assign_speakers(words, turns)]
    assert got == ["A", "B", "B", "B"]      # «yo»: هم‌پوشانی با B بیشتر؛ «late» بدون هم‌پوشانی ⇒ نزدیک‌ترین نوبت (B)


def test_speaker_segments_merge():
    w = [{"word": "a", "start": 0, "end": 1, "speaker": "A"}, {"word": "b", "start": 1, "end": 2, "speaker": "A"},
         {"word": "c", "start": 2, "end": 3, "speaker": "B"}]
    segs = to_speaker_segments(w)
    assert len(segs) == 2 and segs[0]["text"] == "a b" and segs[0]["end"] == 2


def test_chunk_and_map_reduce():
    text = " ".join(f"w{i}" for i in range(650))
    assert [len(c.split()) for c in chunk_words(text, 300)] == [300, 300, 50]
    calls = []
    def fake(t): calls.append(len(t.split())); return "s"
    out = summarize_long(fake, text, 300)
    assert out == "s" and len(calls) == 4 and calls[-1] == 3      # ۳ تکه + یک reduce روی ۳ خلاصه


def _enc(texts, dim=64):
    out = []
    for t in texts:
        v = np.zeros(dim)
        for w in t.lower().split(): v[hash(w) % dim] += 1
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.array(out)


def test_evidence_trace_flags_unsupported_sentence():
    segs = [{"speaker": "A", "start": 0, "end": 5, "text": "we agreed to ship the report on friday"},
            {"speaker": "B", "start": 5, "end": 9, "text": "budget approval is still pending from finance"}]
    summary = "They agreed to ship the report on friday. The moon is made of cheese entirely."
    r = evidence_trace(summary, segs, _enc, threshold=0.5)
    assert r["items"][0]["evidence"][0]["speaker"] == "A"
    assert r["items"][0]["support"] > r["items"][1]["support"]
    assert r["needs_review"] and len(r["weak_sentences"]) >= 1


def test_concat_turns_reference():
    wav, turns = concat_turns([np.ones(16000), np.ones(8000)], ["A", "B"], sr=16000, gap_sec=0.5)
    assert turns[0] == (0.0, 1.0, "A") and turns[1] == (1.5, 2.0, "B") and len(wav) == 16000 + 8000 + 16000


def test_to_mono_resampled():
    from meetlens.layers.l1_preprocess import to_mono_resampled
    t = np.arange(44100) / 44100.0
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)   # ۱ ثانیه، ۴۴٫۱kHz
    out = to_mono_resampled(stereo, 44100, 16000)
    assert out.ndim == 1 and out.dtype == np.float32 and len(out) == 16000
    assert abs(float(np.abs(out).max()) - 1.0) < 0.05
    same = to_mono_resampled(np.ones(8000), 16000, 16000)
    assert len(same) == 8000


def test_select_remaining_for_resume():
    import pandas as pd
    from meetlens.distributed import select_remaining
    df = pd.DataFrame({"file_id": ["a", "b", "c", "d"], "x": [1, 2, 3, 4]})
    r = select_remaining(df, ["b", "d"])
    assert list(r["file_id"]) == ["a", "c"]
    assert len(select_remaining(df, [])) == 4 and len(select_remaining(df, ["a", "b", "c", "d"])) == 0


def test_ensure_cuda_libs_is_safe_without_packages():
    from meetlens.cuda_fix import ensure_cuda_libs
    assert isinstance(ensure_cuda_libs(), list)         # روی CPU/بدون بسته‌های NVIDIA: بی‌خطا و خالی


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)
