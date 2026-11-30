"""ارکستراسیون شش لایه روی یک فایل صوتی (هر جلسه) با اندازه‌گیری تأخیر هر لایه."""
import time
from .config import WHISPER_SIZE
from .layers.l1_preprocess import preprocess
from .layers.l2_asr import load_model, transcribe
from .layers.l3_diarization import diarize, assign_speakers, to_speaker_segments
from .layers.l4_summarization import Summarizer, summarize_long
from .layers.l5_explainability import load_encoder, evidence_trace


class MeetingPipeline:
    def __init__(self, whisper_size=WHISPER_SIZE, hf_token=None, summarize=True):
        self.asr, self.device = load_model(whisper_size)
        self.whisper_size = whisper_size
        self.diar = None
        if hf_token:
            from .layers.l3_diarization import load_pipeline
            self.diar = load_pipeline(hf_token)
        self.summarizer = Summarizer() if summarize else None
        self.encoder = load_encoder() if summarize else None

    def run(self, path, language=None):
        T, out = {}, {"device": self.device, "model": self.whisper_size}
        t = time.perf_counter(); prep = preprocess(path); T["L1_preprocess"] = time.perf_counter() - t
        out["audio"] = {k: v for k, v in prep.items() if k != "waveform"}

        t = time.perf_counter(); asr = transcribe(self.asr, prep["waveform"], language); T["L2_asr"] = time.perf_counter() - t
        out["transcript"] = {k: asr[k] for k in ("text", "language", "language_probability", "asr_confidence")}

        turns = None
        t = time.perf_counter()
        if self.diar is not None:
            turns = diarize(self.diar, prep["waveform"], prep["sr"])
            words = assign_speakers(asr["words"], turns)
            spk_segments = to_speaker_segments(words)
        else:
            spk_segments = [{"speaker": "SPK?", **{k: s[k] for k in ("start", "end", "text")}} for s in asr["segments"]]
        T["L3_diarization"] = time.perf_counter() - t
        out["diarization_turns"] = turns
        out["speaker_segments"] = spk_segments

        if self.summarizer is not None and asr["text"].strip():
            t = time.perf_counter(); summary = summarize_long(self.summarizer, asr["text"]); T["L4_summarization"] = time.perf_counter() - t
            t = time.perf_counter(); out["summary"] = summary
            out["explainability"] = evidence_trace(summary, spk_segments, self.encoder); T["L5_explainability"] = time.perf_counter() - t

        total = sum(T.values())
        out["layer_seconds"] = T
        out["total_sec"] = total
        out["rtfx"] = prep["duration_sec"] / total if total else None
        return out
