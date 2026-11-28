"""ساخت «جلسه مصنوعی» از جمله‌های چند گوینده LibriSpeech با مرجع نوبت‌ها (برای DER واقعی).
توجه: نوبت‌ها هم‌پوشانی ندارند؛ DER حاصل خوش‌بینانه‌تر از جلسه واقعی است و باید همین‌طور گزارش شود."""
import numpy as np


def concat_turns(arrays, speakers, sr=16000, gap_sec=0.4):
    """arrays: لیست آرایه صوتی؛ speakers: برچسب هر آرایه. خروجی: (wav, ref_turns)."""
    gap = np.zeros(int(gap_sec * sr), dtype=np.float32)
    parts, turns, t = [], [], 0.0
    for a, spk in zip(arrays, speakers):
        a = np.asarray(a, dtype=np.float32)
        parts += [a, gap]
        turns.append((t, t + len(a) / sr, spk)); t += len(a) / sr + gap_sec
    return np.concatenate(parts), turns


def build_meeting(manifest_df, n_speakers=3, n_utts=12, seed=42, sr=16000):
    import soundfile as sf
    from faster_whisper.audio import decode_audio
    rng = np.random.default_rng(seed)
    spks = rng.choice(manifest_df.speaker.unique(), n_speakers, replace=False)
    picks = []
    for i in range(n_utts):
        spk = spks[i % n_speakers] if i < n_speakers else rng.choice(spks)
        row = manifest_df[manifest_df.speaker == spk].sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        picks.append((row["path"], str(spk), row["ref"]))
    arrays = [decode_audio(p, sampling_rate=sr) for p, _, _ in picks]
    wav, turns = concat_turns(arrays, [s for _, s, _ in picks], sr)
    return wav, turns, " ".join(r for _, _, r in picks)
