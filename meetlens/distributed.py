"""L6 — استقرار توزیع‌شده با Ray: هر worker لایه‌های L1 (پیش‌پردازش) و L2 (ASR) را روی shardهای داده اجرا می‌کند.
خروجی هر shard مستقیم به‌صورت یک پارتیشن Parquet نوشته می‌شود.
توجه: روی یک T4 چند worker یک GPU را به‌اشتراک می‌گذارند؛ شتاب واقعی همان چیزی است که اندازه گرفته می‌شود."""
import os, shutil, time
from pathlib import Path
import pandas as pd
from .config import ROOT, RESULTS_DIR, WHISPER_SIZE


class _ASRWorker:
    def __init__(self, size, wid, use_gpu):
        from meetlens.cuda_fix import ensure_cuda_libs
        ensure_cuda_libs()
        from faster_whisper import WhisperModel
        self.wid = wid
        self.size = size
        self.device = "GPU" if use_gpu else "CPU"
        if use_gpu:
            self.model = WhisperModel(size, device="cuda", compute_type="float16")
        else:
            self.model = WhisperModel(size, device="cpu", compute_type="int8")

    def ready(self):
        return self.wid

    def process(self, recs):
        import time as _t
        from meetlens.scoring import score_pair
        from meetlens.layers.l1_preprocess import preprocess
        from meetlens.layers.l2_asr import transcribe
        out = []
        for r in recs:
            t0 = _t.perf_counter(); prep = preprocess(r["path"]); t1 = _t.perf_counter()
            asr = transcribe(self.model, prep["waveform"], language="en", word_timestamps=False); t2 = _t.perf_counter()
            sc = score_pair(r["ref"], asr["text"])
            out.append({"file_id": r["file_id"], "speaker": r["speaker"], "chapter": r["chapter"],
                        "gender": r["gender"], "duration_sec": r["duration_sec"],
                        "prep_sec": t1 - t0, "asr_sec": t2 - t1, "speech_ratio": prep["speech_ratio"],
                        "asr_confidence": asr["asr_confidence"], "worker": self.wid,
                        "device": self.device, "model": self.size, **sc})
        return out


def select_remaining(df, done_ids):
    """فایل‌هایی که هنوز پردازش نشده‌اند (برای resume)."""
    return df[~df["file_id"].isin(set(done_ids))].reset_index(drop=True)


def run_distributed(df, n_workers, out_dir, shard_size=16, model_size=WHISPER_SIZE, keep_output=True, resume=False):
    import ray, torch
    from ray.util import ActorPool
    out_dir = Path(out_dir)
    k0, n_skipped = 0, 0
    if resume and out_dir.exists():
        for t in out_dir.glob("_*.tmp"):            # بقایای نوشتن نیمه‌کاره
            t.unlink()
        parts = sorted(out_dir.glob("part-*.parquet"))
        if parts:
            done = pd.read_parquet(out_dir, columns=["file_id"])["file_id"]
            n_skipped = len(df) - len(select_remaining(df, done))
            df = select_remaining(df, done)
            k0 = len(parts)
            print(f"resume: {n_skipped} فایل قبلاً پردازش شده؛ {len(df)} فایل باقی مانده.")
        if len(df) == 0:
            print("همه فایل‌ها قبلاً پردازش شده‌اند.")
            return {"n_files": 0, "skipped": n_skipped, "note": "already complete", "model": model_size}
    else:
        if out_dir.exists():
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_gpu = torch.cuda.is_available()
    n_cpu = os.cpu_count() or 1
    if n_workers > n_cpu:
        print(f"هشدار: {n_workers} worker روی {n_cpu} هسته CPU؛ worker‌ها برای CPU رقابت می‌کنند (در نتیجه گزارش شود).")
    ray.init(ignore_reinit_error=True, include_dashboard=False, logging_level="ERROR",
             num_cpus=max(n_cpu, n_workers),     # وگرنه worker‌های اضافه در صف می‌مانند و اجرا گیر می‌کند
             runtime_env={"env_vars": {"MEETLENS_HOME": str(ROOT), "MEETLENS_RESULTS": str(RESULTS_DIR)}})
    Worker = ray.remote(num_cpus=1, num_gpus=(1.0 / n_workers if use_gpu else 0))(_ASRWorker)

    t0 = time.perf_counter()
    workers = [Worker.remote(model_size, i, use_gpu) for i in range(n_workers)]
    try:
        ray.get([w.ready.remote() for w in workers], timeout=900)
    except ray.exceptions.GetTimeoutError:
        ray.shutdown()
        raise RuntimeError("بارگذاری worker‌ها بیش از ۱۵ دقیقه طول کشید؛ احتمالاً حافظه GPU یا CPU کافی نیست. تعداد worker را کم کنید.")          # بارگذاری مدل‌ها (بخش تقریباً سریِ سربار)
    t_ready = time.perf_counter()

    cols = ["file_id", "path", "speaker", "chapter", "gender", "duration_sec", "ref"]
    recs = df[cols].to_dict("records")
    shards = [recs[i:i + shard_size] for i in range(0, len(recs), shard_size)]
    pool = ActorPool(workers)
    k = 0
    for res in pool.map_unordered(lambda a, v: a.process.remote(v), shards):
        tmp = out_dir / f"_part-{k0 + k:05d}.tmp"
        pd.DataFrame(res).to_parquet(tmp, index=False)
        os.replace(tmp, out_dir / f"part-{k0 + k:05d}.parquet")     # اتمی: نیمه‌کاره هرگز دیده نمی‌شود
        k += 1
        print(f"shard {k}/{len(shards)}", flush=True)
    print()
    t_end = time.perf_counter()
    ray.shutdown()

    audio_sec = float(df.duration_sec.sum())
    timing = {"n_workers": n_workers, "n_files": int(len(df)), "audio_hours": audio_sec / 3600,
              "startup_sec": t_ready - t0, "process_sec": t_end - t_ready, "wall_sec": t_end - t0,
              "rtfx_wall": audio_sec / (t_end - t0), "device": "GPU" if use_gpu else "CPU",
              "n_shards": k, "shard_size": shard_size, "model": model_size, "skipped_resume": n_skipped}
    if not keep_output:
        shutil.rmtree(out_dir, ignore_errors=True)
    return timing
