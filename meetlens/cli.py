"""اجرا (به ترتیب):
  python -m meetlens gpu-all        # همه مراحل GPU یک‌جا (فقط روی GPU)
  python -m meetlens prefetch      # (روی CPU) دانلود دیتاست و مدل‌ها روی کش Drive
  python -m meetlens manifest
  python -m meetlens scaling --hours 1 --workers 1 2 4
  python -m meetlens volume  --workers 2 --hours-list 0.25 0.5 1 2
  python -m meetlens full    --workers 2
  python -m meetlens analyze
  python -m meetlens meeting [--audio file.wav] [--synthetic]   # اجرای هر ۶ لایه روی یک جلسه
  python -m meetlens figures
"""
import argparse, os, time
from meetlens.config import set_seed, save_json, env_info, PARQUET_DIR, JSON_DIR, CONF_THRESHOLD, WHISPER_SIZE
from meetlens.resume import (current_device, load_json, split_by_config, find_entry, check_device,
                             archive_json, check_full_config, archive_other_device_results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["manifest", "prefetch", "scaling", "volume", "full", "analyze", "meeting", "figures", "status", "gpu-all"])
    ap.add_argument("--hours", type=float, default=1.0, help="حجم زیرمجموعه برای scaling")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--hours-list", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--shard-size", type=int, default=16)
    ap.add_argument("--limit-hours", type=float, default=None, help="در stage full: فقط زیرمجموعه تصادفی (قابل تکرار) با این تعداد ساعت (مثلاً برای CPU)")
    ap.add_argument("--no-summary", action="store_true", help="در stage meeting: L4/L5 را اجرا نکن (دانلود mT5 نیاز نیست)")
    ap.add_argument("--resume", action="store_true", help="(پیش‌فرض است) در stage full: ادامه از فایل‌های پردازش‌شده قبلی")
    ap.add_argument("--force", action="store_true", help="نتایج قبلی را نادیده بگیر و آن مرحله را از اول انجام بده")
    ap.add_argument("--model", default=WHISPER_SIZE, help="اندازه Whisper: tiny/base/small/medium (برای CPU کوچک‌تر بگیرید)")
    ap.add_argument("--audio", default=None, help="فایل صوتی جلسه واقعی")
    ap.add_argument("--synthetic", action="store_true", help="ساخت جلسه مصنوعی از LibriSpeech با مرجع نوبت‌ها")
    ap.add_argument("--language", default=None, help="مثلاً fa یا en؛ پیش‌فرض تشخیص خودکار")
    a = ap.parse_args()
    set_seed()
    tmp = PARQUET_DIR / "_tmp"

    dev = current_device()

    if a.stage == "manifest":
        from meetlens import data, manifest
        from meetlens.config import MANIFEST_PATH
        data.download_librispeech()                       # فقط اگر لازم باشد (کش/نشانگر کامل)
        if MANIFEST_PATH.exists() and not a.force:
            df = manifest.load_manifest(); print("manifest از قبل موجود است؛ دوباره ساخته نشد.")
        else:
            df = manifest.build_manifest()
        hist = load_json(JSON_DIR / "env_history.json") or []
        hist.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **env_info()})
        save_json("env_history.json", hist); save_json("env.json", env_info())
        print(f"{len(df)} فایل | {df.duration_sec.sum()/3600:.2f} ساعت | {df.speaker.nunique()} گوینده")

    elif a.stage == "prefetch":
        from meetlens import data, manifest
        from meetlens.config import MANIFEST_PATH, SUMMARY_MODEL, SBERT_MODEL
        data.download_librispeech()
        if a.force or not MANIFEST_PATH.exists():
            manifest.build_manifest()
        def attempt(name, fn):
            try:
                fn(); print("✓", name)
            except Exception as e:                        # دانلود ناموفق مانع بقیه نمی‌شود
                print("✗", name, "→", e)
        def whisper():
            from faster_whisper.utils import download_model
            download_model(a.model)
        def hub(repo):
            from huggingface_hub import snapshot_download
            # فقط وزن‌های PyTorch؛ نسخه‌های TF/ONNX/OpenVINO/Flax را دانلود نکن (حجم Drive را چند برابر می‌کنند)
            snapshot_download(repo, ignore_patterns=["*.h5", "*.ot", "*.msgpack", "*.onnx", "onnx/*", "openvino/*",
                                                     "tf_model*", "flax_model*", "rust_model*"])
        def pyannote():
            from meetlens.layers.l3_diarization import load_pipeline
            load_pipeline(os.environ["HF_TOKEN"])
        attempt(f"Whisper {a.model}", whisper)
        attempt("mT5 (خلاصه‌سازی)", lambda: hub(SUMMARY_MODEL))
        attempt("SBERT (تفسیرپذیری)", lambda: hub(SBERT_MODEL if "/" in SBERT_MODEL else "sentence-transformers/" + SBERT_MODEL))
        if os.environ.get("HF_TOKEN"):
            attempt("pyannote (تفکیک گوینده)", pyannote)
        else:
            print("HF_TOKEN تنظیم نشده؛ pyannote دانلود نشد.")

    elif a.stage == "status":
        from meetlens.config import RESULTS_DIR, FIG_DIR
        def line(ok, name, detail=""):
            print(("✓ " if ok else "✗ ") + name + (f" — {detail}" if detail else ""))
        print(f"پوشه نتایج: {RESULTS_DIR}\nدستگاه فعلی: {dev}\n")
        line((PARQUET_DIR / "manifest.parquet").exists(), "manifest")
        sc = load_json(JSON_DIR / "scaling.json") or []
        line(bool(sc), "scaling", ", ".join(f"{e.get('n_workers')}w={e.get('wall_sec', 0):.0f}s ({e.get('device')}, {e.get('model')})" for e in sc))
        vo = load_json(JSON_DIR / "volume.json") or []
        line(bool(vo), "volume", ", ".join(f"{e.get('requested_hours')}h={e.get('wall_sec', 0):.0f}s ({e.get('device')})" for e in vo))
        parts = list((PARQUET_DIR / "asr_full").glob("part-*.parquet")) if (PARQUET_DIR / "asr_full").exists() else []
        cfg = load_json(JSON_DIR / "full_config.json")
        line(bool(parts), "full", f"{len(parts)} پارتیشن Parquet" + (f"، تنظیمات: {cfg}" if cfg else ""))
        line((JSON_DIR / "analytics_report.json").exists(), "analyze")
        mt = load_json(JSON_DIR / "meeting.json")
        line(bool(mt), "meeting", (mt or {}).get("source", ""))
        figs = sorted(p.name for p in FIG_DIR.glob("*.png")) if FIG_DIR.exists() else []
        line(bool(figs), "figures", ", ".join(figs))
        if any(not x for x in (sc, vo, parts)):
            print("\nراهنما: مراحل ✗ هنوز انجام نشده‌اند. اگر در پس‌زمینه اجرا کرده‌اید، لاگ را ببینید:  !tail -n 30 /content/gpu_run.log")

    elif a.stage == "gpu-all":
        if dev != "GPU":
            raise SystemExit("GPU در دسترس نیست؛ اجرا متوقف شد تا نتایج CPU با GPU قاطی نشوند. Runtime را روی GPU بگذارید و دوباره اجرا کنید.")
        import subprocess, sys
        for moved in archive_other_device_results(JSON_DIR, PARQUET_DIR, dev):
            print("نتیجه دستگاه دیگر (CPU یا نامعلوم) بایگانی شد، حذف نشد:", moved, flush=True)
        m = ["--model", a.model] + (["--force"] if a.force else [])
        steps = [(["manifest"], True), (["scaling", "--hours", "1", "--workers", "1", "2", "3"] + m, True),
                 (["volume", "--workers", "1", "--hours-list", "0.25", "0.5", "1", "2"] + m, True),
                 (["full", "--workers", "1"] + m, True), (["analyze"], True), (["figures"], False),
                 (["meeting", "--synthetic"] + m, False), (["figures"], False)]
        for st, critical in steps:
            print(f"\n=== {st[0]} === {time.strftime('%H:%M:%S')}", flush=True)
            r = subprocess.run([sys.executable, "-m", "meetlens", *st])
            if r.returncode != 0:
                print(f"مرحله {st[0]} با خطا پایان یافت (کد {r.returncode}).", flush=True)
                if critical:
                    raise SystemExit("متوقف شد. خطا را بالا ببینید و بعد از رفع، همین دستور را دوباره اجرا کنید (مراحل تمام‌شده رد می‌شوند).")
        print("\nهمه مراحل تمام شد. ابتدا سلول «همگام‌سازی با Drive» را اجرا کنید، سپس Runtime را Disconnect and delete کنید.", flush=True)

    elif a.stage == "scaling":
        from meetlens.manifest import ensure_manifest, sample_hours
        from meetlens.distributed import run_distributed
        cfg = {"requested_hours": a.hours, "model": a.model}
        existing = [] if a.force else (load_json(JSON_DIR / "scaling.json") or [])
        res, dropped = split_by_config(existing, **cfg)
        if (dropped or a.force) and (JSON_DIR / "scaling.json").exists():
            print(f"نتایج قبلی با تنظیمات دیگر بایگانی شد: {archive_json(JSON_DIR, 'scaling.json').name}")
        check_device(res, dev, "scaling.json")
        sub = sample_hours(ensure_manifest(), a.hours)
        for p in a.workers:
            if find_entry(res, n_workers=p):
                print(f"--- {p} worker(s): قبلاً انجام شده؛ رد شد ---"); continue
            print(f"--- {p} worker(s) ---")
            t = run_distributed(sub, p, tmp, a.shard_size, model_size=a.model, keep_output=False)
            t.update(cfg); res.append(t); print(t)
            save_json("scaling.json", res)

    elif a.stage == "volume":
        from meetlens.manifest import ensure_manifest, sample_hours
        from meetlens.distributed import run_distributed
        cfg = {"n_workers": a.workers[0], "model": a.model}
        existing = [] if a.force else (load_json(JSON_DIR / "volume.json") or [])
        res, dropped = split_by_config(existing, **cfg)
        if (dropped or a.force) and (JSON_DIR / "volume.json").exists():
            print(f"نتایج قبلی با تنظیمات دیگر بایگانی شد: {archive_json(JSON_DIR, 'volume.json').name}")
        check_device(res, dev, "volume.json")
        full = ensure_manifest()
        for h in a.hours_list:
            if find_entry(res, requested_hours=h):
                print(f"--- {h} ساعت: قبلاً انجام شده؛ رد شد ---"); continue
            t = run_distributed(sample_hours(full, h), a.workers[0], tmp, a.shard_size, model_size=a.model, keep_output=False)
            t.update(cfg); t["requested_hours"] = h; res.append(t); print(t)
            save_json("volume.json", res)

    elif a.stage == "full":
        from meetlens.manifest import ensure_manifest, sample_hours
        from meetlens.distributed import run_distributed
        df_full = ensure_manifest()
        if a.limit_hours:
            df_full = sample_hours(df_full, a.limit_hours)
            print(f"زیرمجموعه: {len(df_full)} فایل، {df_full.duration_sec.sum()/3600:.2f} ساعت")
        out = PARQUET_DIR / "asr_full"
        has_parts = out.exists() and any(out.glob("part-*.parquet"))
        check_full_config(JSON_DIR, has_parts, {"model": a.model, "limit_hours": a.limit_hours}, a.force)
        t = run_distributed(df_full, a.workers[0], out, a.shard_size, model_size=a.model, resume=not a.force)
        if t.get("note") != "already complete":
            save_json("full_run_timing.json", t)
        print(t)

    elif a.stage == "analyze":
        from meetlens import analytics as A
        df = A.load_results(PARQUET_DIR / "asr_full")
        rep = A.build_report(df)
        sc = JSON_DIR / "scaling.json"
        if sc.exists():
            import json
            try:
                t = A.scaling_table(json.loads(sc.read_text()))
                rep["scaling"] = t.to_dict("records")
                if len(t) >= 3:
                    rep["amdahl"] = A.fit_amdahl(t["n_workers"], t["speedup"])
            except ValueError as e:
                rep["scaling_warning"] = str(e); print("هشدار:", e)
        vo = JSON_DIR / "volume.json"
        if vo.exists():
            import json
            try:
                rep["volume_fit"] = A.fit_volume(json.loads(vo.read_text()))
            except ValueError as e:
                rep["volume_warning"] = str(e); print("هشدار:", e)
        save_json("analytics_report.json", rep)
        print(f"WER تجمعی = {rep['corpus_wer_pct']:.2f}%  CI95(گوینده) = {rep['wer_ci95_speaker_bootstrap']}")

    elif a.stage == "meeting":
        from meetlens.config import DATA_DIR
        source = f"{'synthetic' if a.synthetic else a.audio}|model={a.model}|summary={not a.no_summary}|device={dev}"
        prev = load_json(JSON_DIR / "meeting.json")
        if prev and prev.get("source") == source and not a.force:
            print("نتیجه meeting با همین تنظیمات از قبل موجود است؛ رد شد (برای تکرار --force)."); return
        from meetlens.pipeline import MeetingPipeline
        tok = os.environ.get("HF_TOKEN")
        if not tok:
            print("HF_TOKEN تنظیم نشده؛ L3 (تفکیک گوینده) با یک گوینده فرضی جایگزین می‌شود.")
        pipe = MeetingPipeline(whisper_size=a.model, hf_token=tok, summarize=not a.no_summary)
        path, ref_turns = a.audio, None
        if a.synthetic:
            import soundfile as sf
            from meetlens.manifest import ensure_manifest
            from meetlens.synthetic_meeting import build_meeting
            wav, ref_turns, _ = build_meeting(ensure_manifest())
            path = str(DATA_DIR / "synthetic_meeting.wav"); sf.write(path, wav, 16000)
        if not path:
            raise SystemExit("--audio یا --synthetic را مشخص کنید.")
        res = pipe.run(path, language=a.language)
        if ref_turns and res["diarization_turns"]:
            from meetlens.layers.l3_diarization import der_against
            res["DER_synthetic_nonoverlap_pct"] = der_against(ref_turns, res["diarization_turns"])
            res["reference_turns"] = ref_turns
        res["source"] = source
        save_json("meeting.json", res)
        print({k: res[k] for k in ("layer_seconds", "total_sec", "rtfx", "summary") if k in res})

    elif a.stage == "figures":
        from meetlens.figures import make_all
        print("ساخته شد:", make_all())


if __name__ == "__main__":
    main()
