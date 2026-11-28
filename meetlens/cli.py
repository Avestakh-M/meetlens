"""اجرا (به ترتیب):
  python -m meetlens manifest
  python -m meetlens scaling --hours 1 --workers 1 2 4
  python -m meetlens volume  --workers 2 --hours-list 0.25 0.5 1 2
  python -m meetlens full    --workers 2
  python -m meetlens analyze
  python -m meetlens meeting [--audio file.wav] [--synthetic]   # اجرای هر ۶ لایه روی یک جلسه
  python -m meetlens figures
"""
import argparse, os
from meetlens.config import set_seed, save_json, env_info, PARQUET_DIR, JSON_DIR, CONF_THRESHOLD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["manifest", "scaling", "volume", "full", "analyze", "meeting", "figures"])
    ap.add_argument("--hours", type=float, default=1.0, help="حجم زیرمجموعه برای scaling")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--hours-list", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--shard-size", type=int, default=16)
    ap.add_argument("--audio", default=None, help="فایل صوتی جلسه واقعی")
    ap.add_argument("--synthetic", action="store_true", help="ساخت جلسه مصنوعی از LibriSpeech با مرجع نوبت‌ها")
    ap.add_argument("--language", default=None, help="مثلاً fa یا en؛ پیش‌فرض تشخیص خودکار")
    a = ap.parse_args()
    set_seed()
    tmp = PARQUET_DIR / "_tmp"

    if a.stage == "manifest":
        from meetlens import data, manifest
        data.download_librispeech()
        df = manifest.build_manifest()
        save_json("env.json", env_info())
        print(f"{len(df)} فایل | {df.duration_sec.sum()/3600:.2f} ساعت | {df.speaker.nunique()} گوینده")

    elif a.stage == "scaling":
        from meetlens.manifest import load_manifest, sample_hours
        from meetlens.distributed import run_distributed
        sub = sample_hours(load_manifest(), a.hours)
        res = []
        for p in a.workers:
            print(f"--- {p} worker(s) ---")
            res.append(run_distributed(sub, p, tmp, a.shard_size, keep_output=False)); print(res[-1])
            save_json("scaling.json", res)

    elif a.stage == "volume":
        from meetlens.manifest import load_manifest, sample_hours
        from meetlens.distributed import run_distributed
        full, res = load_manifest(), []
        for h in a.hours_list:
            sub = sample_hours(full, h)
            res.append(run_distributed(sub, a.workers[0], tmp, a.shard_size, keep_output=False)); print(res[-1])
            save_json("volume.json", res)

    elif a.stage == "full":
        from meetlens.manifest import load_manifest
        from meetlens.distributed import run_distributed
        t = run_distributed(load_manifest(), a.workers[0], PARQUET_DIR / "asr_full", a.shard_size)
        save_json("full_run_timing.json", t); print(t)

    elif a.stage == "analyze":
        from meetlens import analytics as A
        df = A.load_results(PARQUET_DIR / "asr_full")
        rep = A.build_report(df)
        sc = JSON_DIR / "scaling.json"
        if sc.exists():
            import json
            t = A.scaling_table(json.loads(sc.read_text()))
            rep["scaling"] = t.to_dict("records")
            if len(t) >= 3:
                rep["amdahl"] = A.fit_amdahl(t["n_workers"], t["speedup"])
        vo = JSON_DIR / "volume.json"
        if vo.exists():
            import json
            rep["volume_fit"] = A.fit_volume(json.loads(vo.read_text()))
        save_json("analytics_report.json", rep)
        print(f"WER تجمعی = {rep['corpus_wer_pct']:.2f}%  CI95(گوینده) = {rep['wer_ci95_speaker_bootstrap']}")

    elif a.stage == "meeting":
        from meetlens.pipeline import MeetingPipeline
        from meetlens.config import DATA_DIR
        tok = os.environ.get("HF_TOKEN")
        if not tok:
            print("HF_TOKEN تنظیم نشده؛ L3 (تفکیک گوینده) با یک گوینده فرضی جایگزین می‌شود.")
        pipe = MeetingPipeline(hf_token=tok)
        path, ref_turns = a.audio, None
        if a.synthetic:
            import soundfile as sf
            from meetlens.manifest import load_manifest
            from meetlens.synthetic_meeting import build_meeting
            wav, ref_turns, _ = build_meeting(load_manifest())
            path = str(DATA_DIR / "synthetic_meeting.wav"); sf.write(path, wav, 16000)
        if not path:
            raise SystemExit("--audio یا --synthetic را مشخص کنید.")
        res = pipe.run(path, language=a.language)
        if ref_turns and res["diarization_turns"]:
            from meetlens.layers.l3_diarization import der_against
            res["DER_synthetic_nonoverlap_pct"] = der_against(ref_turns, res["diarization_turns"])
            res["reference_turns"] = ref_turns
        save_json("meeting.json", res)
        print({k: res[k] for k in ("layer_seconds", "total_sec", "rtfx", "summary") if k in res})

    elif a.stage == "figures":
        from meetlens.figures import make_all
        print("ساخته شد:", make_all())


if __name__ == "__main__":
    main()
