"""تست منطق «رد شدن کارهای انجام‌شده» (resume). CLI در یک پردازه جدا و با run_distributed ساختگی اجرا می‌شود
(فقط برای آزمون منطق تصمیم‌گیری؛ هیچ مدل یا نتیجه واقعی‌ای ساخته نمی‌شود)."""
import json, os, pathlib, subprocess, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from meetlens import resume as R

REPO = str(pathlib.Path(__file__).resolve().parent.parent)

DRIVER = r'''
import sys, pathlib
import pandas as pd
import meetlens.distributed as D, meetlens.manifest as M
calls = []
def fake_run(df, n_workers, out_dir, shard_size=16, model_size="small", keep_output=True, resume=False):
    calls.append(n_workers)
    p = pathlib.Path(out_dir); p.mkdir(parents=True, exist_ok=True); (p / "part-00000.parquet").write_text("x")
    return {"n_workers": n_workers, "n_files": len(df), "audio_hours": 1.0, "wall_sec": 10.0 / n_workers, "device": "CPU", "model": model_size}
D.run_distributed = fake_run
M.load_manifest = M.ensure_manifest = lambda: pd.DataFrame({"file_id": ["a", "b"], "duration_sec": [1800.0, 1800.0]})
M.sample_hours = lambda df, h, seed=42: df
from meetlens.cli import main
sys.argv = ["meetlens"] + sys.argv[1:]
main()
print("CALLS", calls)
'''


def run_cli(tmp, *args):
    env = dict(os.environ, MEETLENS_HOME=tmp, MEETLENS_RESULTS=os.path.join(tmp, "res"), PYTHONPATH=REPO)
    p = subprocess.run([sys.executable, "-c", DRIVER, *args], env=env, capture_output=True, text=True)
    calls = None
    for line in p.stdout.splitlines():
        if line.startswith("CALLS"):
            calls = json.loads(line[len("CALLS"):])
    return p.returncode, calls, p.stdout + p.stderr


def test_helpers():
    e = [{"n_workers": 1, "model": "small", "device": "GPU"}, {"n_workers": 2, "model": "tiny", "device": "GPU"}]
    kept, dropped = R.split_by_config(e, model="small")
    assert len(kept) == 1 and dropped == 1
    assert R.find_entry(e, n_workers=2)["model"] == "tiny" and R.find_entry(e, n_workers=9) is None
    R.check_device(e, "GPU", "x")
    try:
        R.check_device(e, "CPU", "x"); raise AssertionError("باید SystemExit می‌داد")
    except SystemExit:
        pass


def test_scaling_skips_done_and_archives_changed_config():
    with tempfile.TemporaryDirectory() as tmp:
        rc, calls, out = run_cli(tmp, "scaling", "--hours", "1", "--workers", "1", "2"); assert rc == 0 and calls == [1, 2], out
        rc, calls, out = run_cli(tmp, "scaling", "--hours", "1", "--workers", "1", "2"); assert rc == 0 and calls == [], out     # همه رد شد
        rc, calls, out = run_cli(tmp, "scaling", "--hours", "1", "--workers", "1", "2", "4"); assert calls == [4], out           # فقط باقی‌مانده
        rc, calls, out = run_cli(tmp, "scaling", "--hours", "1", "--workers", "1", "2", "--model", "tiny")
        assert calls == [1, 2], out                                                                                           # مدل عوض شد: از اول
        assert (pathlib.Path(tmp) / "res" / "json" / "scaling.old1.json").exists()                                           # قدیمی بایگانی شد
        saved = json.loads((pathlib.Path(tmp) / "res" / "json" / "scaling.json").read_text())
        assert {x["model"] for x in saved} == {"tiny"}                                                                       # ترکیب نشد


def test_volume_skips_done():
    with tempfile.TemporaryDirectory() as tmp:
        rc, calls, out = run_cli(tmp, "volume", "--workers", "1", "--hours-list", "0.1", "0.2"); assert calls == [1, 1], out
        rc, calls, out = run_cli(tmp, "volume", "--workers", "1", "--hours-list", "0.1", "0.2"); assert calls == [], out
        rc, calls, out = run_cli(tmp, "volume", "--workers", "1", "--hours-list", "0.1", "0.2", "0.4"); assert calls == [1], out


def test_full_refuses_mixing_models_unless_forced():
    with tempfile.TemporaryDirectory() as tmp:
        rc, calls, out = run_cli(tmp, "full", "--workers", "1", "--model", "tiny"); assert rc == 0 and calls == [1], out
        rc, calls, out = run_cli(tmp, "full", "--workers", "1", "--model", "tiny"); assert rc == 0, out          # همان تنظیمات: مجاز
        rc, calls, out = run_cli(tmp, "full", "--workers", "1", "--model", "small")
        assert rc != 0 and calls is None and "--force" in out, out                                                # مدل عوض شد: رد
        rc, calls, out = run_cli(tmp, "full", "--workers", "1", "--model", "small", "--force"); assert rc == 0 and calls == [1], out


def test_data_cache_marker_and_reextract_after_partial():
    """استخراج از tar کش‌شده (بدون شبکه)، نشانگر کامل‌بودن، و استخراج دوباره اگر ناقص مانده باشد."""
    import tarfile
    code = "from meetlens.data import download_librispeech as d; print('ROOT', d())"
    with tempfile.TemporaryDirectory() as tmp:
        cache = pathlib.Path(tmp) / "cache"; cache.mkdir()
        src = pathlib.Path(tmp) / "src" / "LibriSpeech" / "test-clean" / "1" / "2"; src.mkdir(parents=True)
        (src / "1-2-0000.flac").write_text("x")
        with tarfile.open(cache / "test-clean.tar.gz", "w:gz") as t:
            t.add(pathlib.Path(tmp) / "src" / "LibriSpeech", arcname="LibriSpeech")
        env = dict(os.environ, MEETLENS_HOME=os.path.join(tmp, "home"), MEETLENS_CACHE=str(cache), PYTHONPATH=REPO)
        run = lambda: subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        p = run(); assert p.returncode == 0, p.stderr
        base = pathlib.Path(tmp) / "home" / "data" / "LibriSpeech"
        assert (base / "test-clean" / "1" / "2" / "1-2-0000.flac").exists() and (base / ".test-clean.complete").exists()
        assert (cache / "test-clean.tar.gz").exists()                       # tar روی کش می‌ماند
        (base / ".test-clean.complete").unlink(); (base / "test-clean" / "1" / "2" / "1-2-0000.flac").unlink()   # استخراج ناقص
        p = run(); assert p.returncode == 0, p.stderr
        assert (base / "test-clean" / "1" / "2" / "1-2-0000.flac").exists()   # دوباره استخراج شد


def test_status_reports_done_and_missing():
    with tempfile.TemporaryDirectory() as tmp:
        rc, _, out = run_cli(tmp, "status"); assert rc == 0 and "✗ scaling" in out and "✗ full" in out, out
        run_cli(tmp, "scaling", "--hours", "1", "--workers", "1", "2")
        rc, _, out = run_cli(tmp, "status"); assert rc == 0 and "✓ scaling" in out and "1w=" in out and "2w=" in out, out


def test_gpu_all_refuses_on_cpu():
    with tempfile.TemporaryDirectory() as tmp:
        rc, _, out = run_cli(tmp, "gpu-all")
        assert rc != 0 and "GPU" in out, out
        assert not (pathlib.Path(tmp) / "res" / "json" / "scaling.json").exists()      # هیچ مرحله‌ای اجرا نشد


def test_stages_do_not_require_prior_manifest_stage():
    """scaling/volume/full بدون اجرای قبلی manifest هم باید کار کنند (ensure_manifest)."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, calls, out = run_cli(tmp, "full", "--workers", "1", "--model", "tiny"); assert rc == 0 and calls == [1], out


def test_archive_other_device_results():
    with tempfile.TemporaryDirectory() as tmp:
        j, pq = pathlib.Path(tmp) / "json", pathlib.Path(tmp) / "parquet"
        (pq / "asr_full").mkdir(parents=True); j.mkdir()
        (j / "scaling.json").write_text(json.dumps([{"n_workers": 1, "device": "CPU"}]))
        (j / "volume.json").write_text(json.dumps([{"n_workers": 1, "device": "GPU"}]))
        (pq / "asr_full" / "part-00000.parquet").write_text("x")
        moved = R.archive_other_device_results(j, pq, "GPU", read_devices=lambda d: {"CPU"})
        assert len(moved) == 2                                                                  # scaling (CPU) و asr_full (CPU)
        assert not (j / "scaling.json").exists() and (j / "scaling.old1.json").exists()         # بایگانی شد، حذف نشد
        assert (j / "volume.json").exists()                                                      # GPU: دست‌نخورده
        assert not (pq / "asr_full").exists() and (pq / "asr_full.old1" / "part-00000.parquet").exists()
        # دستگاه نامعلوم (نتایج قدیمی بدون ستون device) هم بایگانی می‌شود؛ دستگاه یکسان نه
        (pq / "asr_full").mkdir(); (pq / "asr_full" / "part-00000.parquet").write_text("x")
        assert R.archive_other_device_results(j, pq, "GPU", read_devices=lambda d: {"GPU"}) == []
        assert len(R.archive_other_device_results(j, pq, "GPU", read_devices=lambda d: None)) == 1


def test_notebook_is_run_all_safe():
    """Run all نباید دو مسیر موازی بسازد، چیزی را در پس‌زمینه رها کند، یا Drive را قبل از پایان کار جدا کند."""
    nb = json.load(open(pathlib.Path(REPO) / "notebooks" / "01_full_pipeline_colab.ipynb", encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    allcode = "\n".join(codes)
    assert "nohup" not in allcode and "&\n" not in allcode and "files.download" not in allcode
    assert allcode.count("meetlens gpu-all") == 1                        # فقط یک مسیر اجرای اصلی
    for step in ("meetlens scaling", "meetlens volume", "meetlens full", "scripts/"):
        assert step not in allcode, step                                 # مراحل جدا/اسکریپت‌ها حذف شده‌اند
    flush = [i for i, c in enumerate(codes) if "flush_and_unmount" in c]
    assert flush == [len(codes) - 1]                                     # آخرین سلول
    assert [i for i, c in enumerate(codes) if "gpu-all" in c][0] < flush[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)
