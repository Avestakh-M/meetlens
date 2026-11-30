"""تست فرمول‌های لایه تحلیل با داده ساختگی (فقط درستی ریاضی؛ این اعداد نتیجه پژوهش نیستند)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from meetlens import analytics as A


def synth():
    rng = np.random.default_rng(0)
    rows = []
    for spk in range(20):
        for u in range(30):
            N = int(rng.integers(5, 60)); S = int(rng.binomial(N, 0.03 + 0.002 * spk))
            rows.append({"file_id": f"{spk}-{u}", "speaker": str(spk), "gender": "M" if spk % 2 else "F",
                         "duration_sec": float(rng.uniform(2, 30)), "asr_sec": float(rng.uniform(0.2, 2)),
                         "N": N, "S": S, "D": 1 if u % 7 == 0 else 0, "I": 0,
                         "errors": [f"S:cat>cut"] * S + (["D:the"] if u % 7 == 0 else [])})
    return A.add_features(pd.DataFrame(rows))


def test_corpus_wer_is_weighted():
    df = pd.DataFrame({"file_id": ["a", "b"], "speaker": ["1", "2"], "duration_sec": [5.0, 5.0], "asr_sec": [1.0, 1.0],
                       "N": [10, 90], "S": [5, 0], "D": [0, 0], "I": [0, 0], "errors": [[], []]})
    df = A.add_features(df)
    assert abs(A.corpus_wer(df) - 5.0) < 1e-9          # 5/100، نه میانگین (50% و 0%)


def test_bootstrap_ci_contains_estimate():
    df = synth(); lo, hi = A.cluster_bootstrap_wer(df, n_boot=500)
    assert lo <= A.corpus_wer(df) <= hi and hi > lo


def test_amdahl_recovers_serial_fraction():
    w = np.array([1, 2, 4, 8, 16]); s = A.amdahl_speedup(w, 0.10)
    fit = A.fit_amdahl(w, s)
    assert abs(fit["serial_fraction"] - 0.10) < 0.01 and abs(fit["max_speedup"] - 10) < 1


def test_scaling_table_and_volume_fit():
    t = A.scaling_table([{"n_workers": 1, "wall_sec": 100.0}, {"n_workers": 2, "wall_sec": 60.0}, {"n_workers": 4, "wall_sec": 40.0}])
    assert abs(t.loc[1, "speedup"] - 100 / 60) < 1e-9 and abs(t.loc[2, "efficiency"] - 0.625) < 1e-9
    v = A.fit_volume([{"audio_hours": h, "wall_sec": 200 * h + 30} for h in (0.5, 1, 2, 4)])
    assert abs(v["sec_per_audio_hour"] - 200) < 1e-6 and abs(v["fixed_overhead_sec"] - 30) < 1e-6 and v["r2"] > 0.999


def test_top_errors_and_concentration_and_report():
    df = synth()
    te = A.top_errors(df, 5)
    assert te.iloc[0]["item"] == "cat>cut" and te.iloc[0]["type"] == "S"
    c = A.error_concentration(df, top_frac=0.1)
    assert c["n_top"] == 2 and 0 < c["share_of_errors_pct"] <= 100
    rep = A.build_report(df)
    import json; json.dumps(rep)                         # قابل ذخیره به JSON باشد
    assert rep["n_speakers"] == 20 and rep["n_files"] == 600


def test_mixed_devices_rejected_and_flagged():
    mixed = [{"n_workers": 1, "wall_sec": 100.0, "device": "GPU"}, {"n_workers": 2, "wall_sec": 90.0, "device": "CPU"}]
    for fn in (A.scaling_table, ):
        try:
            fn(mixed); raise AssertionError("باید خطا می‌داد")
        except ValueError:
            pass
    try:
        A.fit_volume([{"audio_hours": 1, "wall_sec": 10, "device": "GPU"}, {"audio_hours": 2, "wall_sec": 20, "device": "CPU"}])
        raise AssertionError("باید خطا می‌داد")
    except ValueError:
        pass
    same = [{"n_workers": 1, "wall_sec": 100.0, "device": "GPU"}, {"n_workers": 2, "wall_sec": 60.0, "device": "GPU"}]
    assert len(A.scaling_table(same)) == 2
    df = synth(); df["device"] = ["GPU" if i % 2 else "CPU" for i in range(len(df))]
    rep = A.build_report(df)
    assert rep["devices"] == ["CPU", "GPU"] and "mixed_devices_warning" in rep and len(rep["by_device"]) == 2
    df["device"] = "GPU"
    assert "mixed_devices_warning" not in A.build_report(df)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)
