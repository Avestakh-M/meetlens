"""نمودارها فقط از JSON/Parquet واقعی ساخته می‌شوند؛ هیچ عددی در کد hard-code نیست."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import analytics as A
from .config import JSON_DIR, FIG_DIR, PARQUET_DIR


def _load(name):
    p = JSON_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def _load_single_device(name):
    d = _load(name)
    if d and len({x.get("device") for x in d}) > 1:
        print(f"هشدار: {name} اندازه‌گیری روی چند دستگاه دارد؛ نمودارش ساخته نشد.")
        return None
    return d


def _save(fig, name, made):
    fig.tight_layout(); fig.savefig(FIG_DIR / name, dpi=200); plt.close(fig); made.append(name)


def make_all():
    made = []
    sc = _load_single_device("scaling.json")
    if sc:
        t = A.scaling_table(sc)
        fit = A.fit_amdahl(t["n_workers"], t["speedup"]) if len(t) >= 3 else None
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(t["n_workers"], t["n_workers"] / t["n_workers"].min(), "--", color="gray", label="ideal")
        ax[0].plot(t["n_workers"], t["speedup"], "o-", label="measured")
        if fit:
            xs = np.linspace(t["n_workers"].min(), t["n_workers"].max(), 50)
            ax[0].plot(xs, A.amdahl_speedup(xs / t["n_workers"].min(), fit["serial_fraction"]), ":", label=f'Amdahl fit (f={fit["serial_fraction"]:.2f})')
        ax[0].set_xlabel("workers"); ax[0].set_ylabel("speedup"); ax[0].legend()
        ax[1].plot(t["n_workers"], t["efficiency"], "o-"); ax[1].set_ylim(0, 1.1)
        ax[1].set_xlabel("workers"); ax[1].set_ylabel("efficiency")
        dev = t["device"].iloc[0]
        fig.suptitle(f"Worker scaling on one {dev} (workers share the device)")
        _save(fig, "fig_scaling.png", made)
    vol = _load_single_device("volume.json")
    if vol and len(vol) >= 2:
        v = A.fit_volume(vol)
        h = [x["audio_hours"] for x in vol]; w = [x["wall_sec"] for x in vol]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(h, w, "o"); xs = np.linspace(0, max(h), 20)
        ax.plot(xs, v["sec_per_audio_hour"] * xs + v["fixed_overhead_sec"], "--", label=f'fit: {v["sec_per_audio_hour"]:.0f}s/h, R²={v["r2"]:.3f}')
        ax.set_xlabel("audio volume (hours)"); ax.set_ylabel("wall time (s)"); ax.legend()
        ax.set_title("Volume scaling (fixed workers)")
        _save(fig, "fig_volume.png", made)
    mt = _load("meeting.json")
    if mt and mt.get("layer_seconds"):
        ls = mt["layer_seconds"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([k.split("_")[0] for k in ls], list(ls.values()), edgecolor="k")
        ax.set_ylabel("seconds"); ax.set_title(f'Per-layer latency (audio {mt["audio"]["duration_sec"]:.0f}s)')
        _save(fig, "fig_layer_latency.png", made)
    p = PARQUET_DIR / "asr_full"
    if p.exists():
        df = A.load_results(p)
        g = A.group_summary(df, "duration_bucket")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(g["duration_bucket"].astype(str), g["wer"], edgecolor="k")
        ax.set_xlabel("utterance duration"); ax.set_ylabel("corpus WER (%)"); ax.set_title("WER by utterance duration")
        _save(fig, "fig_wer_duration.png", made)
        s = A.group_summary(df, "speaker").sort_values("errors", ascending=False)
        cum_e = s["errors"].cumsum() / s["errors"].sum() * 100
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(np.arange(1, len(s) + 1) / len(s) * 100, cum_e, "o-")
        ax.plot([0, 100], [0, 100], "--", color="gray")
        ax.set_xlabel("% of speakers (most errors first)"); ax.set_ylabel("cumulative % of errors")
        ax.set_title("Error concentration across speakers")
        _save(fig, "fig_error_concentration.png", made)
        te = A.top_errors(df, 15)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh((te["type"] + ":" + te["item"])[::-1], te["count"][::-1])
        ax.set_xlabel("count"); ax.set_title("Most frequent word errors (S=substitution, D=deletion, I=insertion)")
        _save(fig, "fig_top_errors.png", made)
        gg = A.group_summary(df, "gender")
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.bar(gg["gender"], gg["wer"], edgecolor="k"); ax.set_ylabel("corpus WER (%)"); ax.set_title("WER by speaker gender")
        _save(fig, "fig_wer_gender.png", made)
    return made
