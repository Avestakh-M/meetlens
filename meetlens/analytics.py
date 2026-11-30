"""لایه ۴ — تحلیل: همه‌چیز روی جدول نتایج (pandas). بدون وابستگی به مدل/GPU، پس قابل تست است."""
import numpy as np
import pandas as pd

DUR_BINS = [0, 5, 10, 15, 20, 40]
DUR_LABELS = ["<5s", "5-10s", "10-15s", "15-20s", ">20s"]


def load_results(path) -> pd.DataFrame:
    df = pd.read_parquet(path)                   # پوشه‌ای از پارتیشن‌ها هم خوانده می‌شود
    df["errors"] = df["errors"].apply(lambda x: list(x) if x is not None else [])
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["errors_n"] = df["S"] + df["D"] + df["I"]
    df["wer_file"] = np.where(df["N"] > 0, df["errors_n"] / df["N"].where(df["N"] > 0, 1) * 100, np.nan)
    df["duration_bucket"] = pd.cut(df["duration_sec"], bins=DUR_BINS, labels=DUR_LABELS)
    df["proc_sec"] = df["asr_sec"] + (df["prep_sec"] if "prep_sec" in df.columns else 0.0)
    df["rtf"] = df["proc_sec"] / df["duration_sec"]
    return df


def corpus_wer(df) -> float:
    """WER تجمعی (وزن‌دار بر اساس تعداد کلمات مرجع)، نه میانگین WER فایل‌ها."""
    return float(df["errors_n"].sum() / df["N"].sum() * 100)


def group_summary(df, by) -> pd.DataFrame:
    g = df.groupby(by, observed=True).agg(
        n_files=("file_id", "count"), audio_sec=("duration_sec", "sum"), words=("N", "sum"),
        errors=("errors_n", "sum"), proc_sec=("proc_sec", "sum")).reset_index()
    g["hours"] = g["audio_sec"] / 3600
    g["wer"] = g["errors"] / g["words"] * 100
    g["rtfx"] = g["audio_sec"] / g["proc_sec"]
    return g


def cluster_bootstrap_wer(df, cluster="speaker", n_boot=2000, seed=42, alpha=0.05):
    """فاصله اطمینان WER با بازنمونه‌گیری در سطح گوینده (فایل‌های یک گوینده مستقل نیستند)."""
    g = df.groupby(cluster).agg(e=("errors_n", "sum"), n=("N", "sum"))
    e, n = g["e"].to_numpy(float), g["n"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(e), size=(n_boot, len(e)))
    w = e[idx].sum(1) / n[idx].sum(1) * 100
    return float(np.percentile(w, 100 * alpha / 2)), float(np.percentile(w, 100 * (1 - alpha / 2)))


def spearman(df, x, y):
    from scipy import stats
    d = df[[x, y]].dropna()
    r, p = stats.spearmanr(d[x], d[y])
    return float(r), float(p)


def top_errors(df, k=15) -> pd.DataFrame:
    s = df[["errors"]].explode("errors").dropna()
    if s.empty:
        return pd.DataFrame(columns=["type", "item", "count", "share_pct"])
    s["type"] = s["errors"].str[0]
    s["item"] = s["errors"].str[2:]
    c = s.groupby(["type", "item"]).size().reset_index(name="count").sort_values("count", ascending=False)
    c["share_pct"] = c["count"] / c["count"].sum() * 100
    return c.head(k).reset_index(drop=True)


def error_type_split(df) -> dict:
    tot = float(df["errors_n"].sum())
    return {"substitution_pct": float(df["S"].sum() / tot * 100), "deletion_pct": float(df["D"].sum() / tot * 100),
            "insertion_pct": float(df["I"].sum() / tot * 100)}


def error_concentration(df, by="speaker", top_frac=0.1) -> dict:
    """بدترین top_frac گویندگان (بر حسب WER) چه سهمی از خطاها و از کلمات دارند؟"""
    g = group_summary(df, by).sort_values("wer", ascending=False)
    k = max(1, int(np.ceil(top_frac * len(g))))
    top = g.head(k)
    return {"top_frac": top_frac, "n_groups": int(len(g)), "n_top": k,
            "share_of_errors_pct": float(top["errors"].sum() / g["errors"].sum() * 100),
            "share_of_words_pct": float(top["words"].sum() / g["words"].sum() * 100)}


# ---------- مقیاس‌پذیری ----------
def check_single_device(timings, what="اندازه‌گیری"):
    devs = {x.get("device") for x in timings}
    if len(devs) > 1:
        raise ValueError(f"{what} روی دستگاه‌های مختلف گرفته شده ({sorted(map(str, devs))}) و قابل ترکیب نیست؛ "
                         "فقط اندازه‌گیری‌های یک دستگاه را نگه دارید یا همه را روی یک دستگاه دوباره بگیرید.")


def scaling_table(timings) -> pd.DataFrame:
    check_single_device(timings, "مقیاس‌پذیری")
    t = pd.DataFrame(timings).sort_values("n_workers").reset_index(drop=True)
    base = float(t.loc[t["n_workers"] == t["n_workers"].min(), "wall_sec"].iloc[0])
    p0 = int(t["n_workers"].min())
    t["speedup"] = base / t["wall_sec"] * 1.0
    t["efficiency"] = t["speedup"] / (t["n_workers"] / p0)
    return t


def amdahl_speedup(p, f):
    return 1.0 / (f + (1.0 - f) / np.asarray(p, float))


def fit_amdahl(workers, speedups) -> dict:
    from scipy.optimize import minimize_scalar
    w, s = np.asarray(workers, float), np.asarray(speedups, float)
    res = minimize_scalar(lambda f: float(np.sum((amdahl_speedup(w, f) - s) ** 2)),
                          bounds=(1e-6, 1.0), method="bounded")
    f = float(res.x)
    return {"serial_fraction": f, "max_speedup": 1.0 / f}


def fit_volume(timings) -> dict:
    """wall_sec ≈ a·hours + b  →  a: ثانیه به ازای هر ساعت صوت، b: سربار ثابت."""
    check_single_device(timings, "اندازه‌گیری حجم")
    t = pd.DataFrame(timings)
    x, y = t["audio_hours"].to_numpy(float), t["wall_sec"].to_numpy(float)
    a, b = np.polyfit(x, y, 1)
    pred = a * x + b
    ss_res, ss_tot = float(np.sum((y - pred) ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {"sec_per_audio_hour": float(a), "fixed_overhead_sec": float(b),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else 1.0}


def build_report(df) -> dict:
    lo, hi = cluster_bootstrap_wer(df)
    r_dur, p_dur = spearman(df, "duration_sec", "wer_file")
    r_rtf, p_rtf = spearman(df, "duration_sec", "rtf")
    def rec(g): return g.astype({c: str for c in g.select_dtypes("category").columns}).to_dict("records")
    dev = {}
    if "device" in df.columns:
        dev["devices"] = sorted(df["device"].dropna().unique().tolist())
        if len(dev["devices"]) > 1:
            dev["mixed_devices_warning"] = "ردیف‌ها روی چند دستگاه پردازش شده‌اند؛ معیارهای زمان/سرعت را جدا بر اساس by_device بخوانید."
            dev["by_device"] = rec(group_summary(df, "device"))
    return {**dev,
        "n_files": int(len(df)), "audio_hours": float(df["duration_sec"].sum() / 3600),
        "n_speakers": int(df["speaker"].nunique()), "total_ref_words": int(df["N"].sum()),
        "corpus_wer_pct": corpus_wer(df), "wer_ci95_speaker_bootstrap": [lo, hi],
        "error_type_split": error_type_split(df),
        "by_gender": rec(group_summary(df, "gender")),
        "by_duration": rec(group_summary(df, "duration_bucket")),
        "spearman_wer_vs_duration": {"rho": r_dur, "p": p_dur},
        "spearman_rtf_vs_duration": {"rho": r_rtf, "p": p_rtf},
        "error_concentration_top10pct_speakers": error_concentration(df),
        "top_errors": top_errors(df, 15).to_dict("records"),
        "throughput_rtfx_sum": float(df["duration_sec"].sum() / df["proc_sec"].sum()),
    }
