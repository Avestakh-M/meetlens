"""منطق «قبلاً انجام شده؛ رد شود». تصمیم بر اساس نتایج ذخیره‌شده است، نه حافظه نوت‌بوک؛
پس بعد از قطع شدن یا ریست نشست، اجرای دوباره سلول‌ها فقط کارهای باقی‌مانده را انجام می‌دهد."""
import json
from pathlib import Path


def current_device() -> str:
    try:
        import torch
        return "GPU" if torch.cuda.is_available() else "CPU"
    except ImportError:
        return "CPU"


def load_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def split_by_config(entries, **cfg):
    """اندازه‌گیری‌هایی که با تنظیمات فعلی (مدل، حجم، ...) یکی‌اند را نگه می‌دارد. خروجی: (نگه‌داشته‌شده‌ها، تعداد ردشده‌ها)."""
    kept = [e for e in entries if all(e.get(k) == v for k, v in cfg.items())]
    return kept, len(entries) - len(kept)


def find_entry(entries, **key):
    for e in entries:
        if all(e.get(k) == v for k, v in key.items()):
            return e
    return None


def check_device(entries, current, name):
    devs = {e.get("device") for e in entries}
    if entries and devs != {current}:
        raise SystemExit(f"{name} شامل اندازه‌گیری روی {sorted(map(str, devs))} است ولی اکنون روی {current} هستید؛ "
                         "برای جلوگیری از ترکیب دستگاه‌ها متوقف شد. دستگاه قبلی را برگردانید یا با --force از اول بگیرید.")


def archive_json(json_dir, name):
    json_dir = Path(json_dir)
    p = json_dir / name
    i = 1
    while (json_dir / f"{p.stem}.old{i}.json").exists():
        i += 1
    dst = json_dir / f"{p.stem}.old{i}.json"
    p.rename(dst)
    return dst


def check_full_config(json_dir, has_parts, cfg, force):
    """جلوگیری از ادامه دادن `full` با مدل/زیرمجموعه متفاوت (ترکیب بی‌صدای دو آزمایش)."""
    p = Path(json_dir) / "full_config.json"
    old = load_json(p)
    if force or not has_parts:
        p.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        return
    if old is None:
        raise SystemExit("نتایج قبلی full بدون ثبت تنظیمات وجود دارد؛ برای اطمینان از اینکه مدل‌ها ترکیب نمی‌شوند، با --force از اول بگیرید.")
    if old != cfg:
        raise SystemExit(f"نتایج قبلی full با تنظیمات {old} گرفته شده ولی اکنون {cfg} خواسته‌اید؛ "
                         "ترکیبشان معتبر نیست. با --force از اول بگیرید یا همان تنظیمات قبلی را بدهید.")


def archive_dir(path):
    path = Path(path)
    i = 1
    while (path.parent / f"{path.name}.old{i}").exists():
        i += 1
    dst = path.parent / f"{path.name}.old{i}"
    path.rename(dst)
    return dst


def _default_device_reader(out_dir):
    """مجموعه دستگاه‌های ثبت‌شده در پارتیشن‌های Parquet؛ None اگر خوانده نشد (مثلاً نتایج قدیمی بدون ستون device)."""
    try:
        import pandas as pd
        return set(pd.read_parquet(out_dir, columns=["device"])["device"].dropna().unique())
    except Exception:
        return None


def archive_other_device_results(json_dir, parquet_dir, current, read_devices=_default_device_reader):
    """نتایج scaling/volume/full که روی دستگاه دیگر (یا با دستگاه نامعلوم) گرفته شده‌اند را بایگانی می‌کند (حذف نمی‌کند)،
    تا با نتایج دستگاه فعلی ترکیب نشوند. خروجی: لیست مسیرهای بایگانی‌شده."""
    moved = []
    for name in ("scaling.json", "volume.json"):
        entries = load_json(Path(json_dir) / name)
        if entries and {e.get("device") for e in entries} != {current}:
            moved.append(str(archive_json(json_dir, name)))
    out = Path(parquet_dir) / "asr_full"
    if out.exists() and any(out.glob("part-*.parquet")):
        if read_devices(out) != {current}:
            moved.append(str(archive_dir(out)))
    return moved
