"""رفع خطای «libcublas.so.12 / libcudnn not found» در کولب: پیش‌بارگذاری کتابخانه‌های NVIDIA نصب‌شده با pip
(nvidia-cublas-cu12، nvidia-cudnn-cu12). روی CPU یا اگر آن بسته‌ها نصب نباشند، هیچ کاری نمی‌کند."""
import ctypes, glob, importlib, importlib.util, os


def _lib_dirs():
    importlib.invalidate_caches()
    dirs = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ModuleNotFoundError, ValueError):
            continue
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                d = os.path.join(loc, "lib")
                if os.path.isdir(d):
                    dirs.append(d)
    return dirs


def ensure_cuda_libs():
    """مسیر کتابخانه‌ها را به LD_LIBRARY_PATH می‌افزاید و آن‌ها را با RTLD_GLOBAL بارگذاری می‌کند.
    خروجی: لیست فایل‌های بارگذاری‌شده (خالی اگر چیزی لازم نبود)."""
    dirs = _lib_dirs()
    if not dirs:
        return []
    os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")]).strip(":")
    files = [f for d in dirs for f in sorted(glob.glob(os.path.join(d, "lib*.so*")))]
    loaded, pending = [], files
    for _ in range(2):                       # دور دوم برای کتابخانه‌هایی که به بقیه وابسته‌اند
        still = []
        for f in pending:
            try:
                ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL); loaded.append(f)
            except OSError:
                still.append(f)
        pending = still
    return loaded
