#!/usr/bin/env bash
# اجرای کامل مطالعه نهایی روی GPU در یک نشست. اگر GPU نباشد، همان ابتدا متوقف می‌شود
# تا نتایج CPU با GPU قاطی نشوند. نتایج در MEETLENS_RESULTS (ترجیحاً Drive) نوشته می‌شود.
set -e
python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("GPU در دسترس نیست؛ اجرا متوقف شد تا نتایج CPU با GPU قاطی نشود.")
print("GPU:", torch.cuda.get_device_name(0))
PY
step() { echo; echo "=== $1 === $(date +%H:%M:%S)"; }

step "1/7 manifest";            python -m meetlens manifest
step "2/7 scaling (worker)";    python -m meetlens scaling --hours 1 --workers 1 2 3
step "3/7 volume";              python -m meetlens volume --workers 1 --hours-list 0.25 0.5 1 2
step "4/7 full (کل پیکره)";      python -m meetlens full --workers 1 --resume
step "5/7 analyze + figures";   python -m meetlens analyze; python -m meetlens figures
step "6/7 meeting (L1-L5)";     python -m meetlens meeting --synthetic; python -m meetlens figures
step "7/7 تمام"; echo "همه مراحل تمام شد. ابتدا سلول «همگام‌سازی با Drive» را اجرا کنید، سپس Runtime را Disconnect and delete کنید."
