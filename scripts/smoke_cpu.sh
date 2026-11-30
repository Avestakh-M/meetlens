#!/usr/bin/env bash
# آزمون دودی: همه مراحل با مدل tiny و حجم بسیار کم. اعداد این اجرا برای گزارش نیست.
set -e
export MEETLENS_RESULTS="${MEETLENS_RESULTS:-results}_smoke"
echo "نتایج آزمون در: $MEETLENS_RESULTS"
step() { echo; echo "=== $1 ==="; }

step "1/8 manifest";   python -m meetlens manifest
step "2/8 scaling";    python -m meetlens scaling --hours 0.05 --workers 1 2 3 --model tiny
step "3/8 volume";     python -m meetlens volume --workers 1 --hours-list 0.02 0.04 0.06 --model tiny
step "4/8 full";       python -m meetlens full --workers 1 --limit-hours 0.1 --model tiny --resume
step "5/8 resume (باید بگوید همه قبلاً پردازش شده‌اند)"
python -m meetlens full --workers 1 --limit-hours 0.1 --model tiny --resume
step "6/8 analyze";    python -m meetlens analyze
step "7/8 figures";    python -m meetlens figures
step "8/8 meeting (L1-L3، بدون خلاصه‌سازی)"
python -m meetlens meeting --synthetic --model tiny --no-summary

echo; echo "SMOKE TEST PASSED (بدون خلاصه‌سازی)."
echo "برای L4/L5:  python -m meetlens meeting --synthetic --model tiny   (mT5 را دانلود می‌کند)"
