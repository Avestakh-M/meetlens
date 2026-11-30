# شروع کار با MeetLens (به ترتیب)

1. **حساب‌ها:** یک حساب GitHub و یک حساب Hugging Face بسازید.
2. **ریپو:** در GitHub ← New repository ← نام `meetlens` ← Public ← بدون README/LICENSE (چون در پروژه هست).
3. **آپلود:** یا با git (دستورها پایین) یا از وب: Add file ← Upload files و کشیدن *محتوای* پوشه (نه خود zip).
4. **جایگزینی نام‌ها:** در `README.md`، نوت‌بوک، `pyproject.toml` و `LICENSE` عبارت‌های `Avestakh-M` و `Mohammad Avestakh` را عوض کنید.
5. **Hugging Face:** یک توکن Read بسازید و شرایط دو مدل `pyannote/speaker-diarization-3.1` و `pyannote/segmentation-3.0` را بپذیرید.
6. **کولب:** نوت‌بوک را از GitHub باز کنید (یا با دکمه Open in Colab)، Runtime را T4 GPU بگذارید، توکن را در Secrets با نام `HF_TOKEN` ذخیره کنید.
7. **اجرا:** سلول‌ها را به ترتیب اجرا کنید. اول «آزمون سریع» را ببینید که خطا ندارد.
8. **نتایج:** `results.zip` را دانلود و در گیت‌هاب کامیت کنید.
9. **مقاله و ارائه:** `analytics_report.json`، `scaling.json`، `volume.json`، `meeting.json` و نمودارها را بفرستید تا مقاله و اسلایدها بر پایه آن‌ها نوشته شود.

```bash
cd meetlens
git init && git add . && git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/Avestakh-M/meetlens.git
git push -u origin main
```
