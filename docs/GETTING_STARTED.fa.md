# شروع کار با MeetLens

1. ریپو را در GitHub بسازید و محتوای پروژه را آپلود کنید (Add file ← Upload files).
2. در Hugging Face یک توکن Read بسازید و شرایط مدل‌های `pyannote/speaker-diarization-3.1` و `pyannote/segmentation-3.0` را بپذیرید. توکن را در Colab ← Secrets با نام `HF_TOKEN` ذخیره کنید.
3. نوت‌بوک `notebooks/01_full_pipeline_colab.ipynb` را با دکمه Open in Colab باز کنید و **File ← Save a copy in Drive** بزنید.
4. Runtime را روی **T4 GPU** بگذارید و **Runtime ← Run all** را بزنید (بار اول اجازه دسترسی به Drive را بدهید).
5. اگر وسط کار قطع شد یا سهمیه GPU تمام شد: بعداً دوباره Run all؛ مراحل تمام‌شده رد می‌شوند.
6. بعد از پایان، نتایج در `BigData/meetlens_results` روی Drive هستند (`json/`، `parquet/`، `figures/`).
