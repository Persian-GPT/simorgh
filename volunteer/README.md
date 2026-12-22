# برنامه‌ی داوطلب سیمرغ | Simorgh volunteer app

[فارسی](#فارسی) · [English](#english)

## فارسی

با این برنامه کارت گرافیکت توی ساختن مدل زبانی فارسی شریک می‌شه. همه‌چی رایگان و داوطلبانه‌ست و مدل نهایی کاملاً رایگان و بازمتن منتشر می‌شه.

### حداقل سخت‌افزار
- کارت گرافیک NVIDIA با ۸ گیگ حافظه یا بیشتر
- ۱۶ گیگ رم و ۲۰ گیگ فضای خالی
- اینترنت پایدار (هر دور حدود ۲۰۰ تا ۴۰۰ مگابایت ردوبدل می‌شه)

### نصب و اجرا
**ویندوز:** پایتون ۳.۱۲ رو نصب کن، بعد روی `volunteer\start_windows.bat` دوبارکلیک کن.
**لینوکس:** `bash volunteer/start_linux.sh`

بار اول چند گیگ (PyTorch) دانلود می‌شه. بعدش یه صفحه توی مرورگرت باز می‌شه (`http://127.0.0.1:8090`) که ازش شروع و توقف رو کنترل می‌کنی.

### تنظیمات
- **اسم:** برای جدول افتخار سایت؛ اختیاریه.
- **فقط شب‌ها:** فقط بین ساعت ۲۲ تا ۸ صبح کار می‌کنه.
- **حداکثر قدرت:** با ۷۰٪، کارت بین هر قدم استراحت می‌کنه؛ مصرف برق و دما پایین میاد.

### دقیقاً چی کار می‌کنه؟
1. از سرور هماهنگ‌کننده می‌پرسه کدوم نسخه‌ی مدل و کدوم تکه از داده‌ی عمومی FineWeb-2 رو آموزش بده.
2. مدل و اون تکه از داده رو از Hugging Face دانلود می‌کنه.
3. چند صد قدم آموزش می‌ده.
4. فقط «تغییر وزن‌ها» رو می‌فرسته، به‌اضافه‌ی اسمی که خودت نوشتی.

به هیچ فایل شخصی‌ای دست نمی‌زنه، چیزی نصب نمی‌کنه جز کتابخونه‌های پایتون توی پوشه‌ی خودش، و کدش همین‌جاست که بخونی. برای پاک کردن کامل، پوشه رو پاک کن.

## English

This app lets your GPU help train an open Persian language model. Everything is free and voluntary, and the final model will be released completely free and open source.

**Minimum:** NVIDIA GPU with 8 GB+, 16 GB RAM, 20 GB disk, stable internet (~200–400 MB per round).

**Run:** Windows: install Python 3.12, then double-click `volunteer\start_windows.bat`. Linux: `bash volunteer/start_linux.sh`. A control page opens at `http://127.0.0.1:8090`.

**Settings:** name for the hall of fame (optional), nights only (22:00–08:00), max power (rests between steps to save electricity and heat).

**What it does:** asks the coordinator for a model version and a shard of the public FineWeb-2 data, downloads both from Hugging Face, trains a few hundred steps, and uploads only the weight change plus the name you chose. It never touches personal files. Delete the folder to remove it completely.

## How the training works (for developers)

DiLoCo-style local SGD: each volunteer runs `inner_steps` of AdamW from the current global model and sends `delta = global - local`. The coordinator (`coordinator/`, a Docker Space) averages deltas (stale ones from the previous version at half weight, oversized ones rejected), applies Nesterov momentum (lr 0.7, momentum 0.9) and publishes the next version to the model repo. `/status.json` feeds the website's live stats.

Test locally without Hugging Face: set `LOCAL_DIR` (a folder with `global.pt` and a small parquet) for both the coordinator and the app, and `COORD_URL` for the app.
