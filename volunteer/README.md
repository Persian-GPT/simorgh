# برنامه‌ی داوطلب سیمرغ | Simorgh volunteer app

[فارسی](#فارسی) · [English](#english) · [کانال تلگرام / Telegram](https://t.me/SimorghGPT)

## فارسی

با این برنامه کارت گرافیکت توی ساختن مدل زبانی فارسی شریک می‌شه. همه‌چی رایگان و داوطلبانه‌ست و مدل نهایی کاملاً رایگان و بازمتن منتشر می‌شه.

### حداقل سخت‌افزار
- کارت گرافیک NVIDIA با ۸ گیگ حافظه یا بیشتر
- ۱۶ گیگ رم و ۲۰ گیگ فضای خالی
- اینترنت پایدار (هر دور حدود ۲۰۰ تا ۴۰۰ مگابایت ردوبدل می‌شه)
- یه حساب رایگان [Hugging Face](https://huggingface.co/join)

### نصب و اجرا
**ویندوز:** پایتون ۳.۱۲ رو نصب کن، بعد روی `volunteer\start_windows.bat` دوبارکلیک کن.
**لینوکس:** `bash volunteer/start_linux.sh`

بار اول چند گیگ (PyTorch) دانلود می‌شه. بعدش یه صفحه توی مرورگرت باز می‌شه (`http://127.0.0.1:8090`) که ازش شروع و توقف رو کنترل می‌کنی.

### توکن Hugging Face
نتیجه‌ی کارت به شکل یه «درخواست ادغام» (Pull Request) با حساب خودت فرستاده می‌شه؛ برای همین یه توکن لازمه:
1. [این لینک](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&globalPermissions=discussion.write) رو باز کن (یه توکن با کمترین دسترسی: فقط باز کردن بحث و درخواست ادغام).
2. یه اسم بهش بده، مثلاً `simorgh`، و «Create token» رو بزن.
3. توکن رو توی صفحه‌ی برنامه، بخش «حساب Hugging Face»، بچسبون و «ذخیره» رو بزن.

توکن فقط روی کامپیوتر خودت ذخیره می‌شه (همون جایی که `hf auth login` ذخیره می‌کنه) و هر وقت خواستی از همون صفحه‌ی Hugging Face پاکش کن.

### تنظیمات
- **اسم:** برای جدول افتخار سایت؛ اختیاریه.
- **فقط شب‌ها:** فقط بین ساعت ۲۲ تا ۸ صبح کار می‌کنه.
- **حداکثر قدرت:** با ۷۰٪، کارت بین هر قدم استراحت می‌کنه؛ مصرف برق و دما پایین میاد.

### دقیقاً چی کار می‌کنه؟
1. نسخه‌ی فعلی مدل رو از Hugging Face می‌گیره و یه تکه‌ی تصادفی از داده‌ی عمومی FineWeb-2 رو انتخاب می‌کنه.
2. چند صد قدم آموزش می‌ده.
3. فقط «تغییر وزن‌ها» رو به‌اضافه‌ی اسمی که خودت نوشتی، به شکل یه درخواست ادغام عمومی می‌فرسته؛ هر کسی می‌تونه ببینه چی فرستاده شده.
4. صاحب پروژه نتیجه‌ها رو بررسی می‌کنه؛ نتیجه‌های خراب یا مشکوک کنار گذاشته می‌شن و زیر درخواستت نوشته می‌شه استفاده شد یا نه.

به هیچ فایل شخصی‌ای دست نمی‌زنه، چیزی نصب نمی‌کنه جز کتابخونه‌های پایتون توی پوشه‌ی خودش، و کدش همین‌جاست که بخونی. برای پاک کردن کامل، پوشه رو پاک کن.

## English

This app lets your GPU help train an open Persian language model. Everything is free and voluntary, and the final model will be released completely free and open source.

**Minimum:** NVIDIA GPU with 8 GB+, 16 GB RAM, 20 GB disk, stable internet (~200–400 MB per round), a free Hugging Face account.

**Run:** Windows: install Python 3.12, then double-click `volunteer\start_windows.bat`. Linux: `bash volunteer/start_linux.sh`. A control page opens at `http://127.0.0.1:8090`.

**Token:** results are sent as a pull request from your own account. Create a minimal token with [this link](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&globalPermissions=discussion.write) and paste it into the app's page. It is stored only on your computer (same place as `hf auth login`).

**Settings:** name for the hall of fame (optional), nights only (22:00–08:00), max power (rests between steps to save electricity and heat).

**What it does:** downloads the current model from Hugging Face, picks a random piece of the public FineWeb-2 Persian data, trains a few hundred steps, and sends only the weight change plus the name you chose as a public pull request. It never touches personal files. Delete the folder to remove it completely.

## How the training works (for developers)

No server: Hugging Face is the meeting point (`hub.py`).

- `simorgh-lm/simorgh-volunteer` (model repo) holds `global.pt`, `state.json` (version, inner steps, data files) and `status.json` (the website's live stats).
- Volunteers run `inner_steps` of AdamW from the current global model (DiLoCo-style local SGD) and open a pull request on the `simorgh-lm/simorgh-inbox` dataset repo with `delta = global - local` (int8 per row, about 1 byte per parameter) and a small JSON.
- The owner's `aggregate.py loop` (CPU only) checks each result (shape, NaN, size relative to the model, and with `VAL_BIN` that it does not raise validation loss), averages the good ones (one version behind counts half), applies Nesterov momentum (lr 0.7, momentum 0.9), publishes the next version and closes every pull request with a comment.

Owner setup: `hf auth login` (write token), then `python volunteer/aggregate.py init path/to/start.pt`, then `python volunteer/aggregate.py loop`. `pause` / `resume` tell the apps to wait.

Test everything offline: set `LOCAL_DIR` to a folder (with a small parquet) for both scripts; `LOCAL_USER` names the fake volunteer and `SIMORGH_ALLOW_CPU=1` allows a CPU-only test.
