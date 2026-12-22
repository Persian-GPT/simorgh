# برنامه‌ی داوطلب سیمرغ | Simorgh volunteer app

[فارسی](#فارسی) · [English](#english) · [کانال تلگرام / Telegram](https://t.me/SimorghGPT)

## فارسی

با این برنامه کارت گرافیکت توی ساختن مدل زبانی فارسی شریک می‌شه. همه‌چی رایگان و داوطلبانه‌ست و مدل نهایی کاملاً رایگان و بازمتن منتشر می‌شه.

### حداقل سخت‌افزار
- کارت گرافیک NVIDIA با ۸ گیگ حافظه یا بیشتر
- ۱۶ گیگ رم و ۱۲ گیگ فضای خالی
- اینترنت پایدار (بار اول چند گیگ، بعدش هر دور حدود ۱۱۰ مگابایت فرستاده می‌شه)

**حساب کاربری، توکن یا نصب پایتون لازم نیست.**

### نصب و اجرا
**ویندوز:** فایل [Simorgh-Volunteer.bat](https://persian-gpt.github.io/simorgh/Simorgh-Volunteer.bat) رو دانلود کن و روش دوبارکلیک کن. اگه ویندوز پیغام «Windows protected your PC» داد، «More info» و بعد «Run anyway» رو بزن.
**لینوکس:** `bash volunteer/start_linux.sh`

بار اول خودش پایتون و PyTorch رو (چند گیگ) توی پوشه‌ی `SimorghVolunteer` توی پوشه‌ی کاربریت دانلود می‌کنه. هر بار هم که باز می‌شه، آخرین نسخه‌ی کد رو از همین‌جا می‌گیره. بعدش یه صفحه توی مرورگرت باز می‌شه (`http://127.0.0.1:8090`) که ازش شروع و توقف رو کنترل می‌کنی. برای پاک کردن کامل، پوشه‌ی `SimorghVolunteer` رو پاک کن.

### حساب Hugging Face (اختیاری)
بدون حساب، نتیجه‌ها از طریق [رله‌ی سیمرغ](https://huggingface.co/spaces/simorgh-lm/simorgh-relay) فرستاده می‌شن ([کدش](../relay/app.py)) و توی جدول افتخار با اسمی که خودت می‌نویسی (یا «داوطلب») ثبت می‌شی. اگه می‌خوای نتیجه‌ها با حساب خودت فرستاده بشن:
1. [این لینک](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&globalPermissions=discussion.write) رو باز کن (یه توکن با کمترین دسترسی: فقط باز کردن بحث و درخواست ادغام).
2. یه اسم بهش بده، مثلاً `simorgh`، و «Create token» رو بزن.
3. توکن رو توی صفحه‌ی برنامه، بخش «حساب Hugging Face (اختیاری)»، بچسبون و «ذخیره» رو بزن.

### تنظیمات
- **اسم:** برای جدول افتخار سایت؛ اختیاریه.
- **فقط شب‌ها:** فقط بین ساعت ۲۲ تا ۸ صبح کار می‌کنه.
- **حداکثر قدرت:** با ۷۰٪، کارت بین هر قدم استراحت می‌کنه؛ مصرف برق و دما پایین میاد.

### دقیقاً چی کار می‌کنه؟
1. نسخه‌ی فعلی مدل رو از Hugging Face می‌گیره و یه تکه‌ی تصادفی از داده‌ی عمومی FineWeb-2 رو انتخاب می‌کنه.
2. چند صد قدم آموزش می‌ده.
3. فقط «تغییر وزن‌ها» رو به‌اضافه‌ی اسمی که خودت نوشتی، مدل کارت گرافیک و یه شناسه‌ی تصادفی (که فقط برای شمردن دورهات ساخته شده) به شکل یه درخواست ادغام عمومی می‌فرسته؛ هر کسی می‌تونه ببینه چی فرستاده شده.
4. صاحب پروژه نتیجه‌ها رو بررسی می‌کنه؛ نتیجه‌های خراب یا مشکوک کنار گذاشته می‌شن و زیر درخواستت نوشته می‌شه استفاده شد یا نه.

به هیچ فایل شخصی‌ای دست نمی‌زنه، چیزی نصب نمی‌کنه جز کتابخونه‌های پایتون توی پوشه‌ی خودش، و کدش همین‌جاست که بخونی. برای پاک کردن کامل، پوشه رو پاک کن.

## English

This app lets your GPU help train an open Persian language model. Everything is free and voluntary, and the final model will be released completely free and open source.

**Minimum:** NVIDIA GPU with 8 GB+, 16 GB RAM, 12 GB disk, stable internet (a few GB the first time, then ~110 MB per round). **No account, token or Python install needed.**

**Run:** Windows: download [Simorgh-Volunteer.bat](https://persian-gpt.github.io/simorgh/Simorgh-Volunteer.bat) and double-click it (if Windows says "Windows protected your PC", click "More info", then "Run anyway"). Linux: `bash volunteer/start_linux.sh`. The first run downloads Python and PyTorch into `%USERPROFILE%\SimorghVolunteer`; every start fetches the latest code. A control page opens at `http://127.0.0.1:8090`. Delete that folder to remove everything.

**Account (optional):** without one, results go through the [Simorgh relay](https://huggingface.co/spaces/simorgh-lm/simorgh-relay) ([code](../relay/app.py)), which opens the same public pull request for you. To send them from your own account, create a minimal token with [this link](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&globalPermissions=discussion.write) and paste it into the app's page.

**Settings:** name for the hall of fame (optional), nights only (22:00–08:00), max power (rests between steps to save electricity and heat).

**What it does:** downloads the current model from Hugging Face, picks a random piece of the public FineWeb-2 Persian data, trains a few hundred steps, and sends only the weight change plus the name you chose, your GPU model and a random id (only used to count your rounds) as a public pull request. It never touches personal files. Delete the folder to remove it completely.

## How the training works (for developers)

No server: Hugging Face is the meeting point (`hub.py`).

- `simorgh-lm/simorgh-volunteer` (model repo) holds `global.pt`, `state.json` (version, inner steps, data files) and `status.json` (the website's live stats).
- Volunteers without a token send their result to the relay Space (`relay/app.py`, secret `HF_TOKEN` with discussion.write on the inbox); it checks size, version and rate, then opens the pull request with a random volunteer id in the JSON. `aggregate.py` counts those as `anon-<id>`.
- Volunteers run `inner_steps` of AdamW from the current global model (DiLoCo-style local SGD) and open a pull request on the `simorgh-lm/simorgh-inbox` dataset repo with `delta = global - local` (int8 per row, about 1 byte per parameter) and a small JSON.
- The owner's `aggregate.py loop` (CPU only) checks each result (shape, NaN, size relative to the model, and with `VAL_BIN` that it does not raise validation loss), averages the good ones (one version behind counts half), applies Nesterov momentum (lr 0.7, momentum 0.9), publishes the next version and closes every pull request with a comment.

Owner setup: `hf auth login` (write token), then `python volunteer/aggregate.py init path/to/start.pt`, then `python volunteer/aggregate.py loop`. `pause` / `resume` tell the apps to wait.

Test everything offline: set `LOCAL_DIR` to a folder (with a small parquet) for both scripts; `LOCAL_USER` names the fake volunteer and `SIMORGH_ALLOW_CPU=1` allows a CPU-only test.
