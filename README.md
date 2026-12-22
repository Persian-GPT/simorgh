<div dir="rtl">

# سیمرغ (Simorgh): مدل زبانی فارسی، از صفر

> توی منطق‌الطیر عطار، سی تا پرنده به سیمرغ می‌رسن و می‌فهمن سیمرغ خودِ همون «سی مرغ»ـه. این پروژه هم همینه: هر کارت گرافیک یه پرنده‌ست و همه با هم یه مدل فارسی می‌سازن.

یه مدل زبانی فارسی که همه‌چیزش از صفر ساخته شده: توکنایزر، معماری مدل و آموزش. **هیچ مدل یا وزن آماده‌ای استفاده نشده.**

تا الان همه‌چیز روی یه لپ‌تاپ (RTX 5060 با ۸ گیگ حافظه) و Colab رایگان آموزش دیده. قدم بعد، یه مدل ۱ تا ۲ میلیارد پارامتری است که با **کارت گرافیک داوطلب‌ها** ساخته می‌شه و مثل بقیه‌ی پروژه، رایگان و بازمتن منتشر می‌شه.

**[امتحانش کن](https://persian-gpt.github.io/simorgh/chat/)** · **[وزن‌های مدل](https://huggingface.co/simorgh-lm)** · **[سایت پروژه](https://persian-gpt.github.io/simorgh/)** · **[کانال تلگرام](https://t.me/SimorghGPT)** · [English](#english)

## وضعیت

| مدل | پارامتر | داده | وضعیت |
|---|---|---|---|
| مدل اول | ۱۰ میلیون | ویکی‌پدیای فارسی | تموم شده |
| دور دوم | ۳۰ میلیون | ویکی‌پدیا + گفتگو | تموم شده |
| **مدل فعلی** | **۱۰۵ میلیون** | **۲ میلیارد توکن** (ویکی‌پدیا + FineWeb-2) | **در حال آموزش** |
| مدل بعدی | ۱ تا ۲ میلیارد | — | با کمک داوطلب‌ها |

مدل ۱۰۰ میلیونی فارسی روان می‌نویسه، ولی هنوز کوچیکه: خیلی از حرف‌هاش از نظر محتوا درست نیست. برای گفتگوی جدی ساخته نشده؛ یه نقطه‌ی شروع است.

## مشخصات مدل ۱۰۰ میلیونی

- **معماری:** Transformer از نوع GPT (فقط decoder)، ۱۴ لایه، ۱۲ head، بُعد ۷۶۸، طول متن ۵۱۲ توکن، حدود ۱۰۵.۶ میلیون پارامتر
- **توکنایزر:** BPE با ۸۰۰۰ توکن، آموزش‌دیده روی همین داده
- **آموزش:** ۶۱٬۰۰۰ قدم. مدل از روی مدل ۳۰ میلیونی دور قبل بزرگ شده (`grow.py`)، نه از صفرِ تصادفی
- **آموزش همزمان روی دو دستگاه:** لپ‌تاپ و Colab هر کدوم جدا آموزش می‌دن و هر ۱۰۰۰ قدم وزن‌هاشون رو با هم میانگین می‌گیرن (Local SGD، از طریق یه پوشه‌ی مشترک)
- **آموزش گفتگو:** بعد از آموزش اصلی، با نمونه‌های گفتگوی فارسی تنظیم می‌شه (`chat_train.py`)

## داده‌ها

| منبع | کاربرد | مجوز |
|---|---|---|
| ویکی‌پدیای فارسی | آموزش اصلی | CC BY-SA 4.0 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)، بخش فارسی | آموزش اصلی | ODC-By 1.0 |
| [mauxitalk-persian](https://huggingface.co/datasets/xmanii/mauxitalk-persian) | آموزش گفتگو | MIT |
| [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset)، بخش فارسی | آموزش گفتگو | Apache 2.0 |
| [SynTran-fa](https://huggingface.co/datasets/SLPL/syntran-fa) | آموزش گفتگو | MIT |
| [Persian Chat](https://huggingface.co/datasets/saied/Persian_Chat_Dataset) (ترجمه‌ی UltraChat) | آموزش گفتگو | MIT |

داده‌ها و وزن‌ها توی این مخزن نیستن؛ فقط کد این‌جاست.

## اجرا

پایتون ۳ و یه کارت NVIDIA لازمه. `requirements.txt` نسخه‌ی CUDA 13 از PyTorch رو نصب می‌کنه.

```bash
git clone https://github.com/Persian-GPT/simorgh
cd simorgh
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # لینوکس: .venv/bin/python
```

**مدل کوچیک (۱۰ میلیونی)، برای شروع:** فایل‌های متنی (`txt` یا `parquet`) رو توی `data/raw` بذار و:

```bash
python run_all.py      # آماده‌سازی داده، توکنایزر و آموزش
python generate.py     # تولید متن
```

**مدل ۱۰۰ میلیونی:** داده‌ی ۲ میلیارد توکنی رو خودش می‌سازه (FineWeb-2 رو دانلود می‌کنه) و آموزش رو شروع می‌کنه. اگه وسط کار قطع بشه، با اجرای دوباره از آخرین checkpoint ادامه می‌ده:

```bash
python laptop_100m.py
```

**صفحه‌ی گفتگو** (روی http://127.0.0.1:8001):

```bash
python chat_train.py   # آموزش گفتگو، یه بار
python chat.py
```

همه‌ی تنظیمات توی `config.py` هستن.

## فایل‌های اصلی

| فایل | کار |
|---|---|
| `model.py` | معماری GPT |
| `tokenizer.py` | ساخت توکنایزر BPE |
| `prepare.py`، `web_data.py` | آماده‌سازی و تمیز کردن داده |
| `train.py` | آموزش مدل کوچیک |
| `laptop_100m.py`، `distributed/` | آموزش مدل ۱۰۰ میلیونی روی چند دستگاه با میانگین‌گیری وزن‌ها (لپ‌تاپ + Colab) |
| `grow.py` | بزرگ کردن یه مدل کوچیک‌تر به عنوان شروع مدل بزرگ‌تر |
| `chat_data.py`، `chat_train.py`، `chat.py` | آموزش گفتگو و صفحه‌ی گفتگو |
| `feedback_train.py` | آموزش با 👍 و 👎 |
| `space/` | دموی گفتگو روی Hugging Face Spaces |
| `volunteer/` | برنامه‌ی داوطلب و سرور هماهنگ‌کننده‌ی آموزش گروهی |
| `docs/` | سایت پروژه (GitHub Pages) |

## چطوری کمک کنم؟

- **کارت گرافیک:** اگه کارت NVIDIA با ۸ گیگ حافظه یا بیشتر داری، می‌تونی با [برنامه‌ی داوطلب](volunteer/README.md) بخشی از وقت کارتت رو قرض بدی. آموزش گروهی به‌زودی شروع می‌شه.
- **امتحان کردن:** با [دمو](https://persian-gpt.github.io/simorgh/chat/) حرف بزن و جواب‌های بد رو توی Issues بفرست.
- **کد:** Pull Request همیشه خوش‌اومده.
- یه ⭐ هم بدی، پروژه بیشتر دیده می‌شه.

## مجوز

کد با مجوز [MIT](LICENSE). اگه از مدل استفاده می‌کنی، منبع داده‌ها (ویکی‌پدیا و FineWeb-2) رو ذکر کن.

</div>

---

<a id="english"></a>

# Simorgh: a Persian language model from scratch

> In Attar's *Conference of the Birds*, thirty birds reach the Simorgh and find it is themselves: *si morgh* means "thirty birds". Same here: every GPU is a bird, and together they build one Persian model.

A Persian language model where everything is built from scratch: the tokenizer, the model and the training. **No pretrained models or weights are used.**

So far it has been trained on one laptop (RTX 5060, 8 GB) plus free Colab. The next step is a 1–2B-parameter model trained on **GPUs lent by volunteers**, released free and open source like the rest of the project.

**[Try it](https://persian-gpt.github.io/simorgh/chat/)** · **[Model weights](https://huggingface.co/simorgh-lm)** · **[Project site](https://persian-gpt.github.io/simorgh/)** · **[Telegram channel](https://t.me/SimorghGPT)**

## Status

| Model | Parameters | Data | Status |
|---|---|---|---|
| First model | 10M | Persian Wikipedia | Done |
| Round 2 | 30M | Wikipedia + chat | Done |
| **Current** | **105M** | **2B tokens** (Wikipedia + FineWeb-2) | **Training** |
| Next | 1–2B | — | With volunteers |

The 100M model writes fluent Persian, but it is still small and often gets facts wrong. It is a starting point, not a serious assistant.

## The 100M model

- **Architecture:** decoder-only GPT Transformer: 14 layers, 12 heads, width 768, context 512, about 105.6M parameters
- **Tokenizer:** BPE with 8,000 tokens, trained on the same data
- **Training:** 61,000 steps, grown from the round-2 30M model (`grow.py`) rather than from random weights
- **Two machines at once:** the laptop and Colab train separately and average their weights every 1,000 steps (Local SGD through a shared folder)
- **Chat tuning:** after pretraining, fine-tuned on Persian dialogue (`chat_train.py`)

## Data

| Source | Used for | License |
|---|---|---|
| Persian Wikipedia | Pretraining | CC BY-SA 4.0 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), Persian subset | Pretraining | ODC-By 1.0 |
| [mauxitalk-persian](https://huggingface.co/datasets/xmanii/mauxitalk-persian) | Chat tuning | MIT |
| [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), Persian subset | Chat tuning | Apache 2.0 |
| [SynTran-fa](https://huggingface.co/datasets/SLPL/syntran-fa) | Chat tuning | MIT |
| [Persian Chat](https://huggingface.co/datasets/saied/Persian_Chat_Dataset) (UltraChat translation) | Chat tuning | MIT |

Data and weights are not in this repository; it holds code only.

## Running it

You need Python 3 and an NVIDIA GPU. `requirements.txt` installs the CUDA 13 build of PyTorch.

```bash
git clone https://github.com/Persian-GPT/simorgh
cd simorgh
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Linux: .venv/bin/python
```

- **Small 10M model:** put text files (`txt` or `parquet`) in `data/raw`, then `python run_all.py` to prepare data, build the tokenizer and train; `python generate.py` to generate text.
- **100M model:** `python laptop_100m.py` builds the 2B-token dataset (it downloads FineWeb-2) and trains. If it stops, run it again to resume from the last checkpoint.
- **Chat page** (http://127.0.0.1:8001): `python chat_train.py` once, then `python chat.py`.

All settings live in `config.py`.

## Layout

| Path | Purpose |
|---|---|
| `model.py`, `tokenizer.py` | GPT architecture and Persian BPE tokenizer |
| `prepare.py`, `web_data.py` | Data preparation and cleaning |
| `train.py`, `run_all.py` | Training the small model |
| `laptop_100m.py`, `distributed/` | 100M training on several machines with weight averaging (laptop + Colab) |
| `grow.py` | Grow a smaller model into the start of a bigger one |
| `chat_data.py`, `chat_train.py`, `chat.py` | Chat tuning and chat page |
| `feedback_train.py` | Training from 👍 / 👎 |
| `space/` | Chat demo for Hugging Face Spaces |
| `volunteer/` | Volunteer app and group-training coordinator |
| `docs/` | Project site (GitHub Pages) |

## How to help

- **GPU time:** if you have an NVIDIA GPU with 8 GB or more, the [volunteer app](volunteer/README.md) lets you lend part of its time. Group training starts soon.
- **Testing:** chat with the [demo](https://persian-gpt.github.io/simorgh/chat/) and report bad answers in Issues.
- **Code:** pull requests are welcome.
- A ⭐ helps more people find the project.

## License

Code under the [MIT](LICENSE) license. If you use the model, credit its data sources (Wikipedia and FineWeb-2).
