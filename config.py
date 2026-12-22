# همه‌ی تنظیمات پروژه این‌جاست. برای تغییر هر چیزی فقط همین فایل رو عوض کن.
import sys
from pathlib import Path

# ترمینال ویندوز بدون این خط‌ها ممکنه موقع چاپ یا خوندن فارسی خطا بده
for stream in (sys.stdin, sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

# ---------- مسیرها ----------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"              # فایل‌های parquet و txt رو این‌جا بذار
PROCESSED_DIR = ROOT / "data" / "processed"  # خروجی prepare.py و tokenizer.py
CHAT_RAW_DIR = ROOT / "data" / "chat_raw"    # فایل‌های گفتگو (TalkFa و mauxitalk)
CHAT_DIR = ROOT / "checkpoints_chat"         # مدل گفتگو (خروجی chat_train.py)
USE_TALKFA = False                           # TalkFa مجوز مشخصی نداره؛ تا اجازه نگرفتیم توی آموزش گفتگو نیست
FEEDBACK_FILE = ROOT / "data" / "feedback.jsonl"  # 👍 و 👎های صفحه‌ی گفتگو
CHECKPOINT_DIR = ROOT / "checkpoints"        # مدل‌های ذخیره‌شده

# ---------- آماده‌سازی داده ----------
TEXT_COLUMN = "text"              # اسم ستون متن توی فایل parquet
TITLE_PREFIX = "عنوان مقاله:"     # توی فایل‌های txt، خطی که با این شروع بشه اول مقاله‌ی جدیده
MAX_TEXT_BYTES = 1_000_000_000    # حداکثر حجم متن: ۱ گیگابایت (UTF-8)؛ یعنی کل داده‌ی فعلی
MIN_ARTICLE_CHARS = 1000          # مقاله‌های کوتاه‌تر از این حذف می‌شن
VAL_FRACTION = 0.10               # سهم validation از مقاله‌ها
SEED = 1337

# ---------- توکنایزر ----------
VOCAB_SIZE = 8000
EOT = "<|endoftext|>"             # توکن مخصوص مرز بین مقاله‌ها

# ---------- مدل (حدود ۱۰ میلیون پارامتر) ----------
BLOCK_SIZE = 256                  # مدل هر بار چند توکن قبلی رو می‌بینه
N_LAYER = 6
N_HEAD = 5                        # باید N_EMBD بهش بخش‌پذیر باشه
N_EMBD = 320
DROPOUT = 0.1                     # جلوی حفظ کردن متن رو می‌گیره؛ با داده‌ی کم (۱۰۰ مگابایت) ۰٫۲ بذار

# ---------- آموزش ----------
BATCH_SIZE = 64                   # اگه حافظه کم بیاد، خود train.py تکه‌تکه‌اش می‌کنه
MAX_STEPS = 60_000                # روی RTX 5060 لپ‌تاپ (وصل به برق) حدود ۱٫۵ ساعت
WARMUP_STEPS = 1000
LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
LOG_EVERY = 50                    # هر چند قدم یه خط گزارش چاپ بشه
EVAL_EVERY = 500                 # هر چند قدم val loss حساب و checkpoint ذخیره بشه
EVAL_WINDOWS = 1024               # تعداد تکه‌متن‌های ثابت برای حساب کردن loss
PATIENCE = 10                     # اگه val loss این تعداد بار پشت‌سرهم بهتر نشه، توقف

# ---------- تولید متن ----------
TEMPERATURE = 0.8                 # کمتر = محافظه‌کارتر، بیشتر = متنوع‌تر
TOP_K = 50                        # انتخاب فقط از بین k توکن محتمل‌تر (۰ = خاموش)
MAX_NEW_TOKENS = 200

# ---------- صفحه‌ی وب ----------
HOST = "127.0.0.1"                # فقط روی همین کامپیوتر باز می‌شه
PORT = 8000
CHAT_PORT = 8001
