# خوندن فایل‌های خام، تمیز کردن، و جدا کردن train و validation
# خروجی: train.jsonl و val.jsonl (هر خط یک مقاله)
import argparse
import codecs
import json
import random

import pyarrow.parquet as pq

import config

# تبدیل «ي» و «ك» عربی به «ی» و «ک» فارسی
ARABIC_TO_PERSIAN = str.maketrans({"\u064a": "\u06cc", "\u0643": "\u06a9"})


def normalize(text):
    return text.translate(ARABIC_TO_PERSIAN)


def read_parquet(path):
    """مقاله‌ها رو دسته‌دسته می‌خونه تا کل فایل یک‌جا وارد حافظه نشه."""
    file = pq.ParquetFile(path)
    if config.TEXT_COLUMN not in file.schema_arrow.names:
        raise SystemExit(f"خطا: فایل {path.name} ستونی به اسم «{config.TEXT_COLUMN}» نداره.")
    for batch in file.iter_batches(batch_size=1000, columns=[config.TEXT_COLUMN]):
        for text in batch.column(0).to_pylist():
            if text:
                yield text


def detect_encoding(path):
    """UTF-8 رو امتحان می‌کنه؛ اگه نشد فرض می‌کنه فایل قدیمی ویندوزه."""
    with open(path, "rb") as f:
        sample = f.read(1_000_000)
    if sample.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    try:
        codecs.getincrementaldecoder("utf-8")().decode(sample)
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "cp1256"


def read_txt(path):
    """
    مرز مقاله‌ها یا خط «عنوان مقاله: ...» است یا خط <|endoftext|>
    (خود این خط‌ها وارد متن نمی‌شن).
    اگه فایل هیچ‌کدوم رو نداشته باشه، به تکه‌هایی شبیه مقاله تقسیمش می‌کنیم:
    بعد از ۴۰۰۰ حرف، سر اولین خط خالی می‌بُریم (یا حداکثر بعد از ۲۰۰۰۰ حرف).
    """
    with open(path, encoding=detect_encoding(path), errors="replace") as f:
        parts, size, has_markers = [], 0, False
        for line in iter(lambda: f.readline(20_000), ""):
            is_marker = line.strip() == config.EOT or line.startswith(config.TITLE_PREFIX)
            if is_marker:
                has_markers = True
            else:
                parts.append(line)
                size += len(line)
            too_long = size >= 20_000 or (size >= 4000 and not line.strip())
            if is_marker or (too_long and not has_markers):
                yield "".join(parts)
                parts, size = [], 0
        yield "".join(parts)


def raw_files():
    # اول txtها، چون معمولاً کوچیک‌ترن و نباید پشت سقف ۱۰۰ مگابایت بمونن
    return sorted(config.RAW_DIR.glob("*.txt")) + sorted(config.RAW_DIR.glob("*.parquet"))


def signature(files):
    """مشخصات ورودی‌ها؛ اگه عوض نشده باشه لازم نیست دوباره آماده‌سازی کنیم."""
    return {
        "files": [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in files],
        "settings": [config.TEXT_COLUMN, config.TITLE_PREFIX,config.MAX_TEXT_BYTES, config.MIN_ARTICLE_CHARS,
                     config.VAL_FRACTION, config.SEED],
    }


def collect_articles(files):
    articles, seen = [], set()
    total_bytes = too_short = duplicates = 0
    for path in files:
        print(f"در حال خوندن {path.name} ...")
        reader = read_parquet if path.suffix == ".parquet" else read_txt
        for text in reader(path):
            text = normalize(text).replace(config.EOT, " ").strip()
            if len(text) < config.MIN_ARTICLE_CHARS:
                too_short += 1
                continue
            # مقاله‌ی تکراری نباید هم توی train باشه هم توی validation
            if hash(text) in seen:
                duplicates += 1
                continue
            size = len(text.encode("utf-8", errors="ignore"))
            if total_bytes + size > config.MAX_TEXT_BYTES:
                print("به سقف حجم متن رسیدیم؛ بقیه‌ی داده استفاده نمی‌شه.")
                return articles, total_bytes, too_short, duplicates
            seen.add(hash(text))
            articles.append(text)
            total_bytes += size
    return articles, total_bytes, too_short, duplicates


def write_jsonl(path, articles):
    with open(path, "w", encoding="utf-8", errors="ignore", newline="\n") as f:
        for text in articles:
            f.write(json.dumps(text, ensure_ascii=False) + "\n")


def main(force=False):
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = config.PROCESSED_DIR / "prepare_meta.json"
    old_meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else None

    files = raw_files()
    if not files:
        if old_meta:
            print("فایل خامی نیست، ولی داده از قبل آماده شده. از همون استفاده می‌کنم.")
            return
        raise SystemExit(f"خطا: هیچ فایل parquet یا txt پیدا نشد. فایل داده رو این‌جا بذار:\n{config.RAW_DIR}")

    sig = signature(files)
    if old_meta and old_meta["signature"] == sig and not force:
        print("داده از قبل آماده شده و عوض نشده؛ این مرحله رد شد.")
        return

    articles, total_bytes, too_short, duplicates = collect_articles(files)
    if len(articles) < 10:
        raise SystemExit(f"خطا: فقط {len(articles)} مقاله‌ی قابل استفاده پیدا شد. داده‌ی بیشتری لازمه.")

    # انتخاب تصادفی دقیقاً ۱۰٪ از مقاله‌ها برای validation
    n_val = max(1, round(len(articles) * config.VAL_FRACTION))
    val_ids = set(random.Random(config.SEED).sample(range(len(articles)), n_val))
    train = [a for i, a in enumerate(articles) if i not in val_ids]
    val = [a for i, a in enumerate(articles) if i in val_ids]

    # مشخصات آخر از همه نوشته می‌شه؛ پس اگه وسط کار قطع بشه، دفعه‌ی بعد از نو انجام می‌شه
    meta_path.unlink(missing_ok=True)
    write_jsonl(config.PROCESSED_DIR / "train.jsonl", train)
    write_jsonl(config.PROCESSED_DIR / "val.jsonl", val)
    meta_path.write_text(json.dumps({"signature": sig}), "utf-8")

    print(f"حجم متن: {total_bytes / 1e6:.1f} MB")
    print(f"مقاله‌ها: train={len(train):,}  val={len(val):,}")
    print(f"حذف‌شده‌ها: کوتاه={too_short:,}  تکراری={duplicates:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="آماده‌سازی داده")
    parser.add_argument("--force", action="store_true", help="حتی اگه داده آماده است، از نو انجام بده")
    main(parser.parse_args().force)
