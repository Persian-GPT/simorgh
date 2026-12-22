# اضافه کردن متن وب (FineWeb-2 فارسی) به داده‌ی ویکی‌پدیا، برای دور بعدی آموزش
# توکنایزر همون قبلیه، پس مدل فعلی می‌تونه از همین‌جا ادامه بده و لازم نیست از صفر شروع کنه.
# ورودی: data/fineweb2/*.parquet و خروجی قبلی prepare.py و tokenizer.py
# خروجی: پوشه‌ی data/processed_mix (به پوشه‌ی processed دست نمی‌زنه)
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

import config
from prepare import normalize

WEB_DIR = config.ROOT / "data" / "fineweb2"
MIX_DIR = config.ROOT / "data" / "processed_mix"
MIN_PERSIAN = 0.70        # صفحه‌ای که کمتر از ۷۰٪ حرف‌هاش فارسی باشه حذف می‌شه
WEB_VAL_FRACTION = 0.015  # سهم validation از صفحه‌های وب
WORKERS = 6               # چند پردازش هم‌زمان؛ هرکدوم حدود ۲۰۰ مگابایت حافظه می‌خواد

SPACES = re.compile(r"\s+")
NOT_PERSIAN = re.compile("[^\u0600-\u06ff\u200c]+")
# تبلیغ سایت‌های شرط‌بندی و صفحه‌های بزرگسال (سه بار یا بیشتر = حذف)
BAD_WORDS = re.compile("شرط[ \u200c]?بندی|کازینو|سکسی|پورن|صیغه[ \u200c]?یابی")


def why_drop(text, url):
    """اگه صفحه به درد نخوره دلیلش رو برمی‌گردونه، وگرنه None."""
    if "wikipedia.org" in url:
        return "ویکی‌پدیا"  # از قبل داریمش؛ نباید بخشی از validation وارد train بشه
    if len(text) < config.MIN_ARTICLE_CHARS:
        return "کوتاه"
    if len(NOT_PERSIAN.sub("", text)) < MIN_PERSIAN * len(SPACES.sub("", text)):
        return "غیرفارسی"
    if (text.count("...") + text.count("…")) * 500 > len(text):
        return "اسپم"  # صفحه‌های چسبونده‌شده از تکه‌های نتیجه‌ی جستجو پر از «...» هستن
    if len(BAD_WORDS.findall(text)) >= 3:
        return "نامناسب"
    return None


def start_worker(tokenizer_path):
    global worker_tok
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # موازی بودن با خود پردازش‌هاست
    worker_tok = Tokenizer.from_file(tokenizer_path)


def read_group(job):
    """یه تکه از فایل رو تمیز و توکنایز می‌کنه: (اثر انگشت، توکن‌ها)ی هر صفحه و تعداد حذف‌شده‌ها."""
    path, group = job
    rows = pq.ParquetFile(path).read_row_group(group, columns=["text", "url"])
    keep, dropped = [], Counter()
    for text, url in zip(rows["text"].to_pylist(), rows["url"].to_pylist()):
        text = normalize(text or "").replace(config.EOT, " ").strip()
        reason = why_drop(text, url or "")
        if reason:
            dropped[reason] += 1
        else:
            keep.append(text)
    pages = [(hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).digest(), np.array(enc.ids, dtype=np.uint16))
             for text, enc in zip(keep, worker_tok.encode_batch(keep))]
    return pages, dropped


def file_digest(*paths):
    """همون اثر انگشتی که tokenizer.py می‌سازه، ولی بدون آوردن کل فایل به حافظه."""
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                digest.update(chunk)
    return digest.hexdigest()


def main(max_tokens):
    files = sorted(WEB_DIR.glob("*.parquet"))
    if not files:
        raise SystemExit(f"خطا: هیچ فایل parquet این‌جا نیست:\n{WEB_DIR}")
    wiki_meta = json.loads((config.PROCESSED_DIR / "meta.json").read_text("utf-8"))
    tok = Tokenizer.from_file(str(config.PROCESSED_DIR / "tokenizer.json"))
    eot = tok.token_to_id(config.EOT)

    MIX_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = MIX_DIR / "meta.json"
    meta_path.unlink(missing_ok=True)  # آخر از همه نوشته می‌شه؛ اگه نباشه یعنی کار نصفه مونده
    for name in ("tokenizer.json", "train.bin", "val.bin"):
        shutil.copyfile(config.PROCESSED_DIR / name, MIX_DIR / name)  # اول ویکی‌پدیا

    rng = random.Random(config.SEED)
    seen, dropped = set(), Counter()
    pages = {"train": 0, "val": 0}
    tokens = {"train": 0, "val": 0}
    start, report = time.time(), 100_000_000

    jobs = [(path, group) for path in files for group in range(pq.ParquetFile(path).num_row_groups)]
    print(f"{len(files)} فایل، {len(jobs)} تکه", flush=True)
    with (Pool(WORKERS, start_worker, (str(MIX_DIR / "tokenizer.json"),)) as pool,
          open(MIX_DIR / "train.bin", "ab") as train_f, open(MIX_DIR / "val.bin", "ab") as val_f):
        out = {"train": train_f, "val": val_f}
        # imap ترتیب رو نگه می‌داره، پس با هر تعداد پردازش خروجی همونه
        for group_pages, group_dropped in pool.imap(read_group, jobs):
            dropped.update(group_dropped)
            ids = {"train": [], "val": []}
            for key, page in group_pages:
                if key in seen:
                    dropped["تکراری"] += 1
                    continue
                seen.add(key)
                part = "val" if rng.random() < WEB_VAL_FRACTION else "train"
                ids[part] += [np.array([eot], dtype=np.uint16), page]
                pages[part] += 1
            for part, arrays in ids.items():
                if arrays:
                    joined = np.concatenate(arrays)
                    joined.tofile(out[part])
                    tokens[part] += len(joined)
            if tokens["train"] >= report:
                print(f"  {tokens['train'] / 1e6:.0f} میلیون توکن | {time.time() - start:.0f} ثانیه", flush=True)
                report += 100_000_000
            if tokens["train"] >= max_tokens:
                print("به سقف توکن رسیدیم؛ بقیه‌ی داده استفاده نمی‌شه.")
                break

    meta = {"vocab_size": wiki_meta["vocab_size"],
            "train_tokens": wiki_meta["train_tokens"] + tokens["train"],
            "val_tokens": wiki_meta["val_tokens"] + tokens["val"],
            "data_id": file_digest(MIX_DIR / "tokenizer.json", MIX_DIR / "train.bin"),
            "source": {"wiki": wiki_meta["data_id"], "web": [[p.name, p.stat().st_size] for p in files],
                       "web_pages": pages, "web_tokens": tokens}}
    meta_path.write_text(json.dumps(meta), "utf-8")

    print(f"صفحه‌های وب: train={pages['train']:,}  val={pages['val']:,}")
    print("حذف‌شده‌ها:", "  ".join(f"{k}={v:,}" for k, v in dropped.items()))
    print(f"توکن‌های وب: train={tokens['train']:,}  val={tokens['val']:,}")
    print(f"جمع با ویکی‌پدیا: train={meta['train_tokens']:,}  val={meta['val_tokens']:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="اضافه کردن متن وب به داده")
    parser.add_argument("--max-tokens", type=int, default=1_500_000_000, help="حداکثر توکن وب برای train")
    main(parser.parse_args().max_tokens)
