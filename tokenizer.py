# آموزش توکنایزر BPE از صفر (فقط روی train) و تبدیل متن‌ها به عدد
# خروجی: tokenizer.json، train.bin، val.bin و meta.json
import argparse
import hashlib
import json

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

import config

# متن اول به «کلمه» تقسیم می‌شه و BPE داخل هر کلمه کار می‌کنه.
# نیم‌فاصله (200c) و اعراب جزو کلمه حساب می‌شن تا «می‌شود» تکه‌تکه نشه.
WORD_PATTERN = (
    " ?[\\p{L}\\p{M}\u200c]+"            # حرف‌ها
    "| ?\\p{N}+"                          # عددها
    "| ?[^\\s\\p{L}\\p{M}\\p{N}\u200c]+"  # علامت‌ها
    "|\\s+(?!\\S)|\\s+"                   # فاصله‌ها و خط جدید
)


def read_articles(name):
    with open(config.PROCESSED_DIR / f"{name}.jsonl", encoding="utf-8", newline="\n") as f:
        for line in f:
            yield json.loads(line)


def train_bpe(texts):
    """یه BPE خالی می‌سازه و فقط با متن‌های داده‌شده آموزشش می‌ده."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(WORD_PATTERN), behavior="isolated"),
        # کار روی بایت‌ها باعث می‌شه هیچ کاراکتری «ناشناخته» نباشه
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=config.VOCAB_SIZE,
        min_frequency=2,
        special_tokens=[config.EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def encode_to_file(tok, name):
    """همه‌ی مقاله‌ها رو پشت‌سرهم، با توکن EOT بینشون، توی یه فایل عددی می‌نویسه."""
    eot = tok.token_to_id(config.EOT)
    count = 0

    def write(batch, f):
        ids = []
        for enc in tok.encode_batch(batch):
            ids.append(eot)
            ids.extend(enc.ids)
        np.array(ids, dtype=np.uint16).tofile(f)  # ۸۰۰۰ توکن توی ۱۶ بیت جا می‌شه
        return len(ids)

    with open(config.PROCESSED_DIR / f"{name}.bin", "wb") as f:
        batch = []
        for text in read_articles(name):
            batch.append(text)
            if len(batch) == 500:
                count += write(batch, f)
                batch = []
        if batch:
            count += write(batch, f)
    return count


def main(force=False):
    prepare_meta = config.PROCESSED_DIR / "prepare_meta.json"
    if not prepare_meta.exists():
        raise SystemExit("خطا: اول prepare.py رو اجرا کن.")
    source = [json.loads(prepare_meta.read_text("utf-8")), config.VOCAB_SIZE]

    meta_path = config.PROCESSED_DIR / "meta.json"
    if meta_path.exists() and not force:
        if json.loads(meta_path.read_text("utf-8"))["source"] == source:
            print("توکنایزر از قبل آماده است؛ این مرحله رد شد.")
            return
    meta_path.unlink(missing_ok=True)

    print("آموزش توکنایزر BPE فقط روی train ...")
    tok = train_bpe(read_articles("train"))
    tok.save(str(config.PROCESSED_DIR / "tokenizer.json"))

    print("تبدیل متن‌ها به توکن ...")
    n_train = encode_to_file(tok, "train")
    n_val = encode_to_file(tok, "val")

    # اثر انگشت داده؛ train.py باهاش می‌فهمه checkpoint مال همین داده است یا نه
    digest = hashlib.sha256((config.PROCESSED_DIR / "tokenizer.json").read_bytes())
    digest.update((config.PROCESSED_DIR / "train.bin").read_bytes())
    meta = {"vocab_size": tok.get_vocab_size(), "train_tokens": n_train, "val_tokens": n_val,
            "data_id": digest.hexdigest(), "source": source}
    meta_path.write_text(json.dumps(meta), "utf-8")
    print(f"تعداد توکن‌های واژگان: {meta['vocab_size']:,}")
    print(f"تعداد توکن‌ها: train={n_train:,}  val={n_val:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="آموزش توکنایزر")
    parser.add_argument("--force", action="store_true", help="حتی اگه آماده است، از نو انجام بده")
    main(parser.parse_args().force)
