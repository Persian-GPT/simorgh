# آموزش تکمیلی برای گفتگو، از دو نوع نمونه:
# ۱) گفتگوهای واقعی از data/chat_raw (chat_data.py)
# ۲) مقاله‌های خودت: سؤال = عنوان مقاله، جواب = پاراگراف اول همون مقاله
import math
import re
import time

import numpy as np
import torch
from tokenizers import Tokenizer

import config
import train
from chat_data import read_dialogs, views
from model import GPT
from prepare import normalize

MAX_ANSWER_CHARS = 500
MIN_ARTICLE_CHARS = 500  # مقاله‌های خیلی کوتاه بیشتر متن‌های تکراری درباره‌ی روستا و سیارکن
ARTICLES_PER_EPOCH = 2_000  # حدود ۱۰٪ نمونه‌ها؛ بیشتر بشه مدل شبیه ویکی‌پدیا جواب می‌ده
EPOCHS = 4
BATCH = 128
EVAL_EVERY = 250


def make_prompt(topic):
    return f"پرسش: {topic}\nپاسخ:"


def short_answer(paragraph):
    """پاراگراف رو سر آخرین جمله‌ی کامل می‌بره تا مدل یاد بگیره جوابش رو تموم کنه."""
    if len(paragraph) > MAX_ANSWER_CHARS:
        paragraph = paragraph[:MAX_ANSWER_CHARS]
        paragraph = paragraph[:paragraph.rfind(". ") + 1]
    return paragraph if len(paragraph) >= 40 and paragraph[-1] in ".!؟" else None


def read_pairs():
    pairs = {}
    for path in sorted(config.RAW_DIR.glob("*.txt")):
        for article in path.read_text("utf-8").split(config.TITLE_PREFIX)[1:]:
            title, _, body = normalize(article).partition("\n")
            title = re.sub(r"\s*\([^)]*\)", "", title).strip()  # «رباط (مراکش)» می‌شه «رباط»
            paragraphs = [p.strip() for p in body.split("\n") if p.strip()]
            if len(body) < MIN_ARTICLE_CHARS or not paragraphs or not 2 <= len(title) <= 60:
                continue
            answer = short_answer(paragraphs[0])
            if answer and "<" not in answer and title not in pairs:
                pairs[title] = answer
    return list(pairs.items())


def encode_dialogs(dialogs, tok, block_size):
    """گفتگوها رو به (توکن‌ها، کدوم توکن‌ها جوابن) تبدیل می‌کنه. بعد از هر جواب توکن پایان میاد."""
    eot = tok.token_to_id(config.EOT)
    parts = []
    for dialog in dialogs:
        for i, text in enumerate(dialog):
            parts.append(make_prompt(text) if i % 2 == 0 else " " + text)
    encoded = iter(tok.encode_batch(parts))
    samples = []
    for dialog in dialogs:
        ids, is_answer = [eot], [False]
        turns = [next(encoded).ids for _ in dialog]
        for question, answer in zip(turns[::2], turns[1::2]):
            if len(ids) + len(question) + len(answer) + 1 > block_size + 1:
                break  # گفتگوی بلند: همون حرف‌هایی که جا شدن کافیه
            ids += question + answer + [eot]
            is_answer += [False] * len(question) + [True] * (len(answer) + 1)
        if len(ids) > 1:
            samples.append((np.array(ids, dtype=np.int64), np.array(is_answer)))
    return samples


def make_batch(samples, device):
    width = max(len(ids) for ids, _ in samples) - 1
    x = np.zeros((len(samples), width), dtype=np.int64)
    y = np.full((len(samples), width), -100, dtype=np.int64)  # ۱۰۰- یعنی این‌جا رو توی خطا حساب نکن
    for i, (ids, is_answer) in enumerate(samples):
        x[i, :len(ids) - 1] = ids[:-1]
        y[i, :len(ids) - 1] = np.where(is_answer[1:], ids[1:], -100)  # فقط جواب‌ها مهمن، نه سؤال‌ها
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def batches(samples, rng):
    """نمونه‌های هم‌طول رو کنار هم می‌ذاره تا جای خالی کمتری حساب بشه، بعد ترتیب رو تصادفی می‌کنه."""
    order = rng.permutation(len(samples))
    result = []
    for i in range(0, len(order), BATCH * 50):
        chunk = sorted(order[i:i + BATCH * 50], key=lambda j: len(samples[j][0]))
        result += [[samples[j] for j in chunk[k:k + BATCH]] for k in range(0, len(chunk), BATCH)]
    rng.shuffle(result)
    return result


def epoch_batches(talks, articles, epoch):
    """هر دور: همه‌ی گفتگوها + یه بخش تصادفی از مقاله‌ها"""
    rng = np.random.default_rng([config.SEED, epoch])
    some = rng.choice(len(articles), min(ARTICLES_PER_EPOCH, len(articles)), replace=False)
    return batches(talks + [articles[i] for i in some], rng)


@torch.no_grad()
def evaluate(model, samples, device):
    model.eval()
    total = count = 0
    for i in range(0, len(samples), 32):
        x, y = make_batch(samples[i:i + 32], device)
        n = (y != -100).sum().item()
        with train.autocast(device):
            total += model(x, y).item() * n
        count += n
    model.train()
    return total / count


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = torch.load(config.CHECKPOINT_DIR / "best.pt", map_location=device)
    tok = Tokenizer.from_str(base["tokenizer"])
    torch.manual_seed(config.SEED)
    model = GPT(**base["model_args"]).to(device)
    model.load_state_dict(base["model"])

    print("ساختن نمونه‌ها ...", flush=True)
    rng = np.random.default_rng(config.SEED)
    pairs = [list(pair) for pair in read_pairs()]
    rng.shuffle(pairs)
    articles = encode_dialogs(pairs, tok, model.block_size)
    val_articles, articles = articles[:1000], articles[1000:]

    dialogs = read_dialogs()
    if not dialogs:
        raise SystemExit(f"خطا: گفتگویی توی {config.CHAT_RAW_DIR} پیدا نشد.")
    rng.shuffle(dialogs)
    # اول جدا می‌کنیم بعد دوطرفه می‌کنیم، تا هیچ گفتگویی هم توی آموزش نباشه هم توی آزمون
    val_talks = encode_dialogs([v for d in dialogs[:600] for v in views(*d)], tok, model.block_size)
    talks = encode_dialogs([v for d in dialogs[600:] for v in views(*d)], tok, model.block_size)

    plan = [epoch_batches(talks, articles, epoch) for epoch in range(EPOCHS)]
    steps = sum(len(p) for p in plan)
    print(f"{len(dialogs)} گفتگو ({len(talks)} نمونه‌ی آموزش)، {len(articles)} مقاله، {steps} قدم", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95),
                                  weight_decay=0.01, fused=(device == "cuda"))
    scaler = torch.amp.GradScaler(device, enabled=train.needs_fp16(device))
    config.CHAT_DIR.mkdir(exist_ok=True)
    config.CHECKPOINT_DIR = config.CHAT_DIR  # از این‌جا به بعد همه‌چیز توی پوشه‌ی گفتگو ذخیره می‌شه

    def check():
        talk, article = evaluate(model, val_talks, device), evaluate(model, val_articles, device)
        return (talk + article) / 2, f"گفتگو {talk:.4f} | مقاله {article:.4f}"

    best, text = check()
    print(f"خطا قبل از آموزش: {text}", flush=True)
    step, micro, start = 0, BATCH, time.time()
    train.keep_awake(True)
    for epoch in range(EPOCHS):
        for batch in plan[epoch]:
            for group in optimizer.param_groups:
                warm = min(1.0, (step + 1) / 100)
                group["lr"] = warm * (3e-5 + 2.7e-4 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            answers = sum(int(a[1:].sum()) for _, a in batch)

            def forward_backward(size):
                optimizer.zero_grad(set_to_none=True)
                for i in range(0, len(batch), size):
                    part = batch[i:i + size]
                    x, y = make_batch(part, device)
                    with train.autocast(device):
                        loss = model(x, y) * (y != -100).sum() / answers
                    scaler.scale(loss).backward()

            _, micro = train.with_smaller_batch_on_oom(forward_backward, micro)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            step += 1

            if step % EVAL_EVERY == 0 or step == steps:
                loss, text = check()
                note = ""
                if loss < best:
                    best, note = loss, "| best, saved"
                    train.save({"model": model.state_dict(), "model_args": base["model_args"],
                                "tokenizer": base["tokenizer"], "step": step, "val_loss": loss}, "best.pt")
                eta = (time.time() - start) / step * (steps - step)
                print(f">>> step {step}/{steps} | {text} | ETA {train.format_time(eta)} {note}", flush=True)
    train.keep_awake(False)
    print(f"آموزش گفتگو تموم شد. بهترین خطا: {best:.4f}")


if __name__ == "__main__":
    main()
