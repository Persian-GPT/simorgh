# تشویق و تنبیه: مدل گفتگو رو با 👍 و 👎هایی که توی صفحه‌ی گفتگو زدی آموزش می‌ده.
# 👍 یعنی احتمال گفتن اون جواب بیشتر بشه، 👎 یعنی کمتر بشه.
import json
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import config
import train
from chat import build_ids
from chat_data import clean, read_dialogs, views
from chat_train import encode_dialogs, evaluate, make_batch
from model import GPT

ROUNDS = 8               # هر 👍 یا 👎 چند بار دیده بشه
FEEDBACK_PER_STEP = 8
TALKS_PER_STEP = 32      # کنارش گفتگوی معمولی هم می‌بینه تا چیزهایی که بلده یادش نره
LEARNING_RATE = 3e-5
BETA = 0.1               # تنبیه هرچی اثر کنه خودش ضعیف‌تر می‌شه تا مدل خراب نشه (روش NPO)
MAX_DAMAGE = 0.05        # اگه خطای گفتگوی معمولی بیشتر از این بالا بره، نتیجه ذخیره نمی‌شه


def read_feedback():
    """اگه نظرت رو درباره‌ی یه جواب عوض کرده باشی، آخری حساب می‌شه."""
    latest = {}
    if config.FEEDBACK_FILE.exists():
        for line in config.FEEDBACK_FILE.read_text("utf-8").splitlines():
            item = json.loads(line)
            latest[(*item["lines"], item["answer"])] = item
    return list(latest.values())


def encode_feedback(items, tok, block_size):
    eot = tok.token_to_id(config.EOT)
    samples = []
    for item in items:
        # جواب خوب باید سر جاش هم تموم بشه؛ ولی تموم کردنِ جواب بد گناهی نداره
        answer = tok.encode(" " + clean(item["answer"])).ids + ([eot] if item["good"] else [])
        answer = answer[:block_size // 2]
        prompt = build_ids([clean(line) for line in item["lines"]], tok, block_size - len(answer))
        prompt = prompt[-(block_size - len(answer)):]
        ids = np.array(prompt + answer, dtype=np.int64)
        samples.append((ids, np.arange(len(ids)) >= len(prompt), item["good"]))
    return samples


def answer_loss(model, sample, device):
    """(خطای مدل روی این جواب، تعداد توکن‌های جواب). خطای کمتر یعنی احتمال گفتنش بیشتره."""
    x, y = make_batch([sample[:2]], device)
    with train.autocast(device):
        return model(x, y).float(), int(sample[1][1:].sum())


def feedback_loss(model, sample, before, device):
    loss, n = answer_loss(model, sample, device)
    if sample[2]:
        return loss
    more_likely = (before - loss) * n  # نسبت به قبل از تنبیه چقدر محتمل‌تر شده
    return F.softplus(BETA * more_likely) * 2 / BETA / n


def average_losses(model, samples, device):
    model.eval()
    with torch.no_grad():
        losses = [answer_loss(model, s, device)[0].item() for s in samples]
    model.train()
    return losses


def main():
    items = read_feedback()
    if not items:
        raise SystemExit("هنوز هیچ 👍 یا 👎 ثبت نشده. اول chat.py رو باز کن و به جواب‌ها نظر بده.")
    path = config.CHAT_DIR / "best.pt"
    if not path.exists():
        raise SystemExit("خطا: مدل گفتگو پیدا نشد. اول chat_train.py رو اجرا کن.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config.SEED)
    ckpt, original = torch.load(path, map_location=device), config.CHAT_DIR / "before_feedback.pt"
    again = ckpt.get("feedback") and original.exists()
    if again:  # همه‌ی نظرها هر بار از اول روی مدلِ قبل از تنبیه اجرا می‌شن، تا روی هم جمع نشن
        ckpt = torch.load(original, map_location=device)
    tok = Tokenizer.from_str(ckpt["tokenizer"])
    model = GPT(**ckpt["model_args"]).to(device)
    model.load_state_dict(ckpt["model"])

    samples = encode_feedback(items, tok, model.block_size)
    good = [i for i, s in enumerate(samples) if s[2]]
    bad = [i for i, s in enumerate(samples) if not s[2]]
    print(f"{len(good)} تشویق، {len(bad)} تنبیه", flush=True)

    rng = np.random.default_rng(config.SEED)
    dialogs = read_dialogs()
    if len(dialogs) < 1000:
        raise SystemExit(f"خطا: گفتگوی کافی توی {config.CHAT_RAW_DIR} پیدا نشد.")
    rng.shuffle(dialogs)
    check = encode_dialogs([v for d in dialogs[:300] for v in views(*d)], tok, model.block_size)
    talks = encode_dialogs([v for d in dialogs[300:] for v in views(*d)], tok, model.block_size)

    before = average_losses(model, samples, device)
    talk_before = evaluate(model, check, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler(device, enabled=train.needs_fp16(device))

    import time
    total = ROUNDS * ((len(samples) + FEEDBACK_PER_STEP - 1) // FEEDBACK_PER_STEP)
    done, t0 = 0, time.time()
    print(f"آموزش شروع شد: {total} قدم", flush=True)
    for _ in range(ROUNDS):
        order = rng.permutation(len(samples))
        for start in range(0, len(order), FEEDBACK_PER_STEP):
            done += 1
            if done % 50 == 0 or done == 5:
                left = (time.time() - t0) / done * (total - done) / 60
                print(f"پیشرفت: {done}/{total} ({100 * done / total:.1f}٪)، حدود {left:.0f} دقیقه مونده", flush=True)
            part = order[start:start + FEEDBACK_PER_STEP]
            optimizer.zero_grad(set_to_none=True)
            for i in part:
                scaler.scale(feedback_loss(model, samples[i], before[i], device) / len(part)).backward()
            picked = rng.integers(0, len(talks), size=TALKS_PER_STEP)
            x, y = make_batch([talks[i] for i in picked], device)
            with train.autocast(device):
                loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

    after = average_losses(model, samples, device)
    talk_after = evaluate(model, check, device)
    for name, group in (("تشویق‌شده‌ها (باید کم بشه)", good), ("تنبیه‌شده‌ها (باید زیاد بشه)", bad)):
        if group:
            print(f"خطای {name}: {np.mean([before[i] for i in group]):.3f} -> {np.mean([after[i] for i in group]):.3f}")
    print(f"خطای گفتگوی معمولی (نباید زیاد بشه): {talk_before:.3f} -> {talk_after:.3f}")
    if not talk_after <= talk_before + MAX_DAMAGE:
        raise SystemExit("تنبیه به بقیه‌ی حرف زدن مدل آسیب زد؛ چیزی ذخیره نشد و مدل قبلی سر جاشه.")

    if not again:
        shutil.copyfile(path, original)  # برای برگشتن به قبل
    config.CHECKPOINT_DIR = config.CHAT_DIR
    train.save({**ckpt, "model": model.state_dict(), "feedback": True}, "best.pt")
    print("ذخیره شد. chat.py رو ببند و دوباره باز کن. نسخه‌ی قبلی: before_feedback.pt")


if __name__ == "__main__":
    main()
