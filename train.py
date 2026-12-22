# آموزش مدل. اگه قطع شد، فقط دوباره اجراش کن؛ از آخرین checkpoint ادامه می‌ده.
import argparse
import ctypes
import json
import math
import os
import signal
import time

import numpy as np
import torch

import config
from grow import grow
from model import GPT


def load_data():
    meta_path = config.PROCESSED_DIR / "meta.json"
    if not meta_path.exists():
        raise SystemExit("خطا: اول prepare.py و tokenizer.py رو اجرا کن.")
    meta = json.loads(meta_path.read_text("utf-8"))
    data = {name: np.fromfile(config.PROCESSED_DIR / f"{name}.bin", dtype=np.uint16)
            for name in ("train", "val")}
    for name, tokens in data.items():
        if len(tokens) < config.BLOCK_SIZE + 2:
            raise SystemExit(f"خطا: داده‌ی {name} خیلی کمه ({len(tokens)} توکن).")
    return meta, data


def make_batch(tokens, starts, device):
    """از هر نقطه‌ی شروع یه تکه برمی‌داره. جواب درست هر توکن، توکن بعدیشه."""
    windows = tokens[starts[:, None] + np.arange(config.BLOCK_SIZE + 1)].astype(np.int64)
    windows = torch.from_numpy(windows).to(device)
    return windows[:, :-1], windows[:, 1:]


def needs_fp16(device):
    """کارت‌های قدیمی‌تر (مثل T4 توی Kaggle) bf16 رو فقط شبیه‌سازی می‌کنن و خیلی کند می‌شن."""
    return device == "cuda" and torch.cuda.get_device_capability()[0] < 8


def autocast(device):
    """mixed precision: محاسبات با اعداد ۱۶ بیتی که سریع‌تره و حافظه‌ی کمتری می‌خواد."""
    return torch.autocast(device, dtype=torch.float16 if needs_fp16(device) else torch.bfloat16)


@torch.no_grad()
def evaluate(model, tokens, micro, device):
    """loss روی تکه‌های ثابت حساب می‌شه تا عددها با هم قابل مقایسه باشن."""
    model.eval()
    last = len(tokens) - config.BLOCK_SIZE - 1
    starts = np.unique(np.linspace(0, last, config.EVAL_WINDOWS, dtype=np.int64))
    total = 0.0
    for i in range(0, len(starts), micro):
        x, y = make_batch(tokens, starts[i:i + micro], device)
        with autocast(device):
            total += model(x, y).item() * len(x)
    model.train()
    return total / len(starts)


def with_smaller_batch_on_oom(func, micro):
    """func(micro) رو اجرا می‌کنه؛ اگه حافظه کم اومد micro رو نصف می‌کنه و دوباره می‌ره."""
    while True:
        try:
            return func(micro), micro
        except torch.OutOfMemoryError:
            if micro == 1:
                raise SystemExit("خطا: حتی با batch=1 هم حافظه کافی نیست. N_EMBD یا BLOCK_SIZE رو کم کن.")
        # بیرون از except هستیم تا حافظه‌ی تلاش قبلی واقعاً آزاد بشه
        micro = max(1, micro // 2)
        torch.cuda.empty_cache()
        print(f"حافظه‌ی کارت کم اومد؛ batch شد {micro}", flush=True)


def learning_rate(step):
    """اول کم‌کم زیاد می‌شه (warmup)، بعد آروم پایین میاد (cosine)."""
    if step < config.WARMUP_STEPS:
        return config.LEARNING_RATE * (step + 1) / config.WARMUP_STEPS
    progress = (step - config.WARMUP_STEPS) / max(1, config.MAX_STEPS - config.WARMUP_STEPS)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return config.MIN_LEARNING_RATE + (config.LEARNING_RATE - config.MIN_LEARNING_RATE) * cosine


def save(obj, name):
    """اول توی فایل موقت می‌نویسه تا اگه وسطش برق رفت، checkpoint قبلی خراب نشه."""
    tmp = config.CHECKPOINT_DIR / (name + ".tmp")
    torch.save(obj, tmp)
    for attempt in range(20):
        try:
            os.replace(tmp, config.CHECKPOINT_DIR / name)
            return
        except PermissionError:  # مثلاً generate.py همین لحظه داره فایل رو می‌خونه
            if attempt == 19:
                raise
            time.sleep(0.5)


def keep_awake(on):
    """تا وقتی آموزش در جریانه نمی‌ذاره ویندوز از بی‌کاری بره به Sleep (تنظیمات ویندوز عوض نمی‌شه)."""
    if os.name == "nt":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ctypes.c_uint(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)))


def format_time(seconds):
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}"


def main(fresh=False, grow_from=None, stop_at=None):
    meta, data = load_data()
    tokenizer_json = (config.PROCESSED_DIR / "tokenizer.json").read_text("utf-8")
    torch.manual_seed(config.SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        # ویندوز وقتی حافظه‌ی کارت پر بشه بی‌صدا از RAM استفاده می‌کنه و آموزش خیلی کند می‌شه.
        # با این سقف، به‌جاش خطای کمبود حافظه می‌گیریم و batch رو کم می‌کنیم.
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(0.95 * free / total)
    else:
        print("هشدار: GPU پیدا نشد! آموزش روی CPU خیلی خیلی کنده.")

    if fresh and config.CHECKPOINT_DIR.exists():
        backup = config.CHECKPOINT_DIR.with_name("checkpoints_old_" + time.strftime("%Y%m%d_%H%M%S"))
        config.CHECKPOINT_DIR.rename(backup)
        print(f"checkpointهای قبلی منتقل شدن به {backup.name}")
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- ساخت مدل ----------
    model_args = dict(vocab_size=meta["vocab_size"], block_size=config.BLOCK_SIZE, n_layer=config.N_LAYER,
                      n_head=config.N_HEAD, n_embd=config.N_EMBD, dropout=config.DROPOUT)
    model = GPT(**model_args).to(device)
    print(f"تعداد پارامترها: {model.num_params() / 1e6:.2f} میلیون")

    # weight decay فقط روی ماتریس‌ها، نه روی LayerNorm
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": config.WEIGHT_DECAY},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=config.LEARNING_RATE, betas=(0.9, 0.95), fused=(device == "cuda"))
    # fp16 عددهای خیلی کوچیک رو صفر می‌کنه؛ scaler موقتاً بزرگشون می‌کنه. با bf16 خاموشه و اثری نداره
    scaler = torch.amp.GradScaler(device, enabled=needs_fp16(device))

    # ---------- ادامه از checkpoint قبلی ----------
    step, best_val, bad_evals, micro = 0, float("inf"), 0, config.BATCH_SIZE
    last_path = config.CHECKPOINT_DIR / "last.pt"
    if last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        if ckpt["data_id"] != meta["data_id"] or ckpt["model_args"] != model_args:
            raise SystemExit("خطا: checkpoint موجود مال داده یا تنظیمات مدل دیگه‌ایه.\n"
                             "برای شروع از صفر (با نگه داشتن نسخه‌ی قبلی) بزن: python train.py --fresh")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        step, best_val, bad_evals = ckpt["step"], ckpt["best_val"], ckpt["bad_evals"]
        micro = min(ckpt["micro"], config.BATCH_SIZE)
        del ckpt
        print(f"ادامه از قدم {step} (بهترین val loss تا حالا: {best_val:.4f})")
        if bad_evals >= config.PATIENCE or step >= config.MAX_STEPS:
            print("آموزش قبلاً تموم شده. برای شروع از صفر: python train.py --fresh")
            return
    elif grow_from:
        small = torch.load(grow_from, map_location="cpu")
        if small["tokenizer"] != tokenizer_json:
            raise SystemExit("خطا: این مدل با توکنایزر دیگه‌ای آموزش دیده و نمی‌شه بزرگش کرد.")
        model.load_state_dict(grow(small["model"], small["model_args"], model_args))
        print(f"شروع از روی مدل کوچیک‌تر: {grow_from} (قدم {small['step']})")
        del small

    def save_last():
        save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "scaler": scaler.state_dict(), "model_args": model_args,
              "data_id": meta["data_id"], "step": step, "best_val": best_val,
              "bad_evals": bad_evals, "micro": micro}, "last.pt")

    # با Ctrl+C وسط محاسبه نمی‌پریم بیرون؛ قدم فعلی تموم و ذخیره می‌شه، بعد خارج می‌شیم
    stop = stop_at is not None and step >= stop_at

    def on_interrupt(*_):
        nonlocal stop
        stop = True
        print("\nدر حال ذخیره و خروج ...", flush=True)

    old_handler = signal.signal(signal.SIGINT, on_interrupt)

    # ---------- حلقه‌ی آموزش ----------
    keep_awake(True)
    model.train()
    start_time, start_step = time.time(), step
    while step < config.MAX_STEPS and not stop:
        lr = learning_rate(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # بذر تصادفی به شماره‌ی قدم وابسته است؛ پس بعد از قطع شدن، داده‌ها تکراری نمی‌شن
        rng = np.random.default_rng([config.SEED, step])
        starts = rng.integers(0, len(data["train"]) - config.BLOCK_SIZE, size=config.BATCH_SIZE)

        def forward_backward(size):
            # اگه batch کامل توی حافظه جا نشه، تکه‌تکه حساب می‌شه و گرادیان‌ها جمع می‌شن
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for i in range(0, len(starts), size):
                x, y = make_batch(data["train"], starts[i:i + size], device)
                with autocast(device):
                    loss = model(x, y) * len(x) / len(starts)
                scaler.scale(loss).backward()
                loss_sum += loss.detach()
            return loss_sum

        batch_loss, micro = with_smaller_batch_on_oom(forward_backward, micro)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        step += 1

        if step % config.LOG_EVERY == 0:
            eta = (time.time() - start_time) / (step - start_step) * (config.MAX_STEPS - step)
            print(f"step {step}/{config.MAX_STEPS} | batch loss {batch_loss.item():.4f} | "
                  f"lr {lr:.1e} | ETA {format_time(eta)}", flush=True)

        if step % config.EVAL_EVERY == 0 or step == config.MAX_STEPS:
            train_loss, micro = with_smaller_batch_on_oom(
                lambda m: evaluate(model, data["train"], m, device), micro)
            val_loss, micro = with_smaller_batch_on_oom(
                lambda m: evaluate(model, data["val"], m, device), micro)
            improved = val_loss < best_val
            if improved:
                best_val, bad_evals = val_loss, 0
                # توکنایزر هم داخل checkpoint هست تا همیشه با مدل هماهنگ بمونه
                save({"model": model.state_dict(), "model_args": model_args, "tokenizer": tokenizer_json,
                      "step": step, "val_loss": val_loss}, "best.pt")
            else:
                bad_evals += 1
            save_last()
            eta = (time.time() - start_time) / (step - start_step) * (config.MAX_STEPS - step)
            note = "best, saved" if improved else f"no improvement {bad_evals}/{config.PATIENCE}"
            print(f">>> step {step} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
                  f"ETA {format_time(eta)} | {note}", flush=True)
            if bad_evals >= config.PATIENCE:
                print("val loss دیگه بهتر نمی‌شه؛ آموزش متوقف شد.")
                break

        if step == stop_at:  # فقط برای تست کوتاه؛ برنامه‌ی نرخ یادگیری همون برنامه‌ی کامله
            stop = True

    keep_awake(False)
    signal.signal(signal.SIGINT, old_handler)
    if stop:
        save_last()
        print(f"در قدم {step} ذخیره شد. برای ادامه همون دستور رو دوباره بزن.")
    else:
        print(f"آموزش تموم شد. بهترین val loss: {best_val:.4f}")
        print(f"مدل نهایی: {config.CHECKPOINT_DIR / 'best.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="آموزش مدل")
    parser.add_argument("--fresh", action="store_true", help="از صفر شروع کن (checkpoint قبلی نگه داشته می‌شه)")
    parser.add_argument("--grow-from", help="شروع از روی best.pt یه مدل کوچیک‌تر (اگه checkpoint نباشه)")
    parser.add_argument("--stop-at", type=int, help="توی این قدم ذخیره کن و بایست")
    args = parser.parse_args()
    main(args.fresh, args.grow_from, args.stop_at)
