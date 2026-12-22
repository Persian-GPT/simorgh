# آموزش مدل ۱۰۰ میلیونی روی دو تا کارت T4 در Kaggle.
# اجرا:  torchrun --nproc_per_node=2 kaggle_train.py
# هر کارت نصف batch رو حساب می‌کنه و گرادیان‌ها با هم جمع می‌شن (DDP)، پس تقریباً دو برابر سریع‌تره.
# هر نوبت Kaggle حداکثر ۱۲ ساعته؛ قبلش خودش ذخیره می‌کنه و بیرون میاد. نوبت بعد از همون‌جا ادامه می‌ده.
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config                                            # noqa: E402
import train                                             # noqa: E402
from grow import grow                                    # noqa: E402
from model import GPT                                    # noqa: E402

# ---------- تنظیمات ----------
config.BLOCK_SIZE, config.N_LAYER, config.N_HEAD, config.N_EMBD = 512, 14, 12, 768   # حدود ۱۰۵ میلیون
config.DROPOUT = 0.0               # داده رو فقط یه بار می‌بینه
config.BATCH_SIZE = 64             # کل batch (هر کارت ۳۲): ۶۴ × ۵۱۲ = ۳۲ هزار توکن در هر قدم
MICRO = 16                         # هر کارت هر بار چند تکه رو با هم حساب کنه
config.MAX_STEPS = int(os.environ.get("MAX_STEPS", 61_000))         # ۲ میلیارد توکن ÷ ۳۲ هزار = یه بار خوندن کل داده
config.WARMUP_STEPS = 1000
config.LEARNING_RATE, config.MIN_LEARNING_RATE = 3e-4, 3e-5
config.EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 1000))
config.EVAL_WINDOWS = 512
TIME_LIMIT = float(os.environ.get("TIME_LIMIT", 11.2 * 3600))          # کمی قبل از سقف ۱۲ ساعته‌ی Kaggle ذخیره کن و بیرون بیا

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else HERE / "out"
INPUT = Path("/kaggle/input") if Path("/kaggle/input").exists() else HERE / "in"
CKPT = Path(os.environ["CKPT_DIR"]) if os.environ.get("CKPT_DIR") else WORK / "ckpt_100m"
# Shared folder (Google Drive) for averaging weights between machines every EVAL_EVERY steps.
SYNC_DIR = Path(os.environ["SYNC_DIR"]) if os.environ.get("SYNC_DIR") else None
SYNC_NAME = os.environ.get("SYNC_NAME", "worker")
SYNC_MAX_AGE = 3 * 3600   # ignore a partner that has been silent this long
_merged = {}              # partner file -> mtime already merged
_partner_step = {}        # partner file -> its step at the last merge


def sync_weights(model, step):
    """Publish my weights, then average with every fresh partner file not merged yet."""
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    mine = SYNC_DIR / f"{SYNC_NAME}.pt"
    sd = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": sd, "step": step}, SYNC_DIR / f"{SYNC_NAME}.tmp")
    os.replace(SYNC_DIR / f"{SYNC_NAME}.tmp", mine)
    extra = 0
    for other in SYNC_DIR.glob("*.pt"):
        if other == mine:
            continue
        try:
            mtime = other.stat().st_mtime
            if time.time() - mtime > SYNC_MAX_AGE or _merged.get(other.name) == mtime:
                continue
            theirs = torch.load(other, map_location="cpu", weights_only=False)
        except Exception as e:  # file still being written by Drive; try next time
            print(f"sync: skip {other.name} ({e})", flush=True)
            continue
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(((v.float() + theirs["model"][k].to(v.device).float()) / 2).to(v.dtype))
        _merged[other.name] = mtime
        # count the partner's new steps too, so the shared budget (MAX_STEPS) finishes sooner
        gained = max(0, theirs["step"] - _partner_step.get(other.name, theirs["step"]))
        _partner_step[other.name] = theirs["step"]
        extra += gained
        print(f"sync: averaged with {other.name} (their step {theirs['step']}, +{gained})", flush=True)
    return extra


def find(pattern):
    """تازه‌ترین فایل با این اسم رو توی ورودی‌ها پیدا می‌کنه."""
    hits = sorted(INPUT.rglob(pattern), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def log(*args):
    if dist.get_rank() == 0:
        print(*args, flush=True)


def save(obj, name):
    torch.save(obj, CKPT / (name + ".tmp"))
    os.replace(CKPT / (name + ".tmp"), CKPT / name)


def main():
    start_time = time.time()
    dist.init_process_group(os.environ.get("DIST_BACKEND", "nccl"))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    device = "cuda"  # بعد از set_device یعنی کارت خود همین پردازش
    log(f"{world} کارت: {torch.cuda.get_device_name(0)}")

    # ---------- داده (بدون آوردن کل فایل به حافظه) ----------
    meta_path = WORK / "data_2b" / "meta.json"
    if not meta_path.exists():
        meta_path = find("data_2b/meta.json") or sys.exit("داده‌ی data_2b پیدا نشد؛ اول نوت‌بوک داده رو اجرا کن.")
    data_dir = meta_path.parent
    meta = json.loads(meta_path.read_text("utf-8"))
    tokenizer_json = (data_dir / "tokenizer.json").read_text("utf-8")
    data = {n: np.memmap(data_dir / f"{n}.bin", dtype=np.uint16, mode="r") for n in ("train", "val")}
    log(f"داده: {len(data['train']) / 1e9:.2f} میلیارد توکن")

    model_args = dict(vocab_size=meta["vocab_size"], block_size=config.BLOCK_SIZE, n_layer=config.N_LAYER,
                      n_head=config.N_HEAD, n_embd=config.N_EMBD, dropout=config.DROPOUT)
    model = GPT(**model_args).to(device)
    log(f"تعداد پارامترها: {model.num_params() / 1e6:.1f} میلیون")
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": config.WEIGHT_DECAY},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=config.LEARNING_RATE, betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=train.needs_fp16("cuda"))

    # ---------- ادامه از نوبت قبل، یا شروع از مدل ۳۰ میلیونی ----------
    CKPT.mkdir(parents=True, exist_ok=True)
    step, best_val = 0, float("inf")
    last = CKPT / "last.pt" if (CKPT / "last.pt").exists() else find("ckpt_100m/last.pt")
    if last:
        ckpt = torch.load(last, map_location=device, weights_only=False)
        if ckpt["model_args"] != model_args or ckpt["data_id"] != meta["data_id"]:
            sys.exit("checkpoint مال تنظیمات یا داده‌ی دیگه‌ایه.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        del ckpt
        if rank == 0 and last.parent != CKPT:  # بهترین مدل نوبت قبل هم کنار بقیه بمونه
            for name in ("best.pt",):
                if (last.parent / name).exists():
                    shutil.copyfile(last.parent / name, CKPT / name)
        log(f"ادامه از قدم {step} (بهترین val loss: {best_val:.4f})")
    else:
        small_path = find("start_30m.pt") or (HERE / "start_30m.pt" if (HERE / "start_30m.pt").exists() else None) or sys.exit("مدل شروع (start_30m.pt) پیدا نشد.")
        small = torch.load(small_path, map_location="cpu", weights_only=False)
        if small["tokenizer"] != tokenizer_json:
            sys.exit("توکنایزر مدل شروع با داده یکی نیست.")
        model.load_state_dict(grow(small["model"], small["model_args"], model_args))
        log(f"شروع از روی مدل ۳۰ میلیونی (قدم {small['step']})")
        del small
        partners = sorted(SYNC_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime) if SYNC_DIR and SYNC_DIR.exists() else []
        if partners:  # join a running team: start from the partner's weights and step
            theirs = torch.load(partners[-1], map_location="cpu", weights_only=False)
            model.load_state_dict({k: v.float() for k, v in theirs["model"].items()})
            step = theirs["step"]
            log(f"start from partner {partners[-1].name} at step {step}")
            del theirs
    ddp = DDP(model, device_ids=[rank]) if world > 1 else model  # با یه کارت DDP لازم نیست

    def save_last():
        save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
              "model_args": model_args, "data_id": meta["data_id"], "step": step, "best_val": best_val}, "last.pt")

    # ---------- حلقه‌ی آموزش ----------
    per_rank = config.BATCH_SIZE // world
    t0, s0 = time.time(), step
    while step < config.MAX_STEPS:
        lr = train.learning_rate(step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        # all GPUs of one machine draw the same numbers; each synced machine gets its own data order
        rng = np.random.default_rng([config.SEED, step] + ([zlib.crc32(SYNC_NAME.encode())] if SYNC_DIR else []))
        starts = rng.integers(0, len(data["train"]) - config.BLOCK_SIZE, size=config.BATCH_SIZE)
        mine = starts[rank * per_rank:(rank + 1) * per_rank]  # هر کارت سهم خودش
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        chunks = range(0, per_rank, MICRO)
        for i in chunks:
            x, y = train.make_batch(data["train"], mine[i:i + MICRO], device)
            last_chunk = i + MICRO >= per_rank
            # فقط تکه‌ی آخر گرادیان‌ها رو بین کارت‌ها جمع می‌کنه؛ بقیه منتظر نمی‌مونن
            ctx = ddp.no_sync() if world > 1 and not last_chunk else torch.enable_grad()
            with ctx, train.autocast("cuda"):
                loss = ddp(x, y) * len(x) / per_rank
            scaler.scale(loss).backward()
            loss_sum += loss.detach()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        step += 1

        if step % config.LOG_EVERY == 0:
            if world > 1:
                dist.all_reduce(loss_sum)
            eta = (time.time() - t0) / (step - s0) * (config.MAX_STEPS - step)
            log(f"step {step}/{config.MAX_STEPS} | loss {loss_sum.item() / world:.4f} | lr {lr:.1e} | "
                f"ETA {train.format_time(eta)}")

        # همه‌ی کارت‌ها با هم تصمیم می‌گیرن که وقت تموم شده یا نه
        out_of_time = torch.tensor(float(time.time() - start_time > TIME_LIMIT), device=device)
        if world > 1:
            dist.all_reduce(out_of_time, op=dist.ReduceOp.MAX)

        if step % config.EVAL_EVERY == 0 or step == config.MAX_STEPS or out_of_time.item():
            if rank == 0:
                val = train.evaluate(model, data["val"], MICRO * 2, device)
                note = ""
                if val < best_val:
                    best_val, note = val, "best, saved"
                    save({"model": model.state_dict(), "model_args": model_args, "tokenizer": tokenizer_json,
                          "step": step, "val_loss": val}, "best.pt")
                if SYNC_DIR:
                    step = min(config.MAX_STEPS, step + sync_weights(model, step))
                save_last()
                log(f">>> step {step} | val loss {val:.4f} | {time.strftime('%H:%M')} {note}")
            if world > 1:
                dist.barrier()
        if out_of_time.item():
            log(f"نزدیک سقف زمان Kaggle؛ در قدم {step} ذخیره شد. نوبت بعد از همین‌جا ادامه می‌ده.")
            break

    if step >= config.MAX_STEPS:
        log(f"آموزش تموم شد! بهترین val loss: {best_val:.4f}")
        if rank == 0:
            (CKPT / "done").touch()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
