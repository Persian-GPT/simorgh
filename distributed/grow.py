# بزرگ کردن مدل آموزش‌دیده: وزن‌های قبلی رو توی یه مدل بزرگ‌تر می‌ذاره تا آموزش از صفر شروع نشه
import math

import torch

from model import GPT


def grow(old_state, old_args, new_args):
    """وزن‌های مدل بزرگ‌تر رو برمی‌گردونه؛ بخش‌های جدید تصادفی و کوچیکن."""
    d, D = old_args["n_embd"], new_args["n_embd"]
    h, H = old_args["n_head"], new_args["n_head"]
    if old_args["vocab_size"] != new_args["vocab_size"]:
        raise SystemExit("خطا: توکنایزر دو مدل یکی نیست.")
    if d // h != D // H or D < d or new_args["n_layer"] < old_args["n_layer"] \
            or new_args["block_size"] < old_args["block_size"]:
        raise SystemExit("خطا: مدل جدید باید بزرگ‌تر باشه و اندازه‌ی هر head (N_EMBD / N_HEAD) عوض نشه.")

    new = GPT(**new_args).state_dict()
    # LayerNorm روی عرض بیشتری حساب می‌شه؛ این ضریب اثرش رو برای بخش قدیمی جبران می‌کنه
    norm_scale = math.sqrt(d / D)

    for name, w in new.items():
        if name.startswith("blocks.") and int(name.split(".")[1]) >= old_args["n_layer"]:
            if name.endswith("proj.weight"):
                w.zero_()  # لایه‌ی جدید اولش هیچ اثری نداره و کم‌کم یاد می‌گیره
            continue
        old = old_state[name]
        if name == "pos_emb.weight":
            # جایگاه‌های جدید تا حالا آموزش ندیدن؛ با تکرار جایگاه‌های قبلی شروع می‌کنن
            w[:, :d] = old[torch.arange(len(w)) % len(old)]
        elif name.endswith("qkv.weight"):
            # سه تا ماتریس (q و k و v) پشت‌سرهم هستن؛ هر کدوم جدا باید سر جاش بره
            w.view(3, D, D)[:, :d, :d] = old.view(3, d, d)
        elif w.dim() == 1:
            w[:d] = old * norm_scale
        else:
            w[:old.shape[0], :old.shape[1]] = old
    return new
