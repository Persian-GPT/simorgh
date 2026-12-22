# مدل رو برای اجرا داخل مرورگر بسته‌بندی می‌کنه: یه فایل که هم وزن‌ها (int8) و هم توکنایزر توشه.
# python export_web.py checkpoints_chat_100m/best.pt docs/chat/simorgh-100m-q8.bin
# قالب فایل: "SIMORGH1" + طول سربرگ (uint32) + سربرگ JSON + داده‌ها (هر تکه از مضرب ۱۶ شروع می‌شه)
import json
import struct
import sys

import numpy as np
import torch


def quantize(w):
    """هر سطر ماتریس با یه ضریب جدا به عدد صحیح ۸ بیتی تبدیل می‌شه."""
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127
    return torch.round(w / scale[:, None]).to(torch.int8).numpy(), scale.float().numpy()


def main(src, dst):
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = {k: v.float() for k, v in ckpt["model"].items() if k != "head.weight"}  # head همون tok_emb است
    tok = json.loads(ckpt["tokenizer"])
    vocab = sorted(tok["model"]["vocab"].items(), key=lambda kv: kv[1])
    assert [i for _, i in vocab] == list(range(len(vocab)))
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]

    tensors, chunks, offset = [], [], 0

    def add(name, array, kind):
        nonlocal offset
        data = np.ascontiguousarray(array).tobytes()
        tensors.append({"name": name, "kind": kind, "shape": list(array.shape), "offset": offset})
        pad = (-len(data)) % 16
        chunks.append(data + b"\0" * pad)
        offset += len(data) + pad

    for name, w in state.items():
        if w.dim() == 2 and name != "pos_emb.weight":
            q, scale = quantize(w)
            add(name, q, "i8")
            add(name + ".scale", scale, "f32")
        else:
            add(name, w.numpy().astype(np.float32), "f32")

    header = json.dumps({
        "config": {k: v for k, v in ckpt["model_args"].items() if k != "dropout"},
        "step": ckpt.get("step"), "val_loss": ckpt.get("val_loss"),
        "vocab": [t for t, _ in vocab], "merges": merges,
        "pattern": tok["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
        "tensors": tensors,
    }, ensure_ascii=False).encode("utf-8")
    header += b" " * ((-(12 + len(header))) % 16)
    with open(dst, "wb") as f:
        f.write(b"SIMORGH1" + struct.pack("<I", len(header)) + header)
        for c in chunks:
            f.write(c)
    print(f"{dst}: {(12 + len(header) + offset) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
