# Hugging Face Spaces chat demo (Gradio, CPU is enough for 100M).
# Set MODEL_REPO to the Hugging Face model repo that holds best.pt.
import os

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from model import GPT

MODEL_REPO = os.environ.get("MODEL_REPO", "simorgh-lm/simorgh-100m")
EOT = "<|endoftext|>"

ckpt = torch.load(hf_hub_download(MODEL_REPO, "best.pt"), map_location="cpu", weights_only=False)
model = GPT(**ckpt["model_args"]).eval()
model.load_state_dict(ckpt["model"])
tok = Tokenizer.from_str(ckpt["tokenizer"])
eot = tok.token_to_id(EOT)
torch.set_num_threads(os.cpu_count() or 2)


@torch.no_grad()
def reply(message, history, temperature=0.7, top_k=40, max_tokens=150):
    turns = []
    pairs, q = [], None
    for h in history or []:  # newer Gradio: list of {"role", "content"}; older: [user, bot]
        if isinstance(h, dict):
            if h["role"] == "user":
                q = h["content"]
            elif q is not None:
                pairs.append((q, h["content"])); q = None
        else:
            pairs.append(tuple(h))
    for user, bot in pairs[-3:]:
        turns.append(f"پرسش: {user}\nپاسخ: {bot}{EOT}")
    prompt = "".join(turns) + f"پرسش: {message}\nپاسخ:"
    ids = [eot] + tok.encode(prompt).ids
    ids = ids[-(model.block_size - max_tokens):]
    out, recent = [], []
    for _ in range(max_tokens):
        x = torch.tensor([ids + out])[:, -model.block_size:]
        logits = model(x)[0].float()
        for t in set(recent[-40:]):  # light repetition penalty
            logits[t] = logits[t] / 1.2 if logits[t] > 0 else logits[t] * 1.2
        logits = logits / max(temperature, 1e-3)
        v, i = torch.topk(logits, top_k)
        nxt = i[torch.multinomial(torch.softmax(v, -1), 1)].item()
        if nxt == eot:
            break
        out.append(nxt); recent.append(nxt)
        yield tok.decode(out).strip()


demo = gr.ChatInterface(
    reply,
    title="سیمرغ: مدل زبانی فارسی از صفر",
    description="یه مدل ۱۰۰ میلیونی که از صفر و بدون هیچ وزن آماده‌ای ساخته شده. جواب‌ها ممکنه غلط باشن.",
    examples=["سلام، خوبی؟", "تهران چیست؟", "حافظ کیست؟"],
    additional_inputs=[gr.Slider(0.1, 1.5, 0.7, label="temperature"),
                       gr.Slider(1, 100, 40, step=1, label="top_k"),
                       gr.Slider(20, 300, 150, step=10, label="max tokens")],
    rtl=True,
)

if __name__ == "__main__":
    demo.launch()
