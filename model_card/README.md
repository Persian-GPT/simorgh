---
language:
- fa
license: mit
library_name: pytorch
pipeline_tag: text-generation
tags:
- persian
- farsi
- gpt
- from-scratch
datasets:
- HuggingFaceFW/fineweb-2
- CohereLabs/aya_dataset
- SLPL/syntran-fa
- saied/Persian_Chat_Dataset
- xmanii/mauxitalk-persian
---

<div dir="rtl">

# سیمرغ ۱۰۰ میلیونی (Simorgh 100M)

یه مدل زبانی فارسی که **کاملاً از صفر** ساخته شده: توکنایزر، معماری و آموزش. هیچ مدل یا وزن آماده‌ای استفاده نشده. کل آموزش روی یه لپ‌تاپ (RTX 5060، ۸ گیگ) و Colab رایگان انجام شده.

[امتحانش کن](https://persian-gpt.github.io/simorgh/chat/) · [کد](https://github.com/Persian-GPT/simorgh) · [سایت](https://persian-gpt.github.io/simorgh/) · [کانال تلگرام](https://t.me/SimorghGPT)

**محدودیت:** مدل کوچیکه. فارسی روان می‌نویسه ولی خیلی از حرف‌هاش از نظر محتوا غلطه. برای کار جدی یا اطلاعات مهم ازش استفاده نکن.

</div>

## Model

| | |
|---|---|
| Architecture | Decoder-only GPT: 14 layers, 12 heads, width 768, learned positions, tied embeddings |
| Parameters | ~105.6M |
| Context | 512 tokens |
| Tokenizer | Byte-level BPE, 8,000 tokens, trained on the same data |
| Pretraining | 61,000 steps on 2B tokens (Persian Wikipedia + FineWeb-2 Persian), grown from a 30M model; laptop and Colab averaged weights every 1,000 steps |
| Validation loss | VAL_LOSS (pretraining) |
| Chat tuning | Aya (Persian), SynTran-fa, Persian Chat (UltraChat translation), mauxitalk-persian, plus Wikipedia title → first paragraph pairs |

## Files

- `best.pt`: PyTorch checkpoint, a dict with `model` (state dict), `model_args` and `tokenizer` (tokenizer JSON as a string).

## Usage

The model class is `model.py` in the [code repository](https://github.com/Persian-GPT/simorgh).

```python
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from model import GPT  # from the code repository

ckpt = torch.load(hf_hub_download("simorgh-lm/simorgh-100m", "best.pt"), map_location="cpu", weights_only=False)
model = GPT(**ckpt["model_args"]).eval()
model.load_state_dict(ckpt["model"])
tok = Tokenizer.from_str(ckpt["tokenizer"])

eot = tok.token_to_id("<|endoftext|>")
ids = [eot] + tok.encode("پرسش: حافظ کیست؟\nپاسخ:").ids
with torch.no_grad():
    for _ in range(100):
        logits = model(torch.tensor([ids[-model.block_size:]]))[0] / 0.7
        v, i = torch.topk(logits, 40)
        nxt = i[torch.multinomial(torch.softmax(v, -1), 1)].item()
        if nxt == eot:
            break
        ids.append(nxt)
print(tok.decode(ids[1:]))
```

Chat format: `پرسش: <question>\nپاسخ: <answer><|endoftext|>`, repeated for earlier turns.

## Limitations

Small model: fluent Persian, weak facts and reasoning. It can produce wrong, biased or made-up statements. Not for medical, legal, financial or other important decisions.

## Data and licenses

| Source | License |
|---|---|
| Persian Wikipedia | CC BY-SA 4.0 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), Persian | ODC-By 1.0 |
| [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), Persian | Apache 2.0 |
| [SynTran-fa](https://huggingface.co/datasets/SLPL/syntran-fa) | MIT |
| [Persian Chat](https://huggingface.co/datasets/saied/Persian_Chat_Dataset) | MIT |
| [mauxitalk-persian](https://huggingface.co/datasets/xmanii/mauxitalk-persian) | MIT |

## Name

In Attar's *Conference of the Birds*, thirty birds (*si morgh*) reach the Simorgh and find it is themselves. The next Simorgh model (1–2B) will be trained on GPUs lent by volunteers.
