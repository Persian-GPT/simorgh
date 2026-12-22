# تولید متن: اول جمله رو بنویس، مدل کلمه‌به‌کلمه ادامه می‌ده
import argparse

import torch
from tokenizers import Tokenizer

import config
from model import GPT
from prepare import normalize


def load_model():
    path = config.CHECKPOINT_DIR / "best.pt"
    if not path.exists():
        raise SystemExit("خطا: مدل آموزش‌دیده پیدا نشد. اول run_all.py رو اجرا کن.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(path, map_location=device)
    model = GPT(**ckpt["model_args"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, Tokenizer.from_str(ckpt["tokenizer"])


def pick_next(logits, temperature, top_k, recent=(), penalty=1.0):
    """انتخاب توکن بعدی از روی امتیازهای مدل."""
    if penalty != 1.0 and recent:
        seen = torch.tensor(sorted(set(recent)), device=logits.device)
        logits = logits.clone()
        logits[seen] = torch.where(logits[seen] > 0, logits[seen] / penalty, logits[seen] * penalty)
    if temperature <= 0:
        return logits.argmax().item()  # همیشه محتمل‌ترین
    logits = logits.float() / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, len(logits))).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(torch.softmax(logits, dim=-1), 1).item()


@torch.no_grad()
def generate(model, tok, prompt, temperature=config.TEMPERATURE, top_k=config.TOP_K,
             max_new_tokens=config.MAX_NEW_TOKENS, penalty=1.0):
    """متن جدید رو کلمه‌به‌کلمه برمی‌گردونه (بدون خود prompt)."""
    device = next(model.parameters()).device
    eot = tok.token_to_id(config.EOT)
    if isinstance(prompt, list):
        ids = list(prompt)  # گفتگو (chat.py) خودش متن رو به توکن تبدیل کرده
    else:
        # فاصله به اول کلمه‌ی بعدی می‌چسبه، پس فاصله‌ی آخر prompt رو برمی‌داریم
        ids = [eot] + tok.encode(normalize(prompt).rstrip()).ids
    new_ids, shown = [], 0

    for _ in range(max_new_tokens):
        context = torch.tensor([ids[-model.block_size:]], device=device)
        next_id = pick_next(model(context)[0], temperature, top_k, new_ids[-64:], penalty)
        if next_id == eot:  # مدل می‌گه مقاله تموم شد
            break
        ids.append(next_id)
        new_ids.append(next_id)

        # یه کلمه ممکنه چند توکن باشه؛ فقط تا آخرین فاصله رو نشون می‌دیم که کامل شده
        text = tok.decode(new_ids)
        end = max(text.rfind(" "), text.rfind("\n"))
        if end > shown:
            yield text[shown:end]
            shown = end

    rest = tok.decode(new_ids)[shown:].rstrip("\ufffd")  # کاراکتر نصفه‌ی آخر حذف می‌شه
    if rest:
        yield rest


def main():
    parser = argparse.ArgumentParser(description="تولید متن فارسی")
    parser.add_argument("--prompt", help="اول جمله؛ اگه ندی، ازت می‌پرسه")
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--max-tokens", type=int, default=config.MAX_NEW_TOKENS)
    args = parser.parse_args()

    model, tok = load_model()

    def run(prompt):
        print(prompt.rstrip(), end="", flush=True)
        for piece in generate(model, tok, prompt, args.temperature, args.top_k, args.max_tokens):
            print(piece, end="", flush=True)
        print("\n")

    if args.prompt is not None:
        run(args.prompt)
        return
    print("اول جمله رو بنویس و Enter بزن (برای خروج، Enter خالی):")
    while True:
        try:
            prompt = input("> ")
            if not prompt.strip():
                break
            run(prompt)
        except (EOFError, KeyboardInterrupt):
            break


if __name__ == "__main__":
    main()
