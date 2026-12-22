# ساخت داده‌ی ۲ میلیارد توکنی روی Kaggle (نوت‌بوک بدون GPU، تا سهمیه‌ی کارت خرج نشه).
# ویکی‌پدیای توکن‌شده از دیتاست آپلودی میاد؛ متن وب (FineWeb-2 فارسی) همین‌جا از Hugging Face دانلود می‌شه.
# خروجی: /kaggle/working/data_2b  (train.bin, val.bin, tokenizer.json, meta.json)
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config      # noqa: E402
import web_data    # noqa: E402

URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/fas_Arab/train/{}.parquet"
FILES = ["004_00000", "004_00001", "004_00002", "004_00004"]   # حدود ۴٫۵ گیگ
TOTAL_TOKENS = 2_000_000_000

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else HERE / "out"
TMP = Path("/kaggle/tmp") if Path("/kaggle").exists() else HERE / "tmp"


def download(name, dest):
    """دانلود با ادامه از جای قطع‌شده."""
    if dest.exists() and dest.stat().st_size > 0 and not dest.with_suffix(".part").exists():
        return
    part = dest.with_suffix(".part")
    for attempt in range(10):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(URL.format(name), headers={"Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            part.rename(dest)
            print(f"  دانلود شد: {name} ({dest.stat().st_size / 1e9:.2f} گیگ)", flush=True)
            return
        except Exception as e:  # اینترنت قطع‌ووصل شد؛ از همون‌جا ادامه
            print(f"  خطای دانلود {name}: {e}؛ دوباره ...", flush=True)
            time.sleep(10)
    raise SystemExit(f"دانلود {name} نشد.")


def main():
    web_dir = TMP / "fineweb2"
    web_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, web_dir / f"fas_Arab_{name}.parquet")

    config.PROCESSED_DIR = HERE / "wiki"          # ویکی‌پدیای توکن‌شده (از لپ‌تاپ)
    web_data.WEB_DIR = web_dir
    web_data.MIX_DIR = WORK / "data_2b"
    web_data.WORKERS = 4                           # Kaggle چهار هسته‌ی CPU داره
    wiki = __import__("json").loads((config.PROCESSED_DIR / "meta.json").read_text("utf-8"))
    web_data.main(TOTAL_TOKENS - wiki["train_tokens"])


if __name__ == "__main__":
    main()
