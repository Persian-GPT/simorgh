# Train the ~105M model on this laptop: build 2B-token data (wiki + FineWeb-2), then train.
# Run:  .\.venv\Scripts\python.exe laptop_100m.py
# Safe to stop and rerun: downloads resume, data is reused, training resumes from last.pt.
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_drive = Path(r"G:\My Drive")
if _drive.exists() and "--no-sync" not in sys.argv:   # average weights with Colab every 1000 steps
    os.environ.setdefault("SYNC_DIR", str(_drive / "persian-gpt" / "sync"))
    os.environ.setdefault("SYNC_NAME", "laptop")
sys.path.insert(0, str(ROOT / "distributed"))

import config      # noqa: E402
import web_data    # noqa: E402
import kaggle_data  # noqa: E402
import kaggle_train  # noqa: E402

DATA = ROOT / "data" / "data_2b"


def build_data():
    if (DATA / "meta.json").exists():
        print("data ready:", DATA, flush=True)
        return
    web_dir = ROOT / "data" / "fineweb2"
    for name in kaggle_data.FILES:
        kaggle_data.download(name, web_dir / f"fas_Arab_{name}.parquet")
    config.PROCESSED_DIR = ROOT / "data" / "processed"
    web_data.WEB_DIR = web_dir
    web_data.MIX_DIR = DATA
    web_data.WORKERS = 6
    wiki = json.loads((config.PROCESSED_DIR / "meta.json").read_text("utf-8"))
    web_data.main(kaggle_data.TOTAL_TOKENS - wiki["train_tokens"])


def train():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ["DIST_BACKEND"] = "gloo"
    kaggle_train.WORK = ROOT / "data"                 # reads data/data_2b
    kaggle_train.INPUT = ROOT / "distributed" / "in"       # start_30m.pt (round 2 model)
    kaggle_train.CKPT = ROOT / "checkpoints_100m"
    kaggle_train.MICRO = int(os.environ.get("MICRO", 8))
    kaggle_train.TIME_LIMIT = float("inf")
    kaggle_train.main()


if __name__ == "__main__":
    if __import__("multiprocessing").current_process().name == "MainProcess":
        build_data()
        if "--data-only" not in sys.argv:
            train()

