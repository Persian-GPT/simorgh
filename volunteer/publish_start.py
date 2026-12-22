# Uploads the starting model for volunteer training to the model repo (run once, by the project owner).
# Usage: python volunteer/publish_start.py path/to/best.pt simorgh-lm/simorgh-volunteer
# Needs a write token in the HF_TOKEN environment variable (never put it in a file in this repo).
import os
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi

src, repo = sys.argv[1], sys.argv[2]
ckpt = torch.load(src, map_location="cpu", weights_only=False)
out = {"model": {k: v.half() for k, v in ckpt["model"].items()}, "model_args": ckpt["model_args"],
       "tokenizer": ckpt["tokenizer"], "version": 0}
path = Path(tempfile.mkdtemp()) / "global.pt"
torch.save(out, path)
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, exist_ok=True)
api.upload_file(path_or_fileobj=str(path), path_in_repo="global.pt", repo_id=repo, commit_message="starting model")
print(f"uploaded {path.stat().st_size / 1e6:.0f} MB to {repo}")
