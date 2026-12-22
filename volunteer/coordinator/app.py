# Coordinator for volunteer training (runs as a Hugging Face Space, Docker SDK).
#
# How it works (DiLoCo-style):
#   1. A volunteer asks /task: gets the current model version and a data shard (FineWeb-2 file + row groups).
#   2. It downloads that model version from the public model repo, trains INNER_STEPS locally,
#      and uploads delta = global - local to /submit. Volunteers never need a token.
#   3. When enough deltas arrive (or ROUND_SECONDS passed), they are averaged and applied with
#      Nesterov momentum; the new version is pushed to the model repo with this Space's HF_TOKEN secret.
#
# Space secrets/variables: HF_TOKEN (write), MODEL_REPO (e.g. simorgh-lm/simorgh-volunteer).
# LOCAL_DIR=<folder> runs everything without Hugging Face, for testing.
import io
import json
import os
import re
import threading
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

MODEL_REPO = os.environ.get("MODEL_REPO", "simorgh-lm/simorgh-volunteer")
LOCAL_DIR = os.environ.get("LOCAL_DIR")          # test mode: a folder instead of the Hub
WORK = Path(os.environ.get("WORK_DIR", "/tmp/coord"))
INNER_STEPS = int(os.environ.get("INNER_STEPS", 500))
MIN_DELTAS = int(os.environ.get("MIN_DELTAS", 4))
ROUND_SECONDS = int(os.environ.get("ROUND_SECONDS", 3600))
OUTER_LR, MOMENTUM = 0.7, 0.9
MAX_REL_NORM = 0.5          # reject deltas larger than half the model's own norm (broken or hostile)
ONLINE_WINDOW = 15 * 60     # a volunteer counts as online if seen in the last 15 minutes
DATASET = "HuggingFaceFW/fineweb-2"
SUBSET = "data/fas_Arab/train/"
GROUPS_PER_SHARD = 4        # a row group is 1,000 documents (~2M tokens per task)
SHARDS_PER_FILE = 660       # each Persian file has ~2,645 row groups

WORK.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()


# ---------- storage (Hub or local folder) ----------
def fetch(name):
    if LOCAL_DIR:
        p = Path(LOCAL_DIR) / name
        return p if p.exists() else None
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(MODEL_REPO, name, token=os.environ.get("HF_TOKEN")))
    except Exception:
        return None


def push(files, message):
    if LOCAL_DIR:
        for name, path in files.items():
            os.replace(path, Path(LOCAL_DIR) / name)
        return
    from huggingface_hub import CommitOperationAdd, HfApi
    HfApi(token=os.environ["HF_TOKEN"]).create_commit(
        MODEL_REPO, [CommitOperationAdd(name, str(path)) for name, path in files.items()], commit_message=message)


def shard_files():
    if LOCAL_DIR:
        return sorted(p.name for p in Path(LOCAL_DIR).glob("*.parquet"))
    from huggingface_hub import HfApi
    return sorted(f[len(SUBSET):] for f in HfApi().list_repo_files(DATASET, repo_type="dataset")
                  if f.startswith(SUBSET) and f.endswith(".parquet"))


# ---------- state ----------
state = json.loads(fetch("state.json").read_text("utf-8")) if fetch("state.json") else {
    "version": 0, "rounds": 0, "next_shard": 0, "tokens": 0, "gpu_hours": 0.0, "contributors": {}}
state.setdefault("seen", {})
glob_path = fetch("global.pt")
if glob_path is None:
    raise SystemExit("global.pt is missing in the model repo; upload the starting model first (publish_start.py).")
ckpt = torch.load(glob_path, map_location="cpu", weights_only=False)
weights = {k: v.float() for k, v in ckpt["model"].items()}
mom_path = fetch("momentum.pt")
momentum = torch.load(mom_path, weights_only=True) if mom_path else {k: torch.zeros_like(v) for k, v in weights.items()}
global_norm = torch.sqrt(sum((v ** 2).sum() for v in weights.values())).item()
pending = {"sum": None, "weight": 0.0, "count": 0, "first": None, "names": []}
FILES = shard_files()


def aggregate():
    """Average pending deltas, apply Nesterov momentum, publish the new version."""
    global global_norm
    avg = {k: v / pending["weight"] for k, v in pending["sum"].items()}
    for k in weights:
        momentum[k].mul_(MOMENTUM).add_(avg[k])
        weights[k].sub_(OUTER_LR * (avg[k] + MOMENTUM * momentum[k]))
    global_norm = torch.sqrt(sum((v ** 2).sum() for v in weights.values())).item()
    state["version"] += 1
    state["rounds"] += 1
    out = dict(ckpt, model={k: v.half() for k, v in weights.items()}, version=state["version"])
    torch.save(out, WORK / "global.pt")
    torch.save(momentum, WORK / "momentum.pt")
    (WORK / "state.json").write_text(json.dumps(state, ensure_ascii=False), "utf-8")
    push({"global.pt": WORK / "global.pt", "momentum.pt": WORK / "momentum.pt", "state.json": WORK / "state.json"},
         f"version {state['version']} from {pending['count']} volunteers")
    pending.update(sum=None, weight=0.0, count=0, first=None, names=[])


def round_timer():
    while True:
        time.sleep(30)
        with lock:
            if pending["count"] and time.time() - pending["first"] > ROUND_SECONDS:
                aggregate()


threading.Thread(target=round_timer, daemon=True).start()

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


def clean_name(name):
    name = re.sub(r"[^\w\u0600-\u06ff\u200c \-]", "", name or "")[:30].strip()
    return name or "ناشناس"


@app.get("/task")
def task(name: str = ""):
    with lock:
        state["seen"][clean_name(name)] = time.time()
        i = state["next_shard"]
        state["next_shard"] += 1
    return {"version": state["version"], "model_repo": MODEL_REPO, "inner_steps": INNER_STEPS,
            "dataset": DATASET, "file": SUBSET + FILES[(i // SHARDS_PER_FILE) % len(FILES)],
            "row_groups": [((i % SHARDS_PER_FILE) * GROUPS_PER_SHARD + g) for g in range(GROUPS_PER_SHARD)]}


@app.post("/submit")
async def submit(delta: UploadFile = File(...), name: str = Form(""), version: int = Form(...),
                 steps: int = Form(...), tokens: int = Form(...), gpu_seconds: float = Form(...)):
    name = clean_name(name)
    if version not in (state["version"], state["version"] - 1):
        raise HTTPException(409, "model version is too old; fetch a new task")
    data = torch.load(io.BytesIO(await delta.read()), map_location="cpu", weights_only=True)
    if data.keys() != weights.keys() or any(data[k].shape != weights[k].shape for k in weights):
        raise HTTPException(400, "delta does not match the model")
    norm = torch.sqrt(sum((v.float() ** 2).sum() for v in data.values())).item()
    if not norm == norm or norm > MAX_REL_NORM * global_norm:   # NaN or too large
        raise HTTPException(400, "delta rejected (norm)")
    w = min(steps, INNER_STEPS) / INNER_STEPS * (1.0 if version == state["version"] else 0.5)
    with lock:
        if pending["sum"] is None:
            pending["sum"] = {k: torch.zeros_like(v) for k, v in weights.items()}
            pending["first"] = time.time()
        for k in weights:
            pending["sum"][k].add_(data[k].float(), alpha=w)
        pending["weight"] += w
        pending["count"] += 1
        state["tokens"] += int(tokens)
        hours = max(0.0, min(float(gpu_seconds), 6 * 3600)) / 3600
        state["gpu_hours"] += hours
        state["contributors"][name] = state["contributors"].get(name, 0.0) + hours
        state["seen"][name] = time.time()
        if pending["count"] >= MIN_DELTAS:
            aggregate()
    return {"ok": True, "version": state["version"]}


@app.get("/status")
@app.get("/status.json")
def status():
    now = time.time()
    top = sorted(state["contributors"].items(), key=lambda kv: -kv[1])[:50]
    return {"online": sum(1 for t in state["seen"].values() if now - t < ONLINE_WINDOW),
            "gpu_hours": round(state["gpu_hours"], 1), "version": state["version"],
            "tokens": state["tokens"], "progress": min(100.0, state["tokens"] / float(os.environ.get("TARGET_TOKENS", 4e10)) * 100),
            "waiting": pending["count"], "contributors": [{"name": n, "hours": round(h, 1)} for n, h in top]}
