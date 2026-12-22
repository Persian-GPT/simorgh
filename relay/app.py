# Relay for volunteers without a Hugging Face account.
# The volunteer app POSTs its result here; the relay opens it as a public pull request on the inbox,
# exactly like a volunteer with a token would. aggregate.py still checks every result before use.
#
# Local test: DRY_DIR=<folder> stores results in that folder instead of opening pull requests.
import json
import os
import re
import shutil
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

INBOX = os.environ.get("SIMORGH_INBOX_REPO", "simorgh-lm/simorgh-inbox")
MODEL = os.environ.get("SIMORGH_MODEL_REPO", "simorgh-lm/simorgh-volunteer")
MAX_BYTES = int(os.environ.get("MAX_BYTES", 160_000_000))   # 100M model: ~110 MB per result
MIN_GAP = int(os.environ.get("MIN_GAP", 180))               # seconds between results of one volunteer
PER_IP_HOUR = int(os.environ.get("PER_IP_HOUR", 20))
DRY_DIR = os.environ.get("DRY_DIR")

app = FastAPI()
last_by_id, by_ip = {}, defaultdict(deque)
state_cache = {"at": 0.0, "state": None}


def api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ.get("HF_TOKEN"))


def current_state():
    """state.json of the shared model, re-read at most once a minute."""
    if DRY_DIR:
        p = Path(DRY_DIR) / "state.json"
        return json.loads(p.read_text("utf-8")) if p.exists() else None
    if time.time() - state_cache["at"] > 60:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(MODEL, "state.json", force_download=True)
            state_cache.update(at=time.time(), state=json.loads(Path(path).read_text("utf-8")))
        except Exception:
            state_cache["at"] = time.time() - 30   # try again in half a minute
    return state_cache["state"]


def client_ip(request):
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "?")


@app.get("/")
def health():
    return {"ok": True, "ready": bool(DRY_DIR or os.environ.get("HF_TOKEN"))}


@app.post("/submit")
async def submit(request: Request, delta: UploadFile = File(...), meta: str = Form(...), volunteer: str = Form(...)):
    if not re.fullmatch(r"[0-9a-f]{32}", volunteer):
        raise HTTPException(400, "bad volunteer id")
    now, ip = time.time(), client_ip(request)
    hits = by_ip[ip]
    while hits and now - hits[0] > 3600:
        hits.popleft()
    if len(hits) >= PER_IP_HOUR or now - last_by_id.get(volunteer, 0) < MIN_GAP:
        raise HTTPException(429, "too many results, try again later")

    if len(meta) > 10_000:
        raise HTTPException(400, "meta too large")
    try:
        info = json.loads(meta)
        version, steps = int(info["version"]), int(info["steps"])
    except Exception:
        raise HTTPException(400, "bad meta")
    state = current_state()
    if state and version not in (state["version"], state["version"] - 1):
        raise HTTPException(409, f"made from an old version ({version}); the current one is {state['version']}")
    if steps < 1:
        raise HTTPException(400, "bad step count")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "delta.pt"
        size = 0
        with open(path, "wb") as f:
            while chunk := await delta.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "result too large")
                f.write(chunk)
        with open(path, "rb") as f:
            if f.read(2) != b"PK":   # torch.save files are zip archives
                raise HTTPException(400, "not a model result")

        info["volunteer"] = volunteer
        tag = f"v{version}/{int(now)}-{volunteer[:8]}"
        body = json.dumps(info, ensure_ascii=False).encode()
        if DRY_DIR:
            out = Path(DRY_DIR) / "inbox" / tag
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, f"{out}.pt")
            Path(f"{out}.json").write_bytes(body)
            pr = len(list((Path(DRY_DIR) / "inbox").rglob("*.json")))
        else:
            from huggingface_hub import CommitOperationAdd
            done = api().create_commit(INBOX, [CommitOperationAdd(f"{tag}.pt", str(path)),
                                               CommitOperationAdd(f"{tag}.json", body)],
                                       repo_type="dataset", create_pr=True,
                                       commit_message=f"result for version {version} (relay)")
            pr = done.pr_num
    last_by_id[volunteer] = now
    hits.append(now)
    return {"pr": pr}
