"""Where volunteer training meets: no server of our own.

- The model repo on Hugging Face holds the current global model (global.pt) and state.json.
- A volunteer sends its result as a pull request to the inbox dataset repo: with their own free HF
  account if they saved a token, otherwise through the relay Space (relay/app.py), which opens the
  same kind of pull request for them.
- The project owner's aggregate.py reads those pull requests, merges good results into a new
  global model, closes the pull requests and publishes the next version.

LOCAL_DIR=<folder> swaps Hugging Face for plain folders so the whole loop can be tested offline.
"""
import io
import json
import os
import shutil
import time
from pathlib import Path

import torch

MODEL_REPO = os.environ.get("SIMORGH_MODEL_REPO", "simorgh-lm/simorgh-volunteer")
INBOX_REPO = os.environ.get("SIMORGH_INBOX_REPO", "simorgh-lm/simorgh-inbox")
LOCAL_DIR = os.environ.get("LOCAL_DIR")


# ---------- delta packing: int8 with one scale per row for matrices, fp16 for the rest ----------
def pack(delta):
    out = {}
    for k, v in delta.items():
        v = v.float()
        if v.dim() == 2:
            scale = v.abs().amax(dim=1).clamp(min=1e-12) / 127
            out[k + ".q"] = torch.round(v / scale[:, None]).to(torch.int8)
            out[k + ".s"] = scale.half()
        else:
            out[k] = v.half()
    buf = io.BytesIO()
    torch.save(out, buf)
    return buf.getvalue()


def unpack(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    out = {}
    for k, v in raw.items():
        if k.endswith(".q"):
            out[k[:-2]] = v.float() * raw[k[:-2] + ".s"].float()[:, None]
        elif not k.endswith(".s"):
            out[k] = v.float()
    return out


# ---------- storage ----------
class HFHub:
    def __init__(self, token=None):
        from huggingface_hub import HfApi
        self.api = HfApi(token=token)

    def whoami(self):
        return self.api.whoami()["name"]

    def model_file(self, name, fresh=False):
        """Path to a file of the model repo. Cached copies are reused while the file is unchanged."""
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(MODEL_REPO, name, force_download=fresh))

    def state(self):
        from huggingface_hub import hf_hub_download
        return json.loads(Path(hf_hub_download(MODEL_REPO, "state.json", force_download=True)).read_text("utf-8"))

    def open_pr(self, files, title):
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(name, data) for name, data in files.items()]
        info = self.api.create_commit(INBOX_REPO, ops, repo_type="dataset", commit_message=title, create_pr=True)
        return info.pr_num

    # owner side
    def open_prs(self):
        return [{"num": d.num, "author": d.author, "time": d.created_at.timestamp()}
                for d in self.api.get_repo_discussions(INBOX_REPO, repo_type="dataset",
                                                       discussion_type="pull_request", discussion_status="open")]

    def pr_files(self, num):
        """Files a pull request adds: {path: size}. Its branch also holds main's own files (README, .gitattributes)."""
        tree = lambda rev: [f for f in self.api.list_repo_tree(INBOX_REPO, repo_type="dataset", revision=rev, recursive=True)  # noqa: E731
                            if hasattr(f, "size")]
        base = {f.path for f in tree("main")}
        return {f.path: f.size for f in tree(f"refs/pr/{num}") if f.path not in base}

    def pr_file(self, num, name):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(INBOX_REPO, name, repo_type="dataset", revision=f"refs/pr/{num}"))

    def close_pr(self, num, comment):
        self.api.change_discussion_status(INBOX_REPO, num, "closed", comment=comment, repo_type="dataset")

    def publish(self, files, message):
        from huggingface_hub import CommitOperationAdd
        self.api.create_repo(MODEL_REPO, exist_ok=True)
        self.api.create_repo(INBOX_REPO, repo_type="dataset", exist_ok=True)
        self.api.create_commit(MODEL_REPO, [CommitOperationAdd(n, str(p)) for n, p in files.items()],
                               commit_message=message)


class LocalHub:
    """Same interface on top of folders: LOCAL_DIR/model and LOCAL_DIR/inbox/<num>."""

    def __init__(self, token=None, user="tester"):
        self.root = Path(LOCAL_DIR)
        self.user = os.environ.get("LOCAL_USER", user)
        (self.root / "model").mkdir(parents=True, exist_ok=True)
        (self.root / "inbox").mkdir(parents=True, exist_ok=True)

    def whoami(self):
        return self.user

    def model_file(self, name, fresh=False):
        return self.root / "model" / name

    def state(self):
        return json.loads((self.root / "model" / "state.json").read_text("utf-8"))

    def open_pr(self, files, title):
        nums = [int(p.name) for p in (self.root / "inbox").iterdir() if p.name.isdigit()]
        num = max(nums, default=0) + 1
        d = self.root / "inbox" / str(num)
        d.mkdir()
        for name, data in files.items():
            (d / name).parent.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(data)
        (d / ".pr.json").write_text(json.dumps({"author": self.user, "time": time.time(), "open": True, "title": title}))
        return num

    def _meta(self, num):
        return json.loads((self.root / "inbox" / str(num) / ".pr.json").read_text())

    def open_prs(self):
        out = []
        for d in sorted((self.root / "inbox").iterdir(), key=lambda p: int(p.name)):
            m = self._meta(int(d.name))
            if m["open"]:
                out.append({"num": int(d.name), "author": m["author"], "time": m["time"]})
        return out

    def pr_files(self, num):
        d = self.root / "inbox" / str(num)
        return {p.relative_to(d).as_posix(): p.stat().st_size for p in d.rglob("*") if p.is_file() and p.name != ".pr.json"}

    def pr_file(self, num, name):
        return self.root / "inbox" / str(num) / name

    def close_pr(self, num, comment):
        m = self._meta(num)
        m.update(open=False, comment=comment)
        (self.root / "inbox" / str(num) / ".pr.json").write_text(json.dumps(m, ensure_ascii=False))

    def publish(self, files, message):
        for name, path in files.items():
            shutil.copyfile(path, self.root / "model" / name)


def connect(token=None):
    return LocalHub(token) if LOCAL_DIR else HFHub(token)


# ---------- relay: for volunteers without a Hugging Face account ----------
RELAY_URL = os.environ.get("SIMORGH_RELAY_URL", "https://simorgh-relay.onrender.com")
# results that came through the relay carry the relay owner's account as PR author
RELAY_ACCOUNTS = set(os.environ.get("SIMORGH_RELAY_ACCOUNTS", "Persian-GPT").split(","))


class RelayRefused(Exception):
    """The relay said no for a reason that retrying won't fix (old version, bad file)."""


def relay_submit(delta_bytes, meta, volunteer_id, tries=8):
    """Send one result through the relay; returns the pull request number.
    Retries while the relay wakes up (a sleeping Space needs a minute or two) or the network is down."""
    import requests
    for attempt in range(tries):
        try:
            r = requests.post(f"{RELAY_URL}/submit", timeout=(300, 900),  # the free relay can take a minute to wake; big writes are slow
                              data={"meta": json.dumps(meta, ensure_ascii=False), "volunteer": volunteer_id},
                              files={"delta": ("delta.pt", delta_bytes, "application/octet-stream")})
            if r.ok:
                return r.json()["pr"]
            if r.status_code in (400, 409, 413):
                try:
                    detail = str(r.json().get("detail"))
                except ValueError:
                    detail = r.text
                raise RelayRefused(detail[:200])
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(min(60 * (attempt + 1), 300))
    raise RuntimeError("relay not reachable")
