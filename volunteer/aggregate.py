"""Project owner's side of volunteer training. Runs on the owner's computer, CPU only, no server needed.

  python volunteer/aggregate.py init path/to/start.pt   # publish version 0 (global.pt + state.json)
  python volunteer/aggregate.py once                    # read volunteers' pull requests once
  python volunteer/aggregate.py loop                    # same, every 10 minutes
  python volunteer/aggregate.py pause | resume          # ask volunteers' apps to wait / go on
  python volunteer/aggregate.py sync path/to/newer.pt   # replace the shared model with a newer own checkpoint
  FOLLOW=path/to/best.pt ... loop                       # loop also syncs whenever that file gets a newer step

Volunteers send `delta = global - local` after INNER_STEPS of AdamW (DiLoCo). Each result arrives as a
pull request on the inbox repo. Good ones are averaged (one version behind counts half), the average is
applied with Nesterov momentum, and the next version is published. Every pull request is closed with a
comment saying whether it was used.

Hugging Face login: run `hf auth login` yourself once (a write token); this script never asks for it.
Optional: VAL_BIN=<uint16 token file> checks that each result does not make the model worse.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hub  # noqa: E402

WORK = Path(os.environ.get("WORK_DIR", Path.home() / "simorgh-aggregator"))
INNER_STEPS = int(os.environ.get("INNER_STEPS", 500))
MIN_DELTAS = int(os.environ.get("MIN_DELTAS", 4))           # publish when this many results are in ...
ROUND_SECONDS = int(os.environ.get("ROUND_SECONDS", 3 * 3600))  # ... or this long after the first one
OUTER_LR, MOMENTUM = 0.7, 0.9
MAX_REL_NORM = 0.5           # a result may not move the model by more than half its own size
MAX_VAL_WORSE = 0.05         # with VAL_BIN: the result alone may not raise validation loss by more than this
TARGET_TOKENS = float(os.environ.get("TARGET_TOKENS", 4e10))
ACTIVE_WINDOW = 3 * 3600     # "online" on the site = sent a result in the last 3 hours
FOLLOW_EVERY = int(os.environ.get("FOLLOW_EVERY", 3600))  # loop + FOLLOW: sync with own training at most hourly
DATASET, SUBSET = "HuggingFaceFW/fineweb-2", "data/fas_Arab/train/"
torch.set_num_threads(2)     # keep the laptop responsive


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, path)


def load_json(path, default):
    return json.loads(path.read_text("utf-8")) if path.exists() else default


def norm(d):
    return torch.sqrt(sum((v.float() ** 2).sum() for v in d.values())).item()


def clean_name(name, fallback):
    name = re.sub(r"[^\w\u0600-\u06ff\u200c \-]", "", str(name or ""))[:30].strip()
    return name or fallback


class Owner:
    def __init__(self):
        WORK.mkdir(parents=True, exist_ok=True)
        self.store = hub.connect()
        self.state = load_json(WORK / "state.json", None)
        self.private = load_json(WORK / "private.json", {"seen": {}, "done": [], "pending": [], "first": None})

    # ---------- files on this computer ----------
    def load_model(self):
        ckpt = torch.load(WORK / "master.pt", map_location="cpu", weights_only=False)
        mom = WORK / "momentum.pt"
        momentum = torch.load(mom, weights_only=True) if mom.exists() else {k: torch.zeros_like(v) for k, v in ckpt["model"].items()}
        acc = WORK / "pending.pt"
        pending = torch.load(acc, weights_only=True) if acc.exists() else None
        return ckpt, momentum, pending

    def save_private(self):
        save_json(WORK / "private.json", self.private)
        save_json(WORK / "state.json", self.state)

    # ---------- publishing ----------
    def publish(self, ckpt, message):
        out = dict(ckpt, model={k: v.half() for k, v in ckpt["model"].items()}, version=self.state["version"])
        torch.save(out, WORK / "global.pt")
        save_json(WORK / "status.json", self.status())
        save_json(WORK / "state.json", self.state)
        self.store.publish({"global.pt": WORK / "global.pt", "state.json": WORK / "state.json",
                            "status.json": WORK / "status.json"}, message)

    def publish_state(self, message):
        save_json(WORK / "status.json", self.status())
        save_json(WORK / "state.json", self.state)
        self.store.publish({"state.json": WORK / "state.json", "status.json": WORK / "status.json"}, message)

    def status(self):
        now = time.time()
        top = sorted(self.state["contributors"].values(), key=lambda c: -c["hours"])[:50]
        return {"online": sum(1 for t in self.private["seen"].values() if now - t < ACTIVE_WINDOW),
                "gpu_hours": round(self.state["gpu_hours"], 1), "version": self.state["version"],
                "tokens": self.state["tokens"], "progress": round(min(100.0, self.state["tokens"] / TARGET_TOKENS * 100), 3),
                "waiting": len(self.private["pending"]), "updated": int(now),
                "contributors": [{"name": c["name"], "hours": round(c["hours"], 1)} for c in top]}

    # ---------- commands ----------
    def init(self, src):
        if self.state:
            sys.exit(f"Already started (version {self.state['version']}) in {WORK}. Delete that folder to start over.")
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        if "tokenizer" not in ckpt:
            sys.exit("The checkpoint has no tokenizer inside it.")
        master = {"model": {k: v.float() for k, v in ckpt["model"].items() if k != "head.weight"},
                  "model_args": ckpt["model_args"], "tokenizer": ckpt["tokenizer"]}
        torch.save(master, WORK / "master.pt")
        if hub.LOCAL_DIR:
            files = sorted(p.name for p in Path(hub.LOCAL_DIR).glob("*.parquet"))
            groups = int(os.environ.get("ROW_GROUPS_PER_FILE", 4))
        else:
            from huggingface_hub import HfApi
            files = sorted(f for f in HfApi().list_repo_files(DATASET, repo_type="dataset")
                           if f.startswith(SUBSET) and f.endswith(".parquet"))
            groups = 2645
        self.state = {"version": 0, "inner_steps": INNER_STEPS, "dataset": DATASET, "files": files,
                      "row_groups_per_file": groups, "groups_per_task": 4, "min_app": 2, "paused": False,
                      "rounds": 0, "tokens": 0, "gpu_hours": 0.0, "contributors": {},
                      "source_step": ckpt.get("step")}
        self.publish(master, "starting model (version 0)")
        self.save_private()
        print(f"Version 0 published: {sum(v.numel() for v in master['model'].values()) / 1e6:.1f}M parameters, "
              f"{len(files)} data files.")

    def sync(self, src):
        """Replace the shared model with a newer checkpoint of the owner's own training run."""
        if not self.state:
            sys.exit("Not started yet: run init first.")
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        master = torch.load(WORK / "master.pt", map_location="cpu", weights_only=False)
        if ckpt["model_args"] != master["model_args"]:
            sys.exit("The new checkpoint has a different model size; start over with init instead.")
        step = ckpt.get("step")
        if step is not None and step <= self.state.get("source_step", -1):
            print(f"Already at step {self.state['source_step']}; nothing to do.")
            return False
        master["model"] = {k: v.float() for k, v in ckpt["model"].items() if k != "head.weight"}
        torch.save(master, WORK / "master.pt")
        (WORK / "momentum.pt").unlink(missing_ok=True)
        (WORK / "pending.pt").unlink(missing_ok=True)
        self.private.update(pending=[], first=None, synced_at=time.time())
        self.state["version"] += 1
        self.state["source_step"] = step
        self.publish(master, f"version {self.state['version']}: synced with training step {step}")
        self.save_private()
        print(f"Published version {self.state['version']} from training step {step}.", flush=True)
        return True

    def follow(self, path):
        """In loop mode with FOLLOW=<checkpoint>: sync when that file has a newer step, at most every FOLLOW_EVERY s."""
        p = Path(path)
        if not p.exists() or not self.state:
            return
        age = time.time() - p.stat().st_mtime
        if age < 120 or p.stat().st_mtime <= self.private.get("follow_mtime", 0):
            return   # still being written, or already looked at
        if time.time() - self.private.get("synced_at", 0) < FOLLOW_EVERY:
            return
        copy = WORK / "follow.pt"
        mtime = p.stat().st_mtime
        shutil.copyfile(p, copy)
        self.sync(copy)   # if this fails, the file is looked at again next time
        self.private["follow_mtime"] = mtime
        self.save_private()
        copy.unlink(missing_ok=True)

    def repair(self):
        """A publish that died halfway (network) leaves this computer ahead of Hugging Face: send it again."""
        try:
            remote = self.store.state()["version"]
        except Exception:
            return   # offline, or nothing published yet
        if self.state and remote < self.state["version"] and (WORK / "global.pt").exists():
            print(f"Hugging Face still has version {remote}; sending version {self.state['version']} again.", flush=True)
            self.store.publish({n: WORK / n for n in ("global.pt", "state.json", "status.json")},
                               f"version {self.state['version']} (sent again after an interrupted upload)")
            print(f"Version {self.state['version']} is on Hugging Face.", flush=True)

    def set_paused(self, paused):
        self.state["paused"] = paused
        self.publish_state("paused" if paused else "resumed")
        print("paused" if paused else "resumed")

    def check(self, ckpt, delta, val):
        w = ckpt["model"]
        if delta.keys() != w.keys() or any(delta[k].shape != w[k].shape for k in w):
            return "does not match the model"
        n = norm(delta)
        if not np.isfinite(n):
            return "contains NaN or infinity"
        if n > MAX_REL_NORM * norm(w):
            return "change is too large"
        if val is not None:
            before, after = self.val_loss(ckpt, w, val), self.val_loss(ckpt, {k: w[k] - delta[k] for k in w}, val)
            if after > before + MAX_VAL_WORSE:
                return f"made validation loss worse ({before:.3f} -> {after:.3f})"
        return None

    @staticmethod
    def val_loss(ckpt, weights, val):
        from model import GPT
        model = GPT(**ckpt["model_args"])
        model.load_state_dict(weights, strict=False)
        model.eval()
        with torch.no_grad():
            return model(val[0], val[1]).item()

    def val_batch(self, ckpt):
        path = os.environ.get("VAL_BIN")
        if not path:
            return None
        data = np.memmap(path, dtype=np.uint16, mode="r")
        T, rng = min(256, ckpt["model_args"]["block_size"]), np.random.default_rng(0)
        at = rng.integers(0, len(data) - T - 1, 4)
        x = torch.from_numpy(np.stack([data[i:i + T] for i in at]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[i + 1:i + T + 1] for i in at]).astype(np.int64))
        return x, y

    def once(self):
        if not self.state:
            sys.exit("Not started yet: run init first.")
        prs = [p for p in self.store.open_prs() if p["num"] not in self.private["done"]]
        if not prs and not (WORK / "pending.pt").exists():
            return   # nothing to do: don't load the model (saves RAM next to a training run)
        ckpt, momentum, pending = self.load_model()
        val = self.val_batch(ckpt) if prs else None
        expected = sum(v.numel() for v in ckpt["model"].values()) * 1.2 + 10**6
        for pr in prs:
            reason, meta = self.read_pr(pr, ckpt, val, expected)
            num = pr["num"]
            if reason:
                print(f"PR {num} from {pr['author']}: rejected, {reason}")
                self.store.close_pr(num, f"Not used: {reason}. Thank you anyway!")
            else:
                delta, meta = meta
                w = min(meta["steps"], self.state["inner_steps"]) / self.state["inner_steps"]
                w *= 1.0 if meta["version"] == self.state["version"] else 0.5
                if pending is None:
                    pending = {"sum": {k: torch.zeros_like(v) for k, v in ckpt["model"].items()}, "weight": 0.0}
                    self.private["first"] = time.time()
                for k in pending["sum"]:
                    pending["sum"][k].add_(delta[k], alpha=w)
                pending["weight"] += w
                author = pr["author"]
                if author in hub.RELAY_ACCOUNTS and re.fullmatch(r"[0-9a-f]{32}", str(meta.get("volunteer", ""))):
                    author = "anon-" + meta["volunteer"][:12]   # no-account volunteer, counted by its random id
                hours = max(0.0, min(float(meta.get("gpu_seconds", 0)), 6 * 3600)) / 3600
                c = self.state["contributors"].setdefault(author, {"name": author, "hours": 0.0, "rounds": 0})
                c.update(name=clean_name(meta.get("name"), "داوطلب" if author.startswith("anon-") else author), hours=c["hours"] + hours, rounds=c["rounds"] + 1)
                self.state["tokens"] += int(min(meta.get("tokens", 0), 10**9))
                self.state["gpu_hours"] += hours
                self.private["seen"][author] = time.time()
                self.private["pending"].append(num)
                torch.save(pending, WORK / "pending.pt")
                print(f"PR {num} from {author}: accepted (weight {w:.2f})")
                self.store.close_pr(num, f"Thank you! Your result goes into version {self.state['version'] + 1}.")
            self.private["done"] = (self.private["done"] + [num])[-5000:]
            self.save_private()
        due = pending is not None and (len(self.private["pending"]) >= MIN_DELTAS
                                       or time.time() - (self.private["first"] or 0) > ROUND_SECONDS)
        if due:
            self.step(ckpt, momentum, pending)
        elif prs:
            self.publish_state("progress")

    def read_pr(self, pr, ckpt, val, expected):
        files = self.store.pr_files(pr["num"])
        pts = [f for f in files if f.endswith(".pt")]
        metas = [f for f in files if f.endswith(".json")]
        if len(files) != 2 or len(pts) != 1 or len(metas) != 1:
            return "expected one .pt and one .json file", None
        if files[pts[0]] > expected or files[metas[0]] > 10**5:
            return "file too large", None
        try:
            meta = json.loads(self.store.pr_file(pr["num"], metas[0]).read_text("utf-8"))
            if meta.get("version") not in (self.state["version"], self.state["version"] - 1):
                return f"made from an old version ({meta.get('version')})", None
            if not 1 <= int(meta.get("steps", 0)) <= 10 * self.state["inner_steps"]:
                return "bad step count", None
            delta = hub.unpack(self.store.pr_file(pr["num"], pts[0]))
        except Exception as e:
            return f"could not read it ({e!s:.60})", None
        reason = self.check(ckpt, delta, val)
        return (reason, None) if reason else (None, (delta, meta))

    def step(self, ckpt, momentum, pending):
        avg = {k: v / pending["weight"] for k, v in pending["sum"].items()}
        for k, w in ckpt["model"].items():
            momentum[k].mul_(MOMENTUM).add_(avg[k])
            w.sub_(OUTER_LR * (avg[k] + MOMENTUM * momentum[k]))
        count = len(self.private["pending"])
        self.state["version"] += 1
        self.state["rounds"] += 1
        torch.save(ckpt, WORK / "master.pt")
        torch.save(momentum, WORK / "momentum.pt")
        (WORK / "pending.pt").unlink(missing_ok=True)
        self.private.update(pending=[], first=None)
        self.publish(ckpt, f"version {self.state['version']} from {count} results")
        self.save_private()
        print(f"Published version {self.state['version']} from {count} results.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    owner = Owner()
    if cmd == "init" and len(sys.argv) == 3:
        owner.init(sys.argv[2])
    elif cmd == "once":
        owner.once()
    elif cmd == "sync" and len(sys.argv) == 3:
        owner.sync(sys.argv[2])
    elif cmd == "loop":
        while True:
            try:
                o = Owner()
                o.repair()
                if os.environ.get("FOLLOW"):
                    o.follow(os.environ["FOLLOW"])
                o.once()
            except Exception as e:
                print(f"error: {e!s:.200}", flush=True)
            time.sleep(600)
    elif cmd in ("pause", "resume"):
        owner.set_paused(cmd == "pause")
    else:
        print(__doc__)
