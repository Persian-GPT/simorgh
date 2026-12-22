# برنامه‌ی داوطلب: کارت گرافیکت یه تکه از مدل فارسی رو آموزش می‌ده و فقط «تغییر وزن‌ها» رو می‌فرسته.
# به هیچ فایل شخصی‌ای دست نمی‌زنه. اجرا:  python volunteer/volunteer.py   (صفحه‌اش خودش توی مرورگر باز می‌شه)
#
# Volunteer app: trains a piece of the Persian model on your GPU and uploads only the weight change.
# It never touches personal files. Its control page opens in the browser at http://127.0.0.1:8090
import json
import os
import random
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hub                                 # noqa: E402
from model import GPT                      # noqa: E402
from prepare import normalize              # noqa: E402
from web_data import why_drop              # noqa: E402

APP_VERSION = 3
LOCAL_DIR = hub.LOCAL_DIR                  # test mode: model, data and inbox in a folder
PORT = int(os.environ.get("VOLUNTEER_PORT", 8090))
SETTINGS = Path(os.environ.get("SIMORGH_SETTINGS", Path.home() / ".simorgh-volunteer.json"))
ALLOW_CPU = os.environ.get("SIMORGH_ALLOW_CPU") == "1"   # only for testing; CPU training is far too slow
FORCE_RELAY = os.environ.get("SIMORGH_FORCE_RELAY") == "1" # testing: send through the relay even with an account
EOT = "<|endoftext|>"
BATCH, LR = 16, 3e-4

settings = {"name": "", "nights_only": False, "power": 70}
if SETTINGS.exists():
    settings.update(json.loads(SETTINGS.read_text("utf-8")))
if not settings.get("id"):   # random id so the hall of fame can count your rounds without any account
    settings["id"] = uuid.uuid4().hex
    SETTINGS.write_text(json.dumps(settings, ensure_ascii=False), "utf-8")
run = {"on": False, "status": "خاموش", "log": [], "rounds": 0, "hours": 0.0, "thread": None, "user": None}


def account():
    """Hugging Face user name of the saved login, or None (then results go through the relay)."""
    try:
        run["user"] = hub.connect().whoami()
    except Exception:
        run["user"] = None
    return run["user"]


def log(msg):
    line = f"{datetime.now():%H:%M} {msg}"
    print(line, flush=True)
    run["log"] = (run["log"] + [line])[-12:]
    run["status"] = msg


def allowed_now():
    h = datetime.now().hour
    return not settings["nights_only"] or h >= 22 or h < 8


def wait_while_paused():
    """Returns False if the user pressed stop."""
    while run["on"] and not allowed_now():
        run["status"] = "منتظر شب (۲۲ تا ۸)"
        time.sleep(30)
    return run["on"]


def make_task(state):
    """A random piece of the public data: a few row groups (about 1,000 documents each) of one file."""
    file = random.choice(state["files"])
    first = random.randrange(max(1, state["row_groups_per_file"] - state["groups_per_task"]))
    return {"version": state["version"], "inner_steps": state["inner_steps"], "dataset": state["dataset"],
            "file": file, "row_groups": list(range(first, first + state["groups_per_task"]))}


def fetch_tokens(task, tok):
    if LOCAL_DIR:
        source = Path(LOCAL_DIR) / Path(task["file"]).name
    else:
        # each FineWeb-2 file is ~5 GB: read only this task's row groups over HTTP, a few MB
        from huggingface_hub import HfFileSystem
        source = HfFileSystem().open(f"datasets/{task['dataset']}/{task['file']}", block_size=2**20)
    pf, eot, ids = pq.ParquetFile(source), tok.token_to_id(EOT), []
    for g in task["row_groups"]:
        if g >= pf.num_row_groups:
            continue
        rows = pf.read_row_group(g, columns=["text", "url"])
        texts = [normalize(t or "").replace(EOT, " ").strip() for t in rows["text"].to_pylist()]
        keep = [t for t, u in zip(texts, rows["url"].to_pylist()) if not why_drop(t, u or "")]
        for enc in tok.encode_batch(keep):
            ids += enc.ids + [eot]
    return np.array(ids, dtype=np.int64)


def train_round():
    store = hub.connect()
    state = store.state()
    if state.get("paused"):
        log("آموزش گروهی فعلاً متوقفه؛ ۳۰ دقیقه دیگه دوباره سر می‌زنم")
        time.sleep(1800)
        return
    if state.get("min_app", 0) > APP_VERSION:
        log("نسخه‌ی تازه‌ی برنامه اومده؛ پنجره رو ببند و دوباره باز کن تا خودش به‌روز بشه")
        run["on"] = False
        return
    task = make_task(state)
    log(f"گرفتن مدل نسخه‌ی {task['version']} ...")
    ckpt = torch.load(store.model_file("global.pt"), map_location="cpu", weights_only=False)
    if ckpt.get("version") != task["version"]:   # cached copy is older than state.json says
        ckpt = torch.load(store.model_file("global.pt", fresh=True), map_location="cpu", weights_only=False)
    task["version"] = ckpt.get("version", task["version"])
    tok = Tokenizer.from_str(ckpt["tokenizer"])
    log("آماده کردن داده ...")
    data = fetch_tokens(task, tok)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not ALLOW_CPU:
        log("کارت گرافیک NVIDIA پیدا نشد؛ با پردازنده خیلی کنده و فایده نداره")
        run["on"] = False
        return
    model = GPT(**ckpt["model_args"]).to(device)
    # head.weight is the same table as tok_emb.weight (tied), so it is never sent separately
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items() if k != "head.weight"}, strict=False)
    own = lambda: {k: v for k, v in model.state_dict().items() if k != "head.weight"}  # noqa: E731
    start = {k: v.detach().float().cpu().clone() for k, v in own().items()}
    T = model.block_size
    if len(data) < T * BATCH + 1:
        log("داده‌ی این تکه کم بود؛ تکه‌ی بعدی")
        time.sleep(10)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    half = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda" and half == torch.float16))
    rng = np.random.default_rng()
    busy, steps, micro = 0.0, 0, BATCH
    log("آموزش ...")
    for step in range(task["inner_steps"]):
        if not wait_while_paused():
            log("متوقف شد؛ این دور فرستاده نمی‌شه")
            return
        t0 = time.time()
        at = rng.integers(0, len(data) - T - 1, BATCH)
        x = torch.from_numpy(np.stack([data[i:i + T] for i in at])).to(device)
        y = torch.from_numpy(np.stack([data[i + 1:i + T + 1] for i in at])).to(device)
        while True:  # small GPUs: split the batch into smaller pieces when memory runs out
            try:
                opt.zero_grad(set_to_none=True)
                loss = 0.0
                for j in range(0, BATCH, micro):
                    with torch.autocast(device, dtype=half, enabled=device == "cuda"):
                        part = model(x[j:j + micro], y[j:j + micro]) * (len(x[j:j + micro]) / BATCH)
                    scaler.scale(part).backward()
                    loss += part.item()
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1:
                    raise
                micro //= 2
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                log(f"حافظه‌ی کارت کم بود؛ دسته‌ها {micro} تایی شدن")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        busy += dt
        steps += 1
        if step % 50 == 0:
            run["status"] = f"آموزش: قدم {step}/{task['inner_steps']} | خطا {loss:.3f}"
        time.sleep(dt * (100 / max(10, settings["power"]) - 1))   # power limit: rest between steps
    if store.state()["version"] > task["version"] + 1:
        log("مدل اصلی توی این فاصله دو بار جلو رفته؛ این دور کهنه شد، دور بعد")
        return
    delta = {k: start[k] - v.detach().float().cpu() for k, v in own().items()}
    meta = {"version": task["version"], "steps": steps, "tokens": steps * BATCH * T, "gpu_seconds": round(busy, 1),
            "name": settings["name"], "app": APP_VERSION, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "file": task["file"], "row_groups": task["row_groups"]}
    log("فرستادن نتیجه ...")
    packed = hub.pack(delta)
    if run["user"] and not FORCE_RELAY:
        tag = f"v{task['version']}/{int(time.time())}-{random.randrange(10**6):06d}"
        num = store.open_pr({f"{tag}.pt": packed, f"{tag}.json": json.dumps(meta, ensure_ascii=False).encode()},
                            f"result for version {task['version']}")
    else:
        try:
            num = hub.relay_submit(packed, meta, settings["id"])
        except hub.RelayRefused as e:
            log(f"این دور قبول نشد ({e}); دور بعد")
            return
    run["rounds"] += 1
    run["hours"] += busy / 3600
    log(f"دور {run['rounds']} فرستاده شد (درخواست شماره‌ی {num}). ممنون!")


def worker():
    account()
    while run["on"]:
        try:
            if wait_while_paused():
                train_round()
        except Exception as e:
            log(f"خطا: {e!s:.120}؛ یه دقیقه دیگه دوباره")
            time.sleep(60)
    run["status"] = "خاموش"


PAGE = """<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8"><title>داوطلب مدل فارسی</title>
<style>body{font-family:Vazirmatn,Tahoma,sans-serif;background:#0b0d12;color:#eef;max-width:560px;margin:30px auto;padding:0 16px}
.card{background:#151924;border:1px solid #262c3a;border-radius:16px;padding:18px;margin:14px 0}
label{display:block;margin:10px 0}input[type=text]{width:100%;padding:8px;border-radius:8px;border:1px solid #333;background:#0f1218;color:#eef}
button{font:inherit;padding:12px 26px;border:0;border-radius:12px;font-weight:bold;cursor:pointer}
#go{background:linear-gradient(120deg,#34d399,#60a5fa);color:#06110c}#go.on{background:#ef4444;color:#fff}
.mute{color:#98a1b3;font-size:14px}pre{white-space:pre-wrap;font-size:13px;color:#98a1b3}</style></head><body>
<h2>🤝 داوطلب مدل فارسی</h2>
<div class="card"><b id="st">...</b><div class="mute" id="nums"></div></div>
<div class="card">
<label>اسم برای جدول افتخار (اختیاری):<input type="text" id="name" maxlength="30"></label>
<label><input type="checkbox" id="night"> فقط شب‌ها (۲۲ تا ۸ صبح)</label>
<label>حداکثر قدرت: <b id="pv"></b>%<input type="range" id="power" min="30" max="100" step="10" style="width:100%"></label>
<button id="go">شروع</button></div>
<details class="card"><summary><b>حساب Hugging Face (اختیاری)</b></summary><div class="mute" id="acct"></div>
<div id="tokbox"><p class="mute">لازم نیست: بدون حساب هم نتیجه‌ها فرستاده می‌شن. اگه حساب داری و می‌خوای نتیجه‌ها با اسم حساب خودت ثبت بشن، توکن رو این‌جا بذار. فقط روی همین کامپیوتر ذخیره می‌شه.</p>
<label>توکن:<input type="text" id="tok" autocomplete="off" spellcheck="false" placeholder="hf_..."></label>
<button id="login" style="background:#2b3242;color:#eef">ذخیره</button></div></details>
<div class="card mute">این برنامه فقط یه تکه از مدل رو آموزش می‌ده و «تغییر وزن‌ها» رو می‌فرسته. به فایل‌های شخصیت دسترسی نداره.
هر وقت خواستی «توقف» رو بزن یا پنجره رو ببند. برق مصرفی با خودته؛ با قدرت کمتر، مصرف کمتر می‌شه.</div>
<pre id="log"></pre>
<script>
const $=id=>document.getElementById(id);
async function save(){await fetch('/settings',{method:'POST',body:JSON.stringify({name:$('name').value,nights_only:$('night').checked,power:+$('power').value})})}
['name','night','power'].forEach(i=>$(i).onchange=save);$('power').oninput=()=>$('pv').textContent=$('power').value;
$('go').onclick=async()=>{await save();await fetch('/toggle',{method:'POST'});tick()};
let first=true;
async function tick(){const s=await (await fetch('/state')).json();
 if(first){$('name').value=s.settings.name;$('night').checked=s.settings.nights_only;$('power').value=s.settings.power;first=false}
 $('pv').textContent=$('power').value;$('st').textContent=s.status;
 $('nums').textContent=`دورهای فرستاده‌شده: ${s.rounds} · ساعت کارت: ${s.hours.toFixed(2)} · ${s.device}`;
 $('go').textContent=s.on?'توقف':'شروع';$('go').className=s.on?'on':'';$('log').textContent=s.log.join('\\n');
 $('acct').textContent=s.user?('وصل با حساب '+s.user):'بدون حساب: نتیجه‌ها از طریق رله‌ی سیمرغ فرستاده می‌شن';$('tokbox').hidden=!!s.user}
$('login').onclick=async()=>{const r=await (await fetch('/login',{method:'POST',body:JSON.stringify({token:$('tok').value.trim()})})).json();
 $('tok').value='';$('acct').textContent=r.user?('وصل با حساب '+r.user):'توکن درست نبود';tick()};
tick();setInterval(tick,3000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, kind="application/json"):
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/state":
            dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "بدون کارت گرافیک (پردازنده)"
            self.send(json.dumps({k: run[k] for k in ("on", "status", "log", "rounds", "hours", "user")}
                                 | {"settings": settings, "device": dev}, ensure_ascii=False))
        else:
            self.send(PAGE, "text/html")

    def do_POST(self):
        # only accept requests from our own page (blocks other websites from toggling it)
        if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            self.send_response(403); self.end_headers(); return
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/settings":
            new = json.loads(body or b"{}")
            settings.update(name=str(new.get("name", ""))[:30], nights_only=bool(new.get("nights_only")),
                            power=max(30, min(100, int(new.get("power", 70)))))
            SETTINGS.write_text(json.dumps(settings, ensure_ascii=False), "utf-8")
        elif self.path == "/login":
            token = str(json.loads(body or b"{}").get("token", "")).strip()
            if token.startswith("hf_"):
                try:
                    from huggingface_hub import login
                    login(token=token, add_to_git_credential=False)
                except Exception:
                    pass
            self.send(json.dumps({"user": account()}))
            return
        elif self.path == "/toggle":
            run["on"] = not run["on"]
            if run["on"] and not (run["thread"] and run["thread"].is_alive()):
                run["thread"] = threading.Thread(target=worker, daemon=True)
                run["thread"].start()
            if not run["on"]:
                log("در حال توقف ...")
        self.send("{}")


if __name__ == "__main__":
    account()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Volunteer app: {url}  (Ctrl+C to quit)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    if "--start" in sys.argv:
        run["on"] = True
        run["thread"] = threading.Thread(target=worker, daemon=True)
        run["thread"].start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
