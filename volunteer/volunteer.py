# برنامه‌ی داوطلب: کارت گرافیکت یه تکه از مدل فارسی رو آموزش می‌ده و فقط «تغییر وزن‌ها» رو می‌فرسته.
# به هیچ فایل شخصی‌ای دست نمی‌زنه. اجرا:  python volunteer/volunteer.py   (صفحه‌اش خودش توی مرورگر باز می‌شه)
#
# Volunteer app: trains a piece of the Persian model on your GPU and uploads only the weight change.
# It never touches personal files. Its control page opens in the browser at http://127.0.0.1:8090
import io
import json
import os
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import GPT                      # noqa: E402
from prepare import normalize              # noqa: E402
from web_data import why_drop              # noqa: E402

COORD = os.environ.get("COORD_URL", "https://simorgh-lm-coordinator.hf.space")
LOCAL_DIR = os.environ.get("LOCAL_DIR")    # test mode: model and data from a folder
PORT = int(os.environ.get("VOLUNTEER_PORT", 8090))
SETTINGS = Path.home() / ".simorgh-volunteer.json"
EOT = "<|endoftext|>"
BATCH, LR = 16, 3e-4

settings = {"name": "", "nights_only": False, "power": 70}
if SETTINGS.exists():
    settings.update(json.loads(SETTINGS.read_text("utf-8")))
run = {"on": False, "status": "خاموش", "log": [], "rounds": 0, "hours": 0.0, "thread": None}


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


def fetch_model(task):
    if LOCAL_DIR:
        path = Path(LOCAL_DIR) / "global.pt"
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(task["model_repo"], "global.pt", force_download=True)
    return torch.load(path, map_location="cpu", weights_only=False)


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
    task = requests.get(f"{COORD}/task", params={"name": settings["name"]}, timeout=60).json()
    log(f"گرفتن مدل نسخه‌ی {task['version']} ...")
    ckpt = fetch_model(task)
    tok = Tokenizer.from_str(ckpt["tokenizer"])
    log("آماده کردن داده ...")
    data = fetch_tokens(task, tok)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT(**ckpt["model_args"]).to(device)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    start = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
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
    delta = {k: (start[k] - v.detach().float().cpu()).half() for k, v in model.state_dict().items()}
    buf = io.BytesIO()
    torch.save(delta, buf)
    log("فرستادن نتیجه ...")
    r = requests.post(f"{COORD}/submit", files={"delta": ("delta.pt", buf.getvalue())}, timeout=600,
                      data={"name": settings["name"], "version": task["version"], "steps": steps,
                            "tokens": steps * BATCH * T, "gpu_seconds": round(busy, 1)})
    if r.status_code != 200:
        log(f"سرور قبول نکرد: {r.text[:100]}")
        return
    run["rounds"] += 1
    run["hours"] += busy / 3600
    log(f"دور {run['rounds']} فرستاده شد. ممنون! 🙏")


def worker():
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
 $('go').textContent=s.on?'توقف':'شروع';$('go').className=s.on?'on':'';$('log').textContent=s.log.join('\\n')}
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
            self.send(json.dumps({k: run[k] for k in ("on", "status", "log", "rounds", "hours")}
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
        elif self.path == "/toggle":
            run["on"] = not run["on"]
            if run["on"] and not (run["thread"] and run["thread"].is_alive()):
                run["thread"] = threading.Thread(target=worker, daemon=True)
                run["thread"].start()
            if not run["on"]:
                log("در حال توقف ...")
        self.send("{}")


if __name__ == "__main__":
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
