# یه صفحه‌ی وب ساده و راست‌چین برای تولید متن (فقط روی همین کامپیوتر)
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config
from generate import generate, load_model

PAGE = """<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>مدل زبانی فارسی</title>
<style>
  * { box-sizing: border-box; }
  body { font: 17px/1.9 Vazirmatn, "Segoe UI", Tahoma, sans-serif; max-width: 720px;
         margin: 0 auto; padding: 32px 16px; background: #f6f5f1; color: #23221f; }
  h1 { font-size: 24px; margin: 0 0 16px; }
  textarea { width: 100%; font: inherit; padding: 12px; border: 1px solid #b9b5aa;
             border-radius: 8px; resize: vertical; background: #fff; color: inherit; }
  .controls { display: flex; flex-wrap: wrap; gap: 16px; margin: 16px 0; }
  .controls label { flex: 1 1 180px; font-size: 15px; }
  input[type=range] { width: 100%; accent-color: #1f6f5c; }
  button { font: inherit; padding: 6px 24px; border: 1px solid #1f6f5c; border-radius: 8px;
           background: #1f6f5c; color: #fff; cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
  #stop { background: transparent; color: #1f6f5c; }
  #out { margin-top: 24px; min-height: 120px; white-space: pre-wrap; overflow-wrap: anywhere; }
  #out b { color: #1f6f5c; }
</style>
</head>
<body>
<h1>مدل زبانی فارسی</h1>
<textarea id="prompt" rows="3" dir="auto" aria-label="اول جمله"
  placeholder="اول جمله رو بنویس؛ مدل ادامه می‌ده"></textarea>
<div class="controls">
  <label>temperature: <output id="tv"></output>
    <input type="range" id="temperature" min="0" max="2" step="0.05" value="__TEMPERATURE__"></label>
  <label>top-k: <output id="kv"></output>
    <input type="range" id="top_k" min="0" max="200" step="1" value="__TOP_K__"></label>
  <label>حداکثر توکن: <output id="mv"></output>
    <input type="range" id="max_tokens" min="10" max="500" step="10" value="__MAX_TOKENS__"></label>
</div>
<button id="go">ادامه بده</button>
<button id="stop" disabled>توقف</button>
<div id="out" aria-live="polite"></div>
<script>
const $ = id => document.getElementById(id);
for (const [input, label] of [["temperature", "tv"], ["top_k", "kv"], ["max_tokens", "mv"]]) {
  const show = () => $(label).textContent = $(input).value === "0" && input === "top_k" ? "خاموش" : $(input).value;
  $(input).oninput = show; show();
}
let controller;
$("stop").onclick = () => controller.abort();
$("go").onclick = async () => {
  const prompt = $("prompt").value.trimEnd();
  controller = new AbortController();
  $("go").disabled = true; $("stop").disabled = false;
  const start = document.createElement("b");
  start.textContent = prompt;
  $("out").replaceChildren(start);
  try {
    const res = await fetch("/generate", {
      method: "POST", headers: {"Content-Type": "application/json"}, signal: controller.signal,
      body: JSON.stringify({prompt, temperature: +$("temperature").value,
                            top_k: +$("top_k").value, max_tokens: +$("max_tokens").value})});
    if (!res.ok) throw new Error(res.status);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let r; !(r = await reader.read()).done;) $("out").append(r.value);
  } catch (e) {
    if (e.name !== "AbortError") $("out").append("\\n[خطا در ارتباط با برنامه؛ ترمینال رو نگاه کن]");
  }
  $("go").disabled = false; $("stop").disabled = true;
};
</script>
</body>
</html>"""

PAGE = (PAGE.replace("__TEMPERATURE__", str(config.TEMPERATURE))
            .replace("__TOP_K__", str(config.TOP_K))
            .replace("__MAX_TOKENS__", str(config.MAX_NEW_TOKENS)))

model = tok = None
gpu_lock = threading.Lock()  # هر لحظه فقط یه درخواست از مدل استفاده کنه


class Handler(BaseHTTPRequestHandler):
    page = PAGE

    def pieces(self, prompt, temperature, top_k, max_tokens):
        return generate(model, tok, prompt, temperature, top_k, max_tokens)

    def start(self, status, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_GET(self):
        if self.path != "/":
            self.start(404, "text/plain")
            return
        self.start(200, "text/html")
        self.wfile.write(self.page.encode("utf-8"))

    def do_POST(self):
        if self.path != "/generate":
            self.start(404, "text/plain")
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = str(body["prompt"])[:5000]
            temperature = min(max(float(body["temperature"]), 0.0), 5.0)
            top_k = max(int(body["top_k"]), 0)
            max_tokens = min(max(int(body["max_tokens"]), 1), 2000)
        except (KeyError, TypeError, ValueError):
            self.start(400, "text/plain")
            return
        self.start(200, "text/plain")
        try:
            with gpu_lock:
                for piece in self.pieces(prompt, temperature, top_k, max_tokens):
                    self.wfile.write(piece.encode("utf-8"))  # هر کلمه همون لحظه فرستاده می‌شه
        except ConnectionError:
            pass  # کاربر دکمه‌ی توقف رو زده یا صفحه رو بسته

    def log_message(self, *args):
        pass  # ترمینال شلوغ نشه


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # توی ویندوز نذاره دو نسخه روی یه پورت بالا بیان
    daemon_threads = True


def main(handler=Handler, port=config.PORT):
    global model, tok
    model, tok = load_model()
    try:
        server = Server((config.HOST, port), handler)
    except OSError:
        raise SystemExit(f"خطا: پورت {port} در حال استفاده است. PORT رو توی config.py عوض کن.")
    print(f"آماده است! این آدرس رو توی مرورگر باز کن: http://{config.HOST}:{port}")
    print("برای بستن برنامه Ctrl+C بزن.", flush=True)
    webbrowser.open(f"http://{config.HOST}:{port}")  # مرورگر خودش باز می‌شه
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
