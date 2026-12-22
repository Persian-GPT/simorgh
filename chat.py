# صفحه‌ی گفتگو با مدلی که chat_train.py ساخته.
# اگه مدل بزرگ‌تر (checkpoints_chat_big) هم باشه، هر دو به هر حرفت جواب می‌دن تا بشه مقایسه‌شون کرد.
import json
import re

import app
import config
from chat_data import clean
from chat_train import make_prompt
from generate import generate, load_model

PAGE = """<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>گفتگو با مدل فارسی</title>
<style>
  * { box-sizing: border-box; }
  body { font: 17px/1.9 Vazirmatn, "Segoe UI", Tahoma, sans-serif; margin: 0; height: 100vh;
         display: flex; flex-direction: column; background: #f6f5f1; color: #23221f; }
  header, #chat, form { width: 100%; max-width: 720px; margin: 0 auto; padding: 12px 16px; }
  h1 { font-size: 20px; margin: 0; }
  header p { margin: 0; font-size: 14px; color: #625f57; }
  #chat { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
  .msg { flex: none; max-width: 85%; padding: 8px 14px; border-radius: 12px; white-space: pre-wrap; overflow-wrap: anywhere; }
  .me { align-self: flex-start; background: #1f6f5c; color: #fff; }
  .bot { align-self: flex-end; background: #fff; border: 1px solid #d8d4c9; min-height: 48px; min-width: 48px; }
  .rate { align-self: flex-end; display: flex; gap: 8px; margin-top: -4px; }
  .rate button { padding: 0 12px; background: #fff; border-color: #d8d4c9; }
  .rate button[aria-pressed=true] { background: #1f6f5c; border-color: #1f6f5c; }
  form { display: flex; gap: 8px; }
  .wide header, .wide #chat, .wide form, .wide #samples { max-width: 1240px; }
  .pair { flex: none; display: grid; grid-template-columns: repeat(var(--n, 2), minmax(0, 1fr)); gap: 12px; align-items: start; }
  .side { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  .side h2 { font-size: 14px; font-weight: 600; margin: 0; color: #625f57; }
  .side.new h2 { color: #1f6f5c; }
  .side .msg { max-width: 100%; align-self: stretch; }
  .side.new .msg { border-color: #1f6f5c; }
  .side .rate { align-self: flex-start; margin: 0; }
  #samples { width: 100%; max-width: 720px; margin: 0 auto; padding: 0 16px; display: flex; gap: 8px; overflow-x: auto; }
  #samples button { flex: none; background: transparent; color: #1f6f5c; border-color: #b9b5aa; padding: 2px 12px; font-size: 15px; }
  @media (max-width: 640px) { .pair { grid-template-columns: 1fr; } }
  input { flex: 1; min-width: 0; font: inherit; padding: 8px 12px; border: 1px solid #b9b5aa;
          border-radius: 8px; background: #fff; color: inherit; }
  button { font: inherit; padding: 6px 20px; border: 1px solid #1f6f5c; border-radius: 8px;
           background: #1f6f5c; color: #fff; cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
</style>
</head>
<body>
<header><h1>گفتگو با مدل فارسی</h1>
<p>سلام کن، گپ بزن یا بپرس «تهران چیست؟». جواب‌ها ممکنه غلط باشن. برای گفتگوی تازه صفحه رو رفرش کن.</p>
<p id="about"></p></header>
<div id="chat" aria-live="polite"></div>
<div id="samples"></div>
<form id="form"><input id="q" dir="auto" autocomplete="off" maxlength="400" aria-label="پیام" placeholder="یه چیزی بنویس" autofocus>
<button id="send">بفرست</button></form>
<script>
const $ = id => document.getElementById(id);
let models = [{id: "", title: ""}];  // وقتی مدل تازه آماده بشه دوتا می‌شن
const said = {};  // حرف‌های قبلی با هر مدل جدا، یکی در میون: تو، مدل، تو، ...
const oneLine = text => text.replace(/\\s+/g, " ").trim();
async function findModels() {
  try {
    const found = await (await fetch("/models")).json();
    if (!found.length) return;
    models = found;
    document.body.classList.toggle("wide", found.length > 1);
    $("about").textContent = found.length > 1
      ? (models.length === 3 ? "هر سه" : "هر دو") + " مدل جواب می‌دن تا فرقشون رو ببینی. به جواب بهتر 👍 بزن."
      : "مدل تازه هنوز آماده نیست؛ وقتی برسه، همین‌جا کنار این یکی جواب می‌ده.";
  } catch (e) {}  // فقط اطلاعاته؛ گفتگو بدون اون هم کار می‌کنه
}
function bubble(kind, text, place = $("chat")) {
  const div = document.createElement("div");
  div.className = "msg " + kind; div.dir = "auto"; div.textContent = text;
  place.append(div); div.scrollIntoView({block: "nearest"});
  return div;
}
function rating(lines, text, model, place) {  // دکمه‌های تشویق و تنبیه زیر هر جواب
  const row = document.createElement("div");
  row.className = "rate";
  for (const [icon, label, good] of [["👍", "جواب خوب (تشویق)", true], ["👎", "جواب بد (تنبیه)", false]]) {
    const button = document.createElement("button");
    button.type = "button"; button.textContent = icon; button.title = label;
    button.setAttribute("aria-label", label); button.setAttribute("aria-pressed", "false");
    button.onclick = async () => {
      try {
        const res = await fetch("/feedback", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({lines, answer: text, good, model})});
        if (!res.ok) throw new Error(res.status);
        for (const b of row.children) b.setAttribute("aria-pressed", b === button);
      } catch (e) { button.title = "ثبت نشد؛ ترمینال رو نگاه کن"; button.textContent = icon + " ثبت نشد"; }
    };
    row.append(button);
  }
  place.append(row); row.scrollIntoView({block: "nearest"});
}
async function ask(model, prompt, place) {
  const before = said[model.id] ??= [];
  const lines = [...before.slice(-6), oneLine(prompt)];
  const answer = bubble("bot", "", place);
  try {
    const res = await fetch("/generate" + (model.id && "/" + model.id), {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({prompt: lines.join("\\n"), temperature: 0.5, top_k: 40, max_tokens: 120})});
    if (!res.ok) throw new Error(res.status);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let r; !(r = await reader.read()).done;) {
      answer.textContent = (answer.textContent + r.value).trimStart(); answer.scrollIntoView({block: "nearest"});
    }
    if (answer.textContent.trim()) {
      before.push(oneLine(prompt), oneLine(answer.textContent));
      rating(lines, oneLine(answer.textContent), model.id, place);
    } else answer.textContent = "(جوابی نداد)";
  } catch (e) { answer.textContent += " [خطا در ارتباط با برنامه؛ ترمینال رو نگاه کن]"; }
}
$("form").onsubmit = async event => {
  event.preventDefault();
  const prompt = $("q").value.trim();
  if (!prompt || $("send").disabled) return;
  $("q").value = ""; $("send").disabled = true;
  bubble("me", prompt);
  await findModels();
  if (models.length === 1) await ask(models[0], prompt, $("chat"));
  else {
    const pair = document.createElement("div");
    pair.className = "pair"; pair.style.setProperty("--n", models.length); $("chat").append(pair);
    const sides = models.map(model => {
      const side = document.createElement("div"), name = document.createElement("h2");
      side.className = "side " + model.id; name.textContent = model.title;
      side.append(name); pair.append(side);
      return side;
    });
    for (const [i, model] of models.entries()) await ask(model, prompt, sides[i]);
  }
  $("send").disabled = false; $("q").focus();
};
for (const text of ["سلام، خوبی؟", "امروز خیلی خسته‌ام", "تهران چیست؟", "چه غذایی دوست داری؟", "حافظ کیست؟"]) {
  const button = document.createElement("button");
  button.type = "button"; button.textContent = text;
  button.onclick = () => { if (!$("send").disabled) { $("q").value = text; $("form").requestSubmit(); } };
  $("samples").append(button);
}
findModels();
</script>
</body>
</html>"""

# مقاله‌ها با عنوانشون آموزش داده شدن، پس توی سؤال‌های دانستنی کلمه‌های اضافه رو برمی‌داریم:
# «تهران چیست؟» می‌شه «تهران». بقیه‌ی حرف‌ها همون‌طور که هستن می‌رن به مدل.
BEFORE = r"^(لطفا|لطفاً|در مورد|درباره ی|درباره|راجع به|چه کسی|چیست|کیست|کجاست|چیه|کیه)\s+"
AFTER = (r"\s+(چیست|کیست|کجاست|چیه|کیه|کجاس|کجاسه|چه کسی است|چه کسی بود|چی هست|کی بود|یعنی چه|یعنی چی|"
         r"را تعریف کن|رو تعریف کن|توضیح بده|توضیح بدهید|بگو|بگویید|حرف بزن)$")
PERSONAL = re.compile(r"^(من|تو|شما|ما|این|اون|آن|اینجا|اونجا|خودت|اسمت|حالت|نظرت|کارت|شغلت|مشکلت|برنامه ت|برنامت)(\s|$)"
                      r"|\s(من|تو|شما|ما|خودت|خودتون|خودم)$")


def topic(question):
    """اگه سؤال دانستنیه موضوعش رو برمی‌گردونه، وگرنه None (یعنی گپ معمولیه)."""
    start = text = re.sub(r"[\u200c\s]+", " ", question).strip(" ؟?.!،")
    while True:
        shorter = re.sub(AFTER, "", re.sub(BEFORE, "", text)).strip()
        if shorter == text or not shorter:
            break
        text = shorter
    return None if text == start or PERSONAL.search(text) else text


def build_ids(lines, tok, room):
    """حرف‌ها رو مثل موقع آموزش می‌چینه؛ اگه جا نشد قدیمی‌ترین‌ها حذف می‌شن."""
    eot = tok.token_to_id(config.EOT)
    subject = topic(lines[-1])
    if subject:  # سؤال دانستنی ربطی به حرف‌های قبلی نداره
        return [eot] + tok.encode(make_prompt(subject)).ids
    ids = tok.encode(make_prompt(lines[-1])).ids
    for question, answer in reversed(list(zip(lines[:-1:2], lines[1::2]))):
        older = tok.encode(make_prompt(question)).ids + tok.encode(" " + answer).ids + [eot]
        if len(older) + len(ids) + 1 > room:
            break
        ids = older + ids
    return [eot] + ids


MODELS = {"old": ("مدل ۱۰ میلیونی (۶۰ هزار قدم)", config.CHAT_DIR),
          "round1": ("مدل ۳۰ میلیونی، دور ۱", config.ROOT / "checkpoints_chat_round1"),
          "round2": ("مدل ۳۰ میلیونی، دور ۲ با چت ترینینگ", config.ROOT / "checkpoints_chat_round2"),
          "new": ("مدل ۳۰ میلیونی، دور ۲ + نظرهای دستی", config.ROOT / "checkpoints_chat_big"),
          "m100": ("مدل ۱۰۰ میلیونی (در حال آموزش، بدون چت ترینینگ)", config.ROOT / "checkpoints_100m"),
          "m100chat": ("مدل ۱۰۰ میلیونی + چت ترینینگ سبک", config.ROOT / "checkpoints_chat_100m")}
loaded = {}  # اسم مدل -> (زمان فایل، مدل، توکنایزر)


def get_model(name):
    """مدل رو بار می‌کنه؛ اگه فایلش عوض شده باشه خودش نسخه‌ی تازه رو میاره. فقط با gpu_lock صداش بزن."""
    folder = MODELS[name][1]
    if not (folder / "best.pt").exists():
        return None
    changed = (folder / "best.pt").stat().st_mtime
    if name not in loaded or loaded[name][0] != changed:
        config.CHECKPOINT_DIR = folder
        loaded[name] = (changed, *load_model())
    return loaded[name][1:]


class ChatHandler(app.Handler):
    page = PAGE
    compare = False  # phone.py فقط یه مدل داره
    model_name = None

    def list_models(self):
        found = []
        if self.compare:
            with app.gpu_lock:
                for name, (title, _) in MODELS.items():
                    ready = get_model(name)
                    if ready:
                        found.append({"id": name, "title": f"{title} ({ready[0].num_params() / 1e6:.0f} میلیون پارامتر)"})
        self.start(200, "application/json")
        self.wfile.write(json.dumps(found, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/models":
            self.list_models()
        else:
            super().do_GET()

    def pieces(self, prompt, temperature, top_k, max_tokens):
        lines = [clean(line) for line in prompt.split("\n")]
        model, tok = get_model(self.model_name) if self.model_name else (app.model, app.tok)
        ids = build_ids(lines, tok, model.block_size - max_tokens)
        return generate(model, tok, ids, temperature, top_k, max_tokens, penalty=1.15)

    def do_POST(self):
        name = self.path.removeprefix("/generate/")
        if self.compare and name in MODELS and (MODELS[name][1] / "best.pt").exists():
            self.path, self.model_name = "/generate", name
        if self.path != "/feedback":
            super().do_POST()
            return
        try:
            if self.headers.get_content_type() != "application/json":  # سایت‌های دیگه نتونن چیزی ثبت کنن
                raise ValueError
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            lines = [str(line)[:2000] for line in body["lines"]][-7:]
            item = {"lines": lines, "answer": str(body["answer"])[:2000], "good": bool(body["good"])}
            if body.get("model") in MODELS:
                item["model"] = body["model"]
            if len(lines) % 2 == 0 or not item["answer"].strip():
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.start(400, "text/plain")
            return
        with app.gpu_lock, open(config.FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        self.start(200, "text/plain")


if __name__ == "__main__":
    config.CHECKPOINT_DIR = config.CHAT_DIR
    if not (config.CHAT_DIR / "best.pt").exists():
        raise SystemExit("خطا: مدل گفتگو پیدا نشد. اول chat_train.py رو اجرا کن.")
    ChatHandler.compare = True
    app.main(ChatHandler, config.CHAT_PORT)