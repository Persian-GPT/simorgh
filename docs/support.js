// Simorgh site support: a floating button and panel. Messages go to a Google Apps Script web app;
// replies are written later (not instantly) and the visitor reads them with their tracking code.
(() => {
  const API = "https://script.google.com/macros/s/AKfycbzPdTTekaGxIDeMjCJopuUQUv3qi76Q7cS2kIZefANlYBYN7e6O4oWoqq3lPD1hMXd7/exec";
  const STORE = "simorgh-tickets";
  if (!API) return;

  const css = `
#sg-btn{position:fixed;left:22px;bottom:22px;z-index:9998;display:flex;align-items:center;gap:8px;height:48px;padding:0 18px 0 16px;border:0;border-radius:999px;cursor:pointer;
  font:600 14px Vazirmatn,Tahoma,sans-serif;color:#1a1206;background:linear-gradient(120deg,#f6d79b,#e3b464 55%,#d9723c);box-shadow:0 12px 40px -10px rgba(227,180,100,.6);transition:transform .2s}
#sg-btn:hover{transform:translateY(-2px)}
#sg-btn svg{width:20px;height:20px}
#sg-btn .dot{position:absolute;top:6px;right:8px;width:10px;height:10px;border-radius:50%;background:#e5484d;box-shadow:0 0 0 2px #09090b}
#sg-panel{position:fixed;left:22px;bottom:82px;z-index:9999;width:min(380px,calc(100vw - 28px));max-height:min(600px,calc(100vh - 110px));display:flex;flex-direction:column;
  direction:rtl;text-align:right;font:14px/1.9 Vazirmatn,Tahoma,sans-serif;color:#f3efe7;background:rgba(17,16,14,.97);border:1px solid rgba(227,180,100,.22);border-radius:18px;
  box-shadow:0 30px 80px -20px rgba(0,0,0,.8);overflow:hidden;transform-origin:bottom left;animation:sg-in .22s ease-out}
@keyframes sg-in{from{opacity:0;transform:translateY(10px) scale(.97)}}
#sg-panel[hidden],#sg-btn[hidden],#sg-panel [hidden]{display:none!important}
#sg-panel header{padding:16px 18px 12px;border-bottom:1px solid rgba(255,255,255,.07)}
#sg-panel h3{margin:0;font-size:16px;color:#f6d79b}
#sg-panel header p{margin:4px 0 0;font-size:12.5px;color:#9b968d;line-height:1.8}
#sg-panel .x{position:absolute;top:12px;left:12px;width:30px;height:30px;border:0;border-radius:8px;background:none;color:#9b968d;font-size:20px;cursor:pointer}
#sg-panel .x:hover{color:#f3efe7;background:rgba(255,255,255,.06)}
#sg-panel nav{display:flex;gap:6px;padding:10px 18px 0}
#sg-panel nav button{flex:1;height:34px;border:1px solid rgba(255,255,255,.08);border-radius:10px;background:none;color:#9b968d;font:inherit;font-size:13px;cursor:pointer}
#sg-panel nav button.on{color:#1a1206;background:#e3b464;border-color:#e3b464}
#sg-panel .body{padding:14px 18px 18px;overflow-y:auto}
#sg-panel label{display:block;font-size:12.5px;color:#9b968d;margin:0 0 4px}
#sg-panel input,#sg-panel textarea{width:100%;box-sizing:border-box;margin:0 0 12px;padding:9px 12px;border:1px solid rgba(255,255,255,.1);border-radius:10px;
  background:rgba(255,255,255,.03);color:#f3efe7;font:inherit;outline:none;resize:vertical}
#sg-panel input:focus,#sg-panel textarea:focus{border-color:rgba(227,180,100,.55)}
#sg-panel .hp{position:absolute;left:-9999px;width:1px;height:1px;opacity:0}
#sg-panel .go{width:100%;height:42px;border:0;border-radius:12px;cursor:pointer;font:600 14px Vazirmatn,Tahoma,sans-serif;color:#1a1206;background:#e3b464}
#sg-panel .go:disabled{opacity:.55;cursor:default}
#sg-panel .note{font-size:12px;color:#625e58;margin:10px 0 0;line-height:1.8}
#sg-panel .err{color:#f2a27a;font-size:13px;margin:8px 0 0}
#sg-panel .ok{padding:14px;border:1px solid rgba(227,180,100,.3);border-radius:12px;background:rgba(227,180,100,.06);font-size:13.5px}
#sg-panel code{font:600 15px ui-monospace,Consolas,monospace;color:#f6d79b;direction:ltr;unicode-bidi:isolate;letter-spacing:.5px}
#sg-panel .t{padding:12px 0;border-bottom:1px solid rgba(255,255,255,.06)}
#sg-panel .t:last-child{border-bottom:0}
#sg-panel .q{color:#c9c4ba;font-size:13.5px;white-space:pre-wrap;word-break:break-word}
#sg-panel .meta{font-size:11.5px;color:#625e58}
#sg-panel .a{margin-top:8px;padding:10px 12px;border-radius:10px;background:rgba(227,180,100,.07);border-inline-start:2px solid #e3b464;white-space:pre-wrap;word-break:break-word}
#sg-panel .a b{display:block;font-size:12px;color:#e3b464;font-weight:600}
#sg-panel .wait{margin-top:6px;font-size:12.5px;color:#9b968d}
#sg-panel .row{display:flex;gap:8px}
#sg-panel .row input{margin:0;direction:ltr;text-align:left}
#sg-panel .row button{flex:none;width:auto;padding:0 16px;height:40px}
@media (prefers-reduced-motion:reduce){#sg-panel{animation:none}#sg-btn{transition:none}}
`;
  const st = document.createElement("style");
  st.textContent = css;
  document.head.appendChild(st);

  const icon = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/><path d="M8.5 11h7M8.5 14h4"/></svg>`;
  const btn = document.createElement("button");
  btn.id = "sg-btn";
  btn.type = "button";
  btn.setAttribute("aria-label", "پشتیبانی");
  btn.innerHTML = icon + "<span>پشتیبانی</span>";

  const panel = document.createElement("div");
  panel.id = "sg-panel";
  panel.hidden = true;
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-label", "پشتیبانی سیمرغ");
  panel.innerHTML = `
<header>
  <h3>پشتیبانی سیمرغ</h3>
  <p>جواب‌ها آنی نیست؛ معمولاً چند ساعت بعد جواب می‌دیم. بعد از فرستادن، یه کد پیگیری می‌گیری.</p>
  <button class="x" type="button" aria-label="بستن">×</button>
</header>
<nav><button type="button" data-v="new" class="on">پیام تازه</button><button type="button" data-v="track">پیگیری</button></nav>
<div class="body">
  <form data-p="new">
    <label for="sg-name">اسمت (اختیاری)</label>
    <input id="sg-name" maxlength="60" autocomplete="nickname">
    <label for="sg-text">پیامت</label>
    <textarea id="sg-text" rows="5" maxlength="2000" required placeholder="سؤال، پیشنهاد، گزارش مشکل یا هر چیزی…"></textarea>
    <input class="hp" name="website" tabindex="-1" autocomplete="off" aria-hidden="true">
    <button class="go" type="submit">فرستادن</button>
    <div class="err" hidden></div>
    <p class="note">رمز، شماره تلفن یا اطلاعات خصوصی ننویس. اگه فرستاده نشد، شاید سرویس گوگل در دسترس نباشه؛ با VPN امتحان کن.</p>
  </form>
  <div data-p="sent" hidden></div>
  <div data-p="track" hidden>
    <div class="row"><input id="sg-code" maxlength="20" placeholder="کد پیگیری"><button class="go" type="button" id="sg-find">ببین</button></div>
    <div class="err" hidden></div>
    <div id="sg-list"></div>
  </div>
</div>`;
  document.body.append(btn, panel);

  const $ = s => panel.querySelector(s);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const load = () => { try { return JSON.parse(localStorage.getItem(STORE)) || []; } catch (_) { return []; } };
  const save = t => localStorage.setItem(STORE, JSON.stringify(t.slice(0, 20)));
  const when = s => { const d = new Date(s); return isNaN(d) ? "" : d.toLocaleString("fa-IR", {dateStyle: "medium", timeStyle: "short"}); };

  async function get(id) {
    const r = await fetch(API + "?id=" + encodeURIComponent(id));
    return r.json();
  }

  function show(v) {
    panel.querySelectorAll("nav button").forEach(b => b.classList.toggle("on", b.dataset.v === v || (v === "sent" && b.dataset.v === "new")));
    panel.querySelectorAll("[data-p]").forEach(p => p.hidden = p.dataset.p !== v);
    if (v === "track") renderList();
  }

  function ticketHtml(id, d) {
    const a = d.reply
      ? `<div class="a"><b>پشتیبانی سیمرغ (دستیار هوش مصنوعی)</b>${esc(d.reply)}</div>`
      : `<div class="wait">هنوز جواب نگرفته؛ بعداً سر بزن.</div>`;
    return `<div class="t"><div class="meta"><code>${esc(id)}</code> · ${when(d.time)}</div><div class="q">${esc(d.message)}</div>${a}</div>`;
  }

  async function renderList() {
    const list = $("#sg-list"), tickets = load();
    if (!tickets.length) { list.innerHTML = `<p class="note">هنوز پیامی از این مرورگر نفرستادی. اگه کد داری، بالا واردش کن.</p>`; return; }
    list.innerHTML = `<p class="note">در حال گرفتن…</p>`;
    const parts = await Promise.all(tickets.map(async t => {
      try {
        const d = await get(t.id);
        if (!d.ok) return "";
        if (d.reply) t.seen = d.reply_time || "1";
        return ticketHtml(t.id, d);
      } catch (_) { return `<div class="t"><code>${esc(t.id)}</code><div class="err">الان وصل نمی‌شه؛ بعداً یا با VPN امتحان کن.</div></div>`; }
    }));
    save(tickets);
    btn.querySelector(".dot")?.remove();
    list.innerHTML = parts.join("") || `<p class="note">پیامی پیدا نشد.</p>`;
  }

  btn.onclick = () => { panel.hidden = !panel.hidden; if (!panel.hidden) $("#sg-text").focus(); };
  $(".x").onclick = () => { panel.hidden = true; };
  document.addEventListener("keydown", e => { if (e.key === "Escape") panel.hidden = true; });
  panel.querySelectorAll("nav button").forEach(b => b.onclick = () => show(b.dataset.v));

  $("form").onsubmit = async e => {
    e.preventDefault();
    const go = $("form .go"), err = $("form .err"), text = $("#sg-text").value.trim();
    if (!text) return;
    go.disabled = true; go.textContent = "در حال فرستادن…"; err.hidden = true;
    try {
      const r = await fetch(API, {method: "POST", body: JSON.stringify({
        action: "ask", name: $("#sg-name").value.trim(), text, website: $(".hp").value, page: location.pathname})});
      const d = await r.json();
      if (!d.ok) throw new Error(d.busy ? "busy" : "fail");
      const tickets = load();
      tickets.unshift({id: d.id, time: new Date().toISOString()});
      save(tickets);
      $("#sg-text").value = "";
      $("[data-p=sent]").innerHTML = `<div class="ok">پیامت رسید. کد پیگیری: <code>${esc(d.id)}</code><br>
        این کد توی همین مرورگر ذخیره شد. چند ساعت بعد از بخش «پیگیری» جوابت رو ببین.</div>
        <button class="go" type="button" style="margin-top:12px" id="sg-again">پیام دیگه</button>`;
      $("#sg-again").onclick = () => show("new");
      show("sent");
    } catch (x) {
      err.textContent = x.message === "busy" ? "الان پیام‌ها زیاده؛ کمی بعد دوباره بفرست." : "فرستاده نشد. اینترنت یا VPN رو چک کن و دوباره بزن.";
      err.hidden = false;
    } finally {
      go.disabled = false; go.textContent = "فرستادن";
    }
  };

  $("#sg-find").onclick = async () => {
    const id = $("#sg-code").value.trim(), err = $("[data-p=track] .err");
    if (!id) return;
    err.hidden = true;
    try {
      const d = await get(id);
      if (!d.ok) { err.textContent = "این کد پیدا نشد."; err.hidden = false; return; }
      const tickets = load();
      if (!tickets.some(t => t.id === id)) { tickets.unshift({id, time: d.time}); save(tickets); }
      $("#sg-code").value = "";
      renderList();
    } catch (_) { err.textContent = "الان وصل نمی‌شه؛ بعداً یا با VPN امتحان کن."; err.hidden = false; }
  };

  // Red dot when a saved ticket got a reply since the visitor last looked (checked at most every 15 minutes).
  const tickets = load(), last = Number(localStorage.getItem(STORE + "-checked") || 0);
  if (tickets.some(t => !t.seen) && Date.now() - last > 15 * 60e3) {
    localStorage.setItem(STORE + "-checked", String(Date.now()));
    Promise.all(tickets.filter(t => !t.seen).slice(0, 5).map(t => get(t.id).catch(() => ({}))))
      .then(rs => { if (rs.some(d => d.reply)) btn.insertAdjacentHTML("beforeend", '<span class="dot"></span>'); });
  }
})();
