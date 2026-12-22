// Runs the model off the main thread so the page never freezes.
import { parseFile, Tokenizer, Model, reply } from "./simorgh.js";

let model, tok, stopped = false;
const CACHE = "simorgh-weights-v1";

async function download(url) {
  let cache;
  try { cache = await caches.open(CACHE); } catch { /* private mode: no cache */ }
  const hit = cache && await cache.match(url);
  if (hit) { postMessage({ type: "progress", done: 1, total: 1, cached: true }); return hit.arrayBuffer(); }

  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed (${res.status})`);
  const total = +res.headers.get("content-length") || 0, parts = [];
  let done = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    parts.push(value); done += value.length;
    postMessage({ type: "progress", done, total });
  }
  const bytes = new Uint8Array(done);
  let at = 0;
  for (const p of parts) { bytes.set(p, at); at += p.length; }
  if (cache) {
    for (const old of await cache.keys()) if (old.url !== url) cache.delete(old);  // a newer model replaces the old one
    cache.put(url, new Response(bytes.slice())).catch(() => {});
  }
  return bytes.buffer;
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      const file = parseFile(await download(data.url));
      tok = new Tokenizer(file.header); model = new Model(file);
      postMessage({ type: "ready", step: file.header.step, params: file.header.config });
    } else if (data.type === "stop") {
      stopped = true;
    } else if (data.type === "ask") {
      stopped = false;
      const t0 = performance.now();
      for await (const piece of reply(model, tok, data.lines, data.options)) {
        if (stopped) break;
        postMessage({ type: "piece", text: piece });
      }
      postMessage({ type: "done", seconds: (performance.now() - t0) / 1000 });
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err.message || err) });
  }
};
