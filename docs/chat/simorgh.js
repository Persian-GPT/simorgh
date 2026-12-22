// Simorgh in the browser: tokenizer + GPT forward pass in plain JavaScript (no libraries).
// Reads the single file made by export_web.py (int8 weights with one scale per row + tokenizer).

const EOT = 0;

// ---------- file ----------
export function parseFile(buffer) {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 8));
  if (magic !== "SIMORGH1") throw new Error("bad model file");
  const headerLength = new DataView(buffer).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 12, headerLength)));
  const base = 12 + headerLength, tensors = {};
  for (const t of header.tensors) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    tensors[t.name] = t.kind === "i8" ? new Int8Array(buffer, base + t.offset, n)
                                      : new Float32Array(buffer, base + t.offset, n);
  }
  return { header, tensors };
}

// ---------- tokenizer (byte-level BPE, same as the Python `tokenizers` one) ----------
function byteMap() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  for (let b = 0, n = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const toChar = new Array(256), toByte = new Map();
  bs.forEach((b, i) => { toChar[b] = String.fromCharCode(cs[i]); toByte.set(toChar[b], b); });
  return { toChar, toByte };
}

export class Tokenizer {
  constructor({ vocab, merges, pattern }) {
    this.vocab = vocab;
    this.ids = new Map(vocab.map((t, i) => [t, i]));
    this.ranks = new Map(merges.map((m, i) => [m, i]));
    this.re = new RegExp(pattern, "gu");
    Object.assign(this, byteMap());
    this.utf8 = new TextEncoder();
    this.cache = new Map();
  }

  bpe(piece) {
    let word = Array.from(this.utf8.encode(piece), (b) => this.toChar[b]);
    while (word.length > 1) {
      let best = Infinity, at = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const r = this.ranks.get(word[i] + " " + word[i + 1]);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (at < 0) break;
      const a = word[at], b = word[at + 1], next = [];
      for (let i = 0; i < word.length; i++) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) { next.push(a + b); i++; }
        else next.push(word[i]);
      }
      word = next;
    }
    return word.map((t) => this.ids.get(t)).filter((i) => i !== undefined);
  }

  encode(text) {
    const out = [];
    let last = 0;
    const push = (piece) => {
      let ids = this.cache.get(piece);
      if (!ids) { ids = this.bpe(piece); if (this.cache.size < 50000) this.cache.set(piece, ids); }
      out.push(...ids);
    };
    for (const m of text.matchAll(this.re)) {
      if (m.index > last) push(text.slice(last, m.index));
      push(m[0]);
      last = m.index + m[0].length;
    }
    if (last < text.length) push(text.slice(last));
    return out;
  }

  decode(ids) {
    const bytes = [];
    for (const id of ids) {
      if (id === EOT) continue;
      for (const ch of this.vocab[id]) bytes.push(this.toByte.get(ch));
    }
    return new TextDecoder().decode(new Uint8Array(bytes));
  }
}

// ---------- model ----------
function erf(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}

// y[t, o] = scale[o] * sum_i W[o, i] * x[t, i]   (W is int8, one row per output)
function linear(x, T, W, scale, outDim, inDim, y) {
  for (let o = 0; o < outDim; o++) {
    const row = o * inDim, s = scale[o];
    for (let t = 0; t < T; t++) {
      const xo = t * inDim;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, i = 0;
      for (; i < inDim; i += 4) {
        a0 += W[row + i] * x[xo + i];
        a1 += W[row + i + 1] * x[xo + i + 1];
        a2 += W[row + i + 2] * x[xo + i + 2];
        a3 += W[row + i + 3] * x[xo + i + 3];
      }
      y[t * outDim + o] = (a0 + a1 + a2 + a3) * s;
    }
  }
  return y;
}

function layerNorm(x, T, C, w, y) {
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let mean = 0, v = 0;
    for (let i = 0; i < C; i++) mean += x[o + i];
    mean /= C;
    for (let i = 0; i < C; i++) { const d = x[o + i] - mean; v += d * d; }
    const inv = 1 / Math.sqrt(v / C + 1e-5);
    for (let i = 0; i < C; i++) y[o + i] = (x[o + i] - mean) * inv * w[i];
  }
  return y;
}

export class Model {
  constructor({ header, tensors }) {
    const c = header.config;
    Object.assign(this, { V: c.vocab_size, block: c.block_size, L: c.n_layer, H: c.n_head, C: c.n_embd });
    this.hd = this.C / this.H;
    this.w = tensors;
    this.k = Array.from({ length: this.L }, () => new Float32Array(this.block * this.C));
    this.v = Array.from({ length: this.L }, () => new Float32Array(this.block * this.C));
    this.pos = 0;
  }

  reset() { this.pos = 0; }

  lin(name, x, T, outDim, inDim) {
    return linear(x, T, this.w[name], this.w[name + ".scale"], outDim, inDim, new Float32Array(T * outDim));
  }

  // Feeds `ids` after what is already in the cache; returns the logits for the last one.
  forward(ids) {
    const { C, H, hd, block } = this, T = ids.length, p0 = this.pos;
    if (p0 + T > block) throw new Error("context full");
    const emb = this.w["tok_emb.weight"], embScale = this.w["tok_emb.weight.scale"], pe = this.w["pos_emb.weight"];
    const x = new Float32Array(T * C), h = new Float32Array(T * C), att = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      const r = ids[t] * C, s = embScale[ids[t]], p = (p0 + t) * C;
      for (let i = 0; i < C; i++) x[t * C + i] = emb[r + i] * s + pe[p + i];
    }
    const scores = new Float32Array(block), invSqrt = 1 / Math.sqrt(hd);
    for (let l = 0; l < this.L; l++) {
      const pre = `blocks.${l}.`, K = this.k[l], Vc = this.v[l];
      layerNorm(x, T, C, this.w[pre + "norm1.weight"], h);
      const qkv = this.lin(pre + "attn.qkv.weight", h, T, 3 * C, C);
      for (let t = 0; t < T; t++) {
        K.set(qkv.subarray(t * 3 * C + C, t * 3 * C + 2 * C), (p0 + t) * C);
        Vc.set(qkv.subarray(t * 3 * C + 2 * C, t * 3 * C + 3 * C), (p0 + t) * C);
      }
      for (let t = 0; t < T; t++) {
        const n = p0 + t + 1;  // causal: this token sees itself and everything before
        for (let hh = 0; hh < H; hh++) {
          const q = t * 3 * C + hh * hd;
          let max = -Infinity;
          for (let j = 0; j < n; j++) {
            const ko = j * C + hh * hd;
            let s = 0;
            for (let i = 0; i < hd; i++) s += qkv[q + i] * K[ko + i];
            s *= invSqrt;
            scores[j] = s;
            if (s > max) max = s;
          }
          let sum = 0;
          for (let j = 0; j < n; j++) { scores[j] = Math.exp(scores[j] - max); sum += scores[j]; }
          const out = t * C + hh * hd;
          for (let i = 0; i < hd; i++) att[out + i] = 0;
          for (let j = 0; j < n; j++) {
            const p = scores[j] / sum, vo = j * C + hh * hd;
            for (let i = 0; i < hd; i++) att[out + i] += p * Vc[vo + i];
          }
        }
      }
      const a = this.lin(pre + "attn.proj.weight", att, T, C, C);
      for (let i = 0; i < T * C; i++) x[i] += a[i];
      layerNorm(x, T, C, this.w[pre + "norm2.weight"], h);
      const u = this.lin(pre + "up.weight", h, T, 4 * C, C);
      for (let i = 0; i < u.length; i++) u[i] = 0.5 * u[i] * (1 + erf(u[i] * Math.SQRT1_2));
      const m = this.lin(pre + "proj.weight", u, T, C, 4 * C);
      for (let i = 0; i < T * C; i++) x[i] += m[i];
    }
    this.pos += T;
    const last = layerNorm(x.subarray((T - 1) * C), 1, C, this.w["norm.weight"], new Float32Array(C));
    return linear(last, 1, emb, embScale, this.V, C, new Float32Array(this.V));
  }
}

// ---------- chat (same rules as chat.py) ----------
const BEFORE = /^(لطفا|لطفاً|در مورد|درباره ی|درباره|راجع به|چه کسی|چیست|کیست|کجاست|چیه|کیه)\s+/u;
const AFTER = /\s+(چیست|کیست|کجاست|چیه|کیه|کجاس|کجاسه|چه کسی است|چه کسی بود|چی هست|کی بود|یعنی چه|یعنی چی|را تعریف کن|رو تعریف کن|توضیح بده|توضیح بدهید|بگو|بگویید|حرف بزن)$/u;
const PERSONAL = /^(من|تو|شما|ما|این|اون|آن|اینجا|اونجا|خودت|اسمت|حالت|نظرت|کارت|شغلت|مشکلت|برنامه ت|برنامت)(\s|$)|\s(من|تو|شما|ما|خودت|خودتون|خودم)$/u;

export const clean = (text) => text.replace(/\u064a/g, "\u06cc").replace(/\u0643/g, "\u06a9").replace(/\s+/gu, " ").trim();
const makePrompt = (topic) => `پرسش: ${topic}\nپاسخ:`;

function topic(question) {
  const start = question.replace(/[\u200c\s]+/gu, " ").trim().replace(/^[ ؟?.!،]+|[ ؟?.!،]+$/gu, "");
  let text = start;
  for (;;) {
    const shorter = text.replace(BEFORE, "").replace(AFTER, "").trim();
    if (shorter === text || !shorter) break;
    text = shorter;
  }
  return text === start || PERSONAL.test(text) ? null : text;
}

// lines: user, bot, user, ..., user (newest last)
export function buildIds(lines, tok, room) {
  lines = lines.map(clean);
  const subject = topic(lines[lines.length - 1]);
  if (subject) return [EOT, ...tok.encode(makePrompt(subject))];
  let ids = tok.encode(makePrompt(lines[lines.length - 1]));
  for (let i = lines.length - 3; i >= 0; i -= 2) {
    const older = [...tok.encode(makePrompt(lines[i])), ...tok.encode(" " + lines[i + 1]), EOT];
    if (older.length + ids.length + 1 > room) break;
    ids = [...older, ...ids];
  }
  return [EOT, ...ids.slice(-(room - 1))];
}

// Tokens that would repeat an n-token piece already in the answer (stops loops like "a b c a b c").
export function bannedByNgram(ids, n) {
  const banned = new Set();
  if (n <= 0 || ids.length < n) return banned;
  const tail = ids.slice(ids.length - n + 1).join(",");
  for (let i = 0; i + n - 1 < ids.length; i++) if (ids.slice(i, i + n - 1).join(",") === tail) banned.add(ids[i + n - 1]);
  return banned;
}

export function pickNext(logits, temperature, topK, recent, penalty, random = Math.random, banned = new Set()) {
  logits = Float32Array.from(logits);
  for (const t of banned) logits[t] = -Infinity;
  if (penalty !== 1) for (const t of new Set(recent)) logits[t] = logits[t] > 0 ? logits[t] / penalty : logits[t] * penalty;
  if (temperature <= 0) return logits.indexOf(Math.max(...logits));
  const order = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  const kth = logits[order[Math.min(topK, order.length) - 1]];
  const keep = order.filter((i) => logits[i] >= kth);
  const max = logits[keep[0]], p = keep.map((i) => Math.exp((logits[i] - max) / temperature));
  let r = random() * p.reduce((a, b) => a + b, 0);
  for (let j = 0; j < keep.length; j++) { r -= p[j]; if (r <= 0) return keep[j]; }
  return keep[keep.length - 1];
}

// Yields pieces of the answer as words finish (like generate.py).
export async function* reply(model, tok, lines, { temperature = 0.5, topK = 40, maxTokens = 120, penalty = 1.15, noRepeat = 4 } = {}) {
  const ids = buildIds(lines, tok, model.block - maxTokens);
  model.reset();
  let logits = model.forward(ids);
  const fresh = [];
  let shown = 0;
  for (let n = 0; n < maxTokens; n++) {
    const next = pickNext(logits, temperature, topK, fresh.slice(-64), penalty, Math.random, bannedByNgram(fresh, noRepeat));
    if (next === EOT) break;
    fresh.push(next);
    const text = tok.decode(fresh), end = Math.max(text.lastIndexOf(" "), text.lastIndexOf("\n"));
    if (end > shown) { yield text.slice(shown, end); shown = end; }
    if (n < maxTokens - 1) logits = model.forward([next]);
    await new Promise((r) => setTimeout(r, 0));  // lets a "stop" message in
  }
  const rest = tok.decode(fresh).slice(shown).replace(/\ufffd+$/, "");
  if (rest) yield rest;
}
