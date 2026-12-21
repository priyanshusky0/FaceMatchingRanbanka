// Everything here runs in the visitor's browser. No video frame, face or vector is sent anywhere.
// video -> frames -> YuNet faces -> quality checks -> AdaFace vectors -> people per video -> matching across videos
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.logLevel = "error";
const YUNET = "models/yunet.onnx";
// the same files on two hosts: this site, and jsDelivr reading them from this repository at a fixed commit
const HOSTS = ["", "https://cdn.jsdelivr.net/gh/priyanshusky0/FaceMatchingRanbanka@1e0eee9306668f1d27777437a588586ddf9574b2/web/"];
const ADAFACE_PIECES = 46, ADAFACE_BYTES = 48098545;   // made by scripts/shrink_adaface.py
const ADAFACE_SHA256 = "db32cbf39439368e760e56592902d1cb50cc14cb996f256c022899efaa3c2dcb";

export const RULE = {
  fps: 3, maxSamples: 1800,                        // frames checked per second; long videos are sampled more thinly
  detScore: 0.8, minEyes: 20, maxPose: 50, minSharp: 25,   // which faces are good enough to compare
  cosRef: 0.356, cosScale: 0.097,                  // cosine -> 0-100 score (same as the full version)
  faceMin: 85, joinMin: 80, topFaces: 5,           // link / group thresholds (same as the full version)
  frameCos: 0.42, clothes: 15,                     // same person in another pose: three best frame pairs agree, same clothing colour
};
export const score = cos => 100 / (1 + Math.exp(-(cos - RULE.cosRef) / RULE.cosScale));
export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const unit = v => { const n = Math.sqrt(dot(v, v)) || 1; return v.map(x => x / n); };

const CACHE = "face-models-v3";
let yunet, adaface;
export async function getFile(path, i = 0, store = null, onBytes = () => {}) {   // saved copy, or download with up to 8 attempts
  const hit = await store?.match(path);
  if (hit) { const b = await hit.arrayBuffer(); onBytes(b.byteLength); return b; }
  for (let attempt = 1; ; attempt++) {
    const stop = new AbortController(), parts = [];
    let got = 0, timer;
    const alive = () => { clearTimeout(timer); timer = setTimeout(() => stop.abort(), 8000); };   // 8 s without data: try the other host
    try {
      alive();
      const r = await fetch(HOSTS[(i + attempt) % 2] + path, { signal: stop.signal });
      if (!r.ok) throw new Error(`error ${r.status}`);
      const reader = r.body.getReader();
      for (;;) { const { done, value } = await reader.read(); if (done) break; alive(); parts.push(value); got += value.length; onBytes(value.length); }
      const buf = await new Blob(parts).arrayBuffer();
      await store?.put(path, new Response(buf)).catch(() => {});   // no space: it is simply downloaded again next time
      return buf;
    } catch (e) {
      onBytes(-got);
      if (attempt === 8) throw new Error("The connection dropped. What was downloaded is kept, so trying again continues from there.");
      await new Promise(ok => setTimeout(ok, 500 * attempt));
    } finally { clearTimeout(timer); }
  }
}
async function download(onProgress) {
  const store = await globalThis.caches?.open(CACHE).catch(() => null);
  for (const old of ["face-models-v1", "face-models-v2"]) globalThis.caches?.delete(old).catch(() => {});
  const out = new Array(ADAFACE_PIECES);
  let next = 0, got = 0;
  const worker = async () => { while (next < ADAFACE_PIECES) { const i = next++; out[i] = await getFile(`models/adaface/${String(i).padStart(2, "0")}`, i, store, n => { got += n; onProgress(Math.min(1, got / ADAFACE_BYTES)); }); } };
  await Promise.all([worker(), worker(), worker(), worker()]);
  const buf = await new Blob(out).arrayBuffer();
  const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", buf))].map(b => b.toString(16).padStart(2, "0")).join("");
  if (hash !== ADAFACE_SHA256) { await globalThis.caches?.delete(CACHE); throw new Error("The downloaded face model is damaged. Try again."); }
  return buf;
}
export async function loadModels(onProgress = () => {}) {
  const file = adaface ? null : download(onProgress);
  file?.catch(() => {});                         // reported below, after the engine has started
  yunet ??= await ort.InferenceSession.create(await getFile(YUNET, 1), { executionProviders: ["wasm"] });
  if (!adaface) {
    const buf = await file;
    if (navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null))
      adaface = await ort.InferenceSession.create(buf.slice(0), { executionProviders: ["webgpu", "wasm"] }).catch(() => null);
    adaface ??= await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  }
}

const canvas = (w, h) => { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; };
const ctxOf = c => c.getContext("2d", { willReadFrequently: true });
function toTensor(rgba, w, h, f) {            // BGR, planar
  const n = w * h, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { x[i] = f(rgba[4 * i + 2]); x[n + i] = f(rgba[4 * i + 1]); x[2 * n + i] = f(rgba[4 * i]); }
  return new ort.Tensor("float32", x, [1, 3, h, w]);
}
export const iou = (a, b) => {
  const i = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i || 1);
};

// ---- faces -------------------------------------------------------------------------------------------------------
const box640 = canvas(640, 640), box112 = canvas(112, 112);
export async function detect(frame) {
  const k = 640 / Math.max(frame.width, frame.height), g = ctxOf(box640);
  g.fillStyle = "#000"; g.fillRect(0, 0, 640, 640); g.drawImage(frame, 0, 0, frame.width * k, frame.height * k);
  const o = await yunet.run({ input: toTensor(g.getImageData(0, 0, 640, 640).data, 640, 640, v => v) });
  const found = [];
  for (const s of [8, 16, 32]) {
    const [cls, obj, bb, kp] = ["cls", "obj", "bbox", "kps"].map(n => o[`${n}_${s}`].data), n = 640 / s;
    for (let i = 0; i < n * n; i++) {
      const sc = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (sc < RULE.detScore) continue;
      const c = i % n, r = Math.floor(i / n), cx = (c + bb[4 * i]) * s, cy = (r + bb[4 * i + 1]) * s;
      const w = Math.exp(bb[4 * i + 2]) * s, h = Math.exp(bb[4 * i + 3]) * s;
      const marks = [0, 1, 2, 3, 4].map(j => [(kp[10 * i + 2 * j] + c) * s / k, (kp[10 * i + 2 * j + 1] + r) * s / k]);
      found.push({ score: sc, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2].map(v => v / k), marks });
    }
  }
  found.sort((a, b) => b.score - a.score);
  return found.filter((f, i) => !found.slice(0, i).some(g => !g.dropped && iou(f.box, g.box) > 0.3 && (f.dropped = true)));
}
export function pose([re, le, nose, rm, lm]) {   // angles in degrees from the five landmarks, roll removed
  const roll = Math.atan2(le[1] - re[1], le[0] - re[0]), c = Math.cos(-roll), s = Math.sin(-roll);
  const [L, N, R, M] = [le, nose, rm, lm].map(p => [c * (p[0] - re[0]) - s * (p[1] - re[1]), s * (p[0] - re[0]) + c * (p[1] - re[1])]);
  const dr = Math.abs(N[0]), dl = Math.abs(L[0] - N[0]), asin = v => Math.asin(Math.max(-1, Math.min(1, v))) * 180 / Math.PI;
  const yaw = asin(1.25 * (dr - dl) / Math.max(1e-6, dr + dl)), eye = L[1] / 2, span = (R[1] + M[1]) / 2 - eye;
  return [yaw, span <= 1e-6 ? 90 : asin(2.2 * ((N[1] - eye) / span - 0.55))];
}
const REF = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
export function align(frame, m) {               // least-squares similarity transform onto the standard 112x112 face
  const mean = p => [0, 1].map(i => p.reduce((s, q) => s + q[i], 0) / 5), a = mean(m), b = mean(REF);
  let p = 0, q = 0, d = 0;
  for (let i = 0; i < 5; i++) {
    const x = m[i][0] - a[0], y = m[i][1] - a[1], u = REF[i][0] - b[0], v = REF[i][1] - b[1];
    p += x * u + y * v; q += x * v - y * u; d += x * x + y * y;
  }
  p /= d; q /= d;
  const g = ctxOf(box112);
  g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#000"; g.fillRect(0, 0, 112, 112);
  g.setTransform(p, q, -q, p, b[0] - p * a[0] + q * a[1], b[1] - q * a[0] - p * a[1]);
  g.drawImage(frame, 0, 0); g.setTransform(1, 0, 0, 1, 0, 0);
  return g.getImageData(0, 0, 112, 112).data;
}
export function sharpness(px) {                 // variance of the Laplacian on the centre of the aligned face -> 0-100
  const y = new Float32Array(112 * 112); let n = 0, s = 0, s2 = 0;
  for (let i = 0; i < y.length; i++) y[i] = 0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2];
  for (let r = 17; r < 99; r++) for (let c = 21; c < 91; c++) {
    const i = r * 112 + c, l = y[i - 1] + y[i + 1] + y[i - 112] + y[i + 112] - 4 * y[i]; n++; s += l; s2 += l * l;
  }
  return 100 * (1 - Math.exp(-(s2 / n - (s / n) ** 2) / 120));
}
export async function embed(aligned) {
  const o = await adaface.run({ [adaface.inputNames[0]]: toTensor(aligned, 112, 112, v => (v - 127.5) / 127.5) });
  return unit(Array.from(o[adaface.outputNames[0]].data));
}

// ---- one video ---------------------------------------------------------------------------------------------------
const once = (v, ok) => new Promise((res, rej) => {
  const t = setTimeout(() => rej(new Error("The browser stopped responding while reading this video.")), 20000);
  v.addEventListener(ok, () => { clearTimeout(t); res(); }, { once: true });
  v.addEventListener("error", () => { clearTimeout(t); rej(new Error("This browser cannot play the video. Convert it to MP4 (H.264) and try again.")); }, { once: true });
});
export async function analyse(url, videoIndex, onProgress = () => {}) {
  const v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto";
  const ready = once(v, "loadeddata"); v.src = url; await ready;
  if (!v.videoWidth || !isFinite(v.duration)) throw new Error("This browser cannot read the video. Convert it to MP4 (H.264) and try again.");
  const step = Math.max(1 / RULE.fps, v.duration / RULE.maxSamples), n = Math.max(1, Math.floor(v.duration / step));
  const frame = canvas(v.videoWidth, v.videoHeight), g = ctxOf(frame);
  let tracks = [], seen = 0;
  for (let i = 0; i < n; i++) {
    const t = Math.min(i * step + 0.01, Math.max(0, v.duration - 0.05)), done = once(v, "seeked");
    v.currentTime = t; await done;
    if (Math.abs(v.currentTime - t) > 1) throw new Error("This video cannot be searched by time. Convert it to MP4 (H.264) and try again.");
    g.drawImage(v, 0, 0);
    for (const f of await detect(frame)) {
      seen++;
      const [l, r] = f.marks, eyes = Math.hypot(l[0] - r[0], l[1] - r[1]), ang = Math.hypot(...pose(f.marks));
      if (eyes < RULE.minEyes || ang > RULE.maxPose) continue;
      if (f.box[0] <= 2 || f.box[1] <= 2 || f.box[2] >= frame.width - 3 || f.box[3] >= frame.height - 3) continue;
      const a = align(frame, f.marks), sharp = sharpness(a);
      if (sharp < RULE.minSharp) continue;
      const vec = await embed(a);
      const q = 0.3 * sharp + 0.3 * 100 * Math.exp(-((ang / 45) ** 2)) + 0.25 * Math.min(100, eyes / 0.6) + 0.15 * 100 * f.score;
      const face = { t, box: f.box, vec, q, cloth: clothing(frame, f.box) };
      const view = q * lighting(a);                 // which frame a person would pick: also well lit
      // same place in the next frames AND still the same face (so a cut to another person starts a new track)
      let best = null, bestCos = 0.4;
      for (const k of tracks) {
        const z = k.faces.at(-1);
        if (z.t === t || t - z.t > 2.5 * step || iou(z.box, f.box) < 0.1) continue;
        const c = dot(z.vec, vec); if (c > bestCos) { best = k; bestCos = c; }
      }
      if (!best) tracks.push(best = { faces: [], view: -1 });
      best.faces.push(face);
      if (view > best.view) { best.view = view; best.seek = t; best.box = f.box; best.thumb = thumb(frame, f.box); best.wide = wideView(frame, f.box); }
    }
    onProgress((i + 1) / n);
  }
  v.removeAttribute("src"); v.load();
  return { people: mergeTracks(tracks, videoIndex), seen, duration: v.duration };
}
function thumb(frame, [x0, y0, x1, y1]) {
  const m = 0.45 * Math.max(x1 - x0, y1 - y0), s = Math.max(x1 - x0, y1 - y0) + 2 * m, c = canvas(240, 240);
  c.getContext("2d").drawImage(frame, (x0 + x1 - s) / 2, (y0 + y1 - s) / 2, s, s, 0, 0, 240, 240);
  return c.toDataURL("image/jpeg", 0.9);
}
export function template(faces) {               // quality-weighted mean of the five best faces
  const top = [...faces].sort((a, b) => b.q - a.q).slice(0, RULE.topFaces), out = new Array(top[0].vec.length).fill(0);
  for (const f of top) for (let i = 0; i < out.length; i++) out[i] += f.vec[i] * f.q;
  return unit(out);
}
const lighting = px => {                         // 1 = well lit face, towards 0 = very dark or washed out
  let m = 0, n = 0;
  for (let y = 30; y < 100; y++) for (let x = 25; x < 87; x++) { const i = 4 * (y * 112 + x); m += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2]; n++; }
  return Math.exp(-(((m / n - 135) / 70) ** 2));
};
function wideView(frame, [x0, y0, x1, y1]) {     // the person, not only the face: head to about the waist or lower
  const w = x1 - x0, h = y1 - y0, X = Math.max(0, x0 - 1.8 * w), Y = Math.max(0, y0 - 0.9 * h);
  const W = Math.min(frame.width, x1 + 1.8 * w) - X, H = Math.min(frame.height, y1 + 3.6 * h) - Y, k = Math.min(2, 720 / Math.max(W, H));
  const c = canvas(Math.round(W * k), Math.round(H * k));
  c.getContext("2d").drawImage(frame, X, Y, W, H, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.92);
}
const box16 = canvas(16, 16);
function clothing(frame, [x0, y0, x1, y1]) {     // colour (Lab a, b) of the clothes just below the face, or null if out of view
  const w = x1 - x0, h = y1 - y0, cx = (x0 + x1) / 2, X = Math.max(0, cx - 0.8 * w), Y = y1 + 0.25 * h;
  const W = Math.min(frame.width, cx + 0.8 * w) - X, H = Math.min(frame.height, y1 + 1.25 * h) - Y;
  if (H < 0.4 * h) return null;
  const g = ctxOf(box16); g.drawImage(frame, X, Y, W, H, 0, 0, 16, 16);
  const d = g.getImageData(0, 0, 16, 16).data;
  const [R, G, B] = [0, 1, 2].map(c => median(Array.from({ length: 256 }, (_, i) => d[4 * i + c])) / 255).map(v => v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92);
  const f = v => v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116;
  const fx = f((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.9505), fy = f(0.2126 * R + 0.7152 * G + 0.0722 * B), fz = f((0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.089);
  return [500 * (fx - fy), 200 * (fy - fz)];
}
const median = v => v.sort((a, b) => a - b)[v.length >> 1];
// A "piece" is one unbroken appearance. Front view and looking down can average out to different faces, so pieces are also
// compared frame by frame: the three best frame pairs must agree and the clothing colour must match.
export function samePerson(a, b) {
  if (score(dot(a.vec, b.vec)) >= RULE.joinMin) return true;
  if (!a.cloth || !b.cloth || Math.hypot(a.cloth[0] - b.cloth[0], a.cloth[1] - b.cloth[1]) > RULE.clothes) return false;
  const top = [];
  for (const x of a.faces) for (const y of b.faces) top.push(dot(x.vec, y.vec));
  if (top.length < 3) return false;
  top.sort((x, y) => y - x);
  return (top[0] + top[1] + top[2]) / 3 >= RULE.frameCos;
}
// one person leaves and returns, or turns away and back: join pieces that match and are never on screen together
export function mergeTracks(tracks, video) {
  const pieces = tracks.map(k => {
    const c = k.faces.map(f => f.cloth).filter(Boolean);
    return { ...k, vec: template(k.faces), cloth: c.length ? [median(c.map(v => v[0])), median(c.map(v => v[1]))] : null };
  });
  const pairs = [];
  for (let i = 0; i < pieces.length; i++) for (let j = i + 1; j < pieces.length; j++)
    if (samePerson(pieces[i], pieces[j])) pairs.push([dot(pieces[i].vec, pieces[j].vec), pieces[i], pieces[j]]);
  let people = pieces.map(p => [p]);
  for (const [, a, b] of pairs.sort((x, y) => y[0] - x[0])) {
    const A = people.find(g => g.includes(a)), B = people.find(g => g.includes(b));
    if (A === B) continue;
    const times = new Set(A.flatMap(p => p.faces.map(f => f.t)));
    if (B.some(p => p.faces.some(f => times.has(f.t)))) continue;
    A.push(...B); people = people.filter(g => g !== B);
  }
  return people.map(g => {
    const best = g.reduce((x, y) => y.view > x.view ? y : x), t = g.flatMap(p => p.faces.map(f => f.t)).sort((x, y) => x - y);
    return { video, pieces: g, view: best.view, seek: best.seek, box: best.box, thumb: best.thumb, wide: best.wide, count: t.length, first: t[0], last: t.at(-1) };
  }).filter(p => p.count >= 2);                  // one lone frame is too little evidence
}

// ---- across videos: the same rule as crossmatch/match.py, face only ----------------------------------------------
export function matchPeople(people) {
  const n = people.length, S = people.map(a => people.map(b => a.video === b.video ? -1
    : Math.max(...a.pieces.flatMap(p => b.pieces.map(q => score(dot(p.vec, q.vec)))))));   // best appearance against best appearance
  const agree = (x, y) => S[x][y] >= RULE.joinMin || people[x].pieces.some(p => people[y].pieces.some(q => samePerson(p, q)));
  const links = [];
  const best = (i, v) => { let k = -1; for (let j = 0; j < n; j++) if (people[j].video === v && (k < 0 || S[i][j] > S[i][k])) k = j; return k; };
  for (let i = 0; i < n; i++) for (const v of new Set(people.map(p => p.video))) {
    if (v <= people[i].video) continue;
    const j = best(i, v);
    if (S[i][j] >= RULE.faceMin && best(j, people[i].video) === i) links.push({ a: i, b: j, s: S[i][j] });   // mutual best
  }
  let groups = people.map((_, i) => ({ m: [i], s: [] }));
  for (const l of links.sort((x, y) => y.s - x.s)) {
    const A = groups.find(g => g.m.includes(l.a)), B = groups.find(g => g.m.includes(l.b));
    if (A === B) { A.s.push(l.s); continue; }
    if (!A.m.every(x => B.m.every(y => people[x].video === people[y].video || agree(x, y)))) continue;   // no chaining
    A.m.push(...B.m); A.s.push(...B.s, l.s); groups = groups.filter(g => g !== B);
  }
  // a leftover appearance that links strongly to someone in a group, and is never on screen with that group's person, is them too
  const times = i => people[i].pieces.flatMap(p => p.faces.map(f => f.t));
  for (const lone of groups.filter(g => g.m.length === 1)) {
    const [i] = lone.m, together = g => g.m.some(j => people[j].video === people[i].video && times(j).some(t => times(i).includes(t)));
    const fit = groups.filter(g => g.s.length && !together(g)).map(g => [Math.max(...g.m.map(j => S[i][j])), g]).sort((a, b) => b[0] - a[0])[0];
    if (fit && fit[0] >= RULE.faceMin) { fit[1].m.push(i); fit[1].s.push(fit[0]); groups = groups.filter(g => g !== lone); }
  }
  return groups.filter(g => new Set(g.m.map(i => people[i].video)).size > 1)
    .map(g => ({ members: g.m.sort((a, b) => people[a].video - people[b].video || people[a].first - people[b].first), videos: new Set(g.m.map(i => people[i].video)).size,
      best: g.m.reduce((x, y) => people[y].view > people[x].view ? y : x), min: Math.min(...g.s), max: Math.max(...g.s) }))
    .sort((a, b) => b.videos - a.videos || b.max - a.max);
}
