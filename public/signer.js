// Text → sign: turns text into a sequence of gestures and animates them as a drawn hand.
// Recorded gestures (from «Жаттығу») are used first; other words are fingerspelled with the
// built-in dactyl alphabet (dactyl.js). planSigns() is pure (testable in Node).

import { LANDMARKS, SLOT_SIZE } from "./recognizer.js";
import { hasDactyl, dactylKey, letterFrames } from "./dactyl.js";

// MediaPipe hand skeleton (pairs of landmark indices)
export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const PALM = [0, 1, 5, 9, 13, 17];

const WRIST_POS_WEIGHT = 2; // must match recognizer.js

const norm = (s) => s.toLocaleLowerCase("ru").replace(/ё/g, "е").trim();

/** Split text into words (letters, digits, hyphen) in any Cyrillic/Latin script. */
export function tokenize(text) {
  return String(text).match(/[\p{L}\p{N}]+(?:-[\p{L}\p{N}]+)*/gu) || [];
}

/**
 * Plan how to show `text`.
 * Recorded labels match first (multi-word labels greedily, longest first), then the built-in word dictionary
 * (with a simple inflection fallback). Other words are fingerspelled:
 * a recorded letter if there is one, else the built-in dactyl shape. Characters with neither are "missing".
 * @returns {{type:"sign"|"letter"|"missing", source?:"recorded"|"dictionary"|"builtin", label?:string, text:string, word?:string}[]}
 */
// Simple Russian inflection fallback: "дела" → "дело", "маме" → "мама" (only used for the built-in dictionary)
const ENDINGS = ["ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ах", "ях", "ам", "ям", "ом", "ем", "ой", "ей", "ую", "юю",
  "ые", "ие", "ых", "их", "ов", "ев", "ть", "а", "я", "у", "ю", "ы", "и", "е", "о", "ь"];
const BASE_ENDINGS = ["", "а", "я", "о", "е", "ь", "ть", "ый", "ий", "ой"];
export function wordCandidates(word) {
  const w = norm(word);
  const out = [w];
  if (w.length < 4) return out;
  for (const e of ENDINGS) {
    if (!w.endsWith(e) || w.length - e.length < 3) continue;
    const stem = w.slice(0, -e.length);
    for (const b of BASE_ENDINGS) out.push(stem + b);
  }
  return [...new Set(out)];
}

export function planSigns(text, labels, { builtin = true, dictionary = [] } = {}) {
  const byKey = new Map();
  let maxWords = 1;
  for (const label of labels) {
    const key = tokenize(label).map(norm).join(" ");
    if (!key) continue;
    if (!byKey.has(key)) byKey.set(key, label);
    maxWords = Math.max(maxWords, key.split(" ").length);
  }
  const dict = new Map();
  const dictLetters = new Map(); // fingerspelling letters recorded in the dictionary ("А", "Б", …)
  let dictMaxWords = 1;
  for (const w of dictionary) {
    if ([...w].length === 1 && w !== w.toLocaleLowerCase("ru")) {
      dictLetters.set(norm(w), w);
      continue;
    }
    const key = tokenize(w).map(norm).join(" ");
    if (!key || dict.has(key)) continue;
    dict.set(key, w);
    dictMaxWords = Math.max(dictMaxWords, key.split(" ").length);
  }
  const words = tokenize(text);
  const keys = words.map(norm);
  const plan = [];
  const dictMatch = (i) => {
    for (let n = Math.min(dictMaxWords, words.length - i); n >= 1; n--) {
      const key = keys.slice(i, i + n).join(" ");
      if (dict.has(key)) return { n, label: dict.get(key) };
    }
    for (const c of wordCandidates(words[i])) if (dict.has(c)) return { n: 1, label: dict.get(c) };
    return null;
  };
  for (let i = 0; i < words.length; ) {
    let matched = false;
    for (let n = Math.min(maxWords, words.length - i); n >= 1; n--) {
      const key = keys.slice(i, i + n).join(" ");
      if (byKey.has(key)) {
        plan.push({ type: "sign", source: "recorded", label: byKey.get(key), text: words.slice(i, i + n).join(" ") });
        i += n;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    const dm = dictMatch(i);
    if (dm) {
      plan.push({ type: "sign", source: "dictionary", label: dm.label, text: words.slice(i, i + dm.n).join(" ") });
      i += dm.n;
      continue;
    }
    const word = words[i];
    const letters = [...word.toLocaleLowerCase("ru")];
    const canSpell = letters.every((ch) => byKey.has(norm(ch)) || dictLetters.has(norm(ch)) || (builtin && hasDactyl(ch)));
    if (letters.length && canSpell) {
      for (const ch of letters) {
        if (byKey.has(norm(ch))) plan.push({ type: "letter", source: "recorded", label: byKey.get(norm(ch)), text: ch, word });
        else if (dictLetters.has(norm(ch))) plan.push({ type: "letter", source: "dictionary", label: dictLetters.get(norm(ch)), text: ch, word });
        else plan.push({ type: "letter", source: "builtin", text: ch, word });
      }
    } else {
      plan.push({ type: "missing", text: word });
    }
    i++;
  }
  return plan;
}

/** Rebuild drawable hands (0..1 canvas coords, with depth) from one recorded feature frame. */
export function framePoints(f, { scale = 0.14, mirror = true } = {}) {
  const hands = [];
  for (let slot = 0; slot < 2; slot++) {
    const base = slot * SLOT_SIZE;
    if (!f[base + 65]) continue;
    const wx = f[base + 63] / WRIST_POS_WEIGHT + 0.5;
    const wy = f[base + 64] / WRIST_POS_WEIGHT + 0.5;
    const pts = [];
    for (let j = 0; j < LANDMARKS; j++) {
      let x = wx + f[base + j * 3] * scale;
      const y = wy + f[base + j * 3 + 1] * scale;
      if (mirror) x = 1 - x; // match the mirrored camera preview
      pts.push([x, y, -f[base + j * 3 + 2] * scale]); // MediaPipe z: smaller = closer to camera
    }
    hands.push({ slot, pts });
  }
  return hands;
}

/**
 * Recordings often catch the signer's second hand resting at the bottom edge, or a far-away false detection.
 * Drop a hand slot that is rarely visible, much smaller, or idle near the bottom while the other hand signs.
 */
export function dropRestingHands(frames) {
  const stat = {};
  for (const s of [0, 1]) {
    const seen = frames.map((f) => f.find((h) => h.slot === s)).filter(Boolean);
    if (!seen.length) continue;
    const palm = seen.reduce((a, h) => a + Math.hypot(h.pts[9][0] - h.pts[0][0], h.pts[9][1] - h.pts[0][1]), 0) / seen.length;
    const y = seen.reduce((a, h) => a + h.pts[0][1], 0) / seen.length;
    let move = 0;
    for (let k = 1; k < seen.length; k++) move += Math.hypot(seen[k].pts[0][0] - seen[k - 1].pts[0][0], seen[k].pts[0][1] - seen[k - 1].pts[0][1]);
    stat[s] = { presence: seen.length / frames.length, palm, y, move: move / palm };
  }
  if (!stat[0] || !stat[1]) return frames;
  // rules in priority order; each is checked both ways
  const rules = [
    (a, b) => a.presence < 0.6 && b.presence >= 0.85, // rarely tracked
    (a, b) => a.y > b.y + 0.15 && a.move <= b.move * 1.5, // hanging lower and not more active: resting hand
    (a, b) => a.y > 0.78 && a.move < b.move * 0.35, // idle at the bottom edge
    (a, b) => a.palm < b.palm * 0.5, // far-away false detection
  ];
  let victim = null;
  for (const rule of rules) {
    if (rule(stat[0], stat[1])) { victim = 0; break; }
    if (rule(stat[1], stat[0])) { victim = 1; break; }
  }
  if (victim !== null) for (let i = 0; i < frames.length; i++) frames[i] = frames[i].filter((h) => h.slot !== victim);
  return frames;
}

/**
 * Decode a dictionary sign file ({aspect, frames:[[ [slot, x,y,z ×21] ]]}, coords ×1000 in video space)
 * into canvas-normalized hands. The whole clip is fitted into the canvas with one scale so motion is kept.
 */
export function decodeDictionarySign(data, canvasAspect = 1.6, { palmSize = 0.2, mirror = false, palmFrame = false, centerY = null } = {}) {
  const va = data.aspect || 9 / 16; // video width / height
  const frames = data.frames.map((hands) => hands.map(([slot, ...flat]) => {
    const pts = [];
    for (let k = 0; k < 21; k++) pts.push([(flat[k * 3] / 1000) * va, flat[k * 3 + 1] / 1000, -(flat[k * 3 + 2] / 1000) * va]);
    return { slot, pts };
  }));
  dropRestingHands(frames);
  // bounding box (in video-height units) and typical palm size
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, palm = 0, np = 0;
  for (const f of frames) for (const h of f) {
    for (const [x, y] of h.pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    palm += Math.hypot(h.pts[9][0] - h.pts[0][0], h.pts[9][1] - h.pts[0][1]); np++;
  }
  if (!np) return [];
  palm /= np;
  // Fit the whole clip with one scale when the motion range allows a readable hand size; otherwise keep the
  // hand readable (palm ≈ 22% of the height) and let the view follow the hands smoothly.
  const sFit = Math.min((canvasAspect * 0.8) / Math.max(x1 - x0, 1e-3), 0.72 / Math.max(y1 - y0, 1e-3));
  const sHand = palmSize / Math.max(palm, 1e-3);
  const s = Math.min(sFit, sHand * 1.3);
  const slots = new Set(frames.flatMap((f) => f.map((h) => h.slot)));
  // follow only one-handed signs: for two hands the distance between them is part of the sign
  // palmFrame (3D hands): one-handed signs are framed by the palm, since finger landmarks can be stretched
  const follow = slots.size === 1 && (palmFrame || sFit < sHand * 0.75);
  const scale = follow ? sHand : s;
  const gx = (x0 + x1) / 2, gy = (y0 + y1) / 2;
  const centroid = frames.map((f) => { // centre of the frame's hand bounding box
    let ax = Infinity, ay = Infinity, bx = -Infinity, by = -Infinity;
    for (const h of f) for (const [j, [px, py]] of h.pts.entries()) {
      if (palmFrame && ![0, 5, 9, 13, 17].includes(j)) continue; // palm points only
      ax = Math.min(ax, px); bx = Math.max(bx, px); ay = Math.min(ay, py); by = Math.max(by, py);
    }
    return ax < Infinity ? [(ax + bx) / 2, (ay + by) / 2] : null;
  });
  const centers = centroid.map((c, i) => {
    if (!follow) return [gx, gy];
    let x = 0, y = 0, n = 0;
    for (let j = Math.max(0, i - 4); j <= Math.min(centroid.length - 1, i + 4); j++) if (centroid[j]) { x += centroid[j][0]; y += centroid[j][1]; n++; }
    if (!n) return [gx, gy];
    // keep some of the real motion: blend the smoothed centroid with the global centre
    return [gx + (x / n - gx) * 0.85, gy + (y / n - gy) * 0.85];
  });
  return frames.map((f, i) => f.map((h) => ({
    slot: h.slot,
    pts: h.pts.map(([x, y, z]) => {
      const nx = ((x - centers[i][0]) * scale) / canvasAspect;
      return [0.5 + (mirror ? -nx : nx), (centerY ?? (follow && palmFrame ? 0.6 : 0.46)) + (y - centers[i][1]) * scale, z * scale];
    }),
  })));
}

/**
 * Build player clips from a plan. `getFrames(label)` returns a recorded feature sequence or null;
 * `getDictionary(label)` returns decoded dictionary frames (decodeDictionarySign) or null.
 */
export function buildClips(plan, getFrames, { aspect = 1.6, getDictionary = () => null } = {}) {
  const clips = [];
  plan.forEach((p, i) => {
    if (p.type === "missing") return;
    const caption = p.type === "letter" ? p.text.toLocaleUpperCase("ru") : p.text;
    if (p.source === "builtin") {
      clips.push({ i, frames: letterFrames(dactylKey(p.text), 16, { aspect }), caption, ms: 650, builtin: true });
      return;
    }
    if (p.source === "dictionary") {
      const frames = getDictionary(p.label);
      if (frames && frames.length) clips.push({ i, frames, caption, ms: p.type === "letter" ? 800 : 1500, dictionary: true });
      return;
    }
    const seq = getFrames(p.label);
    if (!seq || !seq.length) return;
    clips.push({ i, frames: seq.map((f) => framePoints(f)), caption, ms: p.type === "letter" ? 700 : 1400 });
  });
  return clips;
}

function lerpHands(a, b, t) {
  return b.map((hb) => {
    const ha = a.find((h) => h.slot === hb.slot);
    if (!ha) return hb;
    return { slot: hb.slot, pts: hb.pts.map((p, j) => p.map((v, k) => ha.pts[j][k] + (v - ha.pts[j][k]) * t)) };
  });
}

/** Animates clips on a canvas, drawing a filled, shaded hand. */
export class SignPlayer {
  constructor(canvas, { colors } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.colors = colors || (() => ({ bg: "#eef0f4", skin: "#e8b48f", skinDark: "#b97d57", line: "#7a4a2c", text: "#16181d", muted: "#5d6573" }));
    this.raf = 0;
    this.playing = false;
    this.last = null;
  }

  get aspect() {
    return this.canvas.width / this.canvas.height;
  }

  /**
   * @param {{frames:{slot:number,pts:number[][]}[][], caption:string, ms:number}[]} clips
   * @param {{speed?:number, onClip?:(index:number)=>void}} opts  onClip(-1) when finished
   */
  play(clips, { speed = 1, onClip = () => {} } = {}) {
    this.stop();
    if (!clips.length) return;
    this.playing = true;
    const blend = 160 / speed; // smooth hand transition into each clip
    const gap = 120 / speed;
    let idx = 0;
    let start = performance.now();
    let from = this.last;
    onClip(0);
    const tick = (now) => {
      if (!this.playing) return;
      const clip = clips[idx];
      const dur = clip.ms / speed;
      const t = Math.max(0, now - start); // rAF time can be slightly before start
      if (t >= dur + gap) {
        from = clip.frames[clip.frames.length - 1];
        idx++;
        if (idx >= clips.length) {
          this.playing = false;
          this.drawHands(from, clip.caption, 0.6);
          onClip(-1);
          return;
        }
        start = now;
        onClip(idx);
      } else {
        const p = Math.min(1, t / dur) * (clip.frames.length - 1);
        const i = Math.floor(p);
        let hands = i >= clip.frames.length - 1 ? clip.frames[clip.frames.length - 1] : lerpHands(clip.frames[i], clip.frames[i + 1], p - i);
        if (from && t < blend) hands = lerpHands(from, hands, t / blend);
        this.drawHands(hands, clip.caption, 1);
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  stop() {
    this.playing = false;
    cancelAnimationFrame(this.raf);
  }

  clear(message = "") {
    const { ctx, canvas } = this;
    const c = this.colors();
    this.last = null;
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (message) this.caption(message, c.muted, 0.05);
  }

  caption(text, color, size = 0.08) {
    const { ctx, canvas } = this;
    ctx.fillStyle = color;
    ctx.font = `700 ${Math.round(canvas.height * size)}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(text, canvas.width / 2, canvas.height - canvas.height * 0.04, canvas.width * 0.9);
  }

  drawHands(hands, caption = "", alpha = 1) {
    const { ctx, canvas } = this;
    const c = this.colors();
    const W = canvas.width, H = canvas.height;
    this.last = hands;
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, W, H);
    ctx.globalAlpha = alpha;
    for (const hand of hands) this.drawHand(hand.pts.map(([x, y, z]) => [x * W, y * H, z * H]), c);
    ctx.globalAlpha = 1;
    if (caption) this.caption(caption, c.text);
  }

  drawHand(P, c) {
    const { ctx } = this;
    const palmLen = Math.hypot(P[9][0] - P[0][0], P[9][1] - P[0][1]) || 40;
    const ow = Math.max(1.2, palmLen * 0.018); // outline width
    const skin = c.skin, shade = c.skinDark, line = c.line, light = c.skinLight || "#f6dccd";
    const transparent = (hex) => {
      const m = /^#?([0-9a-f]{6})$/i.exec(String(hex).trim());
      if (!m) return "rgba(235,192,168,0)";
      const n = parseInt(m[1], 16);
      return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},0)`;
    };
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
    const len = (v) => Math.hypot(v[0], v[1]) || 1e-6;
    const unit = (v) => { const l = len(v); return [v[0] / l, v[1] / l]; };

    // capsule from A (radius ra) to B (radius rb), added to the current path
    const capsule = (A, B, ra, rb) => {
      const d = unit(sub(B, A));
      const n = [-d[1], d[0]];
      const an = Math.atan2(n[1], n[0]);
      ctx.moveTo(A[0] + n[0] * ra, A[1] + n[1] * ra);
      ctx.lineTo(B[0] + n[0] * rb, B[1] + n[1] * rb);
      ctx.arc(B[0], B[1], rb, an, an - Math.PI, true);
      ctx.lineTo(A[0] - n[0] * ra, A[1] - n[1] * ra);
      ctx.arc(A[0], A[1], ra, an + Math.PI, an, true);
      ctx.closePath();
    };

    // palm outline: wrist corners, thumb base, knuckles (pushed out a little), smoothed
    const W = P[0];
    const up = unit(sub(P[9], W));
    const acrossV = sub(P[5], P[17]);
    // palm seen from the side looks narrow: keep the projected width (but never a sliver)
    const knuckleSpan = len(acrossV);
    const across = knuckleSpan > palmLen * 0.08 ? unit(acrossV) : [-up[1], up[0]];
    const wristHalf = Math.max(palmLen * 0.13, Math.min(palmLen * 0.36, knuckleSpan * 0.55));
    const out = (k, amt) => { const v = unit(sub(P[k], P[9])); return [P[k][0] + v[0] * amt + up[0] * amt * 0.4, P[k][1] + v[1] * amt + up[1] * amt * 0.4]; };
    const palmPts = [
      [W[0] - across[0] * wristHalf, W[1] - across[1] * wristHalf],
      out(17, palmLen * 0.1),
      [P[13][0] + up[0] * palmLen * 0.06, P[13][1] + up[1] * palmLen * 0.06],
      [P[9][0] + up[0] * palmLen * 0.07, P[9][1] + up[1] * palmLen * 0.07],
      [P[5][0] + up[0] * palmLen * 0.06 + across[0] * palmLen * 0.06, P[5][1] + up[1] * palmLen * 0.06 + across[1] * palmLen * 0.06],
      [(P[2][0] + P[5][0]) / 2 + across[0] * palmLen * 0.05, (P[2][1] + P[5][1]) / 2 + across[1] * palmLen * 0.05],
      [P[1][0] + across[0] * palmLen * 0.12, P[1][1] + across[1] * palmLen * 0.12],
      [W[0] + across[0] * wristHalf, W[1] + across[1] * wristHalf],
    ];
    const smooth = (pts) => {
      const m = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const start = m(pts[pts.length - 1], pts[0]);
      ctx.moveTo(start[0], start[1]);
      pts.forEach((p, i) => { const q = m(p, pts[(i + 1) % pts.length]); ctx.quadraticCurveTo(p[0], p[1], q[0], q[1]); });
      ctx.closePath();
    };
    // forearm (fades out)
    const down = [-up[0], -up[1]];
    const armLen = palmLen * 0.8;
    const fa = ctx.createLinearGradient(W[0], W[1], W[0] + down[0] * armLen, W[1] + down[1] * armLen);
    fa.addColorStop(0, skin);
    fa.addColorStop(1, transparent(skin)); // fade the skin colour itself, not towards grey
    ctx.beginPath();
    ctx.moveTo(W[0] - across[0] * wristHalf * 0.95, W[1] - across[1] * wristHalf * 0.95);
    ctx.lineTo(W[0] + across[0] * wristHalf * 0.95, W[1] + across[1] * wristHalf * 0.95);
    ctx.lineTo(W[0] + across[0] * wristHalf + down[0] * armLen, W[1] + across[1] * wristHalf + down[1] * armLen);
    ctx.lineTo(W[0] - across[0] * wristHalf + down[0] * armLen, W[1] - across[1] * wristHalf + down[1] * armLen);
    ctx.closePath();
    ctx.fillStyle = fa;
    ctx.fill();

    const gradient = (a, b) => {
      const g = ctx.createLinearGradient(a[0], a[1], b[0], b[1]);
      g.addColorStop(0, light);
      g.addColorStop(0.45, skin);
      g.addColorStop(1, shade);
      return g;
    };
    // palm: soft shadow + outline, then shaded fill
    ctx.save();
    ctx.shadowColor = "rgba(40,20,10,0.22)";
    ctx.shadowBlur = palmLen * 0.18;
    ctx.shadowOffsetY = palmLen * 0.05;
    ctx.beginPath(); smooth(palmPts);
    ctx.lineWidth = ow * 2; ctx.strokeStyle = line; ctx.stroke();
    ctx.fillStyle = skin; ctx.fill();
    ctx.restore();
    ctx.beginPath(); smooth(palmPts);
    ctx.fillStyle = gradient([P[5][0], P[5][1]], [W[0] - across[0] * wristHalf, W[1] - across[1] * wristHalf]);
    ctx.fill();
    // palm lines
    ctx.save();
    ctx.globalAlpha = 0.28;
    ctx.strokeStyle = line;
    ctx.lineWidth = ow * 0.9;
    ctx.lineCap = "round";
    const lerp2 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    const heartA = lerp2(P[17], W, 0.22), heartB = lerp2(P[9], P[5], 0.5), heartC = lerp2(heartB, W, 0.18);
    ctx.beginPath(); ctx.moveTo(heartA[0], heartA[1]); ctx.quadraticCurveTo(lerp2(P[13], W, 0.25)[0], lerp2(P[13], W, 0.25)[1], heartC[0], heartC[1]); ctx.stroke();
    const lifeA = lerp2(P[5], P[1], 0.55), lifeB = lerp2(W, P[1], 0.25), lifeC = lerp2(P[9], W, 0.55);
    ctx.beginPath(); ctx.moveTo(lifeA[0], lifeA[1]); ctx.quadraticCurveTo(lifeC[0], lifeC[1], lifeB[0], lifeB[1]); ctx.stroke();
    ctx.restore();

    // fingers: far ones first (larger z = closer to the viewer)
    const RADII = [
      [0.17, 0.15, 0.135, 0.12],   // thumb: CMC, MCP, IP, tip
      [0.118, 0.108, 0.098, 0.09], // index
      [0.124, 0.113, 0.102, 0.093],// middle
      [0.116, 0.105, 0.095, 0.087],// ring
      [0.1, 0.091, 0.083, 0.077],  // little
    ];
    const order = FINGERS.map((f, n) => ({ f, n, z: f.reduce((s, k) => s + P[k][2], 0) / f.length }))
      .sort((a, b) => a.z - b.z);
    for (const { f, n } of order) {
      const r = RADII[n].map((x) => x * palmLen);
      const pts = f.map((k) => [P[k][0], P[k][1]]);
      const curled = f.reduce((s, k) => s + P[k][2], 0) / f.length - P[0][2] > palmLen * 0.25;
      const shape = (grow) => {
        ctx.beginPath();
        for (let i = 0; i < 3; i++) capsule(pts[i], pts[i + 1], r[i] + grow, r[i + 1] + grow);
      };
      // outline (union), then fill
      shape(ow);
      ctx.fillStyle = line;
      ctx.fill("nonzero");
      shape(0);
      ctx.fillStyle = gradient(pts[3], pts[0]);
      ctx.fill("nonzero");
      if (curled) { shape(0); ctx.fillStyle = "rgba(120,60,40,0.12)"; ctx.fill("nonzero"); }
      // highlight along the finger
      ctx.save();
      ctx.globalAlpha = 0.45;
      ctx.strokeStyle = light;
      ctx.lineCap = "round";
      for (let i = 0; i < 3; i++) {
        const d = unit(sub(pts[i + 1], pts[i]));
        const nrm = [-d[1], d[0]];
        const off = r[i + 1] * 0.38;
        ctx.lineWidth = r[i + 1] * 0.45;
        ctx.beginPath();
        ctx.moveTo(pts[i][0] + nrm[0] * off + d[0] * r[i] * 0.4, pts[i][1] + nrm[1] * off + d[1] * r[i] * 0.4);
        ctx.lineTo(pts[i + 1][0] + nrm[0] * off - d[0] * r[i + 1] * 0.4, pts[i + 1][1] + nrm[1] * off - d[1] * r[i + 1] * 0.4);
        ctx.stroke();
      }
      ctx.restore();
      // joint creases (two short lines at each finger joint)
      ctx.save();
      ctx.globalAlpha = 0.4;
      ctx.strokeStyle = line;
      ctx.lineWidth = ow * 0.8;
      ctx.lineCap = "round";
      for (let i = 1; i <= 2; i++) {
        const d = unit(sub(pts[i + 1], pts[i - 1]));
        const nrm = [-d[1], d[0]];
        const rr = r[i] * 0.62;
        for (const k of [-0.12, 0.12]) {
          const cx = pts[i][0] + d[0] * r[i] * k, cy = pts[i][1] + d[1] * r[i] * k;
          ctx.beginPath();
          ctx.moveTo(cx - nrm[0] * rr, cy - nrm[1] * rr);
          ctx.quadraticCurveTo(cx + d[0] * r[i] * 0.15, cy + d[1] * r[i] * 0.15, cx + nrm[0] * rr, cy + nrm[1] * rr);
          ctx.stroke();
        }
      }
      ctx.restore();
    }
  }
}
