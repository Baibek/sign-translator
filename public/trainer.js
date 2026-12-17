// Fingerspelling trainer: compares the user's hand shape with reference letters from the built-in
// RSL dictionary (Slovo dataset). Pure functions, testable in Node.

import { dropRestingHands } from "./signer.js";

/** Normalize 21 points: wrist at origin, scaled by palm length (wrist → middle knuckle); orientation kept. */
export function normalizeHand(pts) {
  const w = pts[0], m = pts[9];
  const s = Math.hypot(m[0] - w[0], m[1] - w[1]) || 1e-6;
  return pts.map((q) => [(q[0] - w[0]) / s, (q[1] - w[1]) / s, ((q[2] || 0) - (w[2] || 0)) / s * 0.5]);
}

/** Mirror a normalized hand left↔right (for the other hand). */
export const mirrorHand = (h) => h.map(([x, y, z]) => [-x, y, z]);

/** Mean distance between two normalized hands (palm units), wrist excluded. */
export function shapeDistance(a, b) {
  let t = 0;
  for (let i = 1; i < 21; i++) t += Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1], a[i][2] - b[i][2]);
  return t / 20;
}

/**
 * Reference shapes of one dictionary sign file ({aspect, frames:[[ [slot, x,y,z ×21] ]]}):
 * the signing hand's normalized shape in the hold phase (middle of the clip).
 */
export function referenceShapes(data) {
  const va = data.aspect || 9 / 16;
  const frames = data.frames.map((hands) => hands.map(([slot, ...flat]) => ({
    slot,
    pts: Array.from({ length: 21 }, (_, k) => [(flat[k * 3] / 1000) * va, flat[k * 3 + 1] / 1000, (flat[k * 3 + 2] / 1000) * va]),
  })));
  dropRestingHands(frames);
  const n = frames.length;
  const hold = frames.slice(Math.floor(n * 0.35), Math.ceil(n * 0.75));
  return hold.map((f) => f[0]).filter(Boolean).map((h) => normalizeHand(h.pts));
}

/** User hand from a MediaPipe result landmark list (normalized image coords) → normalized shape. */
export function userShape(landmarks, aspect) {
  return normalizeHand(landmarks.map((p) => [p.x * aspect, p.y, (p.z || 0) * aspect]));
}

/**
 * Score the user's shape against every letter. Both hands are accepted (the shape is also tried mirrored).
 * @param {number[][]} shape normalized user hand
 * @param {Record<string, number[][][]>} refs letter → reference shapes
 * @returns {{letter:string, dist:number}[]} sorted, best first
 */
export function rankLetters(shape, refs) {
  const mirrored = mirrorHand(shape);
  const out = [];
  for (const [letter, list] of Object.entries(refs)) {
    let best = Infinity;
    for (const r of list) best = Math.min(best, shapeDistance(shape, r), shapeDistance(mirrored, r));
    out.push({ letter, dist: best });
  }
  return out.sort((a, b) => a.dist - b.dist);
}

export const MATCH = { maxDist: 0.45, maxRank: 3 };

/**
 * Does the shape count as the target letter? Close enough to it, and it is among the nearest letters
 * (lenient on purpose: some letters differ only by movement, e.g. Е/Ё, Ш/Щ).
 */
export function matchTarget(shape, refs, target, { maxDist = MATCH.maxDist, maxRank = MATCH.maxRank } = {}) {
  const ranked = rankLetters(shape, refs);
  const rank = ranked.findIndex((r) => r.letter === target);
  const dist = rank >= 0 ? ranked[rank].dist : Infinity;
  return { ok: rank >= 0 && rank < maxRank && dist <= maxDist, dist, rank, best: ranked[0] };
}

/** Closeness 0..1 for a progress meter: full at a very close shape, empty at ~2× the accept distance. */
export const closeness = (dist, maxDist = MATCH.maxDist) => Math.max(0, Math.min(1, (maxDist * 2 - dist) / (maxDist * 1.6)));

// Letters that need a movement in RSL; the trainer checks only the hand shape and shows a tip.
export const MOVING = new Set(["Д", "З", "Й", "Ё", "Щ", "Ц", "Ъ", "К"]);
