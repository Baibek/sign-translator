import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { referenceShapes, rankLetters, matchTarget, mirrorHand, normalizeHand, userShape, shapeDistance } from "../public/trainer.js";

const DIR = new URL("../public/signs/ru/", import.meta.url);
const index = JSON.parse(fs.readFileSync(new URL("index.json", DIR))).words;
const letters = Object.keys(index).filter((k) => [...k].length === 1 && k !== k.toLowerCase());
const refs = Object.fromEntries(letters.map((l) => [l, referenceShapes(JSON.parse(fs.readFileSync(new URL(`${index[l]}.json`, DIR))))]));

// deterministic noise ≈ a different person's hand
let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5);
const jitter = (h, a) => h.map(([x, y, z]) => [x + rnd() * a, y + rnd() * a, z + rnd() * a]);

test("dictionary has the 33 Russian dactyl letters with hold-phase shapes", () => {
  assert.equal(letters.length, 33);
  for (const l of letters) assert.ok(refs[l].length >= 5, l);
});

test("normalization is translation/scale invariant", () => {
  const h = refs["А"][0];
  const moved = h.map(([x, y, z]) => [x * 3 + 5, y * 3 - 2, z * 3]);
  assert.ok(shapeDistance(normalizeHand(moved), normalizeHand(h)) < 1e-9);
});

test("each letter's own shape is accepted, with noise and with the other hand", () => {
  let ok = 0;
  for (const l of letters) {
    const own = refs[l][Math.floor(refs[l].length / 2)];
    const noisy = jitter(own, 0.12);
    if (matchTarget(noisy, refs, l).ok && matchTarget(mirrorHand(noisy), refs, l).ok) ok++;
  }
  assert.ok(ok >= 31, `accepted ${ok}/33`);
});

test("a clearly different letter is rejected", () => {
  // А (fist) shown while the card asks for В (flat hand) and Ж
  const fist = refs["А"][0];
  assert.equal(matchTarget(fist, refs, "В").ok, false);
  assert.equal(matchTarget(fist, refs, "Ж").ok, false);
  assert.equal(rankLetters(fist, refs)[0].letter, "А");
});

test("userShape converts MediaPipe landmarks with the frame aspect", () => {
  const lm = refs["О"][0].map(([x, y, z]) => ({ x: (x * 0.1 + 0.5) / (4 / 3), y: y * 0.1 + 0.5, z: (z * 0.1) / (4 / 3) }));
  assert.equal(rankLetters(userShape(lm, 4 / 3), refs)[0].letter, "О");
});
