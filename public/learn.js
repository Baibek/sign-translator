// Fingerspelling trainer page: flashcards → quiz → spell a word, checked by the webcam.
import { FilesetResolver, HandLandmarker, DrawingUtils } from "./vendor/tasks-vision/vision_bundle.mjs";
import { decodeDictionarySign } from "./signer.js";
import { createSignPlayer } from "./hand3d.js";
import { referenceShapes, userShape, matchTarget, closeness, MOVING } from "./trainer.js";

const $ = (id) => document.getElementById(id);
const WASM_PATH = new URL("./vendor/tasks-vision/wasm", import.meta.url).href;
const MODEL_PATH = new URL("./models/hand_landmarker.task", import.meta.url).href;
const DICT = new URL("./signs/ru/", import.meta.url);
const SAVE_KEY = "ishara.dactyl.v1";
const HOLD_MS = 500;
const SPELL_WORDS = ["МИР", "ДОМ", "МАМА", "СЕМЬЯ", "ДРУГ", "ШКОЛА"];

const LETTERS = [..."АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"];

const state = {
  index: {}, refs: {}, clips: {}, // dictionary
  landmarker: null, stream: null, running: false, lastVideoTime: -1,
  mode: "learn", at: 0, deck: LETTERS, quiz: [], hinted: new Set(), spell: null,
  holdSince: 0, solvedAt: 0, meter: 0,
  done: new Set(load()),
};

// ---------- storage ----------
function load() {
  try { return JSON.parse(localStorage.getItem(SAVE_KEY) || "[]"); } catch { return []; }
}
function save() {
  try { localStorage.setItem(SAVE_KEY, JSON.stringify([...state.done])); } catch { /* private mode */ }
}
function renderProgressLine() {
  const n = LETTERS.filter((l) => state.done.has(l)).length;
  $("progress-line").textContent = n ? `Сіз ${LETTERS.length} әріптің ${n}-ін меңгердіңіз.` : "";
}

// ---------- dictionary ----------
async function loadDictionary() {
  if (Object.keys(state.refs).length) return;
  const idx = await (await fetch(new URL("index.json", DICT))).json();
  state.index = idx.words || {};
  await Promise.all(LETTERS.map(async (l) => {
    const id = state.index[l];
    if (!id) return;
    const data = await (await fetch(new URL(`${id}.json`, DICT))).json();
    state.refs[l] = referenceShapes(data);
    state.clips[l] = data;
  }));
}

// ---------- reference hand animation ----------
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let player = { aspect: 1.6, play() {}, stop() {}, clear() {} }; // replaced by the 3D (or 2D) hand below
createSignPlayer($("card-hand"), {
  colors: () => ({ bg: cssVar("--surface-2"), skin: cssVar("--skin"), skinDark: cssVar("--skin-dark"), skinLight: cssVar("--skin-light"), line: cssVar("--skin-line"), text: cssVar("--text"), muted: cssVar("--muted") }),
}).then((p) => { player = p; player.mirrored = true; if (!$("trainer").hidden) render(); });
let loopTimer = 0;
function showHand(letter) {
  clearTimeout(loopTimer);
  const data = state.clips[letter];
  if (!data) { player.clear("Үлгі жоқ"); return; }
  // larger hand, mirrored like the camera preview so it is easy to copy
  const frames = decodeDictionarySign(data, player.aspect, { palmSize: 0.3, mirror: true, palmFrame: !!player.is3D });
  const loop = () => player.play([{ frames, caption: "", ms: 1600 }], {
    onClip: (k) => { if (k === -1) loopTimer = setTimeout(loop, 700); },
  });
  loop();
}
function hideHand(msg) {
  clearTimeout(loopTimer);
  player.stop();
  player.clear(msg);
}

// ---------- card flow ----------
function target() {
  if (state.mode === "learn") return state.deck[state.at];
  if (state.mode === "quiz") return state.quiz[state.at];
  if (state.mode === "spell") return state.spell.word[state.spell.at];
  return null;
}
function button(label, onClick, main = false) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "btn" + (main ? " primary" : "");
  b.textContent = label;
  b.addEventListener("click", onClick);
  return b;
}
function resetHold() {
  state.holdSince = 0;
  state.solvedAt = 0;
  state.meter = 0;
  $("card").classList.remove("solved");
  $("meter-fill").style.width = "0%";
}
function render() {
  resetHold();
  const actions = $("card-actions");
  actions.replaceChildren();
  $("spell-form").hidden = true;
  const t = target();
  const tip = t && MOVING.has(t) ? "Бұл әріп қозғалыспен көрсетіледі; жаттықтырғыш тек қол пішінін тексереді." : "";

  if (state.mode === "learn") {
    $("trainer-progress").textContent = `Карта ${state.at + 1} / ${state.deck.length}`;
    $("card-label").textContent = state.done.has(t) ? "Меңгерілген ✓" : "Қолды қайтала";
    $("card-letter").textContent = t;
    $("card-tip").textContent = tip;
    showHand(t);
    actions.append(
      button("Артқа", () => go(state.at - 1)),
      button("Келесі", () => (state.at >= state.deck.length - 1 ? quizIntro() : go(state.at + 1)), true),
      button("Басынан", () => go(0)),
    );
  } else if (state.mode === "quizIntro") {
    $("trainer-progress").textContent = "Тест";
    $("card-label").textContent = "Карталар бітті!";
    $("card-letter").textContent = "?";
    $("card-tip").textContent = "Енді әріптер кездейсоқ ретпен, суретсіз шығады. Қиналсаңыз, «Кеңес» басыңыз.";
    hideHand("Суретсіз тест");
    actions.append(button("Тестті бастау", startQuiz, true), button("Карталарға оралу", () => go(0)));
  } else if (state.mode === "quiz") {
    $("trainer-progress").textContent = `Тест ${state.at + 1} / ${state.quiz.length}`;
    $("card-label").textContent = "Осы әріпті көрсет";
    $("card-letter").textContent = t;
    $("card-tip").textContent = tip;
    hideHand("Сурет жасырылған");
    actions.append(
      button("Кеңес", () => { state.hinted.add(t); showHand(t); }),
      button("Өткізу", nextQuiz),
    );
  } else if (state.mode === "spellPick") {
    $("trainer-progress").textContent = "Сөзді әріптеу";
    $("card-label").textContent = "Сөз таңдаңыз";
    $("card-letter").textContent = "Аа";
    $("card-tip").textContent = "Сөзді әріп-әріп көрсетесіз. Әр әріп дұрыс болғанда келесісіне өтеді.";
    hideHand("Сөз таңдаңыз");
    actions.append(...SPELL_WORDS.map((w) => button(w, () => startSpell(w))));
    $("spell-form").hidden = false;
  } else if (state.mode === "spell") {
    const { word, at } = state.spell;
    $("trainer-progress").textContent = `«${word}» · ${at + 1} / ${word.length}`;
    $("card-label").innerHTML = "";
    const w = document.createElement("span");
    w.className = "spell-word";
    [...word].forEach((ch, i) => {
      const s = document.createElement("span");
      s.textContent = ch;
      if (i < at) s.className = "done";
      if (i === at) s.className = "now";
      w.append(s);
    });
    $("card-label").append(w);
    $("card-letter").textContent = word[at];
    $("card-tip").textContent = tip;
    showHand(word[at]);
    actions.append(button("Өткізу", nextSpell), button("Басқа сөз", spellPick));
  } else if (state.mode === "done") {
    const hinted = state.hinted.size;
    $("trainer-progress").textContent = "Нәтиже";
    $("card-label").textContent = "Тест аяқталды!";
    $("card-letter").textContent = "★";
    $("card-tip").textContent = hinted ? `Кеңеспен шешілген әріптер: ${[...state.hinted].join(", ")}. Оларды қайталап көріңіз.` : "Бәрін кеңессіз көрсеттіңіз. Жарайсыз!";
    hideHand("Жарайсыз!");
    actions.append(button("Сөзді әріптеу", spellPick, true), button("Тестті қайталау", startQuiz), button("Карталар", () => go(0)));
  }
}
function go(i) { state.mode = "learn"; state.at = Math.max(0, Math.min(state.deck.length - 1, i)); render(); }
function quizIntro() { state.mode = "quizIntro"; render(); }
function startQuiz() {
  state.mode = "quiz";
  state.quiz = LETTERS.filter((l) => state.refs[l]).sort(() => Math.random() - 0.5);
  state.at = 0;
  state.hinted = new Set();
  render();
}
function nextQuiz() { state.at++; if (state.at >= state.quiz.length) state.mode = "done"; render(); }
function spellPick() { state.mode = "spellPick"; render(); }
function startSpell(word) {
  const w = [...word.toLocaleUpperCase("ru").replace(/[^А-ЯЁ]/g, "")].join("");
  if (!w) return;
  state.mode = "spell";
  state.spell = { word: w, at: 0 };
  render();
}
function nextSpell() {
  state.spell.at++;
  if (state.spell.at >= state.spell.word.length) {
    $("card-label").textContent = `«${state.spell.word}» дайын! ✓`;
    state.mode = "spellPick";
    setTimeout(render, 1200);
    return;
  }
  render();
}
function solved() {
  const t = target();
  state.solvedAt = performance.now();
  $("card").classList.add("solved");
  if (state.mode === "learn" || (state.mode === "quiz" && !state.hinted.has(t))) {
    state.done.add(t);
    save();
    renderProgressLine();
  }
  setTimeout(() => {
    if (state.mode === "learn") {
      if (state.at >= state.deck.length - 1) quizIntro();
      else go(state.at + 1);
    } else if (state.mode === "quiz") nextQuiz();
    else if (state.mode === "spell") nextSpell();
  }, 900);
}

// ---------- camera + recognition ----------
function isSoftwareWebGL() {
  try {
    const gl = document.createElement("canvas").getContext("webgl2") || document.createElement("canvas").getContext("webgl");
    if (!gl) return true;
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    return /swiftshader|llvmpipe|softpipe|software/i.test(String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER)));
  } catch { return false; }
}
async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  const opts = (delegate) => ({ baseOptions: { modelAssetPath: MODEL_PATH, delegate }, runningMode: "VIDEO", numHands: 2 });
  if (isSoftwareWebGL()) return HandLandmarker.createFromOptions(fileset, opts("CPU"));
  try { return await HandLandmarker.createFromOptions(fileset, opts("GPU")); }
  catch { return HandLandmarker.createFromOptions(fileset, opts("CPU")); }
}
function cameraError(e) {
  if (!window.isSecureContext) return "Камера тек https немесе localhost арқылы жұмыс істейді.";
  switch (e && e.name) {
    case "NotAllowedError": case "SecurityError": return "Камераға рұқсат берілмеді. Мекенжай жолағындағы белгіше арқылы рұқсат беріңіз.";
    case "NotFoundError": case "OverconstrainedError": return "Камера табылмады.";
    case "NotReadableError": return "Камера басқа бағдарламада қолданылып жатыр.";
    default: return "Камераны қосу мүмкін болмады.";
  }
}
async function startCamera() {
  const err = $("setup-error");
  err.hidden = true;
  $("setup-go").disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("no camera api");
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
  } catch (e) {
    err.textContent = cameraError(e);
    err.hidden = false;
    $("setup-go").disabled = false;
    return false;
  }
  const v = $("t-video");
  v.srcObject = state.stream;
  await v.play().catch(() => {});
  $("setup").hidden = true;
  $("stage-wrap").hidden = false;
  render();
  try {
    await loadDictionary();
    state.landmarker ||= await createLandmarker();
  } catch (e) {
    console.error(e);
    $("t-status").textContent = "Қол модельі немесе сөздік жүктелмеді. Бетті жаңартып көріңіз.";
    return false;
  }
  render();
  $("t-status").textContent = "Қолыңызды көрсетіңіз";
  state.running = true;
  schedule();
  return true;
}
function stopCamera() {
  state.running = false;
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  state.lastVideoTime = -1;
}
function schedule() {
  if (!state.running) return;
  const v = $("t-video");
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(tick);
  else requestAnimationFrame(tick);
}
let drawer = null;
function tick() {
  try { step(); } catch (e) { console.error(e); }
  schedule();
}
function pickHand(result) {
  const hands = result.landmarks || [];
  if (hands.length < 2) return hands[0] || null;
  // the raised hand (higher wrist) is the one fingerspelling
  return hands[0][0].y <= hands[1][0].y ? hands[0] : hands[1];
}
function step() {
  const v = $("t-video");
  if (!state.landmarker || v.readyState < 2 || v.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = v.currentTime;
  const now = performance.now();
  const result = state.landmarker.detectForVideo(v, now);

  const c = $("t-overlay");
  if (c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  drawer ||= new DrawingUtils(ctx);
  const solvedNow = $("card").classList.contains("solved");
  for (const lm of result.landmarks || []) {
    drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: solvedNow ? "#22c55e" : "#38bdf8", lineWidth: 4 });
    drawer.drawLandmarks(lm, { color: "#ffffff", fillColor: solvedNow ? "#22c55e" : "#38bdf8", radius: 3 });
  }

  const t = target();
  if (!t || state.solvedAt || !state.refs[t]) return;
  const hand = pickHand(result);
  if (!hand) {
    $("t-status").textContent = "Қол көрінбейді";
    state.holdSince = 0;
    state.meter *= 0.8;
    $("meter-fill").style.width = `${Math.round(state.meter * 100)}%`;
    return;
  }
  const m = matchTarget(userShape(hand, v.videoWidth / v.videoHeight), state.refs, t);
  // not the nearest letters yet: the meter never looks "almost done"
  const near = m.ok ? 1 : Math.min(closeness(m.dist), m.rank < 3 ? 0.8 : 0.35);
  state.meter = state.meter * 0.7 + near * 0.3;
  $("meter-fill").style.width = `${Math.round(state.meter * 100)}%`;
  $("t-status").textContent = m.ok ? "Дұрыс! Ұстап тұрыңыз…" : "Қолды үлгідей етіп көрсетіңіз";
  if (m.ok) {
    state.holdSince ||= now;
    if (now - state.holdSince >= HOLD_MS) solved();
  } else {
    state.holdSince = 0;
  }
}

// ---------- open / close ----------
async function open(mode) {
  $("trainer").hidden = false;
  document.body.classList.add("no-scroll");
  state.mode = mode === "quiz" ? "quizIntro" : mode === "spell" ? "spellPick" : "learn";
  if (mode === "cards") state.at = Math.max(0, LETTERS.findIndex((l) => !state.done.has(l)));
  if (state.running) { render(); return; }
  $("setup").hidden = false;
  $("stage-wrap").hidden = true;
  $("setup-go").disabled = false;
  $("setup-go").focus();
}
function close() {
  stopCamera();
  clearTimeout(loopTimer);
  player.stop();
  $("trainer").hidden = true;
  document.body.classList.remove("no-scroll");
}

$("go-cards").addEventListener("click", () => open("cards"));
$("go-quiz").addEventListener("click", () => open("quiz"));
$("go-spell").addEventListener("click", () => open("spell"));
$("setup-go").addEventListener("click", startCamera);
$("t-close").addEventListener("click", close);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("trainer").hidden) close(); });
$("spell-form").addEventListener("submit", (e) => { e.preventDefault(); startSpell($("spell-input").value); });
$("copy-repo").addEventListener("click", async () => {
  const url = "https://github.com/Baibek/sign-translator";
  try { await navigator.clipboard.writeText(url); $("copy-repo").textContent = "Көшірілді ✓"; }
  catch { $("copy-repo").textContent = url; }
});
renderProgressLine();
loadDictionary().catch(() => {});
