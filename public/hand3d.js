// Realistic 3D hand for text → sign: a rigged hand model (WebXR "generic-hand", MIT, © Amazon)
// posed every frame from 21 MediaPipe-style landmarks. Same interface as SignPlayer (play/stop/clear/drawHands).
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { SignPlayer } from "./signer.js";

const MODEL_URL = (side) => new URL(`./models/hands/${side}.glb`, import.meta.url).href;

// WebXR joint names, in the order we fill them. Each entry: [joint, landmark index or "meta:<finger>"]
const FINGER_NAMES = ["index", "middle", "ring", "pinky"];
const MCP = { index: 5, middle: 9, ring: 13, pinky: 17 };
const JOINTS = [
  ["wrist", 0],
  ["thumb-metacarpal", 1], ["thumb-phalanx-proximal", 2], ["thumb-phalanx-distal", 3], ["thumb-tip", 4],
];
for (const f of FINGER_NAMES) {
  const b = MCP[f];
  JOINTS.push(
    [`${f}-finger-metacarpal`, `meta:${f}`],
    [`${f}-finger-phalanx-proximal`, b],
    [`${f}-finger-phalanx-intermediate`, b + 1],
    [`${f}-finger-phalanx-distal`, b + 2],
    [`${f}-finger-tip`, b + 3],
  );
}
// the joint each joint points to (its bone runs along −Z toward it); tips reuse the previous direction
const NEXT = {};
NEXT.wrist = "middle-finger-phalanx-proximal";
const CHAINS = [["thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip"],
  ...FINGER_NAMES.map((f) => [`${f}-finger-metacarpal`, `${f}-finger-phalanx-proximal`, `${f}-finger-phalanx-intermediate`, `${f}-finger-phalanx-distal`, `${f}-finger-tip`])];
for (const c of CHAINS) for (let i = 0; i < c.length - 1; i++) NEXT[c[i]] = c[i + 1];
const PREV = {};
for (const c of CHAINS) PREV[c[c.length - 1]] = c[c.length - 2];

const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);

/** Rest-pose data of one loaded hand model, used to pose it from landmarks. */
function analyseRig(bones) {
  const rest = {};
  for (const [name] of JOINTS) {
    const b = bones[name];
    rest[name] = { pos: b.position.clone(), quat: b.quaternion.clone() };
  }
  const W = rest.wrist.pos;
  const fwd = rest["middle-finger-phalanx-proximal"].pos.clone().sub(W).normalize();
  const wristUp = new THREE.Vector3(0, 1, 0).applyQuaternion(rest.wrist.quat);
  const n = rest["index-finger-phalanx-proximal"].pos.clone().sub(W)
    .cross(rest["pinky-finger-phalanx-proximal"].pos.clone().sub(W));
  const dorsalSign = Math.sign(n.dot(wristUp)) || 1;
  const restWrist = basis(fwd, wristUp);
  const inv = restWrist.clone().invert();
  const local = {};
  for (const [name] of JOINTS) {
    local[name] = {
      up: new THREE.Vector3(0, 1, 0).applyQuaternion(rest[name].quat).applyQuaternion(inv), // joint "up" in wrist frame
      offset: rest[name].pos.clone().sub(W).applyQuaternion(inv), // used for metacarpals
    };
  }
  const palm = rest["middle-finger-phalanx-proximal"].pos.distanceTo(W);
  // bone lengths of the model: joints keep them, landmarks only give directions (no stretched fingers)
  const boneLen = {};
  for (const [name] of JOINTS) if (NEXT[name] && name !== "wrist") boneLen[name] = rest[name].pos.distanceTo(rest[NEXT[name]].pos);
  return { dorsalSign, local, palm, boneLen };
}

/** Rotation whose −Z axis is `forward` and +Y axis is (close to) `up`. */
function basis(forward, up) {
  const z = forward.clone().normalize().negate();
  const y = up.clone().sub(z.clone().multiplyScalar(up.dot(z))).normalize();
  const x = new THREE.Vector3().crossVectors(y, z).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

/** Pose a rig from 21 points (world units, right-handed, y up). */
function poseHand(model, pts) {
  const { rig, bones, group } = model;
  const P = pts.map(v3);
  const W = P[0];
  const palmLen = P[9].distanceTo(W) || 1e-6;
  const k = rig.palm / palmLen; // world → model units
  group.position.copy(W);
  group.scale.setScalar(1 / k);

  const fwd = P[9].clone().sub(W).normalize();
  const n = P[5].clone().sub(W).cross(P[17].clone().sub(W)).multiplyScalar(rig.dorsalSign);
  const wristQ = basis(fwd, n.lengthSq() > 1e-12 ? n.normalize() : new THREE.Vector3(0, 0, 1));

  // joint positions in model units, wrist at the origin. Chain roots (metacarpals) keep the model's palm
  // shape; every next joint follows the landmark direction at the model's own bone length.
  const target = {};
  for (const [name, src] of JOINTS) if (typeof src === "number") target[name] = P[src].clone().sub(W).multiplyScalar(k);
  const pos = { wrist: new THREE.Vector3() };
  for (const chain of CHAINS) {
    pos[chain[0]] = rig.local[chain[0]].offset.clone().applyQuaternion(wristQ);
    for (let i = 1; i < chain.length; i++) {
      const prev = chain[i - 1];
      const from = i === 1 ? pos[prev] : target[prev] || pos[prev];
      const dir = target[chain[i]].clone().sub(from);
      if (dir.lengthSq() < 1e-12) dir.copy(pos[prev]).normalize();
      pos[chain[i]] = pos[prev].clone().add(dir.normalize().multiplyScalar(rig.boneLen[prev]));
    }
  }
  for (const [name] of JOINTS) {
    const to = NEXT[name] ? pos[NEXT[name]].clone().sub(pos[name]) : pos[name].clone().sub(pos[PREV[name]]);
    const up = rig.local[name].up.clone().applyQuaternion(wristQ);
    const b = bones[name];
    b.position.copy(pos[name]);
    b.quaternion.copy(to.lengthSq() > 1e-12 ? basis(to, up) : wristQ);
  }
}

export class Hand3DPlayer extends SignPlayer {
  /** Use `Hand3DPlayer.create(canvas, opts)`; it falls back to null when WebGL or the model is unavailable. */
  constructor(canvas, renderer, models, { colors } = {}) {
    // SignPlayer drives the timing; drawing is done here with WebGL
    super({ width: canvas.width, height: canvas.height, getContext: () => null }, { colors });
    this.canvas = canvas;
    this.renderer = renderer;
    this.models = models;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, canvas.width / canvas.height, 0.05, 20);
    this.camera.position.set(0, 0, 0.5 / Math.tan(THREE.MathUtils.degToRad(15)));
    this.scene.add(new THREE.HemisphereLight(0xfff4ee, 0x7a5a4c, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(0.8, 1.2, 2);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xffe2d2, 0.8);
    rim.position.set(-1.5, 0.5, -1);
    this.scene.add(rim);
    for (const m of Object.values(models)) { m.group.visible = false; this.scene.add(m.group); }
    // wrap the canvas so the caption sits on top of it
    this.caption = document.createElement("p");
    this.caption.className = "hand3d-caption";
    const host = document.createElement("div");
    host.className = "hand3d-host";
    canvas.replaceWith(host);
    host.append(canvas, this.caption);
  }

  get aspect() { return this.canvas.width / this.canvas.height; }
  get is3D() { return true; }

  static async create(canvas, opts = {}) {
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch {
      return null; // no WebGL: caller keeps the 2D hand
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(canvas.width, canvas.height, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    const loader = new GLTFLoader();
    const skin = new THREE.MeshStandardMaterial({ color: 0xe7b598, roughness: 0.58, metalness: 0 });
    const load = async (side) => {
      const gltf = await loader.loadAsync(MODEL_URL(side));
      const bones = {};
      gltf.scene.traverse((o) => {
        if (o.isBone || JOINTS.some(([n]) => n === o.name)) bones[o.name] = o;
        if (o.isMesh) { o.material = skin; o.frustumCulled = false; }
      });
      const group = new THREE.Group();
      group.add(gltf.scene);
      return { group, bones, rig: analyseRig(bones) };
    };
    try {
      const [left, right] = await Promise.all([load("left"), load("right")]);
      return new Hand3DPlayer(canvas, renderer, { left, right }, opts);
    } catch (e) {
      console.warn("3D hand unavailable, using 2D", e);
      renderer.dispose();
      return null;
    }
  }

  clear(message = "") {
    this.last = null;
    for (const m of Object.values(this.models)) m.group.visible = false;
    this.caption.textContent = message;
    this.caption.classList.toggle("muted", !!message);
    this.renderer.render(this.scene, this.camera);
  }

  /**
   * hands: [{slot, pts:[[x,y,z]…]}] in canvas-normalized coords (x,y in 0..1, y down; z toward the viewer).
   * Slot 0 is drawn with the right-hand model, slot 1 with the left (signer facing the camera);
   * a mirrored view swaps them, which `this.mirrored` tells.
   */
  drawHands(hands, caption = "", alpha = 1) {
    this.last = hands;
    const a = this.aspect;
    const used = new Set();
    for (const h of hands) {
      let side = h.slot === 1 ? "left" : "right";
      if (this.mirrored) side = side === "left" ? "right" : "left";
      if (used.has(side)) side = side === "left" ? "right" : "left";
      used.add(side);
      const m = this.models[side];
      poseHand(m, h.pts.map(([x, y, z]) => [(x - 0.5) * a, -(y - 0.5), z]));
      m.group.visible = true;
    }
    for (const [side, m] of Object.entries(this.models)) if (!used.has(side)) m.group.visible = false;
    this.caption.textContent = caption;
    this.caption.classList.remove("muted");
    this.canvas.style.opacity = String(alpha < 1 ? 0.75 : 1);
    this.renderer.render(this.scene, this.camera);
  }
}

/**
 * A 3D hand player when possible, else the 2D one. WebGL is tried on a fresh copy of the canvas,
 * so a failure (no WebGL, model not loaded) leaves the original canvas free for 2D drawing.
 */
export async function createSignPlayer(canvas, opts = {}) {
  const c3 = canvas.cloneNode();
  canvas.replaceWith(c3);
  const p3 = await Hand3DPlayer.create(c3, opts).catch(() => null);
  if (p3) return p3;
  c3.replaceWith(canvas);
  return new SignPlayer(canvas, opts);
}
