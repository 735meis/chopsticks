// slides.js : the Chopsticks deck. One object per slide:
//   { id, dur, cls, html, states: [{ at, trans, style, sweep, spread, mode, focus, cam(t), shape: { frame(t, cl) } }],
//     onFrame?(t, engine, layer), appendix? }
// Facts come from README.md, docs/DEMO_SCRIPT.md and backend/*/artifacts. Landing results live in LANDING.
import {
  T, clamp, sstep, easeInOut, easeOut, easeOut4, hash, placer, circle3, sphere, planet, rock, ring, line, stars,
  groundDisc, booster, rcsPuff, tower, textDots, unitChart, bar, ARM_Y, PIN_Y, CATCH_X,
} from './shapes.js';

// ------------------------------------------------------------------------------------------------
// LANDING RESULTS: the single place for booster-catch numbers (held-out, same seeds for both
// controllers). Values are percentages. RL = PPO residual on top of the tower-aware PID.
// RL vs PID is a statistical tie: the deck never claims that RL beats PID.
export const LANDING = {
  rl: 99.2, pid: 99.4,              // randomized scenarios
  rlCI: '98.4–99.6', pidCI: '98.7–99.7',
  episodes: 1000,
  rlLab: 92.7, pidLab: 93.7,        // Mission Lab grid
  rlNominal: 100, pidNominal: 100,  // nominal scenario
  rlNoRcs: 83.1, pidNoRcs: 83.6,    // RCS disabled
  rcsQaoa: 98.8, rcsExact: 99.0,    // closed loop: QAOA thruster table vs exact allocator
  criteria: '|x| ≤ 3 m · |vx| ≤ 2 m/s · descent ≤ 3 m/s · tilt ≤ 6° · |ω| ≤ 0.15 rad/s',
};
// ------------------------------------------------------------------------------------------------

const v3 = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
// Orbit camera around tgt. shift > 0 slides the subject `shift` world units to the right of frame
// (about 0.235 * dist puts it near x = 1400 px, clear of the text column).
function rig(tgt, dist, yaw, pitch, shift = 0, lift = 0, fov = 32) {
  const dir = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
  const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
  const l = v3(v3(tgt, right, -shift), [0, 1, 0], lift);
  return { p: v3(l, dir, dist), l, fov };
}
const nrm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const gauss = (i) => Math.sqrt(-2 * Math.log(1e-6 + hash(i * 1.37 + 0.5))) * Math.cos(6.2832 * hash(i * 2.11 + 9.1));
const bump = (t, c, w) => Math.exp(-(((t - c) / w) ** 2));

// ---------------------------------------------------------------- HTML helpers
const pctB = (v, d, cls = '') => (v == null
  ? `<b class="${cls}">—<small>%</small></b>`
  : `<b class="${cls}"><span class="cnt" data-to="${v}" data-dec="1" data-d="${d}" data-dur="1.4">0</span><small>%</small></b>`);
const pctT = (v, dec) => (v == null ? '—%' : `${dec != null ? (+v).toFixed(dec) : +v % 1 ? (+v).toFixed(1) : +v}%`);
const cnt = (to, dec, d, o = '') => `<span class="cnt" data-to="${to}" data-dec="${dec}" data-d="${d}" data-dur="1.5" ${o}>0</span>`;
const row = (name, w, val, d, cls = '') =>
  `<div class="row ${cls} fx" data-d="${d}"><span class="nm">${name}</span><span class="bar" data-d="${d + 0.15}" style="--w:${(w * 100).toFixed(1)}%"><i></i></span><span class="v">${val}</span></div>`;

// ---------------------------------------------------------------- shared geometry
const CAUGHT_Y = ARM_Y + 0.5 - PIN_Y; // booster base height when its pins rest on the arms

// tower + booster, in the tower's frame (x, y, z, s, yaw)
function catchScene(cl, t, o = {}) {
  const s = o.s ?? 1, yaw = o.yaw ?? 0, x = o.x ?? 0, y = o.y ?? 0, z = o.z ?? 0;
  tower(cl, { x, y, z, s, yaw, sp: o.sp ?? 0.14, tone: o.towerTone ?? T.SAGE, armTone: o.armTone ?? T.GREEN, open: o.open ?? 0 });
  const bx = o.bx ?? CATCH_X, by = o.by ?? CAUGHT_Y;
  booster(cl, {
    x: x + bx * s * Math.cos(yaw), y: y + by * s, z: z - bx * s * Math.sin(yaw), s, yaw, roll: o.roll ?? 0,
    flame: o.flame ?? 0, t, sp: o.bsp ?? 0.11, tone: o.boosterTone, nFlame: o.nFlame, size: o.bsize ?? 1,
  });
  return { bx, by };
}

// rounded-rectangle outline samples [x, y, nx, ny]
const RR = {};
function rrPerim(W, H, r, step) {
  const key = `${W}:${H}:${r}:${step}`;
  if (RR[key]) return RR[key];
  const out = [], hx = W / 2 - r, hy = H / 2 - r;
  const seg = (x0, y0, x1, y1, nx, ny) => {
    const m = Math.max(1, Math.round(Math.hypot(x1 - x0, y1 - y0) / step));
    for (let i = 0; i < m; i++) { const u = i / m; out.push([x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, nx, ny]); }
  };
  const arc = (cx, cy, a0) => {
    const m = Math.max(2, Math.round((Math.PI / 2) * r / step));
    for (let i = 0; i < m; i++) { const a = a0 + (i / m) * (Math.PI / 2); out.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r, Math.cos(a), Math.sin(a)]); }
  };
  seg(-hx, -H / 2, hx, -H / 2, 0, -1); arc(hx, -hy, -Math.PI / 2);
  seg(W / 2, -hy, W / 2, hy, 1, 0); arc(hx, hy, 0);
  seg(hx, H / 2, -hx, H / 2, 0, 1); arc(-hx, hy, Math.PI / 2);
  seg(-W / 2, hy, -W / 2, -hy, -1, 0); arc(-hx, -hy, Math.PI);
  return (RR[key] = out);
}
const inRR = (x, y, W, H, r) => Math.hypot(Math.max(Math.abs(x) - (W / 2 - r), 0), Math.max(Math.abs(y) - (H / 2 - r), 0)) <= r;

// text rasterised to dots, centred, with a pale offset "shadow" layer for depth
function textCloud(cl, D, o) {
  const P = D.pts, sc = o.sc, put = placer(cl, o);
  for (let i = 0; i < D.n; i++) {
    const x = (P[i * 3] - D.cx) * sc, y = -(P[i * 3 + 1] - D.cy) * sc, ln = P[i * 3 + 2];
    const w = o.wave ? o.wave(x, y) : 0;
    put(x, y, w, 0, 0, 0, o.dot, o.tone ? o.tone(ln, x, y) : T.INK);
    put(x + o.off, y - o.off, w - o.depth, 0, 0, 0, o.dot * 0.85, T.LIGHT);
  }
}

// padlock: body box with keyhole, shackle as a swept tube. local base at y = 0
function padlock(cl, t, o) {
  const put = placer(cl, o), sp = 0.16, W = 9, H = 7.4, D = 2.6;
  for (let y = 0; y <= H + 1e-6; y += sp) for (let x = -W / 2; x <= W / 2 + 1e-6; x += sp) {
    const kh = Math.hypot(x, y - H * 0.6) < 0.78 || (Math.abs(x) < 0.32 && y > H * 0.25 && y < H * 0.6);
    if (kh) put(x, y, D / 2 - 0.3, 0, 0, 1, sp * 1.1, T.OCHRE);
    else put(x, y, D / 2, 0, 0, 1, sp * 1.05, T.INK);
    put(x, y, -D / 2, 0, 0, -1, sp * 1.05, T.INK);
  }
  for (let y = 0; y <= H + 1e-6; y += sp) for (let z = -D / 2 + sp; z < D / 2 - 1e-6; z += sp) {
    put(W / 2, y, z, 1, 0, 0, sp * 1.05, T.INK); put(-W / 2, y, z, -1, 0, 0, sp * 1.05, T.INK);
  }
  for (let x = -W / 2; x <= W / 2 + 1e-6; x += sp) for (let z = -D / 2 + sp; z < D / 2 - 1e-6; z += sp) {
    put(x, H, z, 0, 1, 0, sp * 1.05, T.INK); put(x, 0, z, 0, -1, 0, sp * 1.05, T.INK);
  }
  const R = 2.9, leg = 1.8, tr = 0.6, m = 14;
  const tube = (c, n) => { for (let k = 0; k < m; k++) { const a = (k / m) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a); put(c[0] + n[0] * tr * ca, c[1] + n[1] * tr * ca, sa * tr, n[0] * ca, n[1] * ca, sa, sp * 1.0, T.MUTED); } };
  for (let y = H - 0.2; y <= H + leg; y += sp) { tube([-R, y], [-1, 0]); tube([R, y], [1, 0]); }
  const na = Math.round((Math.PI * R) / sp);
  for (let i = 0; i <= na; i++) { const a = Math.PI - (i / na) * Math.PI; tube([R * Math.cos(a), H + leg + R * Math.sin(a)], [Math.cos(a), Math.sin(a)]); }
}

// phone (screen faces +z, centred at origin) with a tiny tower catching a booster on the screen,
// a fingertip that taps LAUNCH, and tap ripples. Taps at t = 5.6 and 7.6.
function phoneScene(cl, t) {
  const P = { push: placer(cl, { yaw: -0.44 + 0.05 * Math.sin(t * 0.5), pitch: -0.1, roll: 0.07 }) };
  const sp = 0.15, W = 7.2, H = 14.4, D = 0.7, rc = 1.1;
  for (let y = -H / 2; y <= H / 2 + 1e-6; y += sp) for (let x = -W / 2; x <= W / 2 + 1e-6; x += sp) {
    const inA = inRR(x, y, W, H, rc), inS = inRR(x, y, W - 0.7, H - 0.9, rc - 0.35);
    P.push(x, y, -D / 2, 0, 0, -1, inA ? sp * 1.1 : 0, T.INK);
    P.push(x, y, D / 2, 0, 0, 1, inS ? (hash(x * 7 + y * 13) < 0.5 ? sp * 0.3 : 0) : (inA ? sp * 1.1 : 0), inS ? T.LIGHT : T.INK);
  }
  for (const [x, y, nx, ny] of rrPerim(W, H, rc, sp)) for (let z = -D / 2 + sp; z < D / 2; z += sp) P.push(x, y, z, nx, ny, 0, sp * 1.1, T.INK);
  const zS = D / 2 + 0.05;
  // app UI rows
  for (let r = 0; r < 3; r++) {
    const L = [4.8, 3.2, 4.0][r] * easeOut((t - 3.9 - r * 0.25) / 1.0), y = 5.4 - r * 0.62;
    for (let j = 0; j < 44; j++) { const x = -2.7 + j * 0.12; P.push(x, y, zS, 0, 0, 0, x < -2.7 + L ? 0.13 : 0, r === 0 ? T.GREEN : T.SAGE); }
  }
  // tiny tower + booster that launches into the arms after the tap
  const land = easeOut((t - 5.7) / 2.1), by = CAUGHT_Y + 15 * (1 - land) ** 2;
  const fl = t < 7.8 ? 1 : Math.max(0, 1 - (t - 7.8) / 0.3);
  catchScene(P, t, { x: -1.6, y: -4.4, z: zS + 0.3, s: 0.2, sp: 0.2, bsp: 0.16, nFlame: 500, open: 1 - sstep(7.5, 8.1, t), by, flame: fl, towerTone: T.SAGE });
  // LAUNCH button (pill), fills on press
  const btn = [0.4, -5.85], press = Math.max(bump(t, 5.6, 0.22), bump(t, 7.6, 0.22)), lit = sstep(5.55, 5.7, t);
  for (const [x, y] of rrPerim(3.6, 0.9, 0.45, 0.1)) P.push(btn[0] + x, btn[1] + y, zS, 0, 0, 0, 0.09, T.GREEN);
  for (let j = 0; j < 26; j++) for (let k = 0; k < 4; k++) P.push(btn[0] - 1.45 + j * 0.116, btn[1] - 0.22 + k * 0.15, zS, 0, 0, 0, 0.08 * lit, T.GREEN);
  // ripples
  for (const [c, dl] of [[5.6, 0], [5.6, 0.22], [7.6, 0]]) {
    const k = clamp((t - c - dl) / 0.9, 0, 1), on = t > c + dl && k < 1 ? 1 : 0;
    circle3(P, [btn[0], btn[1], zS + 0.05], [1, 0, 0], [0, 1, 0], 0.3 + 2.8 * easeOut(k), 120, 0.1 * (1 - k) * on, T.GREEN);
  }
  // fingertip: hemisphere + cylinder along d, approaching then tapping
  const d = nrm([0.52, -0.6, 0.62]), rt = 0.85;
  const gap = 0.05 + 3.4 * (1 - easeInOut((t - 3.6) / 1.9)) + 0.9 * sstep(5.75, 6.4, t) * (1 - sstep(7.0, 7.5, t)) - 0.05 * press;
  const tip = v3([btn[0], btn[1], zS], d, rt + Math.max(0, gap));
  sphere(P, tip[0], tip[1], tip[2], rt, 800, 0, 0.13, T.OCHRE);
  const u = nrm([d[1], -d[0], 0]), w = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
  for (let s = 0.15; s <= 8; s += 0.16) for (let k = 0; k < 30; k++) {
    const a = (k / 30) * Math.PI * 2, n = v3(v3([0, 0, 0], u, Math.cos(a)), w, Math.sin(a));
    const p = v3(v3(tip, d, s), n, rt);
    P.push(p[0], p[1], p[2], n[0], n[1], n[2], 0.13, T.OCHRE);
  }
}

// four prongs in a row
const PX = [-15, -5, 5, 15];
function pipeline(cl, t) {
  planet(cl, { x: PX[0], y: 0.6, z: 0, r: 2.1, n: 3400, spin: t * 0.35, tilt: 0.4, dot: 0.15, seed: 2.2 });
  ring(cl, PX[0], 0.6, 0, 3.5, 3.5, 300, 0.08, T.SAGE, { tilt: 0.45, rot: 0.3, flow: t * 3, flowK: 18 });
  sphere(cl, PX[0] + 3.5 * Math.cos(t * 0.8), 0.6 - 3.5 * Math.sin(t * 0.8) * Math.sin(0.45), 3.5 * Math.sin(t * 0.8) * Math.cos(0.45), 0.25, 60, 0, 0.09, T.OCHRE);
  // NEO cluster
  ring(cl, PX[1], 0.6, 0, 3.6, 2.0, 320, 0.08, T.SAGE, { tilt: 0.5, rot: -0.3, flow: t * 3, flowK: 18 });
  const R = [[0.9, -0.6, 0.3, 0], [0.55, 1.6, 1.4, -0.9], [0.45, -2.1, 2.0, 0.6], [0.7, 1.9, -0.6, 1.2], [0.35, -0.8, -1.4, -1.6], [0.5, 0.3, 2.4, 1.8]];
  R.forEach(([r, x, y, z], i) => rock(cl, PX[1] + x + 0.15 * Math.sin(t + i), 0.6 + y * 0.8, z, r, Math.round(260 + r * 500), t * 0.6 + i, 0.11, i === 0 ? T.TERRA : T.INK, i * 1.7));
  // QAOA graph: start, 4 stages x 3 lanes, goal
  const gx = (s) => PX[2] - 3 + s * 1.5, gy = (l) => 0.6 + (1 - l) * 1.5, path = [1, 0, 2, 1], haz = new Set(['1:1', '2:0', '3:2']);
  const nodes = [[PX[2] - 4.5, 0.6]];
  for (let s = 0; s < 4; s++) for (let l = 0; l < 3; l++) nodes.push([gx(s), gy(l)]);
  nodes.push([PX[2] + 4.5, 0.6]);
  for (let s = 0; s < 3; s++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) line(cl, [gx(s), gy(a), 0], [gx(s + 1), gy(b), 0], 12, 0.05, T.LIGHT);
  const pts = [[PX[2] - 4.5, 0.6], ...path.map((l, s) => [gx(s), gy(l)]), [PX[2] + 4.5, 0.6]];
  for (let i = 0; i < pts.length - 1; i++) line(cl, [...pts[i], 0], [...pts[i + 1], 0], 18, 0.11, T.GREEN, t * 6 - i * 3, 2);
  for (let s = 0; s < 4; s++) for (let l = 0; l < 3; l++) sphere(cl, gx(s), gy(l), 0, 0.22, 70, t, 0.1, haz.has(`${s}:${l}`) ? T.TERRA : path[s] === l ? T.GREEN : T.INK);
  sphere(cl, PX[2] - 4.5, 0.6, 0, 0.3, 90, t, 0.1, T.INK); sphere(cl, PX[2] + 4.5, 0.6, 0, 0.3, 90, t, 0.1, T.GREEN);
  // catch: tiny tower + booster
  catchScene(cl, t, { x: PX[3] - 1.4, y: -2.2, z: 0, s: 0.2, yaw: -0.25, sp: 0.2, bsp: 0.16, nFlame: 300, by: CAUGHT_Y + 0.4 * Math.sin(t * 1.2) + 0.4, open: 0.25 + 0.15 * Math.sin(t * 1.2) });
  // flowing link
  line(cl, [-19.5, -3.0, 0], [19.5, -3.0, 0], 520, 0.085, T.SAGE, t * 5, 1.2);
  // chevrons between prongs
  for (let i = 0; i < 3; i++) {
    const x = (PX[i] + PX[i + 1]) / 2 + 0.25 * Math.sin(t * 2 + i);
    for (let k = 0; k < 9; k++) { const u = k / 8; cl.push(x - 0.5 + u * 0.5, -3.0 + 0.5 - u * 0.5, 0, 0, 0, 0, 0.1, T.GREEN); cl.push(x - 0.5 + u * 0.5, -3.0 - 0.5 + u * 0.5, 0, 0, 0, 0, 0.1, T.GREEN); }
  }
}

// planetary system with a habitable zone band
function starSystem(cl, t) {
  sphere(cl, 0, 0, 0, 1.9, 2600, t * 0.2, 0.15, T.OCHRE);
  for (let k = 0; k < 7; k++) { const r = 6.6 + k * 0.42; ring(cl, 0, 0, 0, r, r, Math.round(r * 46), 0.07, k === 0 || k === 6 ? T.GREEN : T.SAGE, { phase: k * 0.3, flow: t * 1.5 + k, flowK: 60 }); }
  const orb = [[3.6, 0.9, T.MUTED, 0.45], [8.0, 0.42, null, 1.0], [12.0, 0.28, T.SAGE, 0.8], [16.0, 0.18, T.INK, 0.6]];
  orb.forEach(([r, w, tone, pr], i) => {
    ring(cl, 0, 0, 0, r, r, Math.round(r * 40), 0.055, T.LIGHT);
    const a = t * w + i * 1.9, x = Math.cos(a) * r, z = Math.sin(a) * r;
    if (tone == null) planet(cl, { x, y: 0, z, r: pr, n: 2400, spin: t * 0.6, tilt: 0.4, dot: 0.09, seed: 3.1 });
    else sphere(cl, x, 0, z, pr, Math.round(500 * pr * pr + 200), t, 0.1, tone);
  });
}

// near-Earth asteroid swarm on Keplerian orbits; ~6% potentially hazardous (terracotta)
const AST = [];
for (let i = 0; i < 1700; i++) {
  const pha = hash(i * 7.9 + 5) < 0.059;
  const e = pha ? 0.3 + 0.35 * hash(i * 2.9 + 1) : 0.05 + 0.5 * hash(i * 2.9 + 1);
  const a = pha ? (8 / (1 - e)) * (0.94 + 0.12 * hash(i * 1.3 + 0.2)) : 5.5 + 11 * Math.pow(hash(i * 1.3 + 0.2), 0.8);
  AST.push({ a, e, w: hash(i * 4.1 + 2) * 6.2832, inc: (hash(i * 5.7 + 3) - 0.5) * 0.45, M0: hash(i * 6.3 + 4) * 6.2832, pha });
}
function astPos(o, M) {
  const E = M + o.e * Math.sin(M) + 0.5 * o.e * o.e * Math.sin(2 * M);
  const x = o.a * (Math.cos(E) - o.e), y = o.a * Math.sqrt(1 - o.e * o.e) * Math.sin(E);
  const X = x * Math.cos(o.w) - y * Math.sin(o.w), Z = x * Math.sin(o.w) + y * Math.cos(o.w);
  return [X, Z * Math.sin(o.inc), Z * Math.cos(o.inc)];
}
function neoField(cl, t) {
  sphere(cl, 0, 0, 0, 1.4, 1300, t * 0.2, 0.13, T.OCHRE);
  ring(cl, 0, 0, 0, 8, 8, 700, 0.075, T.GREEN, { flow: t * 2, flowK: 50 });
  const ea = t * 0.22;
  planet(cl, { x: Math.cos(ea) * 8, y: 0, z: Math.sin(ea) * 8, r: 0.75, n: 1300, spin: t, tilt: 0.4, dot: 0.08, seed: 1.3 });
  for (const o of AST) {
    const n = 0.55 * Math.pow(8 / o.a, 1.5);
    for (let k = 0; k < 4; k++) {
      const p = astPos(o, o.M0 + n * t - k * 0.05);
      cl.push(p[0], p[1], p[2], 0, 0, 0, (o.pha ? 0.17 : 0.11) * (1 - k * 0.22), o.pha ? T.TERRA : k === 0 ? T.INK : T.MUTED);
    }
  }
  rock(cl, 6.5, 3.4, 9.5, 1.1, 900, t * 0.5, 0.11, T.TERRA, 1.1);
  rock(cl, -9.5, -1.6, 6.5, 0.8, 650, t * 0.4, 0.11, T.INK, 2.3);
  rock(cl, 13, 1.2, -4, 0.9, 700, t * 0.45, 0.11, T.INK, 3.7);
}
// Earth close-up: debris shell, close-approach tracks, solar-flare streams
function earthLive(cl, t) {
  planet(cl, { x: 0, y: 0, z: 0, r: 4.2, n: 15000, spin: t * 0.12, tilt: 0.41, dot: 0.13, seed: 1.3 });
  for (let i = 0; i < 1500; i++) {
    const r = 5.0 + 1.3 * hash(i * 3.3 + 1), inc = (hash(i * 1.9) - 0.5) * 2.4, nd = hash(i * 5.1) * 6.2832, a = hash(i * 2.7) * 6.2832 + t * 0.35 * Math.pow(5 / r, 1.5);
    const x = Math.cos(a) * r, z0 = Math.sin(a) * r, y = z0 * Math.sin(inc), z = z0 * Math.cos(inc);
    cl.push(x * Math.cos(nd) - z * Math.sin(nd), y, x * Math.sin(nd) + z * Math.cos(nd), 0, 0, 0, 0.06, i % 7 === 0 ? T.TERRA : T.MUTED);
  }
  const tracks = [[[-22, 9, -6], [20, -6, 4], 0.0], [[18, 12, -10], [-16, -9, 8], 0.35], [[-14, -12, 10], [16, 10, -6], 0.7]];
  for (const [a, b, ph] of tracks) {
    const k = ((t * 0.09 + ph) % 1);
    for (let i = 0; i < 70; i++) { const u = i / 69, p = v3(a, v3(b, a, -1), u); cl.push(p[0], p[1], p[2], 0, 0, 0, u < k ? 0.08 * (0.3 + 0.7 * u / Math.max(k, 1e-3)) : 0.03, u < k ? T.TERRA : T.LIGHT); }
    const h = v3(a, v3(b, a, -1), k); rock(cl, h[0], h[1], h[2], 0.45, 160, t, 0.1, T.TERRA, ph * 7);
  }
  const sun = [30, 14, -24];
  for (let s = 0; s < 6; s++) for (let i = 0; i < 90; i++) {
    const u = ((i / 90) + t * 0.18 + s * 0.13) % 1, p = v3(sun, v3([0, 0, 0], sun, -1), u * 0.86);
    const off = Math.sin(u * 3.1416) * (2.0 + s * 0.6);
    cl.push(p[0] + off * Math.sin(s * 1.7), p[1] + off * Math.cos(s * 1.3), p[2] + off * Math.sin(s * 2.3), 0, 0, 0, 0.12 * Math.sin(u * 3.1416), T.OCHRE);
  }
}

// QAOA bitstring landscape: 64 x 64 = 4,096 bitstrings, 81 one-hot-per-stage (valid) corridors
const VALID = [];
for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) for (let c = 0; c < 3; c++) for (let d = 0; d < 3; d++) {
  VALID.push({ bits: (1 << a) | (1 << (3 + b)) | (1 << (6 + c)) | (1 << (9 + d)), cost: [a, b, c, d].join('') === '1021' ? 0 : 0.6 + 2.4 * hash(a * 27 + b * 9 + c * 3 + d + 0.3) });
}
const VALID_SET = new Map(VALID.map((v) => [v.bits, v]));
function bitLandscape(cl, t) {
  const sp = 0.42, g = easeOut((t - 0.6) / 3.6);
  for (let b = 0; b < 4096; b++) {
    const x = ((b & 63) - 31.5) * sp, z = ((b >> 6) - 31.5) * sp, v = VALID_SET.get(b);
    if (!v) {
      const w = 0.04 * Math.sin(t * 1.5 + x * 0.3 + z * 0.2);
      for (let q = 0; q < 4; q++) cl.push(x + ((q & 1) - 0.5) * 0.17, w, z + ((q >> 1) - 0.5) * 0.17, 0, 0, 0, 0.075, hash(b) < 0.5 ? T.LIGHT : T.FAINT);
      continue;
    }
    const opt = v.cost === 0, h = 0.4 + (opt ? 7.2 : 2.6 * Math.exp(-v.cost * 1.1)) * g * (opt ? 1 : 1 - 0.55 * g);
    for (let k = 0; k < 16; k++) { const y = (k / 15) * h; cl.push(x, y, z, 0, 0, 0, k === 15 ? 0.26 : 0.12, opt ? T.OCHRE : T.GREEN); }
    for (let q = 0; q < 4; q++) cl.push(x + ((q & 1) - 0.5) * 0.17, 0, z + ((q >> 1) - 0.5) * 0.17, 0, 0, 0, 0.08, opt ? T.OCHRE : T.GREEN);
  }
}
// route graph on the ground: start -> 4 stages x 3 lanes -> goal, hazards, chosen corridor, ship
function routeGraph(cl, t) {
  const sx = (s) => -9 + s * 6, lz = (l) => (l - 1) * 4.6, path = [1, 0, 2, 1];
  groundDisc(cl, 0, -0.05, 0, 19, 0.6, 0.06, T.LIGHT, 0.4);
  const nodes = [];
  for (let s = 0; s < 4; s++) for (let l = 0; l < 3; l++) nodes.push([sx(s), 0.5, lz(l), s, l]);
  const A = [-15.5, 0.5, 0], B = [15.5, 0.5, 0];
  for (let l = 0; l < 3; l++) { line(cl, A, [sx(0), 0.5, lz(l)], 30, 0.06, T.SAGE); line(cl, [sx(3), 0.5, lz(l)], B, 30, 0.06, T.SAGE); }
  for (let s = 0; s < 3; s++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) line(cl, [sx(s), 0.5, lz(a)], [sx(s + 1), 0.5, lz(b)], 32, 0.06, T.SAGE);
  const haz = [[-6, 2.2, 0.0, 1.1], [0.0, -2.3, -4.6, 0.9], [6.2, 2.0, 4.0, 1.0], [-3.2, 1.1, 5.4, 0.7], [3.0, 1.4, -1.6, 0.6]];
  haz.forEach(([x, y, z, r], i) => {
    rock(cl, x, y, z, r, Math.round(300 + 300 * r), t * 0.5 + i, 0.11, T.TERRA, i * 2.1);
    circle3(cl, [x, 0.02, z], [1, 0, 0], [0, 0, 1], 2.2 * r + 0.25 * Math.sin(t * 2 + i), 90, 0.07, T.TERRA);
  });
  for (const [x, y, z, s, l] of nodes) sphere(cl, x, y, z, 0.42, 150, t, 0.12, path[s] === l ? T.GREEN : T.INK);
  sphere(cl, ...A, 0.55, 200, t, 0.12, T.INK); sphere(cl, ...B, 0.55, 200, t, 0.12, T.GREEN);
  const pts = [A, ...path.map((l, s) => [sx(s), 0.5, lz(l)]), B];
  const segL = pts.slice(1).map((p, i) => Math.hypot(p[0] - pts[i][0], p[2] - pts[i][2])), tot = segL.reduce((a, b) => a + b, 0);
  for (let i = 0; i < pts.length - 1; i++) line(cl, pts[i], pts[i + 1], 44, 0.16, T.GREEN, t * 7 - i * 4, 2.2);
  // ship travelling the corridor
  let dd = ((t * 4.2) % (tot + 6)) - 3, k = 0;
  while (k < segL.length - 1 && dd > segL[k]) { dd -= segL[k]; k++; }
  const u = clamp(dd / segL[k], 0, 1), sp = v3(pts[k], v3(pts[k + 1], pts[k], -1), u);
  sphere(cl, sp[0], 1.3, sp[2], 0.5, 220, t, 0.12, T.OCHRE);
}

// Bloch sphere; noisy=true shows the hardware run as a smeared, shortened state
function bloch(cl, t, noisy) {
  const R = 6, c = [0, 0, 0];
  sphere(cl, 0, 0, 0, R, 4600, t * 0.05, 0.075, T.LIGHT);
  circle3(cl, c, [1, 0, 0], [0, 0, 1], R, 540, 0.1, T.SAGE);
  circle3(cl, c, [1, 0, 0], [0, 1, 0], R, 540, 0.08, T.SAGE);
  circle3(cl, c, [0, 0, 1], [0, 1, 0], R, 540, 0.08, T.SAGE);
  for (const s of [-1, 1]) circle3(cl, [0, s * R * 0.7071, 0], [1, 0, 0], [0, 0, 1], R * 0.7071, 380, 0.06, T.LIGHT);
  line(cl, [-7.6, 0, 0], [7.6, 0, 0], 90, 0.06, T.MUTED); line(cl, [0, -7.6, 0], [0, 7.6, 0], 90, 0.06, T.MUTED); line(cl, [0, 0, -7.6], [0, 0, 7.6], 90, 0.06, T.MUTED);
  const th = 0.95 + 0.35 * Math.sin(t * 0.7), ph = t * 0.55;
  const dir = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)], L = noisy ? 0.6 : 1;
  const tone = noisy ? T.TERRA : T.GREEN;
  line(cl, c, v3(c, dir, R * L), 90, 0.15, tone);
  const tip = v3(c, dir, R * L);
  sphere(cl, tip[0], tip[1], tip[2], 0.5, 380, t, 0.13, tone);
  if (!noisy) {
    for (let i = 0; i < 180; i++) {
      const tt = t - i * 0.03, th2 = 0.95 + 0.35 * Math.sin(tt * 0.7), ph2 = tt * 0.55;
      cl.push(R * Math.sin(th2) * Math.cos(ph2), R * Math.cos(th2), R * Math.sin(th2) * Math.sin(ph2), 0, 0, 0, 0.11 * (1 - i / 180), T.GREEN);
    }
  } else {
    for (let i = 0; i < 1600; i++) {
      const j = Math.floor(i / 2) + Math.floor(t * 6) * 0;
      const n = [gauss(j * 3 + 1), gauss(j * 3 + 2), gauss(j * 3 + 3)], rr = R * (0.35 + 0.65 * hash(j * 1.9)) ;
      const p = nrm(v3(dir, n, 0.55)), wob = 0.08 * Math.sin(t * 2 + j);
      cl.push(p[0] * rr + wob, p[1] * rr, p[2] * rr - wob, 0, 0, 0, 0.1 + 0.05 * hash(j), hash(j * 3.1) < 0.6 ? T.TERRA : T.OCHRE);
    }
  }
}

// browser window with Mission Lab sliders and a tiny booster catch that reacts to the wind slider
function browserLab(cl, t) {
  const P = { push: placer(cl, { yaw: -0.3 + 0.03 * Math.sin(t * 0.4), pitch: 0.03 }) }, W = 15, H = 10;
  for (const [x, y, nx, ny] of rrPerim(W, H, 0.6, 0.1)) for (const z of [0, -0.22]) P.push(x, y, z, nx, ny, 0, 0.1, T.INK);
  for (let y = -H / 2 + 0.35; y < H / 2 - 0.3; y += 0.32) for (let x = -W / 2 + 0.35; x < W / 2 - 0.3; x += 0.32) P.push(x, y, -0.25, 0, 0, -1, 0.06, T.FAINT);
  line(P, [-W / 2 + 0.2, H / 2 - 1.1, 0], [W / 2 - 0.2, H / 2 - 1.1, 0], 150, 0.06, T.LIGHT);
  [T.TERRA, T.OCHRE, T.SAGE].forEach((tone, k) => sphere(P, -W / 2 + 0.8 + k * 0.6, H / 2 - 0.55, 0.05, 0.17, 50, 0, 0.1, tone, true));
  for (const [x, y] of rrPerim(6.4, 0.56, 0.28, 0.1)) P.push(x + 0.6, y + H / 2 - 0.55, 0, 0, 0, 0, 0.06, T.LIGHT);
  const ks = [];
  for (let i = 0; i < 3; i++) {
    const y = 2.4 - i * 1.9, x0 = -6.5, x1 = -1.4, k = 0.5 + 0.38 * Math.sin(t * 0.9 + i * 2.1), xk = x0 + (x1 - x0) * k;
    ks.push(k);
    for (let j = 0; j <= 70; j++) { const x = x0 + ((x1 - x0) * j) / 70; P.push(x, y, 0.05, 0, 0, 0, x <= xk ? 0.11 : 0.07, x <= xk ? T.GREEN : T.LIGHT); }
    sphere(P, xk, y, 0.25, 0.3, 150, t, 0.1, T.GREEN);
    line(P, [x0, y + 0.62, 0.05], [x0 + 1.4 + i * 0.5, y + 0.62, 0.05], 18, 0.07, T.MUTED);
  }
  for (const [x, y] of rrPerim(2.6, 0.8, 0.4, 0.08)) P.push(x - 5.2, y - 3.6, 0.05, 0, 0, 0, 0.09, T.GREEN);
  for (let j = 0; j < 18; j++) for (let k = 0; k < 3; k++) P.push(-6.2 + j * 0.115, -3.78 + k * 0.17, 0.05, 0, 0, 0, 0.08, T.GREEN);
  // right panel: tiny catch on a 5 s loop, drift driven by the wind slider
  const cyc = t % 5, land = easeOut(cyc / 3.4), fade = sstep(0, 0.4, cyc) * (1 - sstep(4.5, 4.95, cyc));
  const wind = (ks[0] - 0.5) * 2;
  catchScene(P, t, {
    x: 1.6, y: -4.5, z: 0.3, s: 0.18, sp: 0.2, bsp: 0.16, nFlame: 300, open: 1 - sstep(3.1, 3.6, cyc),
    by: CAUGHT_Y + 20 * (1 - land) ** 2, bx: CATCH_X + 6 * wind * (1 - land) ** 2, roll: -0.25 * wind * (1 - land), flame: cyc < 3.4 ? 1 : 0, bsize: fade,
  });
  line(P, [0.4, -4.55, 0.3], [6.6, -4.55, 0.3], 70, 0.07, T.SAGE);
}

// ================================================================== slides
export function buildSlides() {
  const S = [];

  // 01 OPEN ----------------------------------------------------------------
  S.push({
    id: 'open', dur: 8.5, cls: 'veil',
    states: [
      {
        at: 0, trans: 1.6, style: 'wipe', sweep: 'radial', cam: (t) => rig([0, 0, 0], 47 - 3 * easeOut(t / 5), 0.3 + 0.03 * t, 0.16, 11.5),
        shape: { frame(t, cl) {
          planet(cl, { x: 0, y: 0, z: 0, r: 9, n: 26000, spin: t * 0.16, tilt: 0.41, dot: 0.17, seed: 1.3 });
          ring(cl, 0, 0, 0, 13.2, 13.2, 1100, 0.085, T.SAGE, { tilt: 0.32, rot: 0.2, flow: t * 2.2, flowK: 40 });
          stars(cl, t, 1600, 150, T.LIGHT, 0.55);
        } },
      },
      {
        at: 3.7, trans: 2.6, spread: 0.32, sweep: 'up', cam: (t) => rig([0, 6.6, 0], 42, -0.38 + 0.025 * t, 0.1, 10.2),
        shape: { frame(t, cl) {
          booster(cl, { x: 0, y: 1.6 + 0.3 * Math.sin(t * 1.3), z: 0, yaw: 0.5 + 0.06 * t, roll: 0.025 * Math.sin(t * 0.9), flame: 1, t, sp: 0.1 });
          groundDisc(cl, 0, -4.4, 0, 15, 0.42, 0.075, T.SAGE, 0.55);
          stars(cl, t, 1600, 150, T.LIGHT, 0.55);
        } },
      },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Bay Valley Hacks 2026 · Elevate the Ordinary</div>
      <div class="h xxl slam" data-d="0.5" style="left:100px;top:325px;font-size:230px">CHOPSTICKS</div>
      <div class="sub big" style="left:110px;top:590px;width:840px">
        <div class="ln" data-d="1.3"><span>Self-landing rocket code.</span></div>
        <div class="ln acc" data-d="1.5"><span>At anyone's fingertips.</span></div></div>
      <div class="tag fx" data-d="2.2" style="left:110px;top:760px">Track · Best AI/ML</div>
      <div class="foot fx" data-d="2.6">Real NASA data · four ML + quantum prongs · every model vs a baseline · runs in a browser</div>`,
  });

  // 02 PROBLEM -------------------------------------------------------------
  S.push({
    id: 'problem', dur: 9.5, cls: 'veil',
    states: [
      {
        at: 0, trans: 2.4, spread: 0.25, sweep: 'y', cam: (t) => rig([2.6, 12.5, 0], 62, -0.62 + 0.02 * t, 0.05, 14.6),
        shape: { frame(t, cl) {
          catchScene(cl, t, { open: 0, by: CAUGHT_Y + 0.04 * Math.sin(t * 1.1) });
          groundDisc(cl, 2.6, 0, 0, 17, 0.55, 0.08, T.SAGE, 0.5);
          stars(cl, t, 1200, 150, T.LIGHT, 0.55);
        } },
      },
      {
        at: 4.6, trans: 2.4, spread: 0.3, sweep: 'radial', cam: (t) => rig([0, 6.0, 0], 40, -0.36 + 0.02 * t, 0.1, 9.4),
        shape: { frame(t, cl) {
          padlock(cl, t, { x: 0, y: 0, z: 0, yaw: 0.3 + 0.06 * Math.sin(t * 0.5) });
          stars(cl, t, 1200, 150, T.LIGHT, 0.55);
        } },
      },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>The problem</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Up until now,</span></div>
        <div class="ln" data-d="0.55"><span>only the <span class="acc">elite</span></span></div>
        <div class="ln gray" data-d="0.7"><span>had this code.</span></div></div>
      <div class="quote fx" data-d="1.6" style="left:128px;top:590px;width:790px">Up until now, only the elite and the cream of the crop had the code to make rockets land by themselves.</div>
      <div class="sub fx" data-d="2.6" style="left:110px;top:800px;width:780px">Guidance, control and the tower catch live inside a few rocket companies and agencies: closed code, costly tools, years of expertise.</div>`,
  });

  // 03 PITCH ---------------------------------------------------------------
  const you = () => textDots(['YOU'], '400 760px "Bebas Neue"', 800, 5, 'you');
  S.push({
    id: 'pitch', dur: 9.5, cls: 'veil',
    states: [
      {
        at: 0, trans: 2.0, spread: 0.28, sweep: 'x', cam: (t) => rig([0, 0, 0], 66, -0.22 + 0.03 * t, 0.04, 15.5),
        shape: { frame(t, cl) {
          textCloud(cl, you(), { sc: 0.028, dot: 0.16, off: 0.24, depth: 1.2, tone: () => T.GREEN, wave: (x, y) => 0.5 * Math.sin(t * 1.3 + x * 0.22 + y * 0.1) });
          stars(cl, t, 1200, 150, T.LIGHT, 0.55);
        } },
      },
      {
        at: 3.4, trans: 2.4, spread: 0.25, sweep: 'radial', cam: (t) => rig([0, 0.2, 0], 44, -0.3 + 0.02 * t, 0.08, 10.3),
        shape: { frame(t, cl) { phoneScene(cl, t); stars(cl, t, 1200, 150, T.LIGHT, 0.55); } },
      },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>The pitch</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>What if anyone</span></div>
        <div class="ln" data-d="0.55"><span>had it at their</span></div>
        <div class="ln acc" data-d="0.7"><span>fingertips?</span></div></div>
      <div class="sub big fx" data-d="1.6" style="left:110px;top:600px;width:860px"><span class="strike" data-d="2.3">the elite</span> &nbsp;·&nbsp; <span class="strike" data-d="2.7">the cream of the crop</span></div>
      <div class="sub big fx" data-d="3.2" style="left:110px;top:665px;width:860px">→ <b class="acc">any ordinary person</b>, with a laptop.</div>
      <div class="sub fx" data-d="4.0" style="left:110px;top:790px;width:780px">Chopsticks is a complete mission brain: pick a world, dodge asteroids, plan a route, catch the booster. All in a browser.</div>`,
  });

  // 04 PIPELINE -------------------------------------------------------------
  S.push({
    id: 'pipeline', dur: 10, cls: 'top',
    states: [{
      at: 0, trans: 2.3, spread: 0.2, sweep: 'x', cam: (t) => rig([0, 0.4, 0], 40, 0.05 * Math.sin(t * 0.3), 0.14, 0, 2.1),
      shape: { frame(t, cl) { pipeline(cl, t); stars(cl, t, 900, 150, T.LIGHT, 0.5); } },
    }],
    onFrame(t, eng, L) {
      if (!L._pl) L._pl = [...L.querySelectorAll('.plab')];
      L._pl.forEach((el, i) => { const [x, y] = eng.project([PX[i], -3.9, 0]); el.style.left = `${x.toFixed(1)}px`; el.style.top = `${y.toFixed(1)}px`; });
    },
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>The pipeline · one autonomous mission</div>
      <div class="h m2" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Comms go dark.</span></div>
        <div class="ln gray" data-d="0.55"><span>The ship decides.</span></div></div>
      <div class="sub fx" data-d="1.0" style="left:1080px;top:200px;width:720px">One mission brain, four prongs. Each one is a real model, trained on real data, checked against a simple baseline.</div>
      <div class="plab fx" data-d="1.2"><b><small>01</small>Habitability</b><span>Which exoplanet is worth the trip?</span><em>Gradient boosting</em></div>
      <div class="plab fx" data-d="1.45"><b><small>02</small>NEO hazard</b><span>What is in the way, live?</span><em>Gradient boosting</em></div>
      <div class="plab fx" data-d="1.7"><b><small>03</small>Route</b><span>Safest corridor through it</span><em>QAOA · 12 qubits</em></div>
      <div class="plab fx" data-d="1.95"><b><small>04</small>Booster catch</b><span>Land it in the chopsticks</span><em>PID + PPO residual</em></div>`,
  });

  // 05 HABITABILITY -------------------------------------------------------
  const hi = new Set();
  for (let i = 0; hi.size < 70; i++) hi.add(Math.floor(hash(i * 3.17 + 0.71) * 5565));
  S.push({
    id: 'habitability', dur: 11, cls: 'veil',
    states: [
      {
        at: 0, trans: 2.2, spread: 0.24, sweep: 'radial', cam: (t) => rig([0, 0, 0], 46, -0.3 + 0.03 * t, 0.5, 10.8),
        shape: { frame(t, cl) { starSystem(cl, t); stars(cl, t, 1200, 150, T.LIGHT, 0.5); } },
      },
      {
        at: 5.0, trans: 2.4, spread: 0.2, sweep: 'x', cam: (t) => rig([0, 0, 0], 44, -0.36 + 0.02 * t, 0.62, 10.3),
        shape: { frame(t, cl) { unitChart(cl, t, { n: 5565, cols: 107, sp: 0.3, x: 0, y: 0, z: 0, hi, lift: 3.4, liftAt: 6.2 }); stars(cl, t, 1200, 150, T.LIGHT, 0.5); } },
      },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Prong 1 · Habitability ML</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Which worlds</span></div>
        <div class="ln gray" data-d="0.55"><span>could host life?</span></div></div>
      <div class="sub fx" data-d="1.1" style="left:110px;top:440px;width:800px"><b>${cnt(5565, 0, 1.1, 'data-sep="1"')}</b> confirmed exoplanets from the NASA Exoplanet Archive, labelled by the PHL Habitable Worlds Catalog. Only <b class="acc">70</b> are positives: 1.3%.</div>
      <div class="cmp fx" data-d="1.8" style="left:110px;top:610px">
        <div class="cap"><span>PR-AUC · stratified 5-fold CV</span><span>higher is better</span></div>
        ${row('Gradient boosting', 0.919, cnt(0.919, 3, 2.0), 1.9, 'win')}
        ${row('HWC flux/size rule', 0.707, '0.707', 2.1)}
        ${row('Logistic regression', 0.459, '0.459', 2.25)}
        ${row('Random', 0.013, '0.013', 2.4)}
      </div>
      <div class="tag fx" data-d="2.8" style="left:110px;top:880px">Recall 0.79 · Precision 0.92</div>
      <div class="spec fx" data-d="3.4" style="left:110px;top:950px;white-space:normal;width:820px"><b>PR-AUC</b> = how well a model finds the rare positives (1.0 is perfect). <b>Gradient boosting</b> = hundreds of small decision trees voting together.</div>`,
  });

  // 06 NEO HAZARD -------------------------------------------------------------
  S.push({
    id: 'neo', dur: 10.5, cls: 'veil',
    states: [
      {
        at: 0, trans: 2.3, spread: 0.24, sweep: 'x', cam: (t) => rig([0, 0, 0], 48, 0.5 + 0.03 * t, 0.42, 11.3),
        shape: { frame(t, cl) { neoField(cl, t); stars(cl, t, 1200, 150, T.LIGHT, 0.5); } },
      },
      {
        at: 5.0, trans: 2.4, spread: 0.26, sweep: 'radial', cam: (t) => rig([0, 0, 0], 34, 0.25 + 0.025 * t, 0.2, 8.0),
        shape: { frame(t, cl) { earthLive(cl, t); stars(cl, t, 1200, 150, T.LIGHT, 0.5); } },
      },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Prong 2 · NEO hazard ML</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Is anything</span></div>
        <div class="ln gray" data-d="0.55"><span>headed our way?</span></div></div>
      <div class="sub fx" data-d="1.1" style="left:110px;top:440px;width:800px"><b>${cnt(42966, 0, 1.1, 'data-sep="1"')}</b> near-Earth asteroids from JPL SBDB, <b>2,552</b> flagged hazardous (5.9%). Live feeds: NASA NeoWs close approaches, NOAA DONKI solar flares, plus synthetic debris.</div>
      <div class="cmp fx" data-d="1.8" style="left:110px;top:620px">
        <div class="cap"><span>PR-AUC · stratified 5-fold CV</span><span>axis 0 – 0.30</span></div>
        ${row('Gradient boosting', 0.24 / 0.3, cnt(0.24, 3, 2.0), 1.9, 'win')}
        ${row('Logistic regression', 0.138 / 0.3, '0.138', 2.1)}
        ${row('Random', 0.059 / 0.3, '0.059', 2.25)}
      </div>
      <div class="spec fx" data-d="2.6" style="left:110px;top:822px">ROC-AUC 0.829 vs logistic 0.750</div>
      <div class="tag light fx" data-d="3.0" style="left:110px;top:875px">No cheating: brightness (H) &amp; closest orbit distance (MOID) hidden, they define the label</div>
      <div class="quote fx" data-d="3.6" style="left:128px;top:945px;font-size:34px">1.7× better than the baseline at spotting hazards.</div>`,
  });

  // 07 QAOA ROUTE ------------------------------------------------------------
  S.push({
    id: 'route', dur: 10.5, cls: 'veil',
    states: [
      {
        at: 0, trans: 2.0, spread: 0.2, sweep: 'x', cam: (t) => rig([0, 1.2, 0], 42, -0.62 + 0.03 * t, 0.52, 9.8),
        shape: { frame(t, cl) { bitLandscape(cl, t); stars(cl, t, 1000, 150, T.LIGHT, 0.5); } },
      },
      {
        at: 4.6, trans: 2.4, spread: 0.24, sweep: 'x', cam: (t) => rig([0, 0, 0], 46, -0.34 + 0.02 * t, 0.78, 10.8),
        shape: { frame(t, cl) { routeGraph(cl, t); stars(cl, t, 1000, 150, T.LIGHT, 0.5); } },
      },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Prong 3 · QAOA route planning</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Plan the</span></div>
        <div class="ln gray" data-d="0.55"><span>safest corridor.</span></div></div>
      <div class="stats" style="left:110px;top:445px">
        <div class="stat fx" data-d="1.1"><b>12<small>qubits</small></b><span><em>QUBO = route as a yes/no puzzle</em>4 stages × 3 lanes, 81 valid corridors</span></div>
        <div class="stat fx" data-d="1.6"><b class="acc">51/51</b><span><em>QAOA · 1,024 shots</em>matched the exact brute-force optimum</span></div>
        <div class="stat fx" data-d="2.1"><b>${cnt(23.5, 1, 2.1)}<small>%</small></b><span><em>baseline · random sampling</em>same 1,024 shots</span></div>
        <div class="stat fx" data-d="2.6"><b class="acc">QAOA</b><span><em>what it is</em>a quantum algorithm that finds the best combination</span></div>
      </div>
      <div class="foot fx" data-d="3.2">Every mission is seeded: a new layout each run, always checked against brute force.</div>`,
  });

  // 08 BOOSTER CATCH ---------------------------------------------------------
  const pose = (t) => {
    const e = clamp(t / 7.0, 0, 1), u = 1 - e;
    const x = (tt) => { const uu = 1 - clamp(tt / 7.0, 0, 1); return CATCH_X + 2.8 * Math.pow(uu, 1.6) * Math.sin(1.25 * tt + 0.5); };
    const vx = (x(t + 0.05) - x(t - 0.05)) / 0.1;
    return { bx: x(t), by: CAUGHT_Y + 19 * u * u + 0.04 * Math.sin(t * 1.4) * e, roll: clamp(-0.07 * vx, -0.14, 0.14), vx, e };
  };
  S.push({
    id: 'catch', dur: 12, cls: 'veil',
    states: [{
      at: 0, trans: 2.3, spread: 0.24, sweep: 'y', cam: (t) => rig([2.6, 15 - 2.5 * easeInOut(t / 7), 0], 64, -0.66 + 0.015 * t, 0.07, 15),
      shape: { frame(t, cl) {
        const p = pose(t), fl = t < 7 ? 0.55 + 0.45 * sstep(3.5, 6.2, t) : Math.max(0, 1 - (t - 7) / 0.35);
        catchScene(cl, t, { open: 1 - sstep(6.2, 7.3, t), bx: p.bx, by: p.by, roll: p.roll, flame: fl, bsp: 0.1 });
        const o = { x: p.bx, y: p.by, z: 0, roll: p.roll };
        const side = p.vx > 0 ? 1 : -1, k = (1 - p.e) * sstep(0.4, 1.2, Math.abs(p.vx));
        rcsPuff(cl, o, side, k, t); rcsPuff(cl, o, -side, 0, t);
        for (let i = 0; i < 70; i++) { const u = i / 69, y = p.by - 1 + (CAUGHT_Y - p.by + 1) * u; cl.push(p.bx + (CATCH_X - p.bx) * u, y, 0, 0, 0, 0, 0.07 * (1 - p.e) * (Math.floor(u * 24) % 2), T.GREEN); }
        groundDisc(cl, 2.6, 0, 0, 17, 0.55, 0.08, T.SAGE, 0.5);
        stars(cl, t, 1000, 150, T.LIGHT, 0.5);
      } },
    }],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Prong 4 · Booster catch</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Catch it with</span></div>
        <div class="ln gray" data-d="0.55"><span>chopsticks.</span></div></div>
      <div class="sub fx" data-d="1.1" style="left:110px;top:425px;width:860px"><b>PID</b> (classic feedback control) flies; <b>PPO</b> (reinforcement learning, trial and reward) adds small fixes.</div>
      <div class="stats" style="left:110px;top:540px;width:820px">
        <div class="stat fx" data-d="1.8">${pctB(LANDING.rl, 1.8)}<span><em>RL autopilot · PID + PPO residual</em>caught · 95% CI ${LANDING.rlCI}</span></div>
        <div class="stat fx" data-d="2.2">${pctB(LANDING.pid, 2.2)}<span><em>baseline · tuned tower-aware PID</em>caught · 95% CI ${LANDING.pidCI}</span></div>
      </div>
      <div class="verdict fx" data-d="2.9" style="left:110px;top:812px"><b>Learned, not hand-coded:</b> RL matches an expert controller.</div>
      <div class="spec fx" data-d="3.2" style="left:110px;top:862px">${LANDING.episodes.toLocaleString('en-US')} randomized held-out episodes, same seeds · Mission Lab grid ${pctT(LANDING.rlLab)} vs ${pctT(LANDING.pidLab)}<br>No RCS ${pctT(LANDING.rlNoRcs)} vs ${pctT(LANDING.pidNoRcs)} · QAOA thruster table in the loop ${pctT(LANDING.rcsQaoa)} vs exact ${pctT(LANDING.rcsExact, 1)}</div>
      <div class="tags" style="left:110px;top:934px"><div class="tag fx" data-d="3.6">RCS side-thruster table · QAOA · 289/289 exact</div><div class="tag warn fx" data-d="3.9">Offline · not in the control loop</div></div>
      <div class="foot fx" data-d="3.6">Catch window: ${LANDING.criteria}</div>`,
  });

  // 09 METRICS ---------------------------------------------------------------
  const GX = [-7.5, -2.5, 2.5, 7.5];
  const VALS = [[0.919, 0.707], [0.24, 0.138], [1.0, 0.235], [LANDING.rl == null ? null : LANDING.rl / 100, LANDING.pid == null ? null : LANDING.pid / 100]];
  S.push({
    id: 'metrics', dur: 10, cls: 'veil',
    states: [{
      at: 0, trans: 2.3, spread: 0.22, sweep: 'up', cam: (t) => rig([0, 4.4, 0], 40, -0.5 + 0.02 * t, 0.26, 9.4),
      shape: { frame(t, cl) {
        for (let g = 0; g < 4; g++) for (let j = 0; j < 2; j++) {
          const v = VALS[g][j], ph = v == null, h = 10 * (ph ? 0.5 : v) * easeOut4((t - 0.8 - g * 0.3 - j * 0.12) / 1.5);
          bar(cl, GX[g] + (j ? 0.95 : -0.95), 0, 0, 1.5, 1.5, h, 0.11, j ? T.SAGE : T.GREEN, ph);
        }
        for (let i = -26; i <= 26; i++) for (let k = -8; k <= 8; k++) cl.push(i * 0.45, -0.05, k * 0.45, 0, 0, 0, 0.05, T.LIGHT);
        stars(cl, t, 900, 150, T.LIGHT, 0.5);
      } },
    }],
    onFrame(t, eng, L) {
      if (!L._gl) L._gl = [...L.querySelectorAll('.glab')];
      L._gl.forEach((el, i) => { const [x, y] = eng.project([GX[i], -0.6, 1.6]); el.style.left = `${x.toFixed(1)}px`; el.style.top = `${y.toFixed(1)}px`; });
    },
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Honest metrics</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Every model vs</span></div>
        <div class="ln gray" data-d="0.55"><span>a simple baseline.</span></div></div>
      <div class="mt fx" data-d="1.0" style="left:110px;top:450px">
        <table>
          <tr><th>Prong</th><th>Production</th><th>Best baseline</th><th>Metric</th></tr>
          <tr class="fx" data-d="1.3"><td>Habitability</td><td class="n"><b>0.919</b></td><td class="n">0.707 rule</td><td>PR-AUC · 5-fold CV</td></tr>
          <tr class="fx" data-d="1.6"><td>NEO hazard</td><td class="n"><b>0.240</b></td><td class="n">0.138 logistic</td><td>PR-AUC · 5-fold CV</td></tr>
          <tr class="fx" data-d="1.9"><td>QAOA route</td><td class="n"><b>51/51</b></td><td class="n">23.5% random</td><td>exact optimum found</td></tr>
          <tr class="fx" data-d="2.2"><td>Booster catch</td><td class="n"><b>${pctT(LANDING.rl)}</b></td><td class="n">${pctT(LANDING.pid)} PID</td><td>catch rate · <b class="tie">matches expert</b></td></tr>
        </table>
      </div>
      <div class="legend fx" data-d="2.6" style="left:110px;top:870px"><i class="g"></i>production model <i class="s"></i>best simple baseline</div>
      <div class="glab fx" data-d="1.2">Habitability</div><div class="glab fx" data-d="1.5">NEO hazard</div><div class="glab fx" data-d="1.8">Route</div><div class="glab fx" data-d="2.1">Catch</div>`,
  });

  // 10 THEN VS NOW --------------------------------------------------------
  const blochCam = (t) => rig([0, 0, 0], 40, 0.55 + 0.03 * t, 0.28, 9.4);
  S.push({
    id: 'v2', dur: 11, cls: 'veil',
    states: [
      { at: 0, trans: 2.2, spread: 0.24, sweep: 'radial', cam: blochCam, shape: { frame(t, cl) { bloch(cl, t, false); stars(cl, t, 1000, 150, T.LIGHT, 0.5); } } },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Then vs now · original AEGIS-NAV → Chopsticks</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>From a demo</span></div>
        <div class="ln acc" data-d="0.55"><span>to the real thing.</span></div></div>
      <div class="mt fx" data-d="1.0" style="left:110px;top:440px">
        <table>
          <tr><th></th><th>Original</th><th>Chopsticks</th></tr>
          <tr class="fx" data-d="1.3"><td>Data</td><td>12 made-up points</td><td><b>5,565 planets + 42,966 asteroids</b></td></tr>
          <tr class="fx" data-d="1.6"><td>Confidence</td><td>hard-coded 0.94</td><td><b>real, tested on unseen data</b></td></tr>
          <tr class="fx" data-d="1.9"><td>Threat</td><td>hand-written formula</td><td><b>trained model, 1.7× baseline</b></td></tr>
          <tr class="fx" data-d="2.2"><td>Route</td><td>quantum result ignored</td><td><b>quantum picks it, 51/51 exact</b></td></tr>
          <tr class="fx" data-d="2.5"><td>Landing</td><td>none</td><td><b>AI booster catch, ${pctT(LANDING.rl)}</b></td></tr>
          <tr class="fx" data-d="2.8"><td>Proof</td><td>0 tests</td><td><b>47 tests + model cards</b></td></tr>
        </table>
      </div>
      <div class="spec fx" data-d="3.4" style="left:110px;top:940px">Quantum plans offline and is checked by an exact solver every run · never in the real-time control loop</div>`,
  });

  // 10b WHY AI/ML · ELEVATE THE ORDINARY -----------------------------------
  S.push({
    id: 'why', dur: 11, cls: 'veil',
    states: [{
      at: 0, trans: 2.0, spread: 0.28, sweep: 'x', cam: (t) => rig([0, 0, 0], 66, -0.22 + 0.03 * t, 0.04, 15.5),
      shape: { frame(t, cl) {
        textCloud(cl, you(), { sc: 0.028, dot: 0.16, off: 0.24, depth: 1.2, tone: () => T.GREEN, wave: (x, y) => 0.5 * Math.sin(t * 1.3 + x * 0.22 + y * 0.1) });
        stars(cl, t, 1200, 150, T.LIGHT, 0.55);
      } },
    }],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Why Best AI/ML · Why it elevates the ordinary</div>
      <div class="h m2" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>AI makes every call.</span></div>
        <div class="ln acc" data-d="0.55"><span>Anyone can run it.</span></div></div>
      <div class="sub fx" data-d="1.2" style="left:110px;top:430px;width:860px"><b>AI/ML:</b> destination and hazard models learn from <b>real NASA data</b>. The landing policy learns from <b>simulated flights</b>. All are tested on held-out examples.</div>
      <div class="sub fx" data-d="2.2" style="left:110px;top:600px;width:860px"><b>Ordinary → elevated:</b> booster-catch autopilots used to live only inside elite rocket companies. Now it runs in <b class="acc">any browser</b>, and retrains on an ordinary laptop in about 6 minutes. No lab, no GPU.</div>
      <div class="tag fx" data-d="3.2" style="left:110px;top:800px">Fly it · tweak the wind · retrain it yourself</div>`,
  });

  // 11 DEMO -------------------------------------------------------------------
  S.push({
    id: 'demo', dur: 10.5, cls: 'veil',
    states: [{
      at: 0, trans: 2.3, spread: 0.22, sweep: 'x', cam: (t) => rig([0, 0, 0], 42, -0.3 + 0.02 * t, 0.06, 10.6),
      shape: { frame(t, cl) { browserLab(cl, t); stars(cl, t, 1000, 150, T.LIGHT, 0.5); } },
    }],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Try it · live demo</div>
      <div class="h m" style="left:104px;top:160px">
        <div class="ln" data-d="0.4"><span>Your turn at</span></div>
        <div class="ln gray" data-d="0.55"><span>the controls.</span></div></div>
      <div class="routes" style="left:110px;top:440px;width:880px">
        <div class="r fx" data-d="1.0"><code>/</code><span>Landing page: the story and the four prongs</span></div>
        <div class="r fx" data-d="1.3"><code>/#/demo</code><span>Full pipeline. Hit <b>Simulate comms blackout</b></span></div>
        <div class="r fx" data-d="1.6"><code>/#/lab</code><span>Mission Lab: wind ±20 m/s · mass ×0.8–1.3 · offset ±80 m, RL vs PID side by side</span></div>
      </div>
      <div class="term fx" data-d="2.0" style="left:110px;top:700px;width:920px">
        <div class="bar3"><i></i><i></i><i></i></div>
        <span class="l"><span class="p">$ </span><span class="type" data-d="2.4" data-cps="44">cd backend &amp;&amp; uvicorn main:app --port 8000</span></span>
        <span class="l"><span class="p">$ </span><span class="type" data-d="3.6" data-cps="44">cd frontend &amp;&amp; VITE_API_URL=http://localhost:8000 npm run dev</span></span>
        <span class="l ok"><span class="type" data-d="5.3" data-cps="60">➜  Local: http://localhost:5173/</span></span>
      </div>`,
  });

  // 12 CLOSE -------------------------------------------------------------------
  const wordmark = () => textDots(['CHOP', 'STICKS'], '400 480px "Bebas Neue"', 430, 5, 'chopsticks');
  S.push({
    id: 'close', dur: 10, cls: 'veil',
    states: [
      {
        at: 0, trans: 2.3, spread: 0.24, sweep: 'y', cam: (t) => rig([2.6, 12.5, 0], 64, 0.5 + 0.03 * t, 0.12, 15),
        shape: { frame(t, cl) {
          catchScene(cl, t, { open: 0, by: CAUGHT_Y + 0.04 * Math.sin(t * 1.1) });
          groundDisc(cl, 2.6, 0, 0, 17, 0.55, 0.08, T.SAGE, 0.5);
          stars(cl, t, 1200, 150, T.LIGHT, 0.55);
        } },
      },
      {
        at: 3.4, trans: 2.6, spread: 0.3, sweep: 'x', cam: (t) => rig([0, 0, 0], 66, -0.2 + 0.02 * t, 0.04, 15.5),
        shape: { frame(t, cl) {
          textCloud(cl, wordmark(), { sc: 0.022, dot: 0.15, off: 0.22, depth: 1.1, tone: (ln) => (ln === 0 ? T.INK : T.GREEN), wave: (x, y) => 0.45 * Math.sin(t * 1.2 + x * 0.25 + y * 0.12) });
          stars(cl, t, 1200, 150, T.LIGHT, 0.55);
        } },
      },
    ],
    html: `<div class="kicker fx" data-d="0.3" style="left:110px;top:120px"><i></i>Bay Valley Hacks 2026 · Best AI/ML</div>
      <div class="h l" style="left:104px;top:170px">
        <div class="ln" data-d="0.4"><span>Elevate the</span></div>
        <div class="ln acc" data-d="0.6"><span class="serif">ordinary.</span></div></div>
      <div class="sub big fx" data-d="1.4" style="left:110px;top:540px;width:860px">Rocket-landing code, <b class="acc">at your fingertips.</b></div>
      <div class="tag fx" data-d="2.0" style="left:110px;top:650px">github.com/735meis/chopsticks</div>
      <div class="sub fx" data-d="2.6" style="left:110px;top:740px;width:780px">Real NASA data. Four AI prongs, each beating or matching its baseline. Quantum route planning, verified every run.</div>
      <div class="foot fx" data-d="3.0">Teaching simulator (rigid 2-D booster), not SpaceX software · press B for the appendix</div>`,
  });

  // A1 FULL METRICS ------------------------------------------------------------
  const apxShape = (seed) => ({ frame(t, cl) {
    planet(cl, { x: 0, y: 0, z: 0, r: 7, n: 12000, spin: t * 0.08, tilt: 0.41, dot: 0.12, seed, land: T.SAGE, sea: T.LIGHT });
    stars(cl, t, 1000, 150, T.LIGHT, 0.5);
  } });
  const apxCam = (t) => rig([0, 0, 0], 40, 0.2 + 0.02 * t, 0.15, 13.5);
  S.push({
    id: 'apx-metrics', dur: 30, cls: 'apx', appendix: true,
    states: [{ at: 0, trans: 2.0, spread: 0.2, sweep: 'x', cam: apxCam, shape: apxShape(0.7) }],
    html: `<div class="kicker fx" data-d="0.2" style="left:110px;top:110px"><i></i>Appendix A1 · full metrics</div>
      <div class="h s" style="left:104px;top:140px"><div class="ln" data-d="0.3"><span>The numbers, <span class="gray">all of them.</span></span></div></div>
      <div class="apxbody fx" data-d="0.6">
        <table>
          <tr><th>Prong</th><th>Production model</th><th>Baselines</th><th>Evaluation</th></tr>
          <tr><td>1 · Habitability</td><td class="n">GB PR-AUC <b>0.919</b><br>recall 0.79 · precision 0.92</td><td class="n">rule 0.707 · logistic 0.459<br>random 0.013</td><td>5,565 planets, 70 positives (1.3%), stratified 5-fold CV</td></tr>
          <tr><td>2 · NEO hazard</td><td class="n">GB PR-AUC <b>0.240</b><br>ROC-AUC 0.829</td><td class="n">logistic 0.138 / 0.750<br>random 0.059</td><td>42,966 NEAs, 2,552 PHAs, 5-fold CV; H &amp; MOID excluded</td></tr>
          <tr><td>3 · QAOA route</td><td class="n"><b>51/51</b> exact optimum</td><td class="n">random 23.5%</td><td>12 qubits, 1,024 shots; median 2.05 s vs 1.2 ms brute force</td></tr>
          <tr><td>4 · RCS table</td><td class="n">QAOA <b>289/289</b> cells<br>closed loop ${pctT(LANDING.rcsQaoa)}</td><td class="n">brute force<br>exact ${pctT(LANDING.rcsExact, 1)}</td><td>8 qubits, precomputed offline; not in the control loop</td></tr>
          <tr><td>4 · Booster catch</td><td class="n">RL residual <b>${pctT(LANDING.rl)}</b><br>95% CI ${LANDING.rlCI}</td><td class="n">tuned PID ${pctT(LANDING.pid)}<br>95% CI ${LANDING.pidCI}</td><td>${LANDING.episodes.toLocaleString('en-US')} randomized held-out episodes, same seeds. <b>Statistical tie.</b></td></tr>
          <tr><td>4 · Stress tests</td><td class="n">RL ${pctT(LANDING.rlLab)} · ${pctT(LANDING.rlNominal)} · ${pctT(LANDING.rlNoRcs)}</td><td class="n">PID ${pctT(LANDING.pidLab)} · ${pctT(LANDING.pidNominal)} · ${pctT(LANDING.pidNoRcs)}</td><td>Mission Lab grid · nominal · RCS disabled</td></tr>
          <tr><td>IBM hardware</td><td class="n">P(opt) <b>2.4%</b></td><td class="n">ideal 9.1% · random 0.39%</td><td>ibm_marrakesh, one QUBO, once, 3 s QPU, 4,096 shots</td></tr>
        </table>
      </div>`,
  });

  // A2 DATA + HONESTY ----------------------------------------------------------
  S.push({
    id: 'apx-sources', dur: 30, cls: 'apx', appendix: true,
    states: [{ at: 0, trans: 2.0, spread: 0.2, sweep: 'x', cam: (t) => rig([0, 0, 0], 40, 1.4 + 0.02 * t, 0.15, 13.5), shape: apxShape(2.9) }],
    html: `<div class="kicker fx" data-d="0.2" style="left:110px;top:110px"><i></i>Appendix A2 · data, tools, limits</div>
      <div class="h s" style="left:104px;top:140px"><div class="ln" data-d="0.3"><span>Sources <span class="gray">&amp; honesty.</span></span></div></div>
      <div class="apxbody cols fx" data-d="0.6">
        <div><h4>Data &amp; tools</h4><ul>
          <li><b>NASA Exoplanet Archive</b> <span>planets</span></li>
          <li><b>PHL Habitable Worlds Catalog</b> <span>habitability labels</span></li>
          <li><b>JPL SBDB</b> <span>asteroid orbits + PHA flags</span></li>
          <li><b>NASA NeoWs</b> <span>live close approaches</span></li>
          <li><b>NOAA / NASA DONKI</b> <span>solar flares</span></li>
          <li><b>Qiskit</b> <span>QAOA + quantum kernel, CPU simulation</span></li>
          <li><b>Gymnasium · Stable-Baselines3</b> <span>booster env + PPO</span></li>
          <li><b>scikit-learn</b> <span>gradient boosting + baselines</span></li>
          <li><b>React Three Fiber</b> <span>3-D mission UI</span></li>
        </ul></div>
        <div><h4>Honesty &amp; limits</h4><ul>
          <li><b>Teaching simulator.</b> <span>Rigid 2-D booster, simple aero. Not SpaceX software or data.</span></li>
          <li><b>Quantum verified.</b> <span>Every quantum answer is checked against an exact solver.</span></li>
          <li><b>Not in the control loop.</b> <span>The booster reads a thruster table precomputed offline.</span></li>
          <li><b>CPU-simulated.</b> <span>Every quantum result in the app; one QUBO also ran once on IBM hardware, outside the app.</span></li>
          <li><b>Baselines everywhere.</b> <span>Every ML model is reported on held-out data next to a simple baseline.</span></li>
          <li><b>NEO hazard is a moderate signal,</b> <span>not a detector.</span></li>
          <li><b>RL ties PID.</b> <span>The residual policy matches a strong tuned PID; it does not beat it. 47 backend tests pass.</span></li>
        </ul></div>
      </div>`,
  });

  return S;
}
