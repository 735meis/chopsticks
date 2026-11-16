// shapes.js : point-cloud builders for the Chopsticks deck.
// A shape is { frame(t, cloud) } and must push the SAME number of points, in the SAME order, on
// every call. The engine builds a slot mapping once per shape and then just streams positions.
// Normals drive the halftone shading (zero normal = flat, unshaded dot). Tones index PALETTE.

export const T = { INK: 0, SAGE: 1, LIGHT: 2, GREEN: 3, TERRA: 4, OCHRE: 5, FAINT: 6, MUTED: 7 };

export class Cloud {
  constructor(cap) {
    this.cap = cap;
    this.P = new Float32Array(cap * 3);
    this.N = new Float32Array(cap * 3);
    this.S = new Float32Array(cap);
    this.C = new Float32Array(cap);
    this.n = 0;
  }
  reset() { this.n = 0; }
  push(x, y, z, nx, ny, nz, s, c) {
    if (this.n >= this.cap) return;
    const i = this.n++, k = i * 3;
    this.P[k] = x; this.P[k + 1] = y; this.P[k + 2] = z;
    this.N[k] = nx; this.N[k + 1] = ny; this.N[k + 2] = nz;
    this.S[i] = s; this.C[i] = c;
  }
}

// ---------------------------------------------------------------- math
export const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
export const lerp = (a, b, k) => a + (b - a) * k;
export const sstep = (a, b, x) => { const k = clamp((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k); };
export const easeInOut = (x) => { x = clamp(x, 0, 1); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
export const easeOut = (x) => 1 - Math.pow(1 - clamp(x, 0, 1), 3);
export const easeOut4 = (x) => 1 - Math.pow(1 - clamp(x, 0, 1), 4);
export function hash(i) { const s = Math.sin(i * 91.3458 + 17.17) * 47453.5453; return s - Math.floor(s); }

// Hilbert-curve index of (x, y) on an n x n grid (n a power of two).
export function hilbert(n, x, y) {
  let d = 0;
  for (let s = n >> 1; s > 0; s >>= 1) {
    const rx = (x & s) > 0 ? 1 : 0, ry = (y & s) > 0 ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) { x = n - 1 - x; y = n - 1 - y; }
      const tmp = x; x = y; y = tmp;
    }
  }
  return d;
}

// placement: scale s, roll about z, pitch about x, yaw about y, then translate
export function placer(cl, o = {}) {
  const s = o.s ?? 1, cr = Math.cos(o.roll || 0), sr = Math.sin(o.roll || 0), cp = Math.cos(o.pitch || 0), sp = Math.sin(o.pitch || 0);
  const cy = Math.cos(o.yaw || 0), sy = Math.sin(o.yaw || 0), ox = o.x || 0, oy = o.y || 0, oz = o.z || 0, ks = (o.size ?? 1) * s;
  return (x, y, z, nx, ny, nz, size, tone) => {
    const px = x * s, py = y * s, pz = z * s;
    const ax = px * cr - py * sr, ay = px * sr + py * cr, mx = nx * cr - ny * sr, my = nx * sr + ny * cr;
    const by = ay * cp - pz * sp, bz = ay * sp + pz * cp, ny2 = my * cp - nz * sp, nz2 = my * sp + nz * cp;
    cl.push(ax * cy + bz * sy + ox, by + oy, -ax * sy + bz * cy + oz, mx * cy + nz2 * sy, ny2, -mx * sy + nz2 * cy, size * ks, tone);
  };
}

// dotted circle with centre c, in-plane unit axes u, v
export function circle3(cl, c, u, v, r, n, dot, tone, flow = null, k = 18) {
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2, ca = Math.cos(a) * r, sa = Math.sin(a) * r;
    const pulse = flow == null ? 1 : 0.35 + 0.65 * Math.max(0, Math.sin(a * k - flow));
    cl.push(c[0] + u[0] * ca + v[0] * sa, c[1] + u[1] * ca + v[1] * sa, c[2] + u[2] * ca + v[2] * sa, 0, 0, 0, dot * pulse, tone);
  }
}

// ---------------------------------------------------------------- primitives
const FIB = {};
export function fib(n) {
  if (FIB[n]) return FIB[n];
  const a = new Float32Array(n * 3), g = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (i / (n - 1)) * 2, r = Math.sqrt(1 - y * y), th = g * i;
    a[i * 3] = Math.cos(th) * r; a[i * 3 + 1] = y; a[i * 3 + 2] = Math.sin(th) * r;
  }
  return (FIB[n] = a);
}

export function sphere(cl, cx, cy, cz, r, n, spin, dot, tone, flat = false) {
  const P = fib(n), c = Math.cos(spin), s = Math.sin(spin);
  for (let i = 0; i < n; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    const X = x * c + z * s, Z = -x * s + z * c;
    if (flat) cl.push(cx + X * r, cy + y * r, cz + Z * r, 0, 0, 0, dot, tone);
    else cl.push(cx + X * r, cy + y * r, cz + Z * r, X, y, Z, dot, tone);
  }
}

// cheap smooth pseudo-noise on the unit sphere (sum of sines)
function landField(x, y, z) {
  return Math.sin(2.3 * x + 0.7) * Math.cos(1.9 * y - 0.3) + 0.65 * Math.sin(3.1 * z + 1.3 + 0.8 * x)
    + 0.45 * Math.sin(5.3 * y + 2.1 * z + 0.4) + 0.3 * Math.cos(7.7 * x - 3.1 * z + 1.9) + 0.18 * Math.sin(11.0 * y + 5.0 * x);
}
const LAND = {};
function landMask(n, seed) {
  const key = n + ':' + seed;
  if (LAND[key]) return LAND[key];
  const P = fib(n), m = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    const f = landField(x + seed, y - seed * 0.7, z + seed * 0.3);
    m[i] = Math.abs(y) > 0.9 ? 2 : f > 0.42 ? 1 : 0;
  }
  return (LAND[key] = m);
}
// planet with continents. o: {x,y,z,r,n,spin,tilt,dot,land,sea,cap,seed}
export function planet(cl, o) {
  const n = o.n, P = fib(n), M = landMask(n, o.seed || 0);
  const c = Math.cos(o.spin || 0), s = Math.sin(o.spin || 0), ct = Math.cos(o.tilt ?? 0.4), st = Math.sin(o.tilt ?? 0.4);
  const r = o.r, dot = o.dot;
  const toneOf = [o.sea ?? T.SAGE, o.land ?? T.GREEN, o.cap ?? T.LIGHT];
  const sizeOf = [dot * 0.82, dot * 1.12, dot * 0.7];
  for (let i = 0; i < n; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    const X = x * c + z * s, Z = -x * s + z * c;
    const X2 = X * ct - y * st, Y2 = X * st + y * ct;
    cl.push(o.x + X2 * r, o.y + Y2 * r, o.z + Z * r, X2, Y2, Z, sizeOf[M[i]] * (o.size ?? 1), toneOf[M[i]]);
  }
}

// lumpy rock (asteroid)
export function rock(cl, cx, cy, cz, r, n, spin, dot, tone, seed) {
  const P = fib(n), c = Math.cos(spin), s = Math.sin(spin), cb = Math.cos(spin * 0.6 + seed), sb = Math.sin(spin * 0.6 + seed);
  for (let i = 0; i < n; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    const bump = 1 + 0.16 * Math.sin(3 * x + seed) * Math.cos(2.4 * y - seed) + 0.1 * Math.sin(5.1 * z + 2 * seed) + 0.25 * (x * 0.6);
    const X = x * c + z * s, Z = -x * s + z * c, Y = y * cb - Z * sb, Z2 = y * sb + Z * cb;
    cl.push(cx + X * r * bump, cy + Y * r * bump * 0.82, cz + Z2 * r * bump, X, Y, Z2, dot, tone);
  }
}

// dotted ellipse in the xz plane (optionally tilted about x), flat dots
export function ring(cl, cx, cy, cz, a, b, n, dot, tone, o = {}) {
  const ti = o.tilt || 0, ct = Math.cos(ti), st = Math.sin(ti), rot = o.rot || 0, cr = Math.cos(rot), sr = Math.sin(rot);
  for (let i = 0; i < n; i++) {
    const th = (i / n) * Math.PI * 2 + (o.phase || 0);
    let x = Math.cos(th) * a, z = Math.sin(th) * b;
    const X = x * cr - z * sr, Z = x * sr + z * cr;
    const y = -Z * st, Z2 = Z * ct;
    const pulse = o.flow ? 0.55 + 0.45 * Math.sin(th * (o.flowK || 24) - o.flow) : 1;
    cl.push(cx + X, cy + y, cz + Z2, 0, 0, 0, dot * pulse, tone);
  }
}

// dotted line segment
export function line(cl, a, b, n, dot, tone, flow = null, k = 1.4) {
  for (let i = 0; i < n; i++) {
    const u = n === 1 ? 0.5 : i / (n - 1);
    const pulse = flow == null ? 1 : 0.45 + 0.55 * Math.max(0, Math.sin(u * k * Math.PI * 2 * (n / 30) - flow));
    cl.push(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, 0, 0, 0, dot * pulse, tone);
  }
}

// faint background stars on a far shell (fixed count); keep R well beyond every camera distance
export function stars(cl, t, n, R, tone = T.LIGHT, dot = 0.3) {
  for (let i = 0; i < n; i++) {
    const u = hash(i * 1.7 + 3), v = hash(i * 2.3 + 11), w = hash(i * 5.1 + 7);
    const th = u * Math.PI * 2, ph = Math.acos(2 * v - 1), rr = R * (0.9 + 0.35 * w);
    const tw = 0.55 + 0.45 * Math.sin(t * (0.8 + w) + i);
    cl.push(Math.sin(ph) * Math.cos(th) * rr, Math.cos(ph) * rr, Math.sin(ph) * Math.sin(th) * rr, 0, 0, 0, dot * tw * (0.5 + w), tone);
  }
}

// ground disc of dots (flat), radius R, spacing sp
export function groundDisc(cl, cx, cy, cz, R, sp, dot, tone, fade = 0.35) {
  const n = Math.round(R / sp);
  for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) {
    const x = i * sp, z = j * sp, d = Math.hypot(x, z) / R;
    const k = d > 1 ? 0 : sstep(1, 1 - fade, d);
    cl.push(cx + x, cy, cz + z, 0, 0, 0, dot * k, tone);
  }
}

// ---------------------------------------------------------------- booster (Super Heavy style)
// local frame: base of the body at y = 0, height 14, radius 1, catch pins at y = PIN_Y on +-z.
export const BOOSTER_H = 14, PIN_Y = 11.0;
const BOOST = {};
function buildBooster(sp) {
  if (BOOST[sp]) return BOOST[sp];
  const A = [], R = 1, H = BOOSTER_H;
  const add = (x, y, z, nx, ny, nz, s, tone) => A.push(x, y, z, nx, ny, nz, s, tone);
  const ringN = Math.round((2 * Math.PI * R) / sp);
  let row = 0;
  for (let y = 0.05; y <= H - 0.2; y += sp * 0.92, row++) {
    for (let i = 0; i < ringN; i++) {
      const a = ((i + (row % 2) * 0.5) / ringN) * Math.PI * 2, nx = Math.cos(a), nz = Math.sin(a);
      let s = sp, tone = T.INK;
      if (y > H - 1.3 && y < H - 0.7) s = i % 3 === 0 ? sp * 0.25 : sp * 1.1; // hot-stage vents
      else if (y < 0.9) tone = T.INK, s = sp * 1.05; // engine skirt
      else if (Math.abs(((y - 0.9) % 1.9) - 0.95) > 0.9) s = sp * 1.25; // weld seams
      add(nx * R, y, nz * R, nx, 0, nz, s, tone);
    }
  }
  // top dome
  for (let r = 0.04; r < R; r += sp * 0.9) {
    const m = Math.max(3, Math.round((2 * Math.PI * r) / sp));
    for (let i = 0; i < m; i++) {
      const a = (i / m) * Math.PI * 2, q = r / R;
      add(Math.cos(a) * r, H - 0.2 + 0.32 * (1 - q * q), Math.sin(a) * r, Math.cos(a) * q * 0.7, 1, Math.sin(a) * q * 0.7, sp, T.INK);
    }
  }
  // grid fins (4) at 45 deg offsets
  for (let f = 0; f < 4; f++) {
    const a = (f * 0.5 + 0.25) * Math.PI, ux = Math.cos(a), uz = Math.sin(a), tx = -uz, tz = ux;
    const cell = 0.18, st = sp * 0.55;
    for (let u = 0; u <= 1.0001; u += st) for (let v = 0; v <= 1.0001; v += st) {
      const gu = (u / cell) % 1, gv = (v / cell) % 1;
      const on = gu < 0.28 || gv < 0.28 || u > 0.98 || v > 0.98;
      if (!on) continue;
      add(ux * (R + 0.04 + u * 1.0), H - 2.7 + v * 1.0, uz * (R + 0.04 + u * 1.0), tx, 0.15, tz, sp * 0.8, T.INK);
    }
  }
  // catch pins (+z / -z)
  for (const sz of [1, -1]) for (let k = 0; k < 6; k++) for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    add(Math.cos(a) * 0.16, PIN_Y + Math.sin(a) * 0.16, sz * (R + 0.05 + k * 0.08), Math.cos(a), Math.sin(a), 0, sp * 0.9, T.INK);
  }
  // engine bells: 3 centre + 10 ring
  const bells = [];
  for (let i = 0; i < 3; i++) bells.push([Math.cos((i / 3) * 6.283) * 0.22, Math.sin((i / 3) * 6.283) * 0.22]);
  for (let i = 0; i < 10; i++) bells.push([Math.cos((i / 10) * 6.283 + 0.3) * 0.66, Math.sin((i / 10) * 6.283 + 0.3) * 0.66]);
  for (const [bx, bz] of bells) for (let j = 0; j < 4; j++) for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2, rr = 0.08 + j * 0.035, y = -j * 0.13;
    add(bx + Math.cos(a) * rr, y, bz + Math.sin(a) * rr, Math.cos(a), -0.4, Math.sin(a), sp * 0.8, T.INK);
  }
  const out = { A: new Float32Array(A), n: A.length / 8 };
  return (BOOST[sp] = out);
}
// o: {x,y,z,s,roll,yaw,flame(0..1),t,sp,tone,nFlame}
export function booster(cl, o) {
  const B = buildBooster(o.sp || 0.12), put = placer(cl, o), A = B.A, tone = o.tone;
  for (let i = 0; i < B.n; i++) {
    const k = i * 8;
    put(A[k], A[k + 1], A[k + 2], A[k + 3], A[k + 4], A[k + 5], A[k + 6], tone ?? A[k + 7]);
  }
  const nF = o.nFlame ?? 1400, fl = o.flame ?? 0, t = o.t || 0, L = 3.2 + 0.6 * Math.sin(t * 13.0) * Math.sin(t * 7.3);
  for (let i = 0; i < nF; i++) {
    const h1 = hash(i * 1.31 + 5), h2 = hash(i * 2.77 + 1), h3 = hash(i * 4.13 + 9);
    const ph = (h1 + t * 1.9) % 1, rr = (0.25 + ph * 0.75) * Math.sqrt(h2) * (0.75 + 0.25 * fl), a = h3 * Math.PI * 2;
    const sz = (o.sp || 0.12) * (1.5 - ph * 1.1) * (fl > 0.02 ? 1 : 0) * (0.6 + 0.4 * fl);
    put(Math.cos(a) * rr, -0.45 - ph * L * fl, Math.sin(a) * rr, 0, 0, 0, sz, ph < 0.3 ? T.OCHRE : ph < 0.75 ? T.TERRA : T.OCHRE);
  }
}

// RCS puffs: small flat bursts on the +-z / +-x sides near the top. side: -1/1, k: 0..1 intensity
export function rcsPuff(cl, o, side, k, t) {
  const put = placer(cl, o);
  for (let i = 0; i < 90; i++) {
    const h1 = hash(i * 3.1 + 2), h2 = hash(i * 1.9 + 4), ph = (h1 + t * 3) % 1;
    put(side * (1.05 + ph * 1.6), BOOSTER_H - 1.0 + (h2 - 0.5) * 0.5 * (0.5 + ph), (hash(i * 7.7) - 0.5) * 0.6 * ph, 0, 0, 0, 0.11 * (1 - ph) * k, T.OCHRE);
  }
}

// ---------------------------------------------------------------- catch tower with chopstick arms
// local frame: tower base centre at origin, column width W, height TOWER_H; arms pivot on the +x face
// at height ARM_Y and reach toward +x. booster centre when caught: x = CATCH_X, z = 0.
export const TOWER_H = 23, ARM_Y = 16.5, CATCH_X = 4.9, TW = 2.4;
const TOWERS = {};
function buildTower(sp) {
  if (TOWERS[sp]) return TOWERS[sp];
  const A = [], W = TW, H = TOWER_H, h = W / 2;
  const add = (x, y, z, nx, ny, nz, s, tone) => A.push(x, y, z, nx, ny, nz, s, tone);
  const corners = [[h, h], [-h, h], [-h, -h], [h, -h]];
  // posts
  for (const [cx, cz] of corners) {
    const l = Math.hypot(cx, cz);
    for (let y = 0; y <= H; y += sp * 0.8) add(cx, y, cz, cx / l, 0, cz / l, sp * 1.25, T.INK);
  }
  // faces: X braces + rungs per bay
  const bay = 1.9, faces = [[[h, h], [h, -h], [1, 0]], [[h, -h], [-h, -h], [0, -1]], [[-h, -h], [-h, h], [-1, 0]], [[-h, h], [h, h], [0, 1]]];
  for (const [a, b, n] of faces) {
    for (let y0 = 0; y0 + bay <= H + 0.01; y0 += bay) {
      const len = Math.hypot(W, bay), m = Math.round(len / (sp * 1.1));
      for (let i = 1; i < m; i++) {
        const u = i / m;
        add(a[0] + (b[0] - a[0]) * u, y0 + bay * u, a[1] + (b[1] - a[1]) * u, n[0], 0, n[1], sp * 0.85, T.INK);
        add(a[0] + (b[0] - a[0]) * u, y0 + bay * (1 - u), a[1] + (b[1] - a[1]) * u, n[0], 0, n[1], sp * 0.85, T.INK);
      }
      const mr = Math.round(W / (sp * 1.1));
      for (let i = 1; i < mr; i++) { const u = i / mr; add(a[0] + (b[0] - a[0]) * u, y0, a[1] + (b[1] - a[1]) * u, n[0], 0, n[1], sp * 0.9, T.INK); }
    }
  }
  // top mast
  for (let y = H; y <= H + 2.2; y += sp * 0.7) add(0, y, 0, 0, 0, 0, sp * 0.9, T.INK);
  // carriage sleeve around the column at arm height
  for (let y = ARM_Y - 0.9; y <= ARM_Y + 0.9; y += sp * 0.8) for (const [a, b, n] of faces) {
    const mm = Math.round(W / (sp * 0.8)) + 2;
    for (let i = 0; i <= mm; i++) { const u = i / mm; add((a[0] + (b[0] - a[0]) * u) * 1.18, y, (a[1] + (b[1] - a[1]) * u) * 1.18, n[0], 0, n[1], sp * 0.95, T.INK); }
  }
  // launch mount: ring of legs + table next to the tower
  const out = { A: new Float32Array(A), n: A.length / 8 };
  return (TOWERS[sp] = out);
}
// arm open angle: 0 = closed (parallel, hugging the booster), 1 = wide open
export function tower(cl, o) {
  const B = buildTower(o.sp || 0.14), put = placer(cl, o), A = B.A, tone = o.tone;
  for (let i = 0; i < B.n; i++) { const k = i * 8; put(A[k], A[k + 1], A[k + 2], A[k + 3], A[k + 4], A[k + 5], A[k + 6], tone ?? A[k + 7]); }
  const open = o.open ?? 1, sp = o.sp || 0.14, armTone = o.armTone ?? tone ?? T.INK;
  const L = 7.4, zc = 1.28, ang = 0.62 * open;
  for (const sz of [1, -1]) {
    const px = TW / 2 + 0.3, pz = sz * zc;
    const dx = Math.cos(ang), dz = sz * Math.sin(ang), nx = -dz * sz, nz = dx * sz; // outward normal
    const m = Math.round(L / (sp * 0.75));
    for (let i = 0; i <= m; i++) {
      const u = (i / m) * L, bx = px + dx * u, bz = pz + dz * u;
      for (const yy of [0.28, -0.28]) for (const w of [0.14, -0.06]) put(bx + nx * w, ARM_Y + yy, bz + nz * w, nx, yy > 0 ? 0.5 : -0.5, nz, sp * 1.0, armTone);
      // zigzag web on the outer face
      const zz = ((u / 0.56) % 1), yz = zz < 0.5 ? zz * 2 : 2 - zz * 2;
      put(bx + nx * 0.16, ARM_Y - 0.28 + 0.56 * yz, bz + nz * 0.16, nx, 0, nz, sp * 0.8, armTone);
      // inner catch rail (where the pins land)
      put(bx - nx * 0.12, ARM_Y + 0.34, bz - nz * 0.12, 0, 1, 0, sp * 0.9, armTone);
    }
  }
}

// ---------------------------------------------------------------- text rasterised to dots
const TXT = {};
export function textDots(lines, font, lineH, step, key) {
  const id = key || lines.join('|') + font + step;
  if (TXT[id]) return TXT[id];
  const W = 2600, H = Math.ceil(lineH * lines.length + 60);
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d');
  g.fillStyle = '#000'; g.font = font; g.textBaseline = 'middle'; g.textAlign = 'left';
  lines.forEach((l, i) => g.fillText(l, 20, 30 + lineH * (i + 0.5)));
  const d = g.getImageData(0, 0, W, H).data, pts = [];
  let minX = 1e9, maxX = -1e9;
  for (let y = 0; y < H; y += step) for (let x = 0; x < W; x += step) {
    if (d[(y * W + x) * 4 + 3] > 120) { pts.push(x, y, Math.floor((y - 30) / lineH)); if (x < minX) minX = x; if (x > maxX) maxX = x; }
  }
  return (TXT[id] = { pts: new Float32Array(pts), n: pts.length / 3, minX, maxX, H, cx: (minX + maxX) / 2, cy: 30 + (lineH * lines.length) / 2 });
}

// ---------------------------------------------------------------- data shapes
// unit chart: one dot per item, `pos` highlighted indices lift out of the plane
export function unitChart(cl, t, o) {
  const { n, cols, sp, x, y, z, hi, lift } = o;
  const rows = Math.ceil(n / cols);
  for (let i = 0; i < n; i++) {
    const c = i % cols, r = Math.floor(i / cols);
    const isHi = hi.has(i);
    const up = isHi ? lift * easeOut4((t - (o.liftAt || 0) - hash(i) * 0.8) / 1.2) : 0;
    const wave = 0.06 * Math.sin(t * 1.4 + c * 0.15 + r * 0.11);
    cl.push(x + (c - cols / 2) * sp, y + wave + up, z + (r - rows / 2) * sp, 0, 0, 0, isHi ? sp * 1.5 : sp * 0.5, isHi ? T.GREEN : (hash(i * 3.3) < 0.5 ? T.SAGE : T.LIGHT));
    if (isHi) for (let k = 1; k <= 6; k++) cl.push(x + (c - cols / 2) * sp, y + wave + (up * k) / 7, z + (r - rows / 2) * sp, 0, 0, 0, sp * 0.35 * (up > 0.05 ? 1 : 0), T.GREEN);
  }
}

// a bar made of dots with face normals (halftone shaded box). h may animate; count stays fixed
export function bar(cl, x, y, z, w, d, h, sp, tone, dashed = false) {
  const nw = Math.max(2, Math.round(w / sp)), nd = Math.max(2, Math.round(d / sp)), nh = 34;
  const H = Math.max(h, 0.001);
  const emit = (px, py, pz, nx, ny, nz, s) => cl.push(px, py, pz, nx, ny, nz, s, tone);
  for (let j = 0; j <= nh; j++) {
    const yy = y + (j / nh) * H, dashOn = !dashed || Math.floor(j / 3) % 2 === 0;
    const s = (dashed ? sp * 0.55 : sp * 1.1) * (dashOn ? 1 : 0) * (h > 0.02 ? 1 : 0);
    for (let i = 0; i <= nw; i++) { const xx = x - w / 2 + (i / nw) * w; if (dashed && i > 0 && i < nw) { emit(xx, yy, z + d / 2, 0, 0, 1, 0); emit(xx, yy, z - d / 2, 0, 0, -1, 0); continue; } emit(xx, yy, z + d / 2, 0, 0, 1, s); emit(xx, yy, z - d / 2, 0, 0, -1, s); }
    for (let i = 1; i < nd; i++) { const zz = z - d / 2 + (i / nd) * d; const on = dashed ? 0 : 1; emit(x + w / 2, yy, zz, 1, 0, 0, s * on); emit(x - w / 2, yy, zz, -1, 0, 0, s * on); }
  }
  for (let j = 0; j <= nd; j++) for (let i = 0; i <= nw; i++) emit(x - w / 2 + (i / nw) * w, y + H, z - d / 2 + (j / nd) * d, 0, 1, 0, (dashed ? sp * 0.5 * ((i + j) % 2) : sp * 1.1) * (h > 0.02 ? 1 : 0));
}
