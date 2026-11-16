// engine.js : a single WebGL point cloud that morphs between "states" (shape + camera), plus a
// time-driven HTML text layer. Every frame is a pure function of (slide index, local time), so
// any moment can be rendered deterministically (?static&slide=N&t=T).
import * as THREE from 'three';
import { Cloud, hilbert, hash, clamp, easeInOut } from './shapes.js';

export const NP = 60000;
// INK, SAGE, LIGHT, GREEN, TERRA, OCHRE, FAINT, MUTED
export const PALETTE = ['#1F2B22', '#8FA98A', '#DED5C1', '#2F5D3A', '#B0472B', '#8A5D12', '#ECE5D2', '#5F685A'];
const PAPER = '#F4EEDF';

const VERT = /* glsl */ `
attribute vec4 aA;  attribute vec4 aAN;
attribute vec4 aB;  attribute vec4 aBN;
attribute vec2 aK;
uniform float uProg, uTime, uPx, uSpread, uWin, uPinch, uCap, uFocusMix, uSeed;
uniform vec3 uFocus, uLight, uEye;
uniform vec3 uPal[8];
varying vec3 vCol;
vec3 swirl(vec3 p){
  return vec3(sin(p.y*0.41+uSeed)+0.6*cos(p.z*0.67-uSeed*0.7),
              cos(p.z*0.37+1.3+uSeed)+0.6*sin(p.x*0.59+2.4),
              sin(p.x*0.33+2.9-uSeed)+0.6*cos(p.y*0.53+0.9));
}
float quint(float x){ return x*x*x*(x*(x*6.0-15.0)+10.0); }
void main(){
  float k = quint(clamp((uProg - aK.x*(1.0-uWin))/uWin, 0.0, 1.0));
  vec3 a = aA.xyz, b = aB.xyz, m = 0.5*(a+b);
  float d = length(b-a);
  vec3 c = m + swirl(m*0.08 + aK.y*0.6)*min(d, 36.0)*uSpread;
  c = mix(c, uFocus + swirl(m*0.3)*1.1, uFocusMix);
  float u = 1.0-k;
  vec3 p = u*u*a + 2.0*u*k*c + k*k*b;
  p += 0.035*vec3(sin(uTime*1.07+p.y*0.8+aK.y*6.0), cos(uTime*0.93+p.z*0.7+aK.y*3.0), sin(uTime*1.21+p.x*0.6));
  float sz = mix(aA.w, aB.w, k);
  vec3 n = mix(aAN.xyz, aBN.xyz, k);
  int ta = int(aAN.w+0.5), tb = int(aBN.w+0.5);
  vec3 col = mix(uPal[ta], uPal[tb], k);
  float nl = length(n);
  if (nl > 0.3) {
    n /= nl;
    float lit = max(dot(n, uLight), 0.0), shade = 1.0-lit;
    float facing = dot(n, normalize(uEye-p));
    sz *= 0.24 + shade*(0.86 + 0.18*shade);
    if (facing < 0.0) { sz *= 0.55; col = mix(col, uPal[2], 0.5*(1.0-sin(3.14159*k))); }
    else sz *= 0.72 + 0.28*smoothstep(0.0, 0.4, facing);
  }
  sz *= 1.0 - uPinch*sin(3.14159*k);
  vec4 mv = modelViewMatrix*vec4(p, 1.0);
  gl_Position = projectionMatrix*mv;
  float cap = (k > 0.0 && k < 1.0) ? uCap : 48.0;
  gl_PointSize = clamp(sz*uPx/max(-mv.z, 0.1), 0.0, cap);
  vCol = col;
}`;
const FRAG = /* glsl */ `
varying vec3 vCol;
void main(){
  float r = length(gl_PointCoord-0.5);
  float a = 1.0 - smoothstep(0.38, 0.5, r);
  if (a < 0.03) discard;
  gl_FragColor = vec4(vCol, a);
}`;

const lerp3 = (a, b, e) => [a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e, a[2] + (b[2] - a[2]) * e];
const eo = (x) => 1 - Math.pow(1 - clamp(x, 0, 1), 4);

export class Engine {
  constructor(stage, canvas, slides) {
    this.stage = stage; this.canvas = canvas; this.slides = slides;
    this.gl = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    this.gl.setClearColor(PAPER, 1);
    this.scene = new THREE.Scene();
    this.cam = new THREE.PerspectiveCamera(32, 16 / 9, 0.1, 800);
    this.probe = new THREE.PerspectiveCamera(32, 16 / 9, 0.1, 800);
    const geo = new THREE.BufferGeometry();
    const attr = (k) => { const a = new THREE.BufferAttribute(new Float32Array(NP * k), k); a.setUsage(THREE.DynamicDrawUsage); return a; };
    this.at = { aA: attr(4), aAN: attr(4), aB: attr(4), aBN: attr(4), aK: attr(2) };
    for (const k in this.at) geo.setAttribute(k, this.at[k]);
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NP * 3), 3));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
    this.u = {
      uProg: { value: 1 }, uTime: { value: 0 }, uPx: { value: 1000 }, uSpread: { value: 0.22 }, uWin: { value: 0.58 }, uPinch: { value: 0.5 },
      uCap: { value: 48 }, uFocusMix: { value: 0 }, uSeed: { value: 0 },
      uFocus: { value: new THREE.Vector3() }, uLight: { value: new THREE.Vector3(-0.55, 0.72, 0.45).normalize() }, uEye: { value: new THREE.Vector3() },
      uPal: { value: PALETTE.map((c) => new THREE.Color(c)) },
    };
    this.mat = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms: this.u, transparent: true, depthTest: true, depthWrite: true });
    this.points = new THREE.Points(geo, this.mat); this.points.frustumCulled = false; this.scene.add(this.points);
    this.cA = new Cloud(150000); this.cB = new Cloud(150000);
    this.active = null; this.warned = new Set();
    this.frameMs = [];
    const host = stage.querySelector('#text');
    this.layers = slides.map((s) => { const d = document.createElement('div'); d.className = 'layer ' + (s.cls || ''); d.innerHTML = s.html || ''; d.style.visibility = 'hidden'; host.appendChild(d); return d; });
    this.resize(); window.addEventListener('resize', () => this.resize());
  }
  resize() {
    const w = window.innerWidth, h = window.innerHeight, sc = Math.min(w / 1920, h / 1080);
    const L = (w - 1920 * sc) / 2, Tp = (h - 1080 * sc) / 2;
    this.stage.style.transform = `translate(${L}px,${Tp}px) scale(${sc})`;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.gl.setPixelRatio(dpr); this.gl.setSize(1920 * sc, 1080 * sc, false);
    Object.assign(this.canvas.style, { left: L + 'px', top: Tp + 'px', width: 1920 * sc + 'px', height: 1080 * sc + 'px' });
    this.pxH = 1080 * sc * dpr;
  }
  // ------------------------------------------------------------ states
  stateIndex(si, tl) { const st = this.slides[si].states; let k = 0; for (let i = 0; i < st.length; i++) if (tl >= st[i].at) k = i; return k; }
  camAt(state, t) { const c = state.cam(t); return { p: c.p, l: c.l, fov: c.fov || 32 }; }
  // Slot mapping: sort the state's points along a Hilbert curve in screen space, then hand slot i
  // to the point at the same rank. Neighbouring slots stay neighbours across states, so a morph
  // reads as one coherent flow. Each slot also gets a start delay from the sweep direction.
  mapping(state, t) {
    if (state._map) return state._map;
    const cl = this.cA; cl.reset(); state.shape.frame(t, cl); const n = Math.max(1, cl.n);
    const cm = this.camAt(state, t), C = this.probe;
    C.fov = cm.fov; C.position.set(...cm.p); C.lookAt(...cm.l); C.updateMatrixWorld(); C.updateProjectionMatrix();
    const v = new THREE.Vector3(), sx = new Float32Array(n), sy = new Float32Array(n);
    for (let i = 0; i < n; i++) { v.set(cl.P[i * 3], cl.P[i * 3 + 1], cl.P[i * 3 + 2]).project(C); sx[i] = clamp(v.x, -1.6, 1.6); sy[i] = clamp(v.y, -1.6, 1.6); }
    const G = 1024, keys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const gx = Math.floor(((sx[i] + 1.6) / 3.2) * (G - 1)), gy = Math.floor(((sy[i] + 1.6) / 3.2) * (G - 1));
      keys[i] = hilbert(G, gx, gy) * 262144 + i;
    }
    keys.sort();
    const order = new Int32Array(n); for (let i = 0; i < n; i++) order[i] = keys[i] % 262144;
    const map = new Int32Array(NP), delay = new Float32Array(NP);
    let fx = 0, fy = 0; if (state.focus) { v.set(...state.focus).project(C); fx = v.x; fy = v.y; }
    const jit = state.style === 'wipe' ? 0.04 : 0.2;
    for (let i = 0; i < NP; i++) {
      const j = order[Math.floor((i * n) / NP)]; map[i] = j;
      let k;
      if (state.sweep === 'radial') k = clamp(Math.hypot(sx[j] - fx, (sy[j] - fy) * 0.56) / 1.3, 0, 1);
      else if (state.sweep === 'y') k = clamp((1 - sy[j]) / 2, 0, 1);
      else if (state.sweep === 'up') k = clamp((1 + sy[j]) / 2, 0, 1);
      else if (state.sweep === 'none') k = 0;
      else k = clamp((sx[j] + 1) / 2, 0, 1);
      delay[i] = clamp(k * (1 - jit) + hash(i * 0.77 + 3) * jit, 0, 1);
    }
    return (state._map = { map, delay, n });
  }
  stream(cl, m, P, N, label) {
    const pa = P.array, na = N.array, map = m.map, CP = cl.P, CN = cl.N, CS = cl.S, CC = cl.C;
    if (cl.n !== m.n && !this.warned.has(label)) { this.warned.add(label); console.warn('[deck] point count changed in', label, m.n, '->', cl.n); }
    const last = Math.max(0, cl.n - 1);
    for (let i = 0; i < NP; i++) {
      const j = Math.min(map[i], last), i4 = i * 4, j3 = j * 3;
      pa[i4] = CP[j3]; pa[i4 + 1] = CP[j3 + 1]; pa[i4 + 2] = CP[j3 + 2]; pa[i4 + 3] = CS[j];
      na[i4] = CN[j3]; na[i4 + 1] = CN[j3 + 1]; na[i4 + 2] = CN[j3 + 2]; na[i4 + 3] = CC[j];
    }
    P.needsUpdate = true; N.needsUpdate = true;
  }
  // ------------------------------------------------------------ frame
  // cur: {si, tl}; from: {si, tl0} or null; T: global seconds (camera drift)
  draw(cur, from, T) {
    const t0 = performance.now();
    const slide = this.slides[cur.si], k = this.stateIndex(cur.si, cur.tl), to = slide.states[k];
    const style = to.style || 'flow';
    const dur = style === 'cut' ? 0.12 : (to.trans ?? 2.2);
    let prev = null, prevT = 0, prog = 1;
    if (k > 0) { prev = slide.states[k - 1]; prevT = cur.tl; prog = (cur.tl - to.at) / dur; }
    else if (from) { const fs = this.slides[from.si]; prev = fs.states[this.stateIndex(from.si, from.tl0)]; prevT = from.tl0 + cur.tl; prog = cur.tl / dur; }
    prog = clamp(prog, 0, 1);
    const mTo = this.mapping(to, to.at + 0.01);
    if (this.active !== to) {
      this.active = to;
      const aK = this.at.aK.array; for (let i = 0; i < NP; i++) { aK[i * 2] = mTo.delay[i]; aK[i * 2 + 1] = hash(i * 3.71 + 1); }
      this.at.aK.needsUpdate = true;
      const U = this.u;
      U.uFocusMix.value = to.focus && to.mode === 'focus' ? (to.focusMix ?? 0.8) : 0; if (to.focus) U.uFocus.value.set(...to.focus);
      U.uSeed.value = (this.slides.indexOf(slide) * 1.37 + k * 0.83) % 6.28;
      U.uSpread.value = style === 'wipe' || style === 'cut' ? (to.spread ?? 0.05) : (to.spread ?? 0.22);
      U.uWin.value = style === 'wipe' ? 0.24 : style === 'cut' ? 1.0 : 0.58;
      U.uPinch.value = to.mode === 'focus' ? 0.75 : 0.45; U.uCap.value = to.mode === 'focus' ? 18 : 48;
    }
    const cB = this.cB; cB.reset(); to.shape.frame(cur.tl, cB); this.stream(cB, mTo, this.at.aB, this.at.aBN, slide.id + ':' + k);
    if (prev && prog < 1) {
      const mF = this.mapping(prev, prev.at + 0.01); const cA = this.cA; cA.reset(); prev.shape.frame(prevT, cA);
      this.stream(cA, mF, this.at.aA, this.at.aAN, 'from');
    }
    this.u.uProg.value = prev ? prog : 1;
    // camera
    let cm = this.camAt(to, cur.tl);
    if (prev && prog < 1) {
      const cf = this.camAt(prev, prevT), e = easeInOut(clamp(prog * 1.05, 0, 1));
      cm = { p: lerp3(cf.p, cm.p, e), l: lerp3(cf.l, cm.l, e), fov: cf.fov + (cm.fov - cf.fov) * e };
    }
    const C = this.cam, dr = 0.32;
    C.position.set(cm.p[0] + Math.sin(T * 0.21) * dr, cm.p[1] + Math.sin(T * 0.17 + 1) * dr * 0.6, cm.p[2] + Math.sin(T * 0.13 + 2) * dr);
    C.fov = cm.fov; C.aspect = 16 / 9; C.updateProjectionMatrix(); C.lookAt(cm.l[0], cm.l[1], cm.l[2]); C.updateMatrixWorld();
    this.u.uEye.value.copy(C.position); this.u.uTime.value = T;
    this.u.uPx.value = this.pxH / (2 * Math.tan((C.fov * Math.PI) / 360));
    this.gl.render(this.scene, C);
    this.text(cur, from);
    this.frameMs.push(performance.now() - t0); if (this.frameMs.length > 120) this.frameMs.shift();
  }
  // world -> stage pixels (1920x1080) using the current camera
  project(p) { const v = new THREE.Vector3(p[0], p[1], p[2]).project(this.cam); return [((v.x + 1) / 2) * 1920, ((1 - v.y) / 2) * 1080]; }
  // ------------------------------------------------------------ text
  text(cur, from) {
    this.layers.forEach((L, i) => {
      if (i === cur.si) { L.style.visibility = 'visible'; L.style.opacity = 1; L.style.transform = ''; animate(L, cur.tl); }
      else if (from && i === from.si && cur.tl < 0.6) { const e = clamp(cur.tl / 0.5, 0, 1); L.style.visibility = 'visible'; L.style.opacity = 1 - e; L.style.transform = `translateY(${-36 * e}px)`; animate(L, from.tl0 + cur.tl); }
      else L.style.visibility = 'hidden';
    });
    const s = this.slides[cur.si]; if (s.onFrame) s.onFrame(cur.tl, this, this.layers[cur.si]);
  }
}

function fmt(v, dec, sep) {
  let s = v.toFixed(dec);
  if (sep) { const [a, b] = s.split('.'); s = a.replace(/\B(?=(\d{3})+(?!\d))/g, ',') + (b ? '.' + b : ''); }
  return s;
}
// Reveal vocabulary (all driven by local slide time t):
//  .ln > span   line-mask slide up        .fx      fade + rise          .slam   scale/tracking slam
//  .cnt         number counter            .strike  animated strike      .type   typewriter + caret
//  .grow        width reveal              .bar > i bar fill (--w)       [data-win="a,b"] timed in/out
export function animate(L, t) {
  if (!L._q) {
    const q = (s) => [...L.querySelectorAll(s)];
    L._q = { ln: q('.ln'), fx: q('.fx'), slam: q('.slam'), cnt: q('.cnt'), strike: q('.strike'), type: q('.type'), grow: q('.grow'), win: q('[data-win]'), bar: q('.bar') };
  }
  const E = L._q;
  for (const el of E.ln) { const d = +el.dataset.d || 0, e = eo((t - d) / 0.75); if (el.firstElementChild) el.firstElementChild.style.transform = `translateY(${(1 - e) * 112}%)`; }
  for (const el of E.fx) { const d = +el.dataset.d || 0, e = eo((t - d) / 0.6); el.style.opacity = e; el.style.transform = `translateY(${(1 - e) * 26}px)`; }
  for (const el of E.slam) {
    const d = +el.dataset.d || 0, x = clamp((t - d) / 0.6, 0, 1), e = eo(x);
    el.style.opacity = clamp(x * 3, 0, 1); el.style.transform = `scale(${1.55 - 0.55 * e})`; el.style.letterSpacing = `${(1 - e) * 0.22}em`;
  }
  for (const el of E.cnt) {
    const d = +el.dataset.d || 0, dur = +el.dataset.dur || 1.6, a = +el.dataset.from || 0, b = +el.dataset.to;
    const x = clamp((t - d) / dur, 0, 1), e = el.dataset.ease === 'expo' ? (x >= 1 ? 1 : 1 - Math.pow(2, -10 * x)) : 1 - Math.pow(1 - x, 3);
    const txt = (el.dataset.pre || '') + fmt(a + (b - a) * e, +el.dataset.dec || 0, el.dataset.sep) + (el.dataset.suf || '');
    if (el._t !== txt) { el.textContent = txt; el._t = txt; }
  }
  for (const el of E.win) {
    const [a, b] = el.dataset.win.split(',').map(Number);
    const inE = eo((t - a) / 0.45), outE = eo((t - b) / 0.35), e = Math.min(inE, 1 - outE);
    el.style.opacity = e; el.style.transform = `translateY(${(1 - inE) * 36 - (t > b ? 28 * outE : 0)}px)`;
  }
  for (const el of E.grow) { const d = +el.dataset.d || 0, k = eo((t - d) / 0.6); el.style.maxWidth = (k * (+el.dataset.max || 1000)).toFixed(1) + 'px'; el.style.opacity = Math.min(1, k * 1.6); }
  for (const el of E.bar) { const d = +el.dataset.d || 0, k = eo((t - d) / 1.1); el.style.setProperty('--k', k.toFixed(4)); }
  for (const el of E.strike) { const d = +el.dataset.d || 0; el.style.setProperty('--k', eo((t - d) / 0.4).toFixed(4)); }
  for (const el of E.type) {
    if (el._full == null) el._full = el.textContent;
    const d = +el.dataset.d || 0, cps = +el.dataset.cps || 40;
    const n = Math.floor(clamp((t - d) * cps, 0, el._full.length));
    if (el._n !== n) { el.textContent = el._full.slice(0, n) || '\u00a0'; el._n = n; }
    el.style.opacity = t >= d ? 1 : 0;
    el.classList.toggle('caret', t >= d && n < el._full.length);
  }
}
