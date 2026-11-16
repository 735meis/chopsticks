// main.js : boot, controls, autoplay and the deterministic render API.
import { Engine } from './engine.js';
import { buildSlides } from './slides.js';

const Q = new URLSearchParams(location.search);

// textDots() rasterises headline fonts onto a canvas, so wait for them (but never hang on a slow CDN).
const fontsReady = Promise.all([
  document.fonts.load('400 200px "Bebas Neue"'),
  document.fonts.load('500 40px "JetBrains Mono"'),
  document.fonts.load('400 30px "DM Sans"'),
  document.fonts.load('italic 400 60px "Instrument Serif"'),
]).catch(() => {});
await Promise.race([fontsReady, new Promise((r) => setTimeout(r, 3500))]);

const slides = buildSlides();
const main = [], apx = [];
slides.forEach((s, i) => (s.appendix ? apx : main).push(i));
const stage = document.getElementById('stage');
const eng = new Engine(stage, document.getElementById('gl'), slides);

// Build every state's slot mapping now so transitions never hitch mid-show.
for (const s of slides) for (const st of s.states) eng.mapping(st, st.at + 0.01);

const offsets = [];
let total = 0;
for (const i of main) { offsets.push(total); total += slides[i].dur; }

const pager = document.getElementById('pager'), prog = document.getElementById('prog');
let cur = main[0], start = performance.now(), from = null, auto = Q.has('autoplay');
const T0 = performance.now();
document.body.classList.toggle('auto', auto);

const hashSlide = parseInt(location.hash.slice(1), 10);
if (hashSlide >= 1 && hashSlide <= slides.length) cur = hashSlide - 1;

const localTime = () => (performance.now() - start) / 1000;
function go(i) {
  i = Math.max(0, Math.min(slides.length - 1, i));
  if (i === cur) return;
  from = { si: cur, tl0: localTime() };
  cur = i; start = performance.now();
  history.replaceState(null, '', '#' + (cur + 1));
}
const orderOf = (i) => (slides[i].appendix ? apx : main);
function next() {
  const o = orderOf(cur), k = o.indexOf(cur);
  if (k < o.length - 1) go(o[k + 1]);
  else if (!slides[cur].appendix && apx.length) go(apx[0]);
}
function prev() {
  const o = orderOf(cur), k = o.indexOf(cur);
  if (k > 0) go(o[k - 1]);
  else if (slides[cur].appendix) go(main[main.length - 1]);
}
function setPager(tl) {
  const s = slides[cur];
  pager.textContent = s.appendix ? `A${apx.indexOf(cur) + 1}` : `${String(main.indexOf(cur) + 1).padStart(2, '0')} / ${String(main.length).padStart(2, '0')}`;
  prog.style.width = s.appendix ? '0' : `${Math.min(1, tl / s.dur) * 100}%`;
}
function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen?.();
}

window.addEventListener('keydown', (e) => {
  const k = e.key;
  if (k === 'ArrowRight' || k === ' ' || k === 'PageDown' || k === 'Enter') { e.preventDefault(); next(); }
  else if (k === 'ArrowLeft' || k === 'PageUp' || k === 'Backspace') { e.preventDefault(); prev(); }
  else if (k === 'f' || k === 'F') toggleFullscreen();
  else if (k === 'a' || k === 'A') { auto = !auto; document.body.classList.toggle('auto', auto); if (auto && slides[cur].appendix) go(main[0]); }
  else if (k === 'b' || k === 'B') go(slides[cur].appendix ? main[main.length - 1] : apx[0]);
  else if (k === 'Home') go(main[0]);
  else if (k === 'End') go(main[main.length - 1]);
});
window.addEventListener('click', (e) => { if (e.button === 0) next(); });
window.addEventListener('contextmenu', (e) => { e.preventDefault(); prev(); });

// Deterministic frames: global autoplay time -> frame, or (slide, local time) -> frame.
function prevOf(si) {
  const k = main.indexOf(si);
  return k > 0 ? { si: main[k - 1], tl0: slides[main[k - 1]].dur } : null;
}
function renderAt(T) {
  T = Math.max(0, Math.min(total - 1e-4, T));
  let k = 0;
  for (let i = 0; i < main.length; i++) if (T >= offsets[i]) k = i;
  cur = main[k];
  const tl = T - offsets[k];
  setPager(tl);
  eng.draw({ si: cur, tl }, prevOf(cur), T);
}
function renderSlide(n, tl) {
  cur = Math.max(0, Math.min(slides.length - 1, n - 1));
  const k = main.indexOf(cur);
  setPager(tl);
  eng.draw({ si: cur, tl }, prevOf(cur), (k >= 0 ? offsets[k] : 0) + tl);
}
window.__deck = {
  renderAt, renderSlide, total, offsets, main, apx, slides,
  frameMs: () => eng.frameMs.slice(),
  ready: true,
};

if (Q.has('render')) {
  document.body.classList.add('render');
  renderAt(+Q.get('t') || 0);
} else if (Q.has('static')) {
  const n = +Q.get('slide') || 1, s = slides[Math.max(0, Math.min(slides.length - 1, n - 1))];
  renderSlide(n, Q.has('t') ? +Q.get('t') : s.dur - 0.3);
} else {
  const loop = () => {
    let tl = localTime();
    if (auto && !slides[cur].appendix && tl > slides[cur].dur) {
      const k = main.indexOf(cur);
      if (k < main.length - 1) { go(main[k + 1]); tl = 0; } else { auto = false; document.body.classList.remove('auto'); }
    }
    setPager(tl);
    eng.draw({ si: cur, tl }, from, (performance.now() - T0) / 1000);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
