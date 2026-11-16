import { useState, useEffect, useRef, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import './App.css'
import SpaceGrid, { SolarSystemView, type HazardNode, type RouteNode } from './components/SpaceGrid'
import StatusLog, { type LogEntry } from './components/StatusLog'
import LandingScene from './components/LandingScene'
import { simulateLanding, OUTCOME_LABEL, type LandingResult } from './landing'
import { fetchModelCards, type ModelCardsResponse } from './modelCards'
import { C, SANS, MONO, SERIF, SHADOW } from './theme'

const API = import.meta.env.VITE_API_URL ?? ''


// ── Global tooltip hook ───────────────────────────────────────────────────────
// Module-level so any component can call it without prop drilling or context.
let _showTip: ((title: string, body: string, x: number, y: number) => void) | null = null

function useTipFn(fn: (title: string, body: string, x: number, y: number) => void) {
  useEffect(() => { _showTip = fn; return () => { _showTip = null } }, [fn])
}

// Wrap any React element to make it open a tooltip on click
function Tip({ children, title, body, block }: {
  children: React.ReactNode
  title: string
  body: string
  block?: boolean
}) {
  return (
    <span
      onClick={(e) => { e.stopPropagation(); _showTip?.(title, body, e.clientX, e.clientY) }}
      style={{
        cursor: 'pointer',
        display: block ? 'block' : 'inline',
        borderBottom: block ? 'none' : `1px dashed ${C.sage}`,
        paddingBottom: block ? 0 : 1,
      }}
    >
      {children}
    </span>
  )
}

// ── Tooltip card ──────────────────────────────────────────────────────────────

interface TooltipData { title: string; body: string; x: number; y: number }

function GlobalTooltip({ data, onClose }: { data: TooltipData; onClose: () => void }) {
  const W = 248
  const MARGIN = 16
  const left = data.x + MARGIN + W > window.innerWidth
    ? data.x - W - MARGIN
    : data.x + MARGIN
  const top = data.y + 180 > window.innerHeight
    ? data.y - 170
    : data.y - 8

  return (
    <>
      {/* invisible backdrop — click outside to dismiss */}
      <div onClick={onClose} style={{ position: 'fixed', inset: 0, zIndex: 490 }} />
      <div style={{
        position: 'fixed', left, top, zIndex: 500, width: W,
        background: C.card, border: `1px solid ${C.border}`,
        borderRadius: 12, padding: '14px 16px',
        boxShadow: SHADOW.lg,
        animation: 'circuit-fadein 0.15s ease-out',
        pointerEvents: 'auto',
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 9 }}>
          <div style={{ fontSize: 9.5, letterSpacing: 1.6, color: C.pine, fontFamily: MONO, fontWeight: 600, lineHeight: 1.4, paddingRight: 8 }}>
            {data.title.toUpperCase()}
          </div>
          <span
            onClick={onClose}
            style={{ cursor: 'pointer', color: C.textDim, fontSize: 16, lineHeight: 1, flexShrink: 0, marginTop: -1 }}
          >
            ×
          </span>
        </div>
        <div style={{ fontSize: 12.5, color: C.inkSoft, lineHeight: 1.6, fontFamily: SANS }}>
          {data.body}
        </div>
      </div>
    </>
  )
}

// ── Hazard data ───────────────────────────────────────────────────────────────

// Each run draws a mission seed. The backend uses it for the start position, the destination slot and
// where every hazard sits on the schematic grid; the frontend uses it for the scenario blockers and the
// landing scenario. A new run gives a new layout, and any run can be replayed from its logged seed.
const DEFAULT_START: RouteNode = { x: 10, y: 50 }

function newMissionSeed(): number {
  return 1 + Math.floor(Math.random() * 2147483646)
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6D2B79F5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

// Demo scenario: three simulated blockers dropped near the straight start→target line so the router
// always has something to avoid. Tagged `scenario` so the UI never presents them as live NASA data.
function scenarioBlockers(start: RouteNode, target: RouteNode, seed: number): HazardNode[] {
  const rand = mulberry32(seed)
  const dx = target.x - start.x, dy = target.y - start.y
  const len = Math.hypot(dx, dy) || 1
  const px = -dy / len, py = dx / len
  return [0.3, 0.5, 0.7].map((t, i): HazardNode => {
    const along = t + (rand() - 0.5) * 0.1
    const side  = (rand() - 0.5) * 8
    return {
      x: Math.round(Math.min(95, Math.max(5, start.x + along * dx + side * px))),
      y: Math.round(Math.min(95, Math.max(5, start.y + along * dy + side * py))),
      threat: 'high', label: `SIM BLOCKER ${'ABC'[i]}`, type: 'asteroid', scenario: true,
    }
  })
}

function distToSegment(a: RouteNode, b: RouteNode, p: RouteNode): number {
  const dx = b.x - a.x, dy = b.y - a.y
  const L2 = dx * dx + dy * dy
  const t = L2 === 0 ? 0 : Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / L2))
  return Math.hypot(a.x + t * dx - p.x, a.y + t * dy - p.y)
}

function classicalStraightLine(
  start: { x: number; y: number },
  end:   { x: number; y: number },
  steps = 14,
): RouteNode[] {
  return Array.from({ length: steps + 1 }, (_, i) => ({
    x: start.x + (end.x - start.x) * (i / steps),
    y: start.y + (end.y - start.y) * (i / steps),
  }))
}

// Offline fallback only (backend unreachable). This is plain A*, not a QAOA result, and the UI says so.
function computeVisualArc(
  start:   { x: number; y: number },
  end:     { x: number; y: number },
  hazards: HazardNode[],
): RouteNode[] {
  const STEP  = 5
  const CLEAR = 8

  const snap    = (v: number) => Math.round(v / STEP) * STEP
  const blocked = (x: number, y: number) =>
    x < 0 || x > 99 || y < 0 || y > 99 ||
    hazards.some(h => (x - h.x) ** 2 + (y - h.y) ** 2 < CLEAR * CLEAR)

  const sx = snap(start.x), sy = snap(start.y)
  let ex = snap(end.x),   ey = snap(end.y)

  if (blocked(ex, ey)) {
    outer: for (let r = STEP; r <= 30; r += STEP) {
      for (let dx = -r; dx <= r; dx += STEP) {
        for (let dy = -r; dy <= r; dy += STEP) {
          if (Math.abs(dx) === r || Math.abs(dy) === r) {
            if (!blocked(ex + dx, ey + dy)) { ex += dx; ey += dy; break outer }
          }
        }
      }
    }
  }

  const axLen = Math.sqrt((ex - sx) ** 2 + (ey - sy) ** 2) || 1
  const cwPX  = (ey - sy) / axLen
  const cwPY  = -(ex - sx) / axLen
  const K     = (x: number, y: number) => x * 128 + y

  const gCost = new Map<number, number>()
  const prev  = new Map<number, number>()
  type Triple = [f: number, x: number, y: number]
  const open: Triple[] = []

  gCost.set(K(sx, sy), 0)
  prev.set(K(sx, sy), -1)
  open.push([0, sx, sy])

  const dirs: [number, number][] = [
    [STEP, 0], [0, STEP], [-STEP, 0], [0, -STEP],
    [STEP, STEP], [-STEP, STEP], [STEP, -STEP], [-STEP, -STEP],
  ]

  for (let guard = 0; guard < 5000 && open.length > 0; guard++) {
    let bi = 0
    for (let i = 1; i < open.length; i++) if (open[i][0] < open[bi][0]) bi = i
    const [, cx, cy] = open.splice(bi, 1)[0]
    if (cx === ex && cy === ey) break

    const cg = gCost.get(K(cx, cy)) ?? Infinity
    for (const [ddx, ddy] of dirs) {
      const nx = cx + ddx, ny = cy + ddy
      if (blocked(nx, ny)) continue
      const ng = cg + Math.sqrt(ddx * ddx + ddy * ddy)
      if (ng >= (gCost.get(K(nx, ny)) ?? Infinity)) continue
      gCost.set(K(nx, ny), ng)
      prev.set(K(nx, ny), K(cx, cy))
      const h = Math.sqrt((nx - ex) ** 2 + (ny - ey) ** 2)
                - (nx * cwPX + ny * cwPY) * 0.12
      open.push([ng + h, nx, ny])
    }
  }

  const raw: RouteNode[] = []
  let k = K(ex, ey)
  while (prev.has(k) && k !== -1) {
    raw.unshift({ x: Math.floor(k / 128), y: k % 128 })
    const pk = prev.get(k)!
    if (pk === -1) break
    k = pk
  }
  if (raw.length < 2) return [start, end]

  for (let round = 0; round < 3; round++) {
    for (let i = 1; i < raw.length - 1; i++) {
      const nx = Math.round((raw[i - 1].x + raw[i + 1].x) / 2)
      const ny = Math.round((raw[i - 1].y + raw[i + 1].y) / 2)
      if (!blocked(nx, ny)) { raw[i].x = nx; raw[i].y = ny }
    }
  }

  return raw
}

// ── Types ─────────────────────────────────────────────────────────────────────

type MissionPhase =
  | 'NOMINAL' | 'BLACKOUT' | 'CLASSIFYING' | 'STAR_LOCKED'
  | 'FETCHING_HAZARDS' | 'ROUTING' | 'ROUTE_COMPLETE'
  | 'LANDING' | 'CAUGHT' | 'CATCH_FAILED'

const AFTER_ROUTE: MissionPhase[] = ['ROUTE_COMPLETE', 'LANDING', 'CAUGHT', 'CATCH_FAILED']

interface StarResult {
  target_star: { x: number; y: number }
  mission?: { seed: number; start: RouteNode; target: RouteNode }
  star_name: string; classification: string
  confidence: number; quantum_depth: number; qubits_used: number; mode: string
}

interface QuantumProof {
  circuit_diagram: string; cobyla_iterations: number; qubits: number
  circuit_depth: number; feature_map: string; ansatz: string
  backend: string; optimizer: string; training_samples: number
  support_vectors?: number
}

async function fetchHazards(seed: number): Promise<HazardNode[]> {
  const res = await fetch(`${API}/api/get-hazards?seed=${seed}`)
  return (await res.json()).hazards ?? []
}

interface RouteResult {
  route:           RouteNode[]
  waypoints:       RouteNode[]
  solver:          'qaoa' | 'exact_fallback'
  total_distance:  number
  qaoa_iterations: number
  formulation:     { stages: number; lanes_per_stage: number; qubits: number; valid_corridors: number; bitstrings: number }
  classical_exact: { method: string; lanes: string[]; cost: number; seconds: number }
  quantum: {
    algorithm?: string; iterations?: number; seconds?: number; qubits?: number
    circuit_depth?: number; two_qubit_gates?: number; lanes?: string[]; cost?: number
    p_optimal?: number; p_optimal_uniform?: number; amplification?: number; error?: string
  }
  agreement:  { optimal: boolean; same_corridor: boolean; cost_gap: number; relative_gap: number } | null
  connection: { min_clearance: number | null; legs_without_clear_path: number; keep_out_violations: number; hazards_at_endpoints: number }
}

async function fetchQuantumRoute(
  start: { x: number; y: number },
  end: { x: number; y: number },
  hazards: HazardNode[],
): Promise<RouteResult> {
  const res = await fetch(`${API}/api/get-route`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ start, target: end, hazards }),
  })
  if (!res.ok) throw new Error(`API error ${res.status}`)
  const data: RouteResult = await res.json()
  if (!Array.isArray(data.route) || data.route.length < 2) throw new Error('empty route')
  return data
}

const delay  = (ms: number) => new Promise(r => setTimeout(r, ms))
const nowTs  = () => new Date().toTimeString().slice(0, 8)

function phaseStatus(phase: MissionPhase) {
  const m: Record<MissionPhase, { color: string; text: string; flash: boolean }> = {
    NOMINAL:          { color: C.green, text: 'MISSION STATUS: NOMINAL',                    flash: false },
    BLACKOUT:         { color: C.red,   text: '⚠  COMMS SEVERED — EMERGENCY OVERRIDE  ⚠',  flash: true  },
    CLASSIFYING:      { color: C.amber, text: 'HABITABILITY MODEL — RANKING REAL EXOPLANETS', flash: false },
    STAR_LOCKED:      { color: C.green, text: 'TARGET LOCKED — SCANNING DEBRIS FIELD',      flash: false },
    FETCHING_HAZARDS: { color: C.amber, text: 'MAPPING THREAT FIELD — NASA · NOAA · DEBRIS FEEDS ACTIVE', flash: false },
    ROUTING:          { color: C.amber, text: 'SOLVING CORRIDOR QUBO — QAOA + EXACT CHECK',  flash: false },
    ROUTE_COMPLETE:   { color: C.green, text: 'QUANTUM SAFE CORRIDOR ESTABLISHED',           flash: false },
    LANDING:          { color: C.amber, text: 'BOOSTER RETURN — RL AUTOPILOT FLYING THE CATCH', flash: false },
    CAUGHT:           { color: C.green, text: 'BOOSTER CAUGHT — MISSION COMPLETE',            flash: false },
    CATCH_FAILED:     { color: C.red,   text: 'CATCH FAILED — SEE TELEMETRY',                 flash: true  },
  }
  return m[phase]
}

// ── Header ────────────────────────────────────────────────────────────────────

function HeaderBar({ phase, clock }: { phase: MissionPhase; clock: string }) {
  const navigate = useNavigate()
  const { color, text, flash } = phaseStatus(phase)
  return (
    <header style={{
      background: C.panel, borderBottom: `1px solid ${C.border}`,
      padding: '12px 24px', display: 'flex', alignItems: 'center',
      justifyContent: 'space-between', flexShrink: 0,
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
        <button
          onClick={() => navigate('/')}
          style={{
            background: 'transparent', border: 'none', cursor: 'pointer',
            fontSize: 13, color: C.textDim, fontFamily: SANS, fontWeight: 500,
            padding: '4px 8px', borderRadius: 6, transition: 'color 0.15s',
            display: 'flex', alignItems: 'center', gap: 4,
          }}
          onMouseEnter={e => (e.currentTarget.style.color = C.cyan)}
          onMouseLeave={e => (e.currentTarget.style.color = C.textDim)}
        >
          ← Home
        </button>
        <button
          onClick={() => navigate('/lab')}
          style={{
            background: C.card, border: `1px solid ${C.borderStrong}`, cursor: 'pointer',
            fontSize: 13, color: C.pine, fontFamily: SANS, fontWeight: 600,
            padding: '5px 12px', borderRadius: 999,
          }}
        >
          Mission Lab
        </button>
        <span style={{ width: 1, height: 22, background: C.border, margin: '0 4px' }} />
        <span style={{ width: 26, height: 26, borderRadius: 8, background: C.pine, display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}>
          <svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2c3 3 4.5 7 4.5 11.5V19h-9v-5.5C7.5 9 9 5 12 2z" fill={C.bg} /><path d="M10 21h4l-2 2.5z" fill={C.ochre} /></svg>
        </span>
        <span style={{ fontSize: 24, color: C.ink, fontFamily: SERIF, lineHeight: 1, letterSpacing: -0.2 }}>
          Chop<span style={{ fontStyle: 'italic', color: C.pine }}>sticks</span>
        </span>
        <span style={{ fontSize: 10, letterSpacing: 1.6, color: C.textDim, fontFamily: MONO, textTransform: 'uppercase', marginLeft: 4 }}>
          Mission pipeline
        </span>
      </div>
      <div style={{
        display: 'flex', alignItems: 'center', gap: 9,
        padding: '6px 16px', border: `1px solid ${color}40`,
        borderRadius: 999, background: `${color}12`,
      }}>
        <span style={{
          width: 7, height: 7, borderRadius: '50%',
          background: color,
          animation: flash ? 'blink 0.8s step-end infinite' : 'pulse 2s infinite',
        }} />
        <span style={{
          fontSize: 10, letterSpacing: 1.6, color, fontFamily: MONO, fontWeight: 600,
          animation: flash ? 'blink 0.8s step-end infinite' : 'none',
        }}>
          {text}
        </span>
      </div>
      <div style={{ fontSize: 11, letterSpacing: 1, color: C.textDim, fontVariantNumeric: 'tabular-nums', fontFamily: MONO }}>
        {clock}
      </div>
    </header>
  )
}

// ── Pipeline bar ──────────────────────────────────────────────────────────────

const PRONG_TIPS = {
  p1: {
    title: 'Prong 1 — Habitability Classifier',
    body:  'A gradient-boosting model trained on 5,500+ real exoplanets (NASA Exoplanet Archive, labeled by the PHL Habitable Worlds Catalog) ranks planets by calibrated habitability probability; the nearest likely-habitable one becomes the destination. A 4-qubit quantum-kernel SVM, simulated exactly on board, gives a second opinion.',
  },
  p2: {
    title: 'Prong 2 — Multi-Source Threat Intelligence',
    body:  "Three live feeds build the hazard field: (1) NASA NeoWs — real near-Earth asteroids over a 7-day window, each scored by a gradient-boosting model that estimates the chance it is a JPL Potentially Hazardous Asteroid from its orbit alone (trained on ~43k catalogued asteroids; size and MOID are excluded because they define the label). (2) NOAA DONKI — solar flare events (Class X/M/C) mapped as sensor blackout zones where navigation goes blind. (3) Orbital debris — synthetic Kessler-syndrome clusters modelling satellite fragmentation fields that shift position daily. All three types are placed on the grid and handed to QAOA as avoidance constraints.",
  },
  p3: {
    title: 'Prong 3 — QAOA Route Optimization',
    body:  "The flight is split into 4 stages with 3 lanes each (right detour, direct, left detour). Choosing one lane per stage is written as a QUBO with 12 binary variables (12 qubits); its cost adds flight length plus a penalty for passing near each hazard, weighted by threat. QAOA (2 layers, simulated exactly on a CPU) samples low-cost corridors, and the same QUBO is also solved by brute force over all 4,096 bitstrings so you can see whether they agree. A* then only draws the connecting legs between the chosen waypoints. No quantum speed-up is claimed: at this size the exact classical solver is faster.",
  },
  p4: {
    title: 'Prong 4 — RL Booster Catch',
    body:  "A Starship-style booster flies back to the tower and must be caught by the two 'chopstick' arms. An RL autopilot (a PPO-trained network that corrects a tower-aware PID controller, trained offline with domain randomization over wind, mass and start offset; served as a pure-numpy forward pass) sets throttle, engine gimbal and a requested RCS force/torque every 0.1 s. The RCS request becomes on/off firings of 8 thrusters through a lookup table that QAOA computed offline and that was checked against brute force for every cell, so no quantum computation runs in the control loop. The physics is a simplified 2-D Python simulator on the server; this view replays its frames.",
  },
}

function ProngStep({ label, active, done, failed, summary, tipTitle, tipBody }: {
  label: string; active: boolean; done: boolean; failed?: boolean; summary?: string
  tipTitle: string; tipBody: string
}) {
  const color = failed ? C.red : done ? C.green : active ? C.amber : C.textDim
  return (
    <div
      onClick={(e) => { e.stopPropagation(); _showTip?.(tipTitle, tipBody, e.clientX, e.clientY) }}
      style={{
        flex: 1, padding: '10px 14px', border: `1px solid ${failed ? `${C.red}55` : done ? `${C.leaf}55` : active ? `${C.amber}55` : C.border}`,
        borderRadius: 10, background: failed ? C.terracottaTint : done ? C.mint : active ? C.ochreTint : C.card,
        textAlign: 'left', minWidth: 0, transition: 'all 0.4s', cursor: 'pointer',
        boxShadow: active ? SHADOW.md : SHADOW.sm,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
        {done && <span style={{ color: C.green, fontSize: 11 }}>✓</span>}
        {failed && <span style={{ color: C.red, fontSize: 11 }}>✕</span>}
        {active && (
          <span style={{
            width: 6, height: 6, borderRadius: '50%',
            background: C.amber,
            animation: 'pulse 1s infinite', display: 'inline-block',
          }} />
        )}
        <span style={{ fontSize: 10, letterSpacing: 1.4, color: done || active || failed ? color : C.inkSoft, fontWeight: 600, fontFamily: MONO, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
          {label}
        </span>
      </div>
      {summary && (
        <div style={{ fontSize: 12, color: failed ? C.red : C.ink, marginTop: 4, fontFamily: SANS, fontWeight: 500 }}>
          {summary}
        </div>
      )}
      <div style={{ fontSize: 10, color: C.faint, marginTop: 3, fontFamily: SANS }}>tap for info</div>
    </div>
  )
}

function routeSummary(r: RouteResult | null): string {
  if (!r) return 'offline A* fallback'
  if (!r.agreement) return 'exact solver fallback'
  return r.agreement.optimal
    ? `${r.formulation.qubits} qubits · matches exact`
    : `${r.formulation.qubits} qubits · ${(r.agreement.relative_gap * 100).toFixed(1)}% gap`
}

function landingSummary(l: LandingResult | null): string | undefined {
  if (!l) return undefined
  return l.success && l.catch_state
    ? `caught · ${Math.abs(l.catch_state.x).toFixed(1)} m off · ${l.controller.toUpperCase()}`
    : OUTCOME_LABEL[l.outcome].toLowerCase()
}

function PipelineBar({ phase, star, hazards, routeInfo, landing }: {
  phase: MissionPhase; star: StarResult | null; hazards: HazardNode[]; routeInfo: RouteResult | null
  landing: LandingResult | null
}) {
  const p1done = ['STAR_LOCKED','FETCHING_HAZARDS','ROUTING', ...AFTER_ROUTE].includes(phase)
  const p2done = ['ROUTING', ...AFTER_ROUTE].includes(phase)
  const p3done = AFTER_ROUTE.includes(phase)
  const p4done = phase === 'CAUGHT'
  const p4fail = phase === 'CATCH_FAILED'
  const arrowColor = (done: boolean) => done ? C.leaf : C.borderStrong

  return (
    <div style={{
      display: 'flex', alignItems: 'stretch', gap: 6, padding: '12px 24px',
      background: C.bg, borderBottom: `1px solid ${C.border}`, flexShrink: 0,
    }}>
      <ProngStep
        label="PRONG 1 · HABITABILITY ML"
        active={phase === 'CLASSIFYING'} done={p1done}
        summary={p1done && star ? `${Math.round(star.confidence * 100)}% conf · ${star.star_name}` : undefined}
        tipTitle={PRONG_TIPS.p1.title} tipBody={PRONG_TIPS.p1.body}
      />
      <div style={{ display: 'flex', alignItems: 'center', color: arrowColor(p1done), fontSize: 16, padding: '0 2px' }}>→</div>
      <ProngStep
        label="PRONG 2 · NASA HAZARDS"
        active={phase === 'FETCHING_HAZARDS'} done={p2done}
        summary={p2done ? `${hazards.length} threats mapped` : undefined}
        tipTitle={PRONG_TIPS.p2.title} tipBody={PRONG_TIPS.p2.body}
      />
      <div style={{ display: 'flex', alignItems: 'center', color: arrowColor(p2done), fontSize: 16, padding: '0 2px' }}>→</div>
      <ProngStep
        label="PRONG 3 · QAOA ROUTE"
        active={phase === 'ROUTING'} done={p3done}
        summary={p3done ? routeSummary(routeInfo) : undefined}
        tipTitle={PRONG_TIPS.p3.title} tipBody={PRONG_TIPS.p3.body}
      />
      <div style={{ display: 'flex', alignItems: 'center', color: arrowColor(p3done), fontSize: 16, padding: '0 2px' }}>→</div>
      <ProngStep
        label="PRONG 4 · RL BOOSTER CATCH"
        active={phase === 'LANDING'} done={p4done} failed={p4fail}
        summary={p4done || p4fail ? landingSummary(landing) : undefined}
        tipTitle={PRONG_TIPS.p4.title} tipBody={PRONG_TIPS.p4.body}
      />
    </div>
  )
}

// ── Quantum circuit modal ─────────────────────────────────────────────────────

const CIRCUIT_TIPS: Record<string, { title: string; body: string }> = {
  'FEATURE MAP': {
    title: 'ZZ Feature Map — Data Encoding',
    body:  "Each planet's six measurements (radius, mass, temperature, starlight, star temperature and size) are compressed to 4 numbers with PCA, then encoded as rotation angles on 4 qubits. The 'ZZ' layers entangle neighbouring qubits so the encoding depends on pairs of features.",
  },
  'ANSATZ': {
    title: 'No Trainable Circuit',
    body:  "This is a quantum-kernel classifier, not a variational one. The circuit is fixed; the similarity between two planets is the overlap of their quantum states. A standard SVM then learns from those similarities.",
  },
  'OPTIMIZER': {
    title: 'SVM Solver — Classical, Convex',
    body:  "The SVM weights are found by libsvm, a classical convex solver, so there is no noisy variational training loop. Bandwidth α and C were chosen by cross-validation inside each training fold.",
  },
  'SUPPORT VECTORS': {
    title: 'Support Vectors',
    body:  "The training planets the SVM actually relies on. A new planet is scored by comparing its quantum state with each of these stored states.",
  },
  'BACKEND': {
    title: 'Statevector — Exact Local Simulation',
    body:  "4 qubits are small enough to simulate exactly on a laptop, so no quantum hardware or account is needed. Because it is classically simulable, no quantum advantage is claimed.",
  },
  'TRAINING SET': {
    title: 'Training Dataset',
    body:  "Confirmed exoplanets from the NASA Exoplanet Archive, labeled by the PHL Habitable Worlds Catalog (about 1.3% positive). Scores are checked on held-out folds against classical models; see the model card.",
  },
  'QUBITS': {
    title: 'Qubits',
    body:  "One qubit per PCA feature. 4 qubits give a 16-dimensional state space for the kernel.",
  },
  'CIRCUIT DEPTH': {
    title: 'Circuit Depth',
    body:  "How many sequential layers of gates the encoding circuit has (two repetitions of the ZZ feature map). Shallower circuits are less affected by noise on real hardware.",
  },
}

function QuantumCircuitModal({ proof, onClose }: { proof: QuantumProof; onClose: () => void }) {
  const barRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const timer = setTimeout(onClose, 4000)
    if (barRef.current) {
      barRef.current.style.transition = 'width 4s linear'
      barRef.current.style.width = '0%'
    }
    return () => clearTimeout(timer)
  }, [onClose])

  const fields: [string, string][] = [
    ['FEATURE MAP',   proof.feature_map],
    ['ANSATZ',        proof.ansatz],
    ['OPTIMIZER',     proof.optimizer],
    ['SUPPORT VECTORS', String(proof.support_vectors ?? '—')],
    ['BACKEND',       proof.backend],
    ['TRAINING SET',  `${proof.training_samples} planets`],
    ['QUBITS',        String(proof.qubits)],
    ['CIRCUIT DEPTH', String(proof.circuit_depth)],
  ]

  return (
    <div
      onClick={onClose}
      style={{
        position: 'absolute', inset: 0, zIndex: 100,
        background: 'rgba(31,43,34,0.38)', backdropFilter: 'blur(3px)', display: 'flex',
        alignItems: 'center', justifyContent: 'center',
        animation: 'circuit-fadein 0.4s ease-out',
        cursor: 'pointer',
      }}
    >
      <div
        onClick={e => e.stopPropagation()}
        style={{
          background: C.card, border: `1px solid ${C.border}`, borderTop: `4px solid ${C.plum}`,
          borderRadius: 14, padding: '28px 32px', maxWidth: 700, width: '90%',
          boxShadow: SHADOW.lg,
          cursor: 'default', position: 'relative',
        }}
      >
        <Tip
          title="Quantum Circuit — What Is This?"
          body="This is the actual circuit used for the quantum second opinion on the destination: four qubits (0–3) encoding the planet's PCA-compressed measurements. The fields below show the exact configuration. The main ranking comes from a classical model; see the model card."
          block
        >
          <div style={{ marginBottom: 20 }}>
            <div style={{ fontSize: 10, letterSpacing: 1.8, color: C.plum, fontFamily: MONO, fontWeight: 600 }}>QUANTUM CIRCUIT · SIMULATED ON CPU</div>
            <div style={{ fontSize: 30, color: C.ink, fontFamily: SERIF, lineHeight: 1.1, marginTop: 6 }}>
              Proof of <span style={{ fontStyle: 'italic', color: C.plum }}>computation</span>
            </div>
          </div>
        </Tip>

        <pre style={{
          fontSize: 11, color: C.ink, margin: '0 0 22px',
          overflowX: 'auto', whiteSpace: 'pre', lineHeight: 1.55,
          fontFamily: MONO, background: C.plumTint, padding: 14,
          borderRadius: 8, border: `1px solid ${C.plum}26`,
        }}>
          {proof.circuit_diagram}
        </pre>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px 28px', fontSize: 10, marginBottom: 22 }}>
          {fields.map(([label, val]) => {
            const tip = CIRCUIT_TIPS[label]
            return (
              <div
                key={label}
                onClick={(e) => { if (tip) { e.stopPropagation(); _showTip?.(tip.title, tip.body, e.clientX, e.clientY) } }}
                style={{
                  display: 'flex', justifyContent: 'space-between',
                  borderBottom: `1px solid ${C.border}`, paddingBottom: 5,
                  cursor: tip ? 'pointer' : 'default',
                }}
              >
                <span style={{
                  color: tip ? C.inkSoft : C.textDim,
                  letterSpacing: 1.2, fontFamily: MONO,
                  borderBottom: tip ? `1px dashed ${C.sage}` : 'none',
                }}>
                  {label}
                </span>
                <span style={{ color: C.plum, fontFamily: MONO, fontWeight: 600 }}>{val}</span>
              </div>
            )
          })}
        </div>

        <div style={{ fontSize: 9, color: C.textDim, textAlign: 'center', marginBottom: 14, fontFamily: SANS }}>
          Tap any label for a plain-English explanation · Click anywhere to dismiss · auto-closing in 4s
        </div>
        <div style={{ height: 3, background: C.sunken, borderRadius: 2 }}>
          <div ref={barRef} style={{ height: '100%', width: '100%', background: C.plum, borderRadius: 2 }} />
        </div>
      </div>
    </div>
  )
}

// ── Sidebar sub-components ────────────────────────────────────────────────────

function SideSection({ title, color, tipTitle, tipBody, children, animate }: {
  title: string; color?: string; tipTitle?: string; tipBody?: string
  children: React.ReactNode; animate?: boolean
}) {
  return (
    <div style={animate ? { animation: 'circuit-fadein 0.5s ease-out' } : undefined}>
      <div
        onClick={(e) => { if (tipTitle && tipBody) { e.stopPropagation(); _showTip?.(tipTitle, tipBody, e.clientX, e.clientY) } }}
        style={{
          fontSize: 10, fontWeight: 600, letterSpacing: 1.6,
          color: color ?? C.textDim, marginBottom: 12,
          fontFamily: MONO, textTransform: 'uppercase' as const,
          cursor: tipTitle ? 'pointer' : 'default',
          display: 'inline-flex', alignItems: 'center', gap: 6,
        }}
      >
        {title}
        {tipTitle && (
          <span style={{ fontSize: 9, color: color ?? C.textDim, border: `1px solid ${color ?? C.textDim}55`, borderRadius: 999, width: 14, height: 14, display: 'inline-flex', alignItems: 'center', justifyContent: 'center', fontWeight: 600, letterSpacing: 0 }}>?</span>
        )}
      </div>
      {children}
    </div>
  )
}

function MetricBig({ label, value, color, suffix, tipTitle, tipBody }: {
  label: string; value: string; color: string; suffix?: string
  tipTitle?: string; tipBody?: string
}) {
  return (
    <div
      onClick={(e) => { if (tipTitle && tipBody) { e.stopPropagation(); _showTip?.(tipTitle, tipBody, e.clientX, e.clientY) } }}
      style={{ cursor: tipTitle ? 'pointer' : 'default' }}
    >
      <div style={{
        fontSize: 11, color: C.textDim, fontFamily: SANS, marginBottom: 3,
        borderBottom: tipTitle ? `1px dashed ${C.sage}` : 'none',
        display: 'inline-block',
      }}>
        {label}
      </div>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 5 }}>
        <span style={{ fontSize: 26, color, fontFamily: SERIF, lineHeight: 1 }}>
          {value}
        </span>
        {suffix && <span style={{ fontSize: 10, color: C.textDim, fontFamily: MONO }}>{suffix}</span>}
      </div>
    </div>
  )
}

// ── Quantum vs. classical panel ───────────────────────────────────────────────
// Replaces the old "Why Quantum?" speedup panel. Every quantum result is shown next to an exact
// or classical solver on the same problem; no speedup is claimed.

function fmtSeconds(s: number): string {
  if (s < 1e-3) return `${(s * 1e6).toFixed(0)} µs`
  if (s < 1) return `${(s * 1e3).toFixed(s < 0.1 ? 1 : 0)} ms`
  return `${s.toFixed(2)} s`
}

interface QuantumUse {
  key: string; name: string; where: string; qubits: number
  quantumLabel: string; quantum: string
  classicalLabel: string; classical: string
  verdict: string; verdictColor: string
  timing?: string
  tip: string
}

function QuantumVsClassicalPanel({ routeInfo, models }: { routeInfo: RouteResult | null; models: ModelCardsResponse | null }) {
  const uses: QuantumUse[] = []

  if (routeInfo) {
    const q = routeInfo.quantum, ex = routeInfo.classical_exact, a = routeInfo.agreement
    const qs = q.seconds
    uses.push({
      key: 'route', name: 'Safe corridor', where: 'this run · live', qubits: routeInfo.formulation.qubits,
      quantumLabel: 'QAOA (simulated)', quantum: q.cost != null ? `cost ${q.cost}` : 'unavailable',
      classicalLabel: 'Exact brute force', classical: `cost ${ex.cost}`,
      verdict: !a ? 'EXACT SOLVER USED' : a.optimal ? '✓ SAME ANSWER' : `QAOA +${(a.relative_gap * 100).toFixed(1)}% WORSE`,
      verdictColor: !a ? C.amber : a.optimal ? C.green : C.amber,
      timing: qs != null ? `${fmtSeconds(qs)} vs ${fmtSeconds(ex.seconds)} · exact solver faster` : undefined,
      tip: `${routeInfo.formulation.qubits}-qubit QUBO (one lane per stage). Brute force checked all ${routeInfo.formulation.bitstrings.toLocaleString()} bitstrings. QAOA put ${((q.p_optimal ?? 0) * 100).toFixed(2)}% of its samples on the optimal corridor, ${q.amplification ?? '—'}× more than random guessing, but at this size the exact solver is both certain and faster.`,
    })
  }

  const thr = models?.cards.find(c => c.id === 'thruster_qubo')
  const thrQ = thr?.table.rows.find(r => r.role === 'quantum'), thrE = thr?.table.rows.find(r => r.role === 'exact')
  if (thrQ && thrE) {
    const circuit = thr?.data.circuit as { qubits?: number } | undefined
    const cells = thr?.evaluation.match(/(\d+) grid cells/)?.[1]
    uses.push({
      key: 'thruster', name: 'RCS thruster table', where: `offline · ${cells ?? 'all'} commands`, qubits: circuit?.qubits ?? 8,
      quantumLabel: 'QAOA (simulated)', quantum: `${(thrQ.values.match_rate * 100).toFixed(1)}% optimal`,
      classicalLabel: 'Brute force (256 patterns)', classical: '100% optimal',
      verdict: thrQ.values.match_rate >= 1 ? '✓ SAME ANSWERS' : 'QAOA MISSED SOME',
      verdictColor: thrQ.values.match_rate >= 1 ? C.green : C.amber,
      timing: `${fmtSeconds(thrQ.values.s_per_cell)} vs ${fmtSeconds(thrE.values.s_per_cell)} per command · brute force faster`,
      tip: 'Picks which of 8 on/off RCS thrusters to fire for a requested side force and torque (||Bx − u||² + λ·fuel). Solved offline for every cell of a 17×17 grid and saved as a table; the booster only looks the answer up, so no quantum computation runs in the control loop.',
    })
  }

  const hab = models?.cards.find(c => c.id === 'habitability')
  const habQ = hab?.table.rows.find(r => r.role === 'quantum')
  const habC = hab?.table.rows.find(r => r.role === 'classical')
  const habP = hab?.table.rows.find(r => r.role === 'production')
  if (habQ && habC && habP) {
    const qWorse = habQ.values.pr_auc < habC.values.pr_auc
    uses.push({
      key: 'hab', name: 'Habitability 2nd opinion', where: 'held-out CV folds', qubits: 4,
      quantumLabel: 'Quantum-kernel SVM', quantum: `PR-AUC ${habQ.values.pr_auc.toFixed(3)}`,
      classicalLabel: 'RBF-SVM, same inputs', classical: `PR-AUC ${habC.values.pr_auc.toFixed(3)}`,
      verdict: qWorse ? 'CLASSICAL BETTER' : 'QUANTUM BETTER',
      verdictColor: qWorse ? C.amber : C.green,
      timing: `production model (gradient boosting): ${habP.values.pr_auc.toFixed(3)}`,
      tip: 'Same 4 PCA features, same folds. The quantum kernel is kept as a second opinion only; the destination ranking comes from the classical gradient-boosting model because it scores best on held-out data.',
    })
  }

  return (
    <SideSection
      title="Quantum vs Classical"
      color={C.cyan}
      tipTitle="An Honest Scorecard"
      tipBody="Quantum is used here as an optimization formulation (QUBO) that could later run on quantum hardware, not as a speed claim. Every quantum answer is checked against an exact or classical solver on the same problem. All circuits are simulated exactly on a CPU with Qiskit."
      animate
    >
      <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 12, padding: '12px 14px', display: 'flex', flexDirection: 'column', gap: 12, boxShadow: SHADOW.sm }}>
        {uses.length === 0 && (
          <div style={{ fontSize: 10, color: C.textDim, fontFamily: SANS }}>Waiting for route and model results…</div>
        )}
        {uses.map(u => (
          <div key={u.key} style={{ paddingBottom: 10, borderBottom: `1px solid ${C.border}` }}>
            <div
              onClick={(e) => { e.stopPropagation(); _showTip?.(u.name, u.tip, e.clientX, e.clientY) }}
              style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', cursor: 'pointer', marginBottom: 2 }}
            >
              <span style={{ fontSize: 11, fontWeight: 700, color: C.text, fontFamily: SANS, borderBottom: `1px dashed ${C.sage}` }}>{u.name}</span>
              <span style={{ fontSize: 9, color: C.plum, fontFamily: MONO, background: C.plumTint, borderRadius: 999, padding: '1px 7px' }}>{u.qubits} qubits</span>
            </div>
            <div style={{ fontSize: 9, color: C.textDim, fontFamily: SANS, marginBottom: 6 }}>{u.where}</div>
            {([[u.quantumLabel, u.quantum, C.plum], [u.classicalLabel, u.classical, C.pine]] as const).map(([l, v, col]) => (
              <div key={l} style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, padding: '1px 0' }}>
                <span style={{ color: C.textDim, fontFamily: SANS }}>{l}</span>
                <span style={{ color: col, fontFamily: MONO }}>{v}</span>
              </div>
            ))}
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 6, flexWrap: 'wrap' }}>
              <span style={{ fontSize: 9, fontWeight: 600, letterSpacing: 1, color: u.verdictColor, background: `${u.verdictColor}14`, border: `1px solid ${u.verdictColor}40`, borderRadius: 999, padding: '2px 8px', fontFamily: MONO }}>
                {u.verdict}
              </span>
            </div>
            {u.timing && <div style={{ fontSize: 9, color: C.textDim, fontFamily: MONO, marginTop: 4, lineHeight: 1.4 }}>{u.timing}</div>}
          </div>
        ))}
        <div style={{ fontSize: 9.5, color: C.textDim, fontFamily: SANS, lineHeight: 1.55 }}>
          <span style={{ color: C.text }}>Why quantum at all?</span> Route and thruster choices are written as QUBOs, the input format quantum optimizers accept.
          Brute force doubles with every added variable (2<sup>12</sup> = 4,096 here), so it cannot follow problems much bigger than these;
          whether QAOA then beats good classical heuristics is an open research question. <span style={{ color: C.amber }}>No speedup is claimed.</span>
        </div>
        <div style={{ fontSize: 9.5, color: C.textDim, fontFamily: SANS, lineHeight: 1.55 }}>
          Circuits are simulated on a CPU, not run on quantum hardware, and quantum never runs in the booster's control loop (it reads a precomputed table).
        </div>
      </div>
    </SideSection>
  )
}

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [viewMode,         setViewMode]         = useState<'solar' | 'grid' | 'landing'>('solar')
  const [clock,            setClock]            = useState('')
  const [phase,            setPhase]            = useState<MissionPhase>('NOMINAL')
  const [star,             setStar]             = useState<StarResult | null>(null)
  const [startPos,         setStartPos]         = useState<RouteNode>(DEFAULT_START)
  const [running,          setRunning]          = useState(false)
  const [hazards,          setHazards]          = useState<HazardNode[]>([])
  const [route,            setRoute]            = useState<RouteNode[]>([])
  const [routeInfo,        setRouteInfo]        = useState<RouteResult | null>(null)
  const [landing,          setLanding]          = useState<LandingResult | null>(null)
  const [blackoutFlash,    setBlackoutFlash]    = useState(false)
  const [quantumProof,     setQuantumProof]     = useState<QuantumProof | null>(null)
  const [showCircuitModal, setShowCircuitModal] = useState(false)
  const [tooltip,          setTooltip]          = useState<TooltipData | null>(null)
  const [models,           setModels]           = useState<ModelCardsResponse | null>(null)
  const [log,              setLog]              = useState<LogEntry[]>([
    { ts: nowTs(), type: 'INFO',    text: 'Chopsticks navigation system initialized.' },
    { ts: nowTs(), type: 'QUANTUM', text: 'Habitability model + 4-qubit quantum-kernel SVM loaded (trained offline).' },
    { ts: nowTs(), type: 'INFO',    text: 'Communications array nominal. Awaiting mission trigger.' },
  ])

  // Wire up the module-level showTip reference
  const showTip = useCallback((title: string, body: string, x: number, y: number) => {
    setTooltip({ title, body, x, y })
  }, [])
  useTipFn(showTip)

  useEffect(() => {
    const tick = () => setClock(new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC')
    tick(); const id = setInterval(tick, 1000); return () => clearInterval(id)
  }, [])

  // Offline benchmark results (thruster QUBO, quantum-kernel SVM) for the quantum-vs-classical panel.
  useEffect(() => { fetchModelCards().then(setModels).catch(() => setModels(null)) }, [])

  const addLog = (type: LogEntry['type'], text: string) =>
    setLog(prev => [...prev, { ts: nowTs(), type, text }])

  const dismissModal = useCallback(() => setShowCircuitModal(false), [])

  const landingReported = useRef<LandingResult | null>(null)
  const onLandingEnd = useCallback((r: LandingResult) => {
    if (landingReported.current === r) return
    landingReported.current = r
    setPhase(r.success ? 'CAUGHT' : 'CATCH_FAILED')
    const cs = r.catch_state
    const ts = nowTs()
    setLog(prev => [
      ...prev,
      r.success && cs
        ? { ts, type: 'INFO', text: `Booster CAUGHT at T+${r.time.toFixed(1)} s · pins ${cs.x.toFixed(2)} m from the catch point · sinking ${Math.abs(cs.vy).toFixed(2)} m/s · tilt ${cs.theta_deg.toFixed(1)}° · ${(r.fuel_used_kg / 1000).toFixed(1)} t fuel · ${r.rcs_firings} RCS firings.` }
        : { ts, type: 'ERROR', text: `Catch failed: ${OUTCOME_LABEL[r.outcome].toLowerCase()}${r.violations.length ? ` (out of limits: ${r.violations.join(', ')})` : ''} at T+${r.time.toFixed(1)} s.` },
      { ts, type: 'INFO', text: r.success ? 'Mission complete: destination chosen, threats mapped, corridor optimised, booster caught.' : 'Mission ended without a catch; telemetry is kept for review.' },
    ])
  }, [])

  async function triggerEmergency() {
    setRunning(true)
    try { await runMission() } finally { setRunning(false) }
  }

  async function runMission() {
    const missionSeed = newMissionSeed()
    setStar(null); setHazards([]); setRoute([]); setRouteInfo(null); setLanding(null)
    setViewMode(v => (v === 'landing' ? 'solar' : v))
    setBlackoutFlash(true)
    setTimeout(() => setBlackoutFlash(false), 1400)
    setPhase('BLACKOUT')
    addLog('WARN',  'SOLAR FLARE DETECTED. Severing uplink to Earth...')
    addLog('ERROR', 'COMMS ARRAY OFFLINE. Radio blackout confirmed.')
    await delay(900)

    setPhase('CLASSIFYING')
    addLog('QUANTUM', 'Ranking confirmed exoplanets with the habitability model...')
    addLog('QUANTUM', 'Encoding the top candidate on a 4-qubit ZZ feature map for a second opinion...')

    let starResult: StarResult
    try {
      const res = await fetch(`${API}/api/classify-star?seed=${missionSeed}`)
      if (!res.ok) throw new Error(`API error ${res.status}`)
      starResult = await res.json()
    } catch (err) {
      addLog('ERROR', `API unreachable — ${err instanceof Error ? err.message : 'network error'}`)
      setPhase('NOMINAL'); return
    }
    const start = starResult.mission?.start ?? DEFAULT_START
    setStartPos(start)
    setStar(starResult)

    try {
      const proof: QuantumProof = await (await fetch(`${API}/api/quantum-circuit`)).json()
      setQuantumProof(proof)
      setShowCircuitModal(true)
      addLog('QUANTUM', `Circuit verified: ${proof.qubits} qubits, depth ${proof.circuit_depth} on ${proof.backend}`)
    } catch { /* non-critical */ }

    addLog('QUANTUM', `Classification complete. Mode: ${starResult.mode}`)
    addLog('QUANTUM', `${starResult.classification} (${Math.round(starResult.confidence * 100)}% confidence)`)
    addLog('INFO',    `Mission seed ${missionSeed}: ship starts at (${start.x}, ${start.y}); safe-harbor ${starResult.star_name} takes destination slot (${starResult.target_star.x}, ${starResult.target_star.y}). Layout and hazard positions are drawn from this seed.`)
    await delay(600)

    setPhase('STAR_LOCKED')
    await delay(500)

    setPhase('FETCHING_HAZARDS')
    addLog('INFO', 'Querying NASA NeoWs asteroid feed, NOAA DONKI solar data, orbital debris catalogue...')
    const fetchedHazards = await fetchHazards(missionSeed)
    const byThreat = (h: HazardNode) => ({ high: 3, medium: 2, low: 1 }[h.threat] ?? 0)
    const topAsteroids = fetchedHazards.filter(h => !h.type || h.type === 'asteroid').sort((a,b) => byThreat(b) - byThreat(a)).slice(0, 6)
    const topDebris    = fetchedHazards.filter(h => h.type === 'debris').slice(0, 4)
    const topFlares    = fetchedHazards.filter(h => h.type === 'solar_flare').sort((a,b) => byThreat(b) - byThreat(a)).slice(0, 3)
    const topNasa      = [...topAsteroids, ...topDebris, ...topFlares]
    const allHazards   = [...scenarioBlockers(start, starResult.target_star, missionSeed), ...topNasa]
    setHazards(allHazards)
    const aC = allHazards.filter(h => !h.type || h.type === 'asteroid').length
    const dC = allHazards.filter(h => h.type === 'debris').length
    const fC = allHazards.filter(h => h.type === 'solar_flare').length
    addLog('WARN',  `${allHazards.length} threats mapped: ${aC} asteroids · ${dC} debris fields · ${fC} solar flare zones.`)
    const nearDirect = allHazards.filter(h => distToSegment(start, starResult.target_star, h) < 8).length
    addLog('WARN',  `Demo scenario adds 3 simulated blockers (SIM BLOCKER A–C) near the straight-line course; ${nearDirect} hazards lie within 8 units of that line.`)
    await delay(500)

    setPhase('ROUTING')
    addLog('INFO',    'Formulating QUBO: 4 stages × 3 lanes, one lane per stage (12 qubits)...')
    addLog('QUANTUM', 'Running QAOA p=2 (exact noiseless simulation) and an exact brute-force check...')
    try {
      const r = await fetchQuantumRoute(start, starResult.target_star, allHazards)
      setRoute(r.route)
      setRouteInfo(r)
      const q = r.quantum, a = r.agreement
      if (r.solver === 'qaoa' && a) {
        addLog('QUANTUM', `QAOA corridor: ${(q.lanes ?? []).join(' → ')} · ${q.iterations} COBYLA evaluations · ${q.seconds}s · ${q.qubits} qubits, depth ${q.circuit_depth}, ${q.two_qubit_gates} CX gates.`)
        addLog(a.optimal ? 'INFO' : 'WARN', `Exact check (all ${r.formulation.bitstrings.toLocaleString()} bitstrings, ${(r.classical_exact.seconds * 1000).toFixed(1)} ms): ${a.optimal ? 'QAOA found the optimal corridor' : `QAOA corridor is ${(a.relative_gap * 100).toFixed(1)}% above the optimum`}.`)
      } else {
        addLog('WARN', `QAOA unavailable (${q.error ?? 'unknown error'}); corridor taken from the exact classical solver.`)
      }
      addLog('INFO', `A* joined ${r.waypoints.length} waypoints into a ${r.route.length}-point path · closest hazard pass ${r.connection.min_clearance ?? '—'} units.`)
      if (r.connection.legs_without_clear_path > 0)
        addLog('WARN', `${r.connection.legs_without_clear_path} route piece(s) could not keep the 8-unit clearance (${r.connection.keep_out_violations} keep-out crossings); hazard field is too dense there.`)
    } catch (err) {
      setRoute(computeVisualArc(start, starResult.target_star, allHazards))
      setRouteInfo(null)
      addLog('ERROR', `Route API unreachable (${err instanceof Error ? err.message : 'network error'}); showing an offline A* fallback, not a QAOA result.`)
    }
    await delay(400)

    setPhase('ROUTE_COMPLETE')
    addLog('INFO', 'Safe corridor established. Initiating evasive burn sequence.')
    await delay(3500)

    // Prong 4: the booster flies back to the tower. Scenario is drawn from the mission seed, inside the trained range.
    const rand     = mulberry32(missionSeed ^ 0x5bd1e995)
    const wind     = Math.round((rand() * 20 - 10) * 2) / 2
    const xOffset  = Math.round(rand() * 80 - 40)
    const seed     = Math.floor(rand() * 1e6)
    setPhase('LANDING')
    addLog('INFO',    'Prong 4: booster returning to the catch tower. RL autopilot (PPO residual on the PID, pure-numpy forward pass) engaged.')
    addLog('QUANTUM', 'RCS firings come from a thruster table QAOA computed offline (every cell checked against brute force). No quantum computation runs in the control loop.')
    try {
      const r = await simulateLanding({ controller: 'rl', wind, x_offset: xOffset, seed })
      addLog('INFO', `Scenario: wind ${wind} m/s, start ${xOffset} m from the catch point, seed ${seed}. Python physics simulated ${r.n_frames} frames in ${r.compute_ms} ms; replaying at 2×.`)
      setLanding(r)
      setViewMode('landing')
    } catch (err) {
      addLog('ERROR', `Landing API unreachable (${err instanceof Error ? err.message : 'network error'}); Prong 4 skipped.`)
      setPhase('ROUTE_COMPLETE')
    }
  }

  const isActive   = phase !== 'NOMINAL'
  const isScanning = phase === 'CLASSIFYING'
  const travelling = AFTER_ROUTE.includes(phase)
  const classicalPath = star ? classicalStraightLine(startPos, star.target_star) : null
  // Same metric as the backend: closest pass, ignoring hazards already within 8 units of an endpoint.
  const directClearance = star
    ? hazards
        .filter(h => Math.hypot(h.x - startPos.x, h.y - startPos.y) >= 8 && Math.hypot(h.x - star.target_star.x, h.y - star.target_star.y) >= 8)
        .reduce<number | null>((m, h) => { const d = distToSegment(startPos, star.target_star, h); return m === null || d < m ? d : m }, null)
    : null
  const routePhase    = AFTER_ROUTE.includes(phase)
  const landingView   = viewMode === 'landing' && landing !== null

  const highCount     = hazards.filter(h => h.threat === 'high').length
  const medCount      = hazards.filter(h => h.threat === 'medium').length
  const lowCount      = hazards.filter(h => h.threat === 'low').length
  const asteroidCount = hazards.filter(h => !h.type || h.type === 'asteroid').length
  const debrisCount   = hazards.filter(h => h.type === 'debris').length
  const flareCount    = hazards.filter(h => h.type === 'solar_flare').length

  return (
    <div style={{
      height: '100vh', display: 'flex', flexDirection: 'column',
      background: C.bg, fontFamily: SANS, color: C.text, overflow: 'hidden',
    }}>

      {blackoutFlash && (
        <div style={{ position: 'fixed', inset: 0, zIndex: 999, background: C.ink, animation: 'blackout-flash 1.4s ease-out forwards', pointerEvents: 'none' }} />
      )}

      {/* Global tooltip */}
      {tooltip && <GlobalTooltip data={tooltip} onClose={() => setTooltip(null)} />}

      <HeaderBar phase={phase} clock={clock} />
      <PipelineBar phase={phase} star={star} hazards={hazards} routeInfo={routeInfo} landing={landing} />

      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>

        {/* ── Sidebar ── */}
        <aside style={{
          width: 288, flexShrink: 0,
          background: C.panel, borderRight: `1px solid ${C.border}`,
          display: 'flex', flexDirection: 'column',
          padding: '24px 20px', overflowY: 'auto', gap: 28,
        }}>

          {/* VESSEL */}
          <SideSection
            title="Vessel"
            tipTitle="CHP-7X Deep Probe"
            tipBody="Your spacecraft, operating in full radio blackout — no contact with Earth mission control. Its on-board computer runs the habitability model and the QAOA router autonomously in emergencies exactly like this one."
          >
            <div style={{ fontSize: 30, color: C.ink, fontFamily: SERIF, lineHeight: 1 }}>
              CHP-7X
            </div>
            <div style={{ fontSize: 11, color: C.textDim, marginTop: 6, fontFamily: MONO }}>DEEP PROBE · POS {startPos.x}, {startPos.y}</div>
            <div style={{ marginTop: 10, display: 'flex', alignItems: 'center', gap: 7, fontSize: 10, color: isActive ? C.red : C.green }}>
              <span style={{
                width: 6, height: 6, borderRadius: '50%',
                background: isActive ? C.red : C.green,
                display: 'inline-block',
                animation: isActive ? 'blink 0.8s step-end infinite' : 'pulse 2s infinite',
              }} />
              COMMS {isActive ? 'OFFLINE' : 'NOMINAL'}
            </div>
          </SideSection>

          {/* DESTINATION */}
          {star && (
            <SideSection
              title="Destination"
              color={C.green}
              tipTitle="Model-Selected Destination"
              tipBody={`The nearest confirmed exoplanet that the habitability model scores at ${Math.round(star.confidence * 100)}% (a calibrated probability of matching the PHL Habitable Worlds Catalog criterion, not proof of habitability). A 4-qubit quantum-kernel SVM gives a second opinion. The grid position is a schematic slot.`}
              animate
            >
              <div style={{ fontSize: 26, color: C.ink, fontFamily: SERIF, lineHeight: 1.05 }}>
                {star.star_name}
              </div>
              <div style={{ fontSize: 11, color: C.textDim, marginTop: 6, fontFamily: MONO }}>
                {Math.round(star.confidence * 100)}% CONF · ({star.target_star.x}, {star.target_star.y})
              </div>
              <div style={{ fontSize: 10, color: C.textDim, marginTop: 4 }}>{star.classification}</div>
            </SideSection>
          )}

          {/* THREAT MATRIX */}
          {hazards.length > 0 && (
            <SideSection
              title="Threat Matrix"
              color={C.red}
              tipTitle="Threat Matrix — Multi-Source Classification"
              tipBody="Three live feeds mapped to HIGH / MED / LOW: NASA NeoWs asteroids (ML probability of being a Potentially Hazardous Asteroid — HIGH = at least half of such objects are real PHAs on held-out data, MED = threshold that still catches 90% of PHAs, LOW = the rest), NOAA DONKI solar flares (Class X/M/C → sensor blackout zones), orbital debris (Kessler-syndrome clusters). All feed into QAOA as avoidance constraints."
              animate
            >
              {/* Threat-level tiles */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8, marginBottom: 10 }}>
                {([
                  { label: 'HIGH', count: highCount, color: C.red,
                    tip: 'Immediate collision risk. Objects large/energetic enough to destroy the vessel on the direct classical route. The quantum router arcs safely around all of them.' },
                  { label: 'MED',  count: medCount,  color: C.amber,
                    tip: 'Warning zone — not on the direct path, but close enough to pose danger. The QAOA optimizer includes these in its cost function to maintain a safe clearance margin.' },
                  { label: 'LOW',  count: lowCount,  color: C.muted,
                    tip: 'Low-risk objects from all three feeds. Unlikely to intersect the optimal corridor, but still included in the quantum optimization for maximum safety.' },
                ] as { label: string; count: number; color: string; tip: string }[]).map(({ label, count, color, tip }) => (
                  <div
                    key={label}
                    onClick={(e) => { e.stopPropagation(); _showTip?.(`${label} — Threat Level`, tip, e.clientX, e.clientY) }}
                    style={{
                      background: C.card, border: `1px solid ${C.border}`, borderTop: `3px solid ${color}`,
                      borderRadius: 10, padding: '12px 8px', textAlign: 'center', cursor: 'pointer',
                    }}
                  >
                    <div style={{ fontSize: 30, color, fontFamily: SERIF, lineHeight: 1 }}>
                      {count}
                    </div>
                    <div style={{ fontSize: 9, color: C.textDim, letterSpacing: 1.4, marginTop: 4, fontFamily: MONO }}>{label}</div>
                  </div>
                ))}
              </div>
              {/* Source breakdown */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 6 }}>
                {([
                  { label: 'ASTEROIDS', count: asteroidCount, color: C.red,      tip: "NASA NeoWs 7-day near-Earth asteroid feed. Each object scored by an orbit-only Potentially-Hazardous-Asteroid classifier. Source: api.nasa.gov/neo + JPL SBDB." },
                  { label: 'DEBRIS',    count: debrisCount,   color: C.terracotta, tip: 'Kessler-syndrome orbital debris clusters — modelled from real satellite fragmentation events (Fengyun-1C, Cosmos-2251, Iridium-33). Position shifts daily as orbits decay.' },
                  { label: 'SOL FLARE', count: flareCount,    color: C.ochre,     tip: 'NOAA DONKI live solar flare feed. Class X/M/C events mapped as sensor blackout zones. Source: kauai.ccmc.gsfc.nasa.gov/DONKI.' },
                ] as { label: string; count: number; color: string; tip: string }[]).map(({ label, count, color, tip }) => (
                  <div
                    key={label}
                    onClick={(e) => { e.stopPropagation(); _showTip?.(`${label} — Data Source`, tip, e.clientX, e.clientY) }}
                    style={{
                      background: `${color}0d`, border: `1px solid ${color}2e`,
                      borderRadius: 8, padding: '8px 6px', textAlign: 'center', cursor: 'pointer',
                    }}
                  >
                    <div style={{ fontSize: 18, fontWeight: 700, color, fontFamily: MONO, lineHeight: 1 }}>
                      {count}
                    </div>
                    <div style={{ fontSize: 8, color: C.textDim, letterSpacing: 1.2, marginTop: 3, fontFamily: MONO }}>{label}</div>
                  </div>
                ))}
              </div>
            </SideSection>
          )}

          {/* QAOA ROUTE */}
          {routePhase && (
            <SideSection
              title="QAOA Route"
              color={C.green}
              tipTitle="QAOA Route Result"
              tipBody="QAOA chose one lane per stage (the green diamonds) by sampling a 12-qubit QUBO; an exact brute-force solver checked the same problem. A* then drew the connecting legs, keeping lattice points and segments at least 8 units from every hazard."
              animate
            >
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <MetricBig
                  label="QAOA vs exact solver"
                  value={!routeInfo ? 'OFFLINE' : !routeInfo.agreement ? 'N/A' : routeInfo.agreement.optimal ? 'MATCH' : `+${(routeInfo.agreement.relative_gap * 100).toFixed(1)}%`}
                  color={routeInfo?.agreement?.optimal ? C.green : C.amber}
                  tipTitle="Checked Against an Exact Solver"
                  tipBody={routeInfo?.agreement
                    ? `QAOA corridor cost ${routeInfo.quantum.cost} vs. exact optimum ${routeInfo.classical_exact.cost} (brute force over all ${routeInfo.formulation.bitstrings.toLocaleString()} bitstrings). QAOA put ${((routeInfo.quantum.p_optimal ?? 0) * 100).toFixed(2)}% of its probability on the optimal corridor, ${routeInfo.quantum.amplification}× more than random guessing.`
                    : 'No QAOA result for this run, so there is nothing to compare.'}
                />
                <MetricBig
                  label="QAOA (simulated)" value={routeInfo?.quantum.seconds != null ? `${routeInfo.quantum.seconds}s` : '—'} color={C.amber}
                  suffix={routeInfo?.quantum.qubits ? `${routeInfo.quantum.qubits} qubits · ${routeInfo.quantum.iterations} evals` : undefined}
                  tipTitle="QAOA Time"
                  tipBody="CPU time to simulate the QAOA circuit exactly and tune its angles with COBYLA. This is a classical simulation, not quantum hardware, and it is slower than the exact solver at this size."
                />
                <MetricBig
                  label="Exact solver" value={routeInfo ? `${(routeInfo.classical_exact.seconds * 1000).toFixed(1)} ms` : '—'} color={C.cyan}
                  tipTitle="Exact Classical Solver"
                  tipBody="Brute force over every bitstring of the same QUBO. It is the ground truth for this demo; a dynamic program would also solve this chain-shaped problem exactly."
                />
                <MetricBig
                  label="Closest hazard pass" value={routeInfo?.connection.min_clearance != null ? String(routeInfo.connection.min_clearance) : '—'} color={C.green}
                  suffix="grid units"
                  tipTitle="Clearance"
                  tipBody="Closest distance between the drawn route and any hazard (hazards already sitting on the start or target are excluded). A* keeps this at 8 units or more wherever a clear path exists."
                />
              </div>
            </SideSection>
          )}

          {/* PRONG 4 — BOOSTER CATCH */}
          {landing && (
            <SideSection
              title="Booster Catch"
              color={phase === 'CATCH_FAILED' ? C.red : phase === 'CAUGHT' ? C.green : C.amber}
              tipTitle={PRONG_TIPS.p4.title}
              tipBody={PRONG_TIPS.p4.body}
              animate
            >
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <MetricBig
                  label="Outcome"
                  value={phase === 'LANDING' ? 'DESCENDING' : landing.success ? 'CAUGHT' : landing.outcome.replace('_', ' ').toUpperCase()}
                  color={phase === 'LANDING' ? C.amber : landing.success ? C.green : C.red}
                  suffix={landing.controller === 'rl' ? 'RL policy' : 'PID'}
                  tipTitle="Catch Criteria"
                  tipBody={`Caught only if, when the pins reach the arms: |x| ≤ ${landing.scene.catch_limits.x} m, |vx| ≤ ${landing.scene.catch_limits.vx} m/s, sink rate ≤ ${landing.scene.catch_limits.vy} m/s, tilt ≤ ${landing.scene.catch_limits.theta_deg}°, spin ≤ ${landing.scene.catch_limits.omega} rad/s. Scenario: wind ${landing.scenario.wind} m/s, start offset ${landing.scenario.x_offset} m, mass ×${landing.scenario.mass_factor}.`}
                />
                {phase !== 'LANDING' && landing.catch_state && (
                  <MetricBig
                    label="Pins vs catch point" value={`${landing.catch_state.x.toFixed(2)} m`} color={landing.success ? C.green : C.amber}
                    suffix={`sink ${Math.abs(landing.catch_state.vy).toFixed(1)} m/s`}
                  />
                )}
                {phase !== 'LANDING' && (
                  <MetricBig
                    label="Fuel · RCS firings" value={`${(landing.fuel_used_kg / 1000).toFixed(1)} t`} color={C.cyan}
                    suffix={`${landing.rcs_firings} firings`}
                    tipTitle="RCS Firings — Precomputed by QAOA"
                    tipBody="Each control step the policy requests a side force and torque; the 8 on/off RCS thrusters that best produce it (with a fuel penalty) are looked up in a 17×17 table. QAOA solved every cell offline and matched the brute-force optimum in all 289; the table, not a quantum computer, runs in the loop."
                  />
                )}
              </div>
            </SideSection>
          )}

          {/* QUANTUM VS CLASSICAL */}
          {routePhase && <QuantumVsClassicalPanel routeInfo={routeInfo} models={models} />}

          <div style={{ flex: 1 }} />

          {/* Trigger button */}
          <button
            disabled={running}
            onClick={triggerEmergency}
            style={{
              padding: '14px 14px',
              background: running ? C.sunken : C.forest,
              border: `1px solid ${running ? C.border : C.forest}`,
              borderRadius: 12, color: running ? C.textDim : C.bg,
              fontSize: 13, fontFamily: SANS, fontWeight: 600, letterSpacing: 0.2,
              cursor: running ? 'not-allowed' : 'pointer',
              boxShadow: running ? 'none' : `0 2px 0 ${C.ink}, ${SHADOW.md}`,
              transition: 'all 0.3s', lineHeight: 1.45, width: '100%',
            }}
          >
            {running
              ? 'Autonomous pipeline running…'
              : isActive
                ? <>↻ Run a new mission<br /><span style={{ fontSize: 11, opacity: 0.75, fontWeight: 400 }}>new seed · new layout</span></>
                : <>Simulate comms blackout<br /><span style={{ fontSize: 11, opacity: 0.75, fontWeight: 400 }}>&amp; debris cascade →</span></>
            }
          </button>
        </aside>

        {/* ── 3D Canvas ── */}
        <main style={{ flex: 1, background: C.bg, position: 'relative', overflow: 'hidden' }}>

          {/* View mode toggle — top-left corner of canvas */}
          <div style={{
            position: 'absolute', top: 16, left: 16, zIndex: 25,
            display: 'flex', gap: 2, padding: 3, borderRadius: 999,
            background: 'rgba(255,252,245,0.9)', border: `1px solid ${C.border}`, boxShadow: SHADOW.sm,
          }}>
            {(landing ? (['solar', 'grid', 'landing'] as const) : (['solar', 'grid'] as const)).map(mode => {
              const active = viewMode === mode
              return (
                <button
                  key={mode}
                  onClick={() => setViewMode(mode)}
                  style={{
                    background: active ? C.pine : 'transparent',
                    border: 'none',
                    borderRadius: 999, cursor: 'pointer',
                    color: active ? C.bg : C.inkSoft,
                    fontFamily: MONO,
                    fontSize: 10, fontWeight: 600, letterSpacing: 1.2,
                    padding: '6px 12px',
                    transition: 'all 0.15s',
                  }}
                >
                  {mode === 'solar' ? '3D SOLAR' : mode === 'grid' ? 'GRID 2D' : 'BOOSTER CATCH'}
                </button>
              )
            })}
          </div>

          {landingView ? (
            <LandingScene result={landing} onComplete={onLandingEnd} onObjectClick={showTip} />
          ) : viewMode === 'solar' ? (
            <SolarSystemView
              shipPosition={startPos}
              targetStar={star ? { x: star.target_star.x, y: star.target_star.y, name: star.star_name, confidence: star.confidence } : null}
              hazards={hazards}
              route={route}
              waypoints={routeInfo?.waypoints}
              classicalPath={classicalPath}
              scanning={isScanning}
              travelling={travelling}
              onObjectClick={showTip}
            />
          ) : (
            <SpaceGrid
              shipPosition={startPos}
              targetStar={star ? { x: star.target_star.x, y: star.target_star.y, name: star.star_name, confidence: star.confidence } : null}
              hazards={hazards}
              route={route}
              waypoints={routeInfo?.waypoints}
              classicalPath={classicalPath}
              scanning={isScanning}
              travelling={travelling}
              onObjectClick={showTip}
            />
          )}

          {showCircuitModal && quantumProof && (
            <QuantumCircuitModal proof={quantumProof} onClose={dismissModal} />
          )}

          {/* HUD overlay */}
          {phase !== 'NOMINAL' && !landingView && (
            <div style={{
              position: 'absolute', top: 20, right: 20, zIndex: 20,
              background: 'rgba(255,252,245,0.94)', border: `1px solid ${C.border}`,
              borderRadius: 14, padding: '16px 20px', minWidth: 280,
              boxShadow: SHADOW.md,
              animation: 'circuit-fadein 0.4s ease-out', backdropFilter: 'blur(4px)',
            }}>
              <div style={{ fontSize: 10, letterSpacing: 1.8, color: C.pine, fontWeight: 600, marginBottom: 10, borderBottom: `1px solid ${C.border}`, paddingBottom: 8, fontFamily: MONO }}>
                MISSION TELEMETRY
              </div>

              {([
                {
                  label: 'STATUS',
                  value: phase === 'CAUGHT' ? 'BOOSTER CAUGHT' : phase === 'CATCH_FAILED' ? 'CATCH FAILED' : phase === 'LANDING' ? 'BOOSTER RETURN' : phase === 'ROUTE_COMPLETE' ? 'ROUTE SECURE' : 'COMMS BLACKOUT',
                  color: phase === 'CATCH_FAILED' ? C.red : phase === 'LANDING' ? C.amber : AFTER_ROUTE.includes(phase) ? C.green : C.red,
                  flash: !AFTER_ROUTE.includes(phase) && phase !== 'ROUTING',
                },
                {
                  label: 'QAOA VS EXACT',
                  value: routeInfo?.agreement
                    ? (routeInfo.agreement.optimal ? 'SAME OPTIMUM' : `+${(routeInfo.agreement.relative_gap * 100).toFixed(1)}% COST`)
                    : AFTER_ROUTE.includes(phase) ? (routeInfo ? 'EXACT FALLBACK' : 'OFFLINE') : phase === 'ROUTING' ? 'RUNNING...' : '—',
                  color: routeInfo?.agreement ? (routeInfo.agreement.optimal ? C.green : C.amber) : C.textDim,
                  flash: false,
                },
                {
                  label: 'QAOA (SIMULATED)',
                  value: routeInfo?.quantum.seconds != null ? `${routeInfo.quantum.seconds}s` : phase === 'ROUTING' ? 'RUNNING...' : '—',
                  color: routeInfo?.quantum.seconds != null ? C.green : phase === 'ROUTING' ? C.amber : C.textDim,
                  flash: false,
                },
                {
                  label: 'CLOSEST HAZARD PASS',
                  value: directClearance === null ? '—'
                    : routeInfo?.connection.min_clearance != null
                      ? `${directClearance.toFixed(1)} → ${routeInfo.connection.min_clearance.toFixed(1)} u`
                      : `${directClearance.toFixed(1)} u (direct)`,
                  color: routeInfo?.connection.min_clearance != null ? C.green : directClearance !== null && directClearance < 8 ? C.red : C.textDim,
                  flash: false,
                },
              ] as { label: string; value: string; color: string; flash: boolean }[]).map(row => (
                <div key={row.label} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '6px 0', borderBottom: `1px solid ${C.border}` }}>
                  <span style={{ fontSize: 9, letterSpacing: 1.2, color: C.textDim, fontFamily: MONO }}>{row.label}</span>
                  <span style={{ fontSize: 11, color: row.color, letterSpacing: 0.6, fontWeight: 600, fontFamily: MONO, animation: row.flash ? 'blink 0.8s step-end infinite' : 'none' }}>
                    {row.value}
                  </span>
                </div>
              ))}

              {AFTER_ROUTE.includes(phase) && !landingView && (
                <div style={{ marginTop: 12, paddingTop: 10, borderTop: `1px solid ${C.border}` }}>
                  <div style={{ fontSize: 9, letterSpacing: 1.4, color: C.textDim, marginBottom: 8, fontFamily: MONO }}>PATH LEGEND</div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 9, marginBottom: 6 }}>
                    <div style={{ width: 26, height: 0, borderTop: `2px dashed ${C.red}99` }} />
                    <span style={{ fontSize: 9, color: C.red, letterSpacing: 0.8, fontFamily: MONO }}>DIRECT LINE — NO AVOIDANCE</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
                    <div style={{ width: 26, height: 2, background: C.pine, borderRadius: 1 }} />
                    <span style={{ fontSize: 9, color: C.pine, letterSpacing: 0.8, fontFamily: MONO }}>QAOA CORRIDOR — EXACT-CHECKED</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {phase === 'NOMINAL' && (
            <div style={{ position: 'absolute', bottom: 18, right: 18, fontSize: 9, letterSpacing: 2, color: C.textDim, fontFamily: MONO }}>
              AWAITING MISSION TRIGGER...
            </div>
          )}
          {phase === 'ROUTING' && (
            <div style={{ position: 'absolute', bottom: 18, left: '50%', transform: 'translateX(-50%)', fontSize: 9, letterSpacing: 3, color: C.amber, animation: 'pulse 1s ease-in-out infinite', fontFamily: MONO }}>
              SOLVING CORRIDOR QUBO · QAOA + EXACT CHECK...
            </div>
          )}
          {AFTER_ROUTE.includes(phase) && !landingView && (
            <div style={{ position: 'absolute', bottom: 18, left: '50%', transform: 'translateX(-50%)', fontSize: 9, letterSpacing: 3, color: C.green, fontFamily: MONO }}>
              QUANTUM SAFE CORRIDOR ESTABLISHED
            </div>
          )}
        </main>
      </div>

      <StatusLog entries={log} />
    </div>
  )
}
