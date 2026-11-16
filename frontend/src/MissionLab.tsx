import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import LandingScene from './components/LandingScene'
import ModelCards from './components/ModelCards'
import { OUTCOME_LABEL, simulateLanding, type LandingResult } from './landing'
import { fetchModelCards, type ModelCardsResponse } from './modelCards'
import { C, MONO, SANS, SERIF, SHADOW } from './theme'

// Mission Lab: anyone can set the conditions and fly the open-source RL autopilot against the PID
// baseline on the same physics and the same seed. All physics runs in the Python env on the server.

const REPO = 'https://github.com/vaishnavhi_adobe/chopsticks'
const BLOB = `${REPO}/blob/main/backend/`

type Allocator = 'qaoa_table' | 'exact' | 'none'
interface LabParams { wind: number; mass_factor: number; x_offset: number; seed: number; allocator: Allocator }
interface Pair { rl: LandingResult; pid: LandingResult; params: LabParams }
interface HistoryRow { n: number; params: LabParams; rl: LandingResult['outcome']; pid: LandingResult['outcome'] }

const DEFAULTS: LabParams = { wind: 0, mass_factor: 1.0, x_offset: 20, seed: 7, allocator: 'qaoa_table' }

const PRESETS: { label: string; hint: string; p: Partial<LabParams> }[] = [
  { label: 'Nominal', hint: 'calm air, standard booster, 20 m off the catch point', p: { wind: 0, mass_factor: 1.0, x_offset: 20, allocator: 'qaoa_table' } },
  { label: 'Crosswind', hint: '12 m/s pushing away from the tower', p: { wind: -12, mass_factor: 1.0, x_offset: -40, allocator: 'qaoa_table' } },
  { label: 'Heavy booster', hint: '30% heavier, starting 50 m out', p: { wind: 6, mass_factor: 1.3, x_offset: 50, allocator: 'qaoa_table' } },
  { label: 'Hardest corner', hint: 'wind +20 toward the tower, light booster, 80 m out: both autopilots caught 1 of 4 held-out seeds here', p: { wind: 20, mass_factor: 0.8, x_offset: 80, allocator: 'qaoa_table' } },
  { label: 'RCS off (ablation)', hint: 'thrusters disabled: both autopilots catch less often', p: { allocator: 'none' } },
]

const ALLOCATORS: { v: Allocator; label: string }[] = [
  { v: 'qaoa_table', label: 'QAOA table (offline, default)' },
  { v: 'exact', label: 'Exact brute force' },
  { v: 'none', label: 'RCS disabled (ablation)' },
]

function runPair(p: LabParams): Promise<[LandingResult, LandingResult]> {
  const base = { wind: p.wind, mass_factor: p.mass_factor, x_offset: p.x_offset, seed: p.seed, allocator: p.allocator }
  return Promise.all([simulateLanding({ ...base, controller: 'rl' }), simulateLanding({ ...base, controller: 'pid' })])
}

function Slider({ label, value, min, max, step, unit, hint, fmt, onChange }: {
  label: string; value: number; min: number; max: number; step: number; unit: string; hint: string
  fmt?: (v: number) => string; onChange: (v: number) => void
}) {
  return (
    <label style={{ display: 'flex', flexDirection: 'column', gap: 6, minWidth: 0 }}>
      <span style={{ display: 'flex', justifyContent: 'space-between', fontFamily: MONO, fontSize: 11 }}>
        <span style={{ color: C.muted, letterSpacing: 1.4 }}>{label}</span>
        <span style={{ color: C.pine, fontWeight: 600 }}>{fmt ? fmt(value) : value} {unit}</span>
      </span>
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(Number(e.target.value))}
        style={{ width: '100%', accentColor: C.pine }}
        aria-label={label}
      />
      <span style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: C.dim, fontFamily: SANS }}>
        <span>{fmt ? fmt(min) : min}</span><span style={{ textAlign: 'center' }}>{hint}</span><span>{fmt ? fmt(max) : max}</span>
      </span>
    </label>
  )
}

function Section({ title, kicker, children }: { title: string; kicker?: string; children: React.ReactNode }) {
  return (
    <section style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div>
        {kicker && <div style={{ fontSize: 10, letterSpacing: 1.8, color: C.pine, fontFamily: MONO, fontWeight: 600, marginBottom: 6 }}>{kicker}</div>}
        <h2 style={{ margin: 0, fontSize: 34, lineHeight: 1.1, color: C.ink, fontFamily: SERIF, fontWeight: 400 }}>{title}</h2>
      </div>
      {children}
    </section>
  )
}

function outcomeColor(r: LandingResult) { return r.success ? C.leaf : C.red }

function CompareTable({ pair }: { pair: Pair }) {
  const { rl, pid } = pair
  const lim = rl.scene.catch_limits
  const cs = (r: LandingResult) => r.catch_state
  // [label, render, limit note, lower-is-better metric used to highlight the better controller]
  const rows: [string, (r: LandingResult) => React.ReactNode, string?, ((r: LandingResult) => number | null)?][] = [
    ['Outcome', r => <span style={{ color: outcomeColor(r), fontWeight: 700 }}>{r.success ? '✓ CAUGHT' : `✕ ${OUTCOME_LABEL[r.outcome]}`}</span>],
    ['Pins off catch point', r => cs(r) ? `${Math.abs(cs(r)!.x).toFixed(2)} m` : '—', `limit ${lim.x} m`, r => cs(r) && Math.abs(cs(r)!.x)],
    ['Sink rate at the arms', r => cs(r) ? `${Math.abs(cs(r)!.vy).toFixed(2)} m/s` : '—', `limit ${lim.vy} m/s`, r => cs(r) && Math.abs(cs(r)!.vy)],
    ['Lateral speed', r => cs(r) ? `${Math.abs(cs(r)!.vx).toFixed(2)} m/s` : '—', `limit ${lim.vx} m/s`, r => cs(r) && Math.abs(cs(r)!.vx)],
    ['Tilt', r => cs(r) ? `${Math.abs(cs(r)!.theta_deg).toFixed(2)}°` : '—', `limit ${lim.theta_deg.toFixed(0)}°`, r => cs(r) && Math.abs(cs(r)!.theta_deg)],
    ['Out of limits', r => r.violations.length ? <span style={{ color: C.amber }}>{r.violations.join(', ')}</span> : '—'],
    ['Flight time', r => `${r.time.toFixed(1)} s`],
    ['Fuel used', r => `${(r.fuel_used_kg / 1000).toFixed(2)} t`, undefined, r => (r.success ? r.fuel_used_kg : null)],
    ['RCS firings', r => String(r.rcs_firings)],
    ['Server sim time', r => `${r.compute_ms} ms`],
  ]
  const better = (m: ((r: LandingResult) => number | null) | undefined, who: 'rl' | 'pid') => {
    if (!m) return false
    const a = m(rl), b = m(pid)
    if (a == null || b == null || Math.abs(a - b) < 1e-9) return false
    return who === 'rl' ? a < b : b < a
  }
  return (
    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12, fontFamily: MONO, tableLayout: 'fixed' }}>
      <colgroup><col style={{ width: '40%' }} /><col style={{ width: '30%' }} /><col style={{ width: '30%' }} /></colgroup>
      <thead>
        <tr>
          <th style={th('left')}></th>
          <th style={{ ...th('right'), color: C.pine }}>RL (PPO residual)</th>
          <th style={{ ...th('right'), color: C.ochre }}>PID</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([k, f, note, m]) => (
          <tr key={k}>
            <td style={{ ...td('left'), color: C.muted, fontFamily: SANS }}>
              {k}{note && <div style={{ color: C.dim, fontSize: 10 }}>{note}</div>}
            </td>
            {(['rl', 'pid'] as const).map(w => (
              <td key={w} style={{ ...td('right'), color: better(m, w) ? C.leaf : C.text, fontWeight: better(m, w) ? 700 : 400, background: better(m, w) ? `${C.mint}aa` : 'transparent' }}>
                {f(w === 'rl' ? rl : pid)}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
      <tfoot>
        <tr><td colSpan={3} style={{ padding: '8px 8px 2px', fontSize: 10, color: C.dim, fontFamily: SANS }}>
          Green highlight = the better of the two on this run (lower is better; fuel only compared when caught).
        </td></tr>
      </tfoot>
    </table>
  )
}

function th(align: 'left' | 'right'): React.CSSProperties {
  return { textAlign: align, fontWeight: 600, fontSize: 10, letterSpacing: 1.4, color: C.dim, padding: '6px 8px', borderBottom: `1px solid ${C.border}` }
}
function td(align: 'left' | 'right'): React.CSSProperties {
  return { textAlign: align, padding: '7px 8px', borderBottom: `1px solid ${C.border}88`, overflowWrap: 'anywhere' }
}

function HeldOut({ models }: { models: ModelCardsResponse | null }) {
  const card = models?.cards.find(c => c.id === 'landing')
  if (!card) return null
  const [rl, pid] = [card.table.rows.find(r => r.role === 'production'), card.table.rows.find(r => r.role === 'baseline')]
  if (!rl || !pid) return null
  const cols: [string, string][] = [['nominal', 'Nominal (50)'], ['randomized', 'Fully randomized (1,000)'], ['lab_grid', 'Lab slider grid (300)'], ['no_rcs', 'RCS disabled (1,000)']]
  return (
    <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 14, padding: '16px 18px', boxShadow: SHADOW.sm }}>
      <div style={{ fontSize: 10, letterSpacing: 1.4, color: C.dim, fontFamily: MONO, fontWeight: 600, marginBottom: 10 }}>
        HELD-OUT CATCH RATE · SAME SEEDS FOR BOTH CONTROLLERS · NEVER USED IN TRAINING OR TUNING
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 12 }}>
        {cols.map(([k, label]) => {
          const a = rl.values[k], b = pid.values[k]
          return (
            <div key={k}>
              <div style={{ fontSize: 11, color: C.muted, fontFamily: SANS, marginBottom: 4 }}>{label}</div>
              <div style={{ fontFamily: MONO, fontSize: 13 }}>
                <span style={{ color: C.pine, fontWeight: 600 }}>RL {(a * 100).toFixed(1)}%</span>
                <span style={{ color: C.dim }}> · </span>
                <span style={{ color: C.ochre, fontWeight: 600 }}>PID {(b * 100).toFixed(1)}%</span>
              </div>
            </div>
          )
        })}
      </div>
      <div style={{ fontSize: 11, color: C.muted, fontFamily: SANS, marginTop: 10, lineHeight: 1.5 }}>
        Your runs above are single samples; these rates are over many held-out scenarios.
        The RL autopilot learns a correction on top of the PID, so the two are close; check the confidence intervals.
      </div>
    </div>
  )
}

const CODE_LINKS: [string, string, string][] = [
  ['Physics env (Gymnasium)', 'ml/landing_env.py', 'booster, wind gusts, domain randomization, catch criteria'],
  ['PID baseline', 'ml/pid_controller.py', 'tower-aware PID (gains tuned by random search); the RL policy corrects it'],
  ['RL training script', 'ml/train_landing.py', 'PPO learns a residual correction on top of the PID (curriculum + domain randomization)'],
  ['Trained policy weights', 'ml/artifacts/landing/policy.npz', 'small MLP (residual); served with a pure-numpy forward pass'],
  ['Policy runtime', 'ml/rl_policy.py', 'no torch needed to fly it'],
  ['Thruster QUBO + QAOA', 'quantum/thruster_allocation.py', '8 on/off thrusters, every cell checked by brute force'],
  ['Precomputed thruster table', 'quantum/artifacts/thruster_table.json', 'what the autopilot looks up each 0.1 s'],
]

export default function MissionLab() {
  const navigate = useNavigate()
  const [params, setParams] = useState<LabParams>(DEFAULTS)
  const [pair, setPair] = useState<Pair | null>(null)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [history, setHistory] = useState<HistoryRow[]>([])
  const [models, setModels] = useState<ModelCardsResponse | null>(null)
  const [modelsErr, setModelsErr] = useState<string | null>(null)
  const [speed, setSpeed] = useState(2)
  const [replay, setReplay] = useState(0)
  const reqId = useRef(0)
  const runCount = useRef(0)

  const apply = useCallback((id: number, p: LabParams, [rl, pid]: [LandingResult, LandingResult]) => {
    if (id !== reqId.current) return
    runCount.current += 1
    const n = runCount.current
    setPair({ rl, pid, params: p })
    setBusy(false)
    setHistory(h => [{ n, params: p, rl: rl.outcome, pid: pid.outcome }, ...h].slice(0, 12))
  }, [])
  const fail = useCallback((id: number, e: unknown) => {
    if (id !== reqId.current) return
    setBusy(false)
    setError(e instanceof Error ? e.message : 'network error')
  }, [])

  useEffect(() => {
    const id = ++reqId.current
    runPair(DEFAULTS).then(r => apply(id, DEFAULTS, r)).catch(e => fail(id, e))
    fetchModelCards().then(setModels).catch(e => setModelsErr(e instanceof Error ? e.message : 'network error'))
  }, [apply, fail])

  const run = (p: LabParams) => {
    const id = ++reqId.current
    setBusy(true)
    setError(null)
    runPair(p).then(r => apply(id, p, r)).catch(e => fail(id, e))
  }
  const set = (patch: Partial<LabParams>) => setParams(p => ({ ...p, ...patch }))
  const randomSeed = () => set({ seed: Math.floor(Math.random() * 100000) })

  const rlWins = history.filter(h => h.rl === 'caught').length
  const pidWins = history.filter(h => h.pid === 'caught').length

  return (
    <div style={{ height: '100%', overflowY: 'auto', background: C.bg, color: C.text, fontFamily: SANS }}>
      <header style={{
        position: 'sticky', top: 0, zIndex: 50, display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap',
        padding: '12px 24px', background: 'rgba(250,246,236,0.92)', borderBottom: `1px solid ${C.border}`, backdropFilter: 'blur(8px)',
      }}>
        <button onClick={() => navigate('/')} style={linkBtn}>← Home</button>
        <span style={{ width: 1, height: 22, background: C.border }} />
        <span style={{ width: 26, height: 26, borderRadius: 8, background: C.pine, display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}>
          <svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2c3 3 4.5 7 4.5 11.5V19h-9v-5.5C7.5 9 9 5 12 2z" fill={C.bg} /><path d="M10 21h4l-2 2.5z" fill={C.ochre} /></svg>
        </span>
        <span style={{ fontSize: 24, color: C.ink, fontFamily: SERIF, lineHeight: 1 }}>Chop<span style={{ fontStyle: 'italic', color: C.pine }}>sticks</span></span>
        <span style={{ fontSize: 10, letterSpacing: 1.6, color: C.muted, fontFamily: MONO, textTransform: 'uppercase' }}>Mission lab</span>
        <span style={{ flex: 1 }} />
        <a href={REPO} target="_blank" rel="noreferrer" style={{ ...linkBtn, textDecoration: 'none' }}>Source code ↗</a>
        <button onClick={() => navigate('/demo')} style={{ ...linkBtn, color: C.bg, background: C.pine, border: `1px solid ${C.pine}`, borderRadius: 999, fontWeight: 600, padding: '6px 14px' }}>Full mission demo →</button>
      </header>

      <main style={{ maxWidth: 1320, margin: '0 auto', padding: '28px 24px 60px', display: 'flex', flexDirection: 'column', gap: 36 }}>
        <div style={{ maxWidth: 860 }}>
          <div style={{ fontSize: 10, letterSpacing: 1.8, color: C.pine, fontFamily: MONO, fontWeight: 600, marginBottom: 10 }}>PRONG 4 · BOOSTER CATCH · OPEN SOURCE</div>
          <h1 style={{ margin: '0 0 14px', fontSize: 56, lineHeight: 1.02, fontFamily: SERIF, fontWeight: 400, color: C.ink, letterSpacing: -0.5 }}>
            Rocket-catching autopilot code, <span style={{ fontStyle: 'italic', color: C.pine }}>at your fingertips.</span>
          </h1>
          <p style={{ margin: 0, fontSize: 16, lineHeight: 1.65, color: C.inkSoft, fontFamily: SANS }}>
            Until now, software that brings a booster back to be caught by its tower lived inside a handful of elite aerospace teams.
            Here the whole stack is open: the physics, a reinforcement-learning autopilot, the classical baseline it has to beat,
            and the trained weights. Set the conditions, then fly both autopilots on the same physics with the same random seed.
          </p>
        </div>

        <Section kicker="1 · SET THE CONDITIONS" title="Mission parameters">
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {PRESETS.map(pr => (
              <button key={pr.label} title={pr.hint} onClick={() => { const p = { ...params, ...pr.p }; setParams(p); run(p) }} style={chip}>
                {pr.label}
              </button>
            ))}
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '18px 28px', background: C.card, border: `1px solid ${C.border}`, borderRadius: 14, padding: '20px 22px', boxShadow: SHADOW.sm }}>
            <Slider label="CROSSWIND" unit="m/s" value={params.wind} min={-20} max={20} step={1}
              hint="+ pushes toward the tower" fmt={v => (v > 0 ? `+${v}` : `${v}`)} onChange={v => set({ wind: v })} />
            <Slider label="BOOSTER MASS" unit="× dry mass" value={params.mass_factor} min={0.8} max={1.3} step={0.05}
              hint="heavier = slower to stop" fmt={v => v.toFixed(2)} onChange={v => set({ mass_factor: v })} />
            <Slider label="START OFFSET" unit="m" value={params.x_offset} min={-80} max={80} step={5}
              hint="lateral distance to the catch point" fmt={v => (v > 0 ? `+${v}` : `${v}`)} onChange={v => set({ x_offset: v })} />
            <label style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <span style={{ fontFamily: MONO, fontSize: 11, color: C.muted, letterSpacing: 1.4 }}>RCS ALLOCATOR</span>
              <select value={params.allocator} onChange={e => set({ allocator: e.target.value as Allocator })} style={input}>
                {ALLOCATORS.map(a => <option key={a.v} value={a.v}>{a.label}</option>)}
              </select>
              <span style={{ fontSize: 10, color: C.dim, fontFamily: SANS }}>QAOA ran offline; the autopilot only looks up the table.</span>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <span style={{ fontFamily: MONO, fontSize: 11, color: C.muted, letterSpacing: 1.4 }}>SEED (GUSTS + SENSOR NOISE)</span>
              <span style={{ display: 'flex', gap: 6 }}>
                <input type="number" min={0} value={params.seed} onChange={e => set({ seed: Math.max(0, Math.floor(Number(e.target.value) || 0)) })} style={{ ...input, flex: 1 }} aria-label="seed" />
                <button onClick={randomSeed} style={chip} title="random seed">🎲</button>
              </span>
              <span style={{ fontSize: 10, color: C.dim, fontFamily: SANS }}>Both autopilots get the identical scenario.</span>
            </label>
            <div style={{ display: 'flex', alignItems: 'flex-end' }}>
              <button onClick={() => run(params)} disabled={busy} style={{
                width: '100%', height: 46, borderRadius: 12, cursor: busy ? 'wait' : 'pointer', fontFamily: SANS, fontWeight: 600,
                letterSpacing: 0.2, fontSize: 15, color: busy ? C.muted : C.bg, background: busy ? C.sunken : C.forest, border: 'none',
                boxShadow: busy ? 'none' : `0 2px 0 ${C.ink}, ${SHADOW.md}`,
              }}>
                {busy ? 'Simulating…' : 'Fly both autopilots →'}
              </button>
            </div>
          </div>
          {error && <div style={{ color: C.red, fontFamily: MONO, fontSize: 12 }}>✕ Simulation failed: {error}. Is the API running?</div>}
        </Section>

        <Section kicker="2 · WATCH THEM FLY" title="RL autopilot vs. PID baseline">
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', fontFamily: MONO, fontSize: 11, color: C.dim }}>
            {pair && (
              <span>
                wind {pair.params.wind > 0 ? '+' : ''}{pair.params.wind} m/s · mass ×{pair.params.mass_factor.toFixed(2)} · offset {pair.params.x_offset > 0 ? '+' : ''}{pair.params.x_offset} m · seed {pair.params.seed} · {ALLOCATORS.find(a => a.v === pair.params.allocator)?.label}
              </span>
            )}
            <span style={{ flex: 1 }} />
            <span>PLAYBACK</span>
            {[1, 2, 4].map(s => <button key={s} onClick={() => setSpeed(s)} style={{ ...chip, padding: '3px 9px', color: speed === s ? C.bg : C.muted, background: speed === s ? C.pine : C.card, borderColor: speed === s ? C.pine : C.border }}>{s}×</button>)}
            <button onClick={() => setReplay(r => r + 1)} style={{ ...chip, padding: '3px 9px' }} disabled={!pair}>↺ REPLAY BOTH</button>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: 16 }}>
            {(['rl', 'pid'] as const).map(k => {
              const r = pair?.[k]
              return (
                <div key={k} style={{ border: `1px solid ${r ? `${outcomeColor(r)}55` : C.border}`, borderRadius: 14, overflow: 'hidden', background: C.card, boxShadow: SHADOW.sm }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', borderBottom: `1px solid ${C.border}`, fontFamily: MONO, fontSize: 11, letterSpacing: 1.2, fontWeight: 600 }}>
                    <span style={{ color: k === 'rl' ? C.pine : C.ochre }}>{k === 'rl' ? 'RL AUTOPILOT · PPO RESIDUAL' : 'PID BASELINE · TUNED'}</span>
                    {r && <span style={{ color: outcomeColor(r), background: `${outcomeColor(r)}14`, borderRadius: 999, padding: '1px 9px' }}>{r.success ? 'CAUGHT' : 'NOT CAUGHT'}</span>}
                  </div>
                  <div style={{ position: 'relative', height: 440 }}>
                    {r ? (
                      <LandingScene result={r} compact speed={speed} replayToken={replay} />
                    ) : (
                      <div style={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', color: C.dim, fontFamily: MONO, fontSize: 12 }}>
                        {busy ? 'SIMULATING…' : 'NO DATA'}
                      </div>
                    )}
                    {busy && r && (
                      <div style={{ position: 'absolute', inset: 0, zIndex: 30, background: 'rgba(244,238,223,0.6)', backdropFilter: 'blur(2px)', display: 'flex', alignItems: 'center', justifyContent: 'center', color: C.pine, fontFamily: MONO, fontSize: 12, fontWeight: 600, letterSpacing: 2 }}>
                        SIMULATING…
                      </div>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
          <div style={{ fontSize: 11, color: C.dim, fontFamily: SANS, lineHeight: 1.5 }}>
            Physics runs in the Python Gymnasium env on the server (one source of truth); the browser only replays the frames.
            The RCS thruster firings are lookups in a table QAOA computed offline, checked cell by cell against brute force: no quantum computation runs in the control loop.
            This is a teaching simulator (rigid 2-D body, simple aerodynamics), not a flight model or SpaceX data.
          </div>
        </Section>

        <Section kicker="3 · COMPARE" title="Outcome stats">
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))', gap: 16, alignItems: 'start' }}>
            <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 14, padding: '12px 14px', boxShadow: SHADOW.sm }}>
              {pair ? <CompareTable pair={pair} /> : <div style={{ color: C.dim, fontFamily: MONO, fontSize: 12, padding: 12 }}>Run a simulation to compare.</div>}
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 14, padding: '16px 18px', boxShadow: SHADOW.sm }}>
                <div style={{ fontSize: 10, letterSpacing: 1.4, color: C.dim, fontFamily: MONO, fontWeight: 600, marginBottom: 8 }}>YOUR RUNS THIS SESSION</div>
                <div style={{ fontFamily: MONO, fontSize: 14, marginBottom: 10 }}>
                  <span style={{ color: C.pine, fontWeight: 600 }}>RL caught {rlWins}/{history.length}</span>
                  <span style={{ color: C.dim }}> · </span>
                  <span style={{ color: C.ochre, fontWeight: 600 }}>PID caught {pidWins}/{history.length}</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 3, maxHeight: 180, overflowY: 'auto' }}>
                  {history.map(h => (
                    <div key={h.n} style={{ display: 'flex', gap: 10, fontFamily: MONO, fontSize: 10, color: C.muted }}>
                      <span style={{ color: C.dim, width: 22 }}>#{h.n}</span>
                      <span style={{ flex: 1 }}>w {h.params.wind > 0 ? '+' : ''}{h.params.wind} · ×{h.params.mass_factor.toFixed(2)} · {h.params.x_offset > 0 ? '+' : ''}{h.params.x_offset} m{h.params.allocator === 'none' ? ' · no RCS' : ''}</span>
                      <span style={{ color: h.rl === 'caught' ? C.leaf : C.red }}>RL {h.rl === 'caught' ? '✓' : '✕'}</span>
                      <span style={{ color: h.pid === 'caught' ? C.leaf : C.red }}>PID {h.pid === 'caught' ? '✓' : '✕'}</span>
                    </div>
                  ))}
                </div>
              </div>
              <HeldOut models={models} />
            </div>
          </div>
        </Section>

        <Section kicker="4 · TAKE THE CODE" title="Everything that flew above is open source">
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))', gap: 16 }}>
            <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 14, padding: '6px 18px', boxShadow: SHADOW.sm }}>
              {CODE_LINKS.map(([name, path, why]) => (
                <a key={path} href={BLOB + path} target="_blank" rel="noreferrer" style={{ display: 'block', padding: '9px 0', borderBottom: `1px solid ${C.border}88`, textDecoration: 'none' }}>
                  <div style={{ fontSize: 14, color: C.pine, fontFamily: SANS, fontWeight: 600 }}>{name} ↗</div>
                  <div style={{ fontSize: 11, color: C.dim, fontFamily: MONO }}>backend/{path} <span style={{ fontFamily: SANS, color: C.muted }}>· {why}</span></div>
                </a>
              ))}
            </div>
            <pre style={{ margin: 0, background: C.forest, border: `1px solid ${C.forest}`, borderRadius: 14, padding: '18px 20px', fontSize: 12, lineHeight: 1.7, color: C.moss, overflowX: 'auto', fontFamily: MONO, boxShadow: SHADOW.sm }}>
{`# fly it locally (numpy policy, no GPU or torch needed)
git clone ${REPO}
cd chopsticks/backend
pip install -r requirements.txt
uvicorn main:app --port 8000

# retrain the autopilot yourself (~6 min on a laptop CPU)
pip install -r requirements-train.txt
python -m ml.train_landing
python -m ml.eval_landing --controller rl

# rebuild the QAOA thruster table (checked vs brute force)
python -m quantum.thruster_allocation`}
            </pre>
          </div>
        </Section>

        <Section kicker="5 · MODEL CARDS" title="Every model, measured against a baseline">
          {models ? <ModelCards data={models} /> : (
            <div style={{ color: modelsErr ? C.red : C.dim, fontFamily: MONO, fontSize: 12 }}>
              {modelsErr ? `✕ Could not load /api/models: ${modelsErr}` : 'Loading model cards…'}
            </div>
          )}
        </Section>
      </main>
    </div>
  )
}

const linkBtn: React.CSSProperties = {
  background: 'transparent', border: `1px solid transparent`, borderRadius: 6, cursor: 'pointer',
  color: C.inkSoft, fontFamily: SANS, fontSize: 13, fontWeight: 500, padding: '5px 10px',
}
const chip: React.CSSProperties = {
  background: C.card, border: `1px solid ${C.borderStrong}`, borderRadius: 999, cursor: 'pointer',
  color: C.ink, fontFamily: SANS, fontSize: 12, fontWeight: 500, padding: '6px 14px',
}
const input: React.CSSProperties = {
  background: C.panel, border: `1px solid ${C.borderStrong}`, borderRadius: 8, color: C.ink,
  fontFamily: MONO, fontSize: 12, padding: '7px 8px', height: 34,
}
