import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { C, MONO } from './theme'
import './landing.css'

const GITHUB_URL = 'https://github.com/vaishnavhi_adobe/chopsticks'

// ── Helpers ───────────────────────────────────────────────────────────────────

function useInView<T extends Element>(rootMargin = '0px 0px -10% 0px') {
  const ref = useRef<T>(null)
  const [inView, setInView] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!el || inView) return
    const obs = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setInView(true)
        obs.disconnect()
      }
    }, { rootMargin, threshold: 0 })
    obs.observe(el)
    return () => obs.disconnect()
  }, [rootMargin, inView])
  return [ref, inView] as const
}

function Reveal({ children, delay = 0, className = '' }: {
  children: ReactNode; delay?: number; className?: string
}) {
  const [ref, inView] = useInView<HTMLDivElement>()
  return (
    <div
      ref={ref}
      className={`lp-reveal${inView ? ' is-in' : ''}${className ? ` ${className}` : ''}`}
      style={{ '--lp-delay': `${delay}ms` } as CSSProperties}
    >
      {children}
    </div>
  )
}

function scrollToSection(id: string) {
  document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

// ── Marks & small illustrations ───────────────────────────────────────────────

function LogoMark({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 30 30" aria-hidden="true">
      <circle cx="15" cy="15" r="14" fill={C.card} stroke={C.ink} strokeWidth="1" />
      <rect x="12.5" y="6" width="5" height="16" rx="1.2" fill={C.pine} />
      <path d="M 6.5 11.5 H 11 M 19 11.5 H 23.5" stroke={C.ink} strokeWidth="1.4" strokeLinecap="round" />
      <path d="M 8 24.5 H 22" stroke={C.ink} strokeWidth="1" strokeLinecap="round" />
    </svg>
  )
}

function IconPlanet() {
  return (
    <svg viewBox="0 0 56 56" aria-hidden="true">
      <path d="M 6 44 A 30 30 0 0 1 44 6" fill="none" stroke={C.sage} strokeWidth="1.2" strokeDasharray="2 3" />
      <circle cx="9" cy="47" r="3" fill={C.ochre} />
      <circle cx="31" cy="27" r="10" fill={C.mint} stroke={C.ink} strokeWidth="1.1" />
      <path d="M 23 24 Q 31 21 39 25" fill="none" stroke={C.pine} strokeWidth="1" />
      <ellipse cx="31" cy="27" rx="17" ry="4.5" fill="none" stroke={C.ink} strokeWidth="1" transform="rotate(-18 31 27)" />
    </svg>
  )
}

function IconHazard() {
  return (
    <svg viewBox="0 0 56 56" aria-hidden="true">
      <ellipse cx="28" cy="30" rx="23" ry="11" fill="none" stroke={C.ink} strokeWidth="1" strokeDasharray="2 3" transform="rotate(-20 28 30)" />
      <circle cx="28" cy="30" r="3.5" fill={C.ochre} />
      <path d="M 40 12 L 47 13 L 49 19 L 45 24 L 38 22 L 36 16 Z" fill={C.terracottaTint} stroke={C.terracotta} strokeWidth="1.1" strokeLinejoin="round" />
      <circle cx="14" cy="44" r="1.6" fill={C.terracotta} />
      <circle cx="19" cy="47" r="1.1" fill={C.terracotta} />
      <circle cx="11" cy="49" r="1.1" fill={C.terracotta} />
    </svg>
  )
}

function IconCorridor() {
  const xs = [12, 24, 36, 48]
  const ys = [16, 28, 40]
  return (
    <svg viewBox="0 0 56 56" aria-hidden="true">
      {xs.flatMap(x => ys.map(y => (
        <circle key={`${x}-${y}`} cx={x} cy={y} r="1.6" fill={C.card} stroke={C.faint} strokeWidth="0.9" />
      )))}
      <path d="M 4 34 L 12 28 L 24 16 L 36 16 L 48 28 L 54 28" fill="none" stroke={C.pine} strokeWidth="1.6" strokeLinejoin="round" />
      {[[12, 28], [24, 16], [36, 16], [48, 28]].map(([x, y]) => (
        <rect key={`d${x}`} x={x - 2.6} y={y - 2.6} width="5.2" height="5.2" fill={C.plum} transform={`rotate(45 ${x} ${y})`} />
      ))}
      <circle cx="30" cy="40" r="5" fill={C.terracottaTint} stroke={C.terracotta} strokeWidth="1" />
    </svg>
  )
}

function IconCatch() {
  return (
    <svg viewBox="0 0 56 56" aria-hidden="true">
      <path d="M 38 6 V 50 M 46 6 V 50 M 38 14 L 46 22 M 46 14 L 38 22 M 38 30 L 46 38 M 46 30 L 38 38" stroke={C.ink} strokeWidth="1" fill="none" />
      <rect x="20" y="10" width="7" height="32" rx="1" fill={C.card} stroke={C.ink} strokeWidth="1.1" />
      <rect x="20" y="15" width="7" height="2.5" fill={C.pine} />
      <path d="M 14 19 H 38" stroke={C.pine} strokeWidth="2" strokeLinecap="round" />
      <path d="M 6 50 H 52" stroke={C.ink} strokeWidth="1" />
    </svg>
  )
}

// ── Plate I: booster catch, drawn like a printed technical illustration ──────

function Booster({ ghost = false }: { ghost?: boolean }) {
  const w = ghost ? 0.9 : 1.15
  return (
    <g>
      <rect x="-18" y="-86" width="6" height="9" fill={C.card} stroke={C.ink} strokeWidth={w} />
      <rect x="12" y="-86" width="6" height="9" fill={C.card} stroke={C.ink} strokeWidth={w} />
      <path
        d="M -12 85 L -12 -88 L -8 -95 L 8 -95 L 12 -88 L 12 85 Z"
        fill={C.card} fillOpacity={ghost ? 0.55 : 1} stroke={C.ink} strokeWidth={w}
      />
      {!ghost && <rect x="4" y="-87" width="8" height="172" fill={C.ink} opacity="0.06" />}
      <line x1="-12" y1="-84" x2="12" y2="-84" stroke={C.ink} strokeWidth="0.7" />
      <rect x="-12" y="-74" width="24" height="6" fill={ghost ? C.sage : C.pine} />
      {[-30, 10, 50].map(y => (
        <line key={y} x1="-12" x2="12" y1={y} y2={y} stroke={C.ink} strokeWidth="0.5" opacity="0.35" />
      ))}
      {!ghost && (
        <>
          <rect x="-14" y="-42" width="2" height="5" fill={C.ink} />
          <rect x="12" y="-42" width="2" height="5" fill={C.ink} />
          <text
            transform="translate(2.5 62) rotate(-90)" fontFamily={MONO} fontSize="6.4"
            letterSpacing="1.6" fill={C.inkSoft}
          >
            CHOPSTICKS
          </text>
        </>
      )}
      <path d="M -12 85 L -15 95 L 15 95 L 12 85 Z" fill={C.sunken} stroke={C.ink} strokeWidth={w} />
      {[-8, 0, 8].map(x => (
        <path key={x} d={`M ${x - 3} 95 L ${x - 4} 100 L ${x + 4} 100 L ${x + 3} 95`} fill="none" stroke={C.ink} strokeWidth="0.9" />
      ))}
    </g>
  )
}

function Marker({ x, y, n }: { x: number; y: number; n: number }) {
  return (
    <g className="lp-plate-marker">
      <circle cx={x} cy={y} r="9" fill={C.card} stroke={C.ink} strokeWidth="1" />
      <text x={x} y={y + 3.4} textAnchor="middle" fontFamily={MONO} fontSize="9.5" fontWeight="600" fill={C.ink}>{n}</text>
    </g>
  )
}

// Quadratic descent curve the ghosts sit on: (34,76) → control (170,140) → caught at (270,245)
const GHOSTS: { x: number; y: number; tilt: number; opacity: number }[] = [
  { x: 107, y: 115, tilt: -16, opacity: 0.32 },
  { x: 161, y: 150, tilt: -10, opacity: 0.48 },
  { x: 211, y: 189, tilt: -5, opacity: 0.66 },
]

function BoosterPlate() {
  const towerY = Array.from({ length: 12 }, (_, i) => 72 + i * 34)
  return (
    <figure className="lp-plate">
      <div className="lp-plate-head">
        <span>Plate I</span>
        <span>Booster catch · side elevation</span>
      </div>
      <svg
        className="lp-plate-svg" viewBox="0 0 440 500" role="img"
        aria-label="Technical illustration: a booster descends in four stages toward a launch tower and is caught between its two chopstick arms."
      >
        <defs>
          <pattern id="lp-graph" width="20" height="20" patternUnits="userSpaceOnUse">
            <path d="M 20 0 L 0 0 0 20" fill="none" stroke={C.ink} strokeWidth="0.4" opacity="0.07" />
          </pattern>
          <pattern id="lp-hatch-ground" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="7" stroke={C.ink} strokeWidth="0.7" opacity="0.45" />
          </pattern>
          <mask id="lp-traj-mask">
            <path className="lp-draw lp-draw-traj" d="M 34 76 Q 170 140 270 245" pathLength={1} fill="none" stroke="#fff" strokeWidth="6" />
          </mask>
        </defs>

        <rect width="440" height="500" fill="url(#lp-graph)" />

        {/* ground */}
        <rect x="14" y="468" width="412" height="12" fill="url(#lp-hatch-ground)" />
        <line x1="14" y1="468" x2="426" y2="468" stroke={C.ink} strokeWidth="1.2" />

        {/* tower */}
        <g stroke={C.ink} fill="none">
          <rect x="308" y="460" width="54" height="8" fill={C.sunken} strokeWidth="1" />
          <line x1="318" y1="70" x2="318" y2="460" strokeWidth="1.2" />
          <line x1="352" y1="70" x2="352" y2="460" strokeWidth="1.2" />
          {towerY.map(y => (
            <g key={y} strokeWidth="0.6" opacity="0.75">
              <line x1="318" y1={y} x2="352" y2={y} />
              {y < 446 && <line x1="318" y1={y} x2="352" y2={y + 34} />}
              {y < 446 && <line x1="352" y1={y} x2="318" y2={y + 34} />}
            </g>
          ))}
          <rect x="312" y="62" width="46" height="8" fill={C.card} strokeWidth="1" />
          <line x1="335" y1="62" x2="335" y2="38" strokeWidth="1" />
          <line x1="329" y1="44" x2="341" y2="44" strokeWidth="0.8" />
        </g>

        {/* back chopstick arm */}
        <path d="M 318 182 L 226 186 L 226 192 L 318 194 Z" fill={C.moss} stroke={C.ink} strokeWidth="0.8" opacity="0.9" />

        {/* descent trajectory, revealed by the mask */}
        <path
          d="M 34 76 Q 170 140 270 245" fill="none" stroke={C.ink} strokeWidth="1"
          strokeDasharray="3 5" opacity="0.55" mask="url(#lp-traj-mask)"
        />

        {/* wind gusts */}
        <g className="lp-plate-wind" stroke={C.sage} strokeWidth="1.4" strokeLinecap="round" fill="none">
          <path d="M 30 384 H 112 M 104 379 L 112 384 L 104 389" />
          <path d="M 44 408 H 140 M 132 403 L 140 408 L 132 413" />
          <path d="M 30 432 H 98 M 90 427 L 98 432 L 90 437" />
        </g>

        {/* chronophotograph ghosts */}
        {GHOSTS.map((g, i) => (
          <g key={i} transform={`translate(${g.x} ${g.y}) rotate(${g.tilt})`}>
            <g className="lp-plate-ghost" style={{ '--lp-delay': `${450 + i * 220}ms`, opacity: g.opacity } as CSSProperties}>
              <Booster ghost />
              {i === 2 && (
                <>
                  <path d="M -7 101 C -6 116 -2 128 0 136 C 2 128 6 116 7 101 Z" fill={C.ochreTint} stroke={C.ochre} strokeWidth="0.9" />
                  <path d="M 13 -62 L 25 -65 M 13 -58 L 27 -58 M 13 -54 L 24 -51" stroke={C.pine} strokeWidth="1.2" strokeLinecap="round" />
                </>
              )}
            </g>
          </g>
        ))}

        {/* caught booster */}
        <g transform="translate(270 245)">
          <g className="lp-plate-final">
            <Booster />
          </g>
        </g>

        {/* front chopstick arm */}
        <path d="M 318 184 L 222 189 L 222 197 L 318 199 Z" fill={C.pine} stroke={C.ink} strokeWidth="1" />
        <circle cx="318" cy="191" r="4" fill={C.card} stroke={C.ink} strokeWidth="1" />

        {/* key markers + leaders */}
        <g className="lp-plate-keys">
          <path d="M 188 322 L 214 306" stroke={C.ink} strokeWidth="0.7" />
          <Marker x={180} y={327} n={1} />
          <path d="M 239 117 L 233 124" stroke={C.ink} strokeWidth="0.7" />
          <Marker x={246} y={110} n={2} />
          <path d="M 300 215 L 300 201" stroke={C.ink} strokeWidth="0.7" />
          <Marker x={300} y={224} n={3} />
          <Marker x={162} y={384} n={4} />
        </g>
      </svg>
      <figcaption>
        <ol className="lp-key">
          <li><b>1</b>RL autopilot (PPO residual on a PID) sets throttle and gimbal (±15°)</li>
          <li><b>2</b>8 RCS thrusters fire from a table QAOA solved offline</li>
          <li><b>3</b>Catch window: |x| ≤ 3 m, descent ≤ 3 m/s, tilt ≤ 6°</li>
          <li><b>4</b>Wind gusts, mass and start offset are randomized</li>
        </ol>
      </figcaption>
    </figure>
  )
}

// ── Fig. 2: the corridor problem ──────────────────────────────────────────────

const STAGE_X = [250, 410, 570, 730]
const LANE_Y = [110, 190, 270]
const CORRIDOR = 'M 90 236 L 250 190 L 410 110 L 570 110 L 730 110 L 890 170'
const CHOSEN: [number, number][] = [[250, 190], [410, 110], [570, 110], [730, 110]]
const DEBRIS: [number, number, number][] = [
  [588, 182, 2.6], [604, 176, 1.8], [616, 190, 3.2], [596, 200, 2], [610, 208, 1.6],
  [582, 196, 1.4], [622, 202, 2.2], [600, 190, 1.4], [590, 212, 1.8],
]

function CorridorFigure() {
  const [ref, inView] = useInView<HTMLElement>('0px 0px -18% 0px')
  const motionRef = useRef<SVGAnimateMotionElement>(null)
  const travelerRef = useRef<SVGGElement>(null)

  useEffect(() => {
    if (!inView || prefersReducedMotion()) return
    const t = window.setTimeout(() => {
      travelerRef.current?.classList.add('is-on')
      motionRef.current?.beginElement()
    }, 1500)
    return () => window.clearTimeout(t)
  }, [inView])

  return (
    <figure ref={ref} className={`lp-fig2${inView ? ' is-drawn' : ''}`}>
      <div className="lp-plate-head">
        <span>Fig. 2</span>
        <span>The corridor problem · plan view</span>
      </div>
      <svg
        viewBox="0 0 960 360" className="lp-fig2-svg" role="img"
        aria-label="Plan view: the straight line from launch to target runs through hazards; the QAOA corridor detours through the top lane."
      >
        <defs>
          <pattern id="lp-graph-2" width="20" height="20" patternUnits="userSpaceOnUse">
            <path d="M 20 0 L 0 0 0 20" fill="none" stroke={C.ink} strokeWidth="0.4" opacity="0.06" />
          </pattern>
          <pattern id="lp-hatch-hazard" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill={C.terracottaTint} />
            <line x1="0" y1="0" x2="0" y2="6" stroke={C.terracotta} strokeWidth="1" opacity="0.6" />
          </pattern>
          <pattern id="lp-hatch-flare" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
            <line x1="0" y1="0" x2="0" y2="7" stroke={C.ochre} strokeWidth="0.8" opacity="0.4" />
          </pattern>
        </defs>

        <rect width="960" height="360" fill="url(#lp-graph-2)" />

        {/* stage guides + labels */}
        {STAGE_X.map((x, i) => (
          <g key={x}>
            <line x1={x} y1="72" x2={x} y2="306" stroke={C.ink} strokeWidth="0.6" strokeDasharray="2 4" opacity="0.35" />
            <text className="lp-svg-label" x={x} y="52" textAnchor="middle" fontFamily={MONO} fontSize="12" letterSpacing="1.8" fill={C.muted}>
              STAGE {i + 1}
            </text>
          </g>
        ))}
        {['A', 'B', 'C'].map((l, i) => (
          <text key={l} className="lp-svg-label" x="204" y={LANE_Y[i] + 4} textAnchor="middle" fontFamily={MONO} fontSize="12" fill={C.muted}>{l}</text>
        ))}

        {/* hazards: asteroid, debris cluster, flare blackout zone, asteroid */}
        <circle cx="410" cy="210" r="42" fill="none" stroke={C.terracotta} strokeWidth="0.8" strokeDasharray="3 4" opacity="0.6" />
        <circle cx="410" cy="210" r="22" fill="url(#lp-hatch-hazard)" stroke={C.terracotta} strokeWidth="1.2" />
        <circle cx="602" cy="194" r="36" fill={C.terracottaTint} fillOpacity="0.45" stroke={C.terracotta} strokeWidth="0.9" strokeDasharray="3 4" />
        {DEBRIS.map(([x, y, r], i) => <circle key={i} cx={x} cy={y} r={r} fill={C.terracotta} />)}
        <circle cx="585" cy="288" r="38" fill="url(#lp-hatch-flare)" stroke={C.ochre} strokeWidth="1" strokeDasharray="5 4" />
        <circle cx="770" cy="186" r="32" fill="none" stroke={C.terracotta} strokeWidth="0.8" strokeDasharray="3 4" opacity="0.6" />
        <circle cx="770" cy="186" r="15" fill="url(#lp-hatch-hazard)" stroke={C.terracotta} strokeWidth="1.2" />

        {/* the naive straight line */}
        <path d="M 90 236 L 890 170" stroke={C.terracotta} strokeWidth="1.4" strokeDasharray="7 6" fill="none" opacity="0.85" />

        {/* lane nodes */}
        {STAGE_X.flatMap(x => LANE_Y.map(y => (
          <circle key={`${x}-${y}`} cx={x} cy={y} r="4.5" fill={C.card} stroke={C.faint} strokeWidth="1" />
        )))}

        {/* the corridor: A* legs between QAOA-chosen waypoints */}
        <path className="lp-draw lp-draw-route" d={CORRIDOR} pathLength={1} fill="none" stroke={C.pine} strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
        {CHOSEN.map(([x, y], i) => (
          <g key={i} transform={`translate(${x} ${y})`}>
            <rect
              className="lp-fig2-node" x="-6.5" y="-6.5" width="13" height="13" fill={C.plum} stroke={C.card} strokeWidth="1.5"
              transform="rotate(45)" style={{ '--lp-delay': `${500 + i * 220}ms` } as CSSProperties}
            />
          </g>
        ))}

        {/* launch + target */}
        <g transform="translate(90 236)">
          <circle r="11" fill={C.card} stroke={C.ink} strokeWidth="1.2" />
          <circle r="3.5" fill={C.ink} />
        </g>
        <text className="lp-svg-label" x="90" y="272" textAnchor="middle" fontFamily={MONO} fontSize="12" letterSpacing="1.8" fill={C.inkSoft}>LAUNCH</text>
        <g transform="translate(890 170)">
          <circle r="20" fill="none" stroke={C.pine} strokeWidth="0.8" opacity="0.5" />
          <circle r="11" fill={C.mint} stroke={C.pine} strokeWidth="1.4" />
          <circle r="3.5" fill={C.pine} />
          <path d="M -28 0 H -22 M 22 0 H 28 M 0 -28 V -22 M 0 22 V 28" stroke={C.pine} strokeWidth="1" />
        </g>
        <text className="lp-svg-label" x="890" y="216" textAnchor="middle" fontFamily={MONO} fontSize="12" letterSpacing="1.8" fill={C.inkSoft}>TARGET</text>

        {/* printed annotations */}
        <text className="lp-svg-label lp-svg-serif" x="270" y="250" fill={C.terracotta}>the straight line</text>
        <text className="lp-svg-label lp-svg-serif" x="436" y="92" fill={C.pine}>QAOA waypoints, A* legs</text>
        <text className="lp-svg-label lp-svg-serif" x="560" y="346" fill={C.ochre}>flare blackout</text>
        <text className="lp-svg-label lp-svg-serif" x="640" y="238" fill={C.terracotta}>debris</text>

        {/* a small craft that flies the corridor once it has been drawn */}
        <g ref={travelerRef} className="lp-traveler">
          <path d="M 9 0 L -6 -5.5 L -3 0 L -6 5.5 Z" fill={C.ink} />
          <animateMotion ref={motionRef} begin="indefinite" dur="4.2s" fill="freeze" rotate="auto" path={CORRIDOR}
            calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.45 0 0.35 1" />
        </g>
      </svg>
      <figcaption className="lp-fig2-caption">
        <ul className="lp-legend">
          <li><i className="lp-sw lp-sw-direct" />Straight line: runs through hazards</li>
          <li><i className="lp-sw lp-sw-route" />Corridor: A* legs, 8 units of clearance</li>
          <li><i className="lp-sw lp-sw-node" />Waypoints picked by QAOA</li>
          <li><i className="lp-sw lp-sw-hazard" />Asteroids &amp; debris</li>
          <li><i className="lp-sw lp-sw-flare" />Solar-flare blackout</li>
        </ul>
      </figcaption>
    </figure>
  )
}

// ── Content ───────────────────────────────────────────────────────────────────

type Tag = { label: string; tone: 'ml' | 'quantum' | 'data' | 'hazard' }

const PRONGS: {
  numeral: string; name: string; title: ReactNode; body: string; result: ReactNode; tags: Tag[]; icon: ReactNode
}[] = [
  {
    numeral: 'I',
    name: 'Habitability ML',
    title: <>Pick a world <em>worth</em> flying to.</>,
    body: 'Gradient boosting ranks 5,565 real exoplanets from the NASA Exoplanet Archive, labeled with the PHL Habitable Worlds Catalog, and locks the nearest likely-habitable one. A 4-qubit quantum-kernel SVM gives a second opinion beside its classical twin.',
    result: <>PR-AUC <b>0.919</b> vs. 0.459 logistic · quantum kernel 0.571 vs. RBF-SVM <b>0.656</b>: classical wins</>,
    tags: [{ label: 'Gradient boosting', tone: 'ml' }, { label: 'NASA Exoplanet Archive', tone: 'data' }, { label: 'Quantum 2nd opinion', tone: 'quantum' }],
    icon: <IconPlanet />,
  },
  {
    numeral: 'II',
    name: 'NEO hazard ML',
    title: <>Know what's <em>in the way.</em></>,
    body: 'Three live feeds build the threat field: NASA NeoWs asteroids scored by a model trained on 42,966 JPL orbits, NOAA DONKI solar flares mapped as blackout zones, and orbital-debris clusters. Label-leaking features are removed, so it is an honest ranking signal, not a detector.',
    result: <>PR-AUC <b>0.240</b> vs. 0.138 logistic · 0.059 random</>,
    tags: [{ label: 'Gradient boosting', tone: 'ml' }, { label: 'NeoWs · DONKI · debris', tone: 'hazard' }],
    icon: <IconHazard />,
  },
  {
    numeral: 'III',
    name: 'QAOA route',
    title: <>Thread the <em>safest</em> corridor.</>,
    body: 'Four stages × three lanes become a 12-qubit QUBO. QAOA picks the lanes, an exact brute-force solver re-solves the same QUBO on every request, and A* only draws the legs between waypoints. Every mission is seeded, so each run is a new layout.',
    result: <>Matched the exact optimum in <b>51/51</b> scenarios · no speedup claimed</>,
    tags: [{ label: 'QAOA · 12 qubits', tone: 'quantum' }, { label: 'Brute-force checked', tone: 'ml' }],
    icon: <IconCorridor />,
  },
  {
    numeral: 'IV',
    name: 'Booster catch',
    title: <>Bring the booster <em>home.</em></>,
    body: 'An RL autopilot (PPO learning a correction on top of a tower-aware PID, trained through wind gusts with randomized mass and start offset) flies a Starship-style booster into the tower’s chopsticks without touching the tower. Its side-force requests go to 8 RCS thrusters through a table QAOA solved offline, so quantum never sits in the control loop.',
    result: <>Caught <b>99.2%</b> of 1,000 held-out episodes; the PID alone caught 99.4%, a statistical tie · thruster table matched brute force in <b>289/289</b> cells</>,
    tags: [{ label: 'Reinforcement learning', tone: 'ml' }, { label: 'QAOA table, offline', tone: 'quantum' }],
    icon: <IconCatch />,
  },
]

const ABOARD: { title: string; body: string; to?: string }[] = [
  { title: 'Mission Lab', body: 'Set the wind, booster mass and start offset, toggle the RCS thrusters, and race the RL autopilot against PID side by side.', to: '/lab' },
  { title: 'Model cards', body: 'All five models and solvers ship a card with held-out metrics against a simple baseline, generated from the metrics files.' },
  { title: 'Quantum vs. classical', body: 'Cost, gap, time and qubits side by side. Today the classical solvers are faster, and the scorecard says so.' },
  { title: 'The real circuit', body: 'After Prong I, the actual Qiskit circuit is drawn from the live circuit object. Every field explains itself in plain English.' },
]

const LEDGER: { prong: string; figure: string; label: string; baseline: ReactNode }[] = [
  { prong: 'I · Habitability', figure: '0.919', label: 'PR-AUC, 5,565 real exoplanets', baseline: <>Logistic baseline 0.459 · random 0.013</> },
  { prong: 'II · NEO hazard', figure: '0.240', label: 'PR-AUC, 42,966 near-Earth asteroids', baseline: <>Logistic baseline 0.138 · random 0.059</> },
  { prong: 'III · Route', figure: '51/51', label: 'Route QUBOs matching the exact optimum', baseline: <>Random sampling, same 1,024 shots: 23.5%</> },
  { prong: 'IV · Booster catch', figure: '99.2%', label: 'Boosters caught, 1,000 held-out randomized episodes', baseline: <>Tuned PID 99.4%: a statistical tie · <Link to="/lab" className="lp-inline-link">race them</Link></> },
]

const STEPS: { title: string; body: string }[] = [
  { title: 'Destination picked', body: 'The habitability model ranks real exoplanets and locks the nearest likely-habitable one. The quantum-kernel circuit appears as a second opinion.' },
  { title: 'Threats mapped', body: 'NASA asteroids, NOAA solar-flare zones and debris clusters load live, and three simulated blockers (tagged SIM) land across the straight-line course.' },
  { title: 'Corridor routed', body: 'QAOA picks one lane per stage, an exact solver double-checks it, and A* joins the waypoints. The ship flies around the hazards.' },
  { title: 'Booster caught', body: 'The RL autopilot throttles, gimbals and fires RCS thrusters from the precomputed table to set the booster into the chopsticks, through the gusts.' },
]

const NAV_LINKS: { label: string; target: string }[] = [
  { label: 'The system', target: 'section-tech' },
  { label: 'Results', target: 'section-stats' },
  { label: 'How it works', target: 'section-how' },
]

function Arrow() {
  return <span className="lp-arrow" aria-hidden="true">→</span>
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function LandingPage() {
  return (
    <div className="lp-root">
      {/* ── Navbar ── */}
      <nav className="lp-nav" aria-label="Primary">
        <div className="lp-nav-inner">
          <Link to="/" className="lp-brand" aria-label="Chopsticks home">
            <LogoMark />
            <span className="lp-brand-name">CHOPSTICKS</span>
            <span className="lp-brand-ver">v2</span>
          </Link>

          <div className="lp-nav-links">
            {NAV_LINKS.map(({ label, target }) => (
              <button key={label} type="button" className="lp-nav-link" onClick={() => scrollToSection(target)}>
                {label}
              </button>
            ))}
            <a className="lp-nav-link" href={GITHUB_URL} target="_blank" rel="noreferrer">GitHub ↗</a>
          </div>

          <div className="lp-nav-cta">
            <Link to="/lab" className="lp-btn lp-btn-ghost lp-btn-sm lp-hide-sm">Mission Lab</Link>
            <Link to="/demo" className="lp-btn lp-btn-primary lp-btn-sm">Launch demo <Arrow /></Link>
          </div>
        </div>
      </nav>

      {/* ── Hero ── */}
      <header className="lp-hero lp-wrap">
        <div className="lp-masthead lp-rise" style={{ '--lp-delay': '0ms' } as CSSProperties}>
          <span>Field notes № 02<span className="lp-hide-sm"> · CHOPSTICKS</span></span>
          <span className="lp-hide-sm">Bay Valley Hacks 2026</span>
          <span>Elevate the Ordinary<span className="lp-hide-sm"> · Best AI/ML</span></span>
        </div>

        <div className="lp-hero-grid">
          <div className="lp-hero-copy">
            <p className="lp-kicker lp-rise" style={{ '--lp-delay': '80ms' } as CSSProperties}>
              Once for the cream of the crop
            </p>
            <h1 className="lp-display lp-rise" style={{ '--lp-delay': '140ms' } as CSSProperties}>
              Self-landing rocket code, at <em>anyone’s</em> fingertips.
            </h1>
            <p className="lp-lede lp-rise" style={{ '--lp-delay': '240ms' } as CSSProperties}>
              Up until now, only the elite, the cream of the crop of aerospace, had the code that makes a rocket land itself.
              <strong> What if any ordinary person could have it at their fingertips?</strong>
            </p>
            <p className="lp-body lp-rise" style={{ '--lp-delay': '300ms' } as CSSProperties}>
              Chopsticks is that code, open source and running in your browser: a reinforcement-learning autopilot that catches a
              Starship-style booster in the tower’s chopsticks, ML models trained on real NASA data, and quantum optimization that is
              always checked against an exact solver.
            </p>
            <div className="lp-cta-row lp-rise" style={{ '--lp-delay': '360ms' } as CSSProperties}>
              <Link to="/demo" className="lp-btn lp-btn-primary">Launch the demo <Arrow /></Link>
              <Link to="/lab" className="lp-btn lp-btn-ghost">Fly it yourself · Mission Lab</Link>
            </div>
            <ul className="lp-checks lp-rise" style={{ '--lp-delay': '420ms' } as CSSProperties}>
              <li>Real NASA data</li>
              <li>Open-source trained models</li>
              <li>Quantum checked against an exact solver</li>
            </ul>
            <p className="lp-fineprint lp-rise" style={{ '--lp-delay': '460ms' } as CSSProperties}>
              A teaching simulator, not SpaceX flight software. Every number on this page is measured on held-out data
              or held-out simulation seeds.
            </p>
          </div>

          <div className="lp-hero-figure lp-rise" style={{ '--lp-delay': '200ms' } as CSSProperties}>
            <BoosterPlate />
          </div>
        </div>
      </header>

      {/* ── The system: four prongs ── */}
      <section id="section-tech" className="lp-section lp-section-rule">
        <div className="lp-wrap">
          <div className="lp-split">
            <div className="lp-split-aside">
              <Reveal>
                <p className="lp-kicker">§ 01 · The system</p>
                <h2 className="lp-h2">Four prongs. <em>One</em> caught booster.</h2>
                <p className="lp-body">
                  Trained models make the decisions. Quantum circuits, simulated on a CPU, solve the optimization pieces and are
                  checked against an exact solver every time. Quantum is never in the real-time loop: the booster reads a precomputed
                  thruster table.
                </p>
                <Link to="/demo" className="lp-text-link">Watch it run in mission control <Arrow /></Link>
              </Reveal>
            </div>

            <ol className="lp-prongs">
              {PRONGS.map((p, i) => (
                <li key={p.numeral}>
                  <Reveal delay={i * 60} className="lp-prong">
                    <div className="lp-prong-numeral" aria-hidden="true">{p.numeral}</div>
                    <div className="lp-prong-main">
                      <p className="lp-prong-kicker">Prong {p.numeral} · {p.name}</p>
                      <h3 className="lp-h3">{p.title}</h3>
                      <p className="lp-body">{p.body}</p>
                      <p className="lp-prong-result"><span>Held-out</span><span>{p.result}</span></p>
                      <div className="lp-tags">
                        {p.tags.map(t => <span key={t.label} className={`lp-tag lp-tag-${t.tone}`}>{t.label}</span>)}
                      </div>
                    </div>
                    <div className="lp-prong-icon">{p.icon}</div>
                  </Reveal>
                </li>
              ))}
            </ol>
          </div>

          <Reveal className="lp-fig2-wrap">
            <CorridorFigure />
          </Reveal>
          <Reveal className="lp-fig2-note">
            <p className="lp-body">
              <b>How the corridor is chosen.</b> “One lane per stage, stay away from hazards” is written as a QUBO with 4,096
              bitstrings and 81 valid corridors. QAOA (p = 2) proposes the lanes; brute force solves the same QUBO on every
              request, and the response reports both costs, the gap and both timings. A* only draws the legs.
            </p>
          </Reveal>

          <div className="lp-aboard">
            <Reveal><p className="lp-kicker lp-kicker-quiet">Also aboard</p></Reveal>
            <div className="lp-aboard-grid">
              {ABOARD.map((a, i) => (
                <Reveal key={a.title} delay={i * 60} className="lp-aboard-item">
                  <h4 className="lp-h4">{a.title}</h4>
                  <p>{a.body}</p>
                  {a.to && <Link to={a.to} className="lp-text-link lp-text-link-sm">Open the lab <Arrow /></Link>}
                </Reveal>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ── Results ── */}
      <section id="section-stats" className="lp-section lp-section-paper">
        <div className="lp-wrap">
          <Reveal className="lp-sec-head">
            <p className="lp-kicker">§ 02 · Results, held-out</p>
            <h2 className="lp-h2">Measured, <em>not</em> promised.</h2>
            <p className="lp-lede lp-lede-narrow">
              Every model is scored on data it never trained on and set beside a simple baseline. Where classical wins, as it
              does against the quantum-kernel SVM, we say so.
            </p>
          </Reveal>

          <div className="lp-ledger">
            {LEDGER.map((l, i) => (
              <Reveal key={l.prong} delay={i * 70} className="lp-ledger-cell">
                <p className="lp-ledger-prong">Prong {l.prong}</p>
                <p className="lp-ledger-figure">{l.figure}</p>
                <p className="lp-ledger-label">{l.label}</p>
                <p className="lp-ledger-base">{l.baseline}</p>
              </Reveal>
            ))}
          </div>

          <div className="lp-principles">
            {([
              ['No speedup claimed.', 'At these sizes the exact classical solvers are faster: a median 2.05 s for route QAOA against 1.2 ms for brute force. We show agreement, not speed.'],
              ['Quantum stays out of the loop.', 'The booster reads a thruster table that QAOA solved offline and brute force verified cell by cell. At runtime it is a lookup.'],
              ['Every model beside a baseline.', 'Five model cards, generated from the metrics files, each with held-out numbers against a simple baseline. None are typed by hand.'],
            ] as [string, string][]).map(([title, body], i) => (
              <Reveal key={title} delay={i * 80} className="lp-principle">
                <span className="lp-principle-num">{['i', 'ii', 'iii'][i]}.</span>
                <h4 className="lp-h4">{title}</h4>
                <p>{body}</p>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      {/* ── How the demo works ── */}
      <section id="section-how" className="lp-section lp-section-rule">
        <div className="lp-wrap">
          <Reveal className="lp-sec-head lp-sec-head-row">
            <div>
              <p className="lp-kicker">§ 03 · Demo walkthrough</p>
              <h2 className="lp-h2">One button. <em>Four</em> prongs.</h2>
            </div>
            <p className="lp-lede lp-lede-narrow">
              Press <kbd className="lp-kbd">⚠ Simulate Comms Blackout</kbd> and watch the whole pipeline unfold, from picking a
              world to the booster settling into the tower’s arms.
            </p>
          </Reveal>

          <ol className="lp-steps">
            {STEPS.map((s, i) => (
              <li key={s.title}>
                <Reveal delay={i * 90} className="lp-step">
                  <span className="lp-step-dot" aria-hidden="true" />
                  <p className="lp-step-num">Step 0{i + 1}</p>
                  <h3 className="lp-h4 lp-step-title">{s.title}</h3>
                  <p>{s.body}</p>
                </Reveal>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* ── CTA band ── */}
      <section className="lp-cta">
        <div className="lp-wrap lp-cta-inner">
          <Reveal className="lp-cta-copy">
            <p className="lp-kicker">Mission control is open</p>
            <h2 className="lp-h2">Ready to fly it <em>yourself?</em></h2>
            <p className="lp-body">
              No account, no lab badge. Open the Mission Lab, crank up the wind, and see whether the RL autopilot or the PID
              controller catches the booster. The code, the trained models and their model cards are open source.
            </p>
          </Reveal>
          <Reveal delay={120} className="lp-cta-actions">
            <Link to="/lab" className="lp-btn lp-btn-primary lp-btn-lg">Open Mission Lab <Arrow /></Link>
            <Link to="/demo" className="lp-btn lp-btn-ghost lp-btn-lg">Launch the demo</Link>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="lp-text-link">Read the code on GitHub ↗</a>
          </Reveal>
        </div>
      </section>

      {/* ── Footer ── */}
      <footer className="lp-footer">
        <div className="lp-wrap">
          <div className="lp-footer-grid">
            <div className="lp-footer-brand">
              <div className="lp-brand">
                <LogoMark size={28} />
                <span className="lp-brand-name">CHOPSTICKS</span>
              </div>
              <p>Self-landing rocket code, open to everyone. Built at Bay Valley Hacks 2026.</p>
            </div>
            <div className="lp-footer-col">
              <p className="lp-footer-head">Explore</p>
              <Link to="/demo">Mission control demo</Link>
              <Link to="/lab">Mission Lab</Link>
              <a href={GITHUB_URL} target="_blank" rel="noreferrer">Source on GitHub ↗</a>
            </div>
            <div className="lp-footer-col">
              <p className="lp-footer-head">On this page</p>
              <button type="button" onClick={() => scrollToSection('section-tech')}>The system</button>
              <button type="button" onClick={() => scrollToSection('section-stats')}>Results</button>
              <button type="button" onClick={() => scrollToSection('section-how')}>How it works</button>
            </div>
          </div>
          <div className="lp-colophon">
            <span>© 2026 Chopsticks · Qiskit · Gymnasium · <span className="lp-nowrap">scikit-learn</span> · open source</span>
            <span>Set in Instrument Serif, DM Sans &amp; JetBrains Mono</span>
          </div>
        </div>
      </footer>
    </div>
  )
}
