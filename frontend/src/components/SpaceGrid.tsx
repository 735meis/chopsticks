import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Line, Html } from '@react-three/drei'
import { useRef, useMemo, useEffect } from 'react'
import * as THREE from 'three'
import { C, MONO, SHADOW, SCENE } from '../theme'

// ── Types ─────────────────────────────────────────────────────────────────────

export interface HazardNode {
  x: number
  y: number
  threat: 'high' | 'medium' | 'low'
  label?: string
  type?: 'asteroid' | 'debris' | 'solar_flare'
  /** placed by the demo scenario, not from a live feed */
  scenario?: boolean
}

export interface RouteNode {
  x: number
  y: number
}

export type OnObjectClick = (title: string, body: string, x: number, y: number) => void

export interface SpaceGridProps {
  shipPosition:  { x: number; y: number }
  targetStar:    { x: number; y: number; name?: string; confidence?: number } | null
  hazards:       HazardNode[]
  route:         RouteNode[]
  /** stage waypoints chosen by QAOA (start and target included) */
  waypoints?:    RouteNode[]
  classicalPath: RouteNode[] | null
  scanning?:     boolean
  travelling?:   boolean
  onObjectClick?: OnObjectClick
}

// Grid coord (0-100) → centred 3D world space
const to3D = (gx: number, gy: number, elev = 0): [number, number, number] =>
  [gx - 50, elev, 50 - gy]

type HazardType = 'asteroid' | 'debris' | 'solar_flare'

const HAZARD_TIPS: Record<HazardType, Record<HazardNode['threat'], string>> = {
  asteroid: {
    high:   'High-risk asteroid. Live NeoWs objects are rated high only when the orbit-based PHA model gives at least a coin-flip probability of being a Potentially Hazardous Asteroid. High threats carry the largest weight in the route cost, so the QAOA corridor steers widest around them.',
    medium: 'Medium-risk asteroid. The route cost charges for passing within 15 grid units of it, and A* keeps the drawn path at least 8 units away.',
    low:    "Low-risk asteroid from NASA's 7-day NEO feed. Unlikely to intersect the corridor, but still included in the quantum optimization for maximum safety margin.",
  },
  debris: {
    high:   'High-density orbital debris cluster — remnants of a fragmented satellite in low orbit. Thousands of fragments at ~28,000 km/h. Even a paint-chip sized shard can breach a hull at this velocity.',
    medium: 'Medium-density debris field from a defunct satellite. Position shifts daily as atmospheric drag decays the orbit — the cluster is recalculated each run.',
    low:    'Low-density debris shard from historical collision cascades (Kessler syndrome). Small individual threat, but part of an expanding debris belt that makes orbital paths increasingly hazardous.',
  },
  solar_flare: {
    high:   'Class-X solar flare — extreme ultraviolet and X-ray burst. Creates a hard sensor blackout zone: navigation instruments go blind, comms are jammed, and unshielded crew faces lethal radiation. It carries the heaviest avoidance weight in the route cost.',
    medium: 'Class-M solar flare — significant radiation storm from NOAA DONKI live feed. Disrupts GPS signals, scrambles onboard sensors, and degrades thrust control authority. QAOA routes around the interference zone.',
    low:    'Class-C solar flare — minor radiation event. Low immediate danger but causes signal degradation and elevated SEU (single-event upset) rates in electronics. Included in the quantum cost function as a soft avoidance zone.',
  },
}

const SCENARIO_TIP = 'Simulated blocker placed by the demo scenario directly on the straight-line course, so the router always has something to avoid. It is not a real NASA object; live asteroids from NeoWs are shown without this tag.'

// ── Daylight styling shared by both views ─────────────────────────────────────

const SKY_BG = `linear-gradient(180deg, ${SCENE.skyTop} 0%, ${SCENE.skyBottom} 70%)`

// Cream card chip for in-scene labels, keyed by a small colored dot.
const chip = (size = 9): React.CSSProperties => ({
  background: C.card, color: C.ink, border: `1px solid ${C.borderStrong}`, borderRadius: 4,
  padding: '2px 7px', fontFamily: MONO, fontSize: size, fontWeight: 500, letterSpacing: '0.1em',
  whiteSpace: 'nowrap', pointerEvents: 'none', boxShadow: SHADOW.sm,
})

function Dot({ color }: { color: string }) {
  return <span style={{ display: 'inline-block', width: 6, height: 6, borderRadius: '50%', background: color, marginRight: 6, verticalAlign: 1 }} />
}

function DaylightRig({ keyPos }: { keyPos: [number, number, number] }) {
  return (
    <>
      <hemisphereLight args={[SCENE.hemiSky, SCENE.hemiGround, 1.6]} />
      <ambientLight intensity={0.35} />
      <directionalLight position={keyPos} intensity={2.2} color={SCENE.keyLight} />
    </>
  )
}

const hash = (n: number) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s) }

const circleCache = new Map<number, [number, number, number][]>()
const circlePts = (r: number) => {
  let pts = circleCache.get(r)
  if (!pts) {
    pts = Array.from({ length: 73 }, (_, i): [number, number, number] => {
      const a = (i / 72) * Math.PI * 2
      return [Math.cos(a) * r, 0, Math.sin(a) * r]
    })
    circleCache.set(r, pts)
  }
  return pts
}

// Sparse ink specks on a spherical shell — a printed star chart instead of a white star field.
function InkDust({ count, inner, outer, opacity = 0.4 }: { count: number; inner: number; outer: number; opacity?: number }) {
  const positions = useMemo(() => {
    const arr = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      const u = hash(i * 3 + 1) * 2 - 1
      const phi = hash(i * 3 + 2) * Math.PI * 2
      const r = inner + hash(i * 3 + 3) * (outer - inner)
      const s = Math.sqrt(1 - u * u)
      arr.set([r * s * Math.cos(phi), r * u, r * s * Math.sin(phi)], i * 3)
    }
    return arr
  }, [count, inner, outer])
  return (
    <points>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <pointsMaterial color={SCENE.dust} size={2} sizeAttenuation={false} transparent opacity={opacity} depthWrite={false} fog={false} />
    </points>
  )
}

const CORNER_MARKS = [
  ['0', '0', '28', '0'], ['0', '0', '0', '28'],
  ['100%', '0', 'calc(100% - 28px)', '0'], ['100%', '0', '100%', '28'],
  ['0', '100%', '28', '100%'], ['0', '100%', '0', 'calc(100% - 28px)'],
  ['100%', '100%', 'calc(100% - 28px)', '100%'], ['100%', '100%', '100%', 'calc(100% - 28px)'],
] as const

function SceneChrome({ scanning }: { scanning: boolean }) {
  return (
    <>
      {scanning && (
        <div style={{
          position: 'absolute', inset: 0, pointerEvents: 'none',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <span style={{
            fontSize: 10, letterSpacing: '0.24em', fontFamily: MONO, fontWeight: 500,
            color: C.plum, background: C.card, border: `1px solid ${C.plum}55`,
            borderRadius: 999, padding: '6px 14px', boxShadow: SHADOW.sm,
            animation: 'pulse 1s ease-in-out infinite',
          }}>
            QUANTUM SCAN IN PROGRESS…
          </span>
        </div>
      )}

      {/* registration marks */}
      <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
        {CORNER_MARKS.map(([x1, y1, x2, y2], i) => (
          <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={C.borderStrong} strokeWidth="2" />
        ))}
      </svg>

      <div style={{
        position: 'absolute', bottom: 40, left: '50%', transform: 'translateX(-50%)',
        fontSize: 9, letterSpacing: '0.14em', color: C.muted, whiteSpace: 'nowrap',
        fontFamily: MONO, pointerEvents: 'none',
      }}>
        DRAG TO ROTATE · SCROLL TO ZOOM · RIGHT-DRAG TO PAN · CLICK OBJECTS FOR INFO
      </div>
    </>
  )
}

// ── Grid floor ────────────────────────────────────────────────────────────────

function GridFloor() {
  const grid = useMemo(() => {
    const g = new THREE.GridHelper(100, 20, new THREE.Color(C.sage), new THREE.Color(C.moss))
    const mats = Array.isArray(g.material) ? g.material : [g.material]
    mats.forEach(m => { m.transparent = true; m.opacity = 0.9 })
    return g
  }, [])
  const edge: [number, number, number][] = [[-50, 0, -50], [50, 0, -50], [50, 0, 50], [-50, 0, 50], [-50, 0, -50]]
  return (
    <group>
      {/* chart sheet under the grid */}
      <mesh position={[0, -0.08, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[100, 100]} />
        <meshBasicMaterial color={SCENE.sheet} transparent opacity={0.85} />
      </mesh>
      <primitive object={grid} position={[0, 0, 0]} />
      <Line points={edge} color={C.borderStrong} lineWidth={1.2} />
    </group>
  )
}

// ── Ship ──────────────────────────────────────────────────────────────────────

function ShipMesh({ initialPos, routePoints, travelling, onObjectClick }: {
  initialPos:    [number, number, number]
  routePoints:   [number, number, number][]
  travelling:    boolean
  onObjectClick?: OnObjectClick
}) {
  const groupRef      = useRef<THREE.Group>(null)
  const lightRef      = useRef<THREE.PointLight>(null)
  const posRef        = useRef(new THREE.Vector3(...initialPos))
  const wpIndexRef    = useRef(0)
  const prevTravRef   = useRef(false)

  useEffect(() => {
    if (travelling && !prevTravRef.current) {
      posRef.current.set(...initialPos)
      wpIndexRef.current = 0
    }
    prevTravRef.current = travelling
  })

  useFrame(({ clock }, delta) => {
    if (lightRef.current)
      lightRef.current.intensity = 1.8 + Math.sin(clock.elapsedTime * 6) * 0.5

    if (!travelling || routePoints.length === 0 || !groupRef.current) return

    const target = routePoints[wpIndexRef.current]
    if (!target) return
    const targetVec = new THREE.Vector3(...target)

    const SPEED = 20
    const dir   = targetVec.clone().sub(posRef.current)
    const dist  = dir.length()
    if (dist > 0.05) {
      posRef.current.addScaledVector(dir.normalize(), Math.min(SPEED * delta, dist))
    } else {
      posRef.current.copy(targetVec)
      wpIndexRef.current = Math.min(wpIndexRef.current + 1, routePoints.length - 1)
    }
    groupRef.current.position.copy(posRef.current)

    if (dist > 0.5) {
      const angle = Math.atan2(dir.x, dir.z)
      groupRef.current.rotation.y = angle
    }
  })

  return (
    <group ref={groupRef} position={initialPos}>
      <pointLight ref={lightRef} color={SCENE.flameMid} intensity={2} distance={28} />
      <mesh
        rotation={[0, Math.PI / 4, Math.PI / 2]}
        onClick={(e) => {
          e.stopPropagation()
          onObjectClick?.(
            'CHP-7X — YOUR VESSEL',
            'Deep-space emergency probe, operating in full radio blackout — no contact with Earth mission control. Navigation is fully autonomous: trained models pick the destination and score threats, and the corridor shown was chosen by QAOA (simulated on a CPU) and confirmed by an exact classical solver.',
            e.nativeEvent.clientX,
            e.nativeEvent.clientY,
          )
        }}
      >
        <coneGeometry args={[2, 9, 4]} />
        <meshStandardMaterial color={C.pine} roughness={0.6} metalness={0.05} flatShading />
      </mesh>
      <mesh position={[-5, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[1.4, 1.4, 0.6, 16]} />
        <meshStandardMaterial color={SCENE.flameMid} emissive={SCENE.flameMid} emissiveIntensity={0.35} roughness={0.7} />
      </mesh>
      <Html center position={[0, 7, 0]} zIndexRange={[15, 0]} style={chip(10)}>
        <Dot color={C.pine} />CHP-7X
      </Html>
    </group>
  )
}

// ── Target star ───────────────────────────────────────────────────────────────

function TargetStarMesh({ pos, name, confidence, onObjectClick }: {
  pos:            [number, number, number]
  name?:          string
  confidence?:    number
  onObjectClick?: OnObjectClick
}) {
  const haloRef = useRef<THREE.Mesh>(null)
  const coreRef = useRef<THREE.Mesh>(null)

  useFrame(({ clock }) => {
    const t = clock.elapsedTime
    if (haloRef.current) {
      haloRef.current.scale.setScalar(1 + Math.sin(t * 1.4) * 0.3)
      ;(haloRef.current.material as THREE.MeshBasicMaterial).opacity =
        0.10 + Math.sin(t * 1.4) * 0.07
    }
    if (coreRef.current)
      coreRef.current.scale.setScalar(1 + Math.sin(t * 2.2) * 0.1)
  })

  const handleClick = (e: { stopPropagation: () => void; nativeEvent: MouseEvent }) => {
    e.stopPropagation()
    const confStr = confidence ? ` with ${Math.round(confidence * 100)}% confidence` : ''
    onObjectClick?.(
      name ?? 'TARGET STAR',
      `Safe-harbor destination: the nearest confirmed exoplanet the habitability model scores as likely habitable${confStr} (trained on NASA Exoplanet Archive data labeled by the PHL Habitable Worlds Catalog). A 4-qubit quantum-kernel SVM gives a second opinion. This is where the ship is heading.`,
      e.nativeEvent.clientX,
      e.nativeEvent.clientY,
    )
  }

  return (
    <group position={pos}>
      <pointLight color={SCENE.star} intensity={4} distance={50} />
      <mesh ref={coreRef} onClick={handleClick}>
        <sphereGeometry args={[2.5, 24, 24]} />
        <meshStandardMaterial color={SCENE.star} emissive={SCENE.star} emissiveIntensity={0.45} roughness={0.8} />
      </mesh>
      <mesh ref={haloRef}>
        <sphereGeometry args={[7, 20, 20]} />
        <meshBasicMaterial color={SCENE.star} transparent opacity={0.10} side={THREE.BackSide} depthWrite={false} />
      </mesh>
      {/* habitable world on a hairline orbit */}
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[9.9, 10.1, 72]} />
        <meshBasicMaterial color={SCENE.orbit} transparent opacity={0.7} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={[7.1, 0, -7.1]}>
        <sphereGeometry args={[1.3, 20, 20]} />
        <meshStandardMaterial color={SCENE.planetTarget} roughness={0.8} />
      </mesh>
      <Line points={[[-18, 0, 0], [18, 0, 0]]} color={SCENE.orbit} lineWidth={0.8} transparent opacity={0.6} />
      <Line points={[[0, 0, -18], [0, 0, 18]]} color={SCENE.orbit} lineWidth={0.8} transparent opacity={0.6} />
      <Html center position={[0, 8, 0]} zIndexRange={[15, 0]} style={chip(10)}>
        <Dot color={SCENE.star} />{name ?? 'TARGET'}
      </Html>
    </group>
  )
}

// ── Hazard node ───────────────────────────────────────────────────────────────

function HazardMesh({ pos, threat, label, type = 'asteroid', scenario = false, onObjectClick }: {
  pos:            [number, number, number]
  threat:         HazardNode['threat']
  label?:         string
  type?:          HazardNode['type']
  scenario?:      boolean
  onObjectClick?: OnObjectClick
}) {
  const ringRef  = useRef<THREE.Mesh>(null)
  const groupRef = useRef<THREE.Group>(null)

  const isDebris = type === 'debris'
  const isFlare  = type === 'solar_flare'

  const color = isFlare ? SCENE.flare
              : threat === 'high' ? SCENE.hazardHigh : threat === 'medium' ? SCENE.hazardMed : SCENE.hazardLow

  const radius = isFlare  ? (threat === 'high' ? 9 : threat === 'medium' ? 7 : 5)
               : threat === 'high' ? 3.8 : threat === 'medium' ? 2.8 : 1.8

  useFrame(({ clock }) => {
    // Debris: tumble the fragment group
    if (isDebris && groupRef.current) {
      groupRef.current.rotation.x = clock.elapsedTime * 0.65
      groupRef.current.rotation.y = clock.elapsedTime * 1.05
    }
    // Flare: slow breathe on the outer shell
    if (isFlare && ringRef.current) {
      const sc = 1 + Math.sin(clock.elapsedTime * 0.7 + pos[0]) * 0.12
      ringRef.current.scale.setScalar(sc)
      ;(ringRef.current.material as THREE.MeshBasicMaterial).opacity =
        0.07 + Math.sin(clock.elapsedTime * 0.7) * 0.03
    }
    // Asteroid: original pulsing ring
    if (!isDebris && !isFlare && ringRef.current) {
      const sc = 1 + Math.sin(clock.elapsedTime * 2.5 + pos[0]) * 0.45
      ringRef.current.scale.setScalar(sc)
      ;(ringRef.current.material as THREE.MeshBasicMaterial).opacity =
        Math.max(0.04, 0.45 - (sc - 1) * 0.55)
    }
  })

  const tipBody  = scenario ? SCENARIO_TIP : (HAZARD_TIPS[type as HazardType] ?? HAZARD_TIPS.asteroid)[threat]
  const typeTag  = isFlare ? 'SOLAR FLARE' : isDebris ? 'DEBRIS FIELD' : 'ASTEROID'
  const tipTitle = label ? label : `${threat.toUpperCase()} — ${typeTag}`

  const handleClick = (e: { stopPropagation: () => void; nativeEvent: MouseEvent }) => {
    e.stopPropagation()
    onObjectClick?.(tipTitle, tipBody, e.nativeEvent.clientX, e.nativeEvent.clientY)
  }

  const labelEl = label && (
    <Html center position={[0, radius + 4, 0]} zIndexRange={[15, 0]} style={chip(9)}>
      <Dot color={color} />{label}
    </Html>
  )

  // ── Solar flare: large translucent sphere + bright core ──
  if (isFlare) {
    return (
      <group position={pos}>
        {/* Outer sensor-blackout zone */}
        <mesh ref={ringRef} onClick={handleClick}>
          <sphereGeometry args={[radius, 28, 28]} />
          <meshBasicMaterial color={color} transparent opacity={0.09} side={THREE.FrontSide} depthWrite={false} />
        </mesh>
        <Line points={circlePts(radius)} color={color} lineWidth={1} dashed dashSize={1.2} gapSize={0.9} transparent opacity={0.8} />
        {/* Corona core */}
        <mesh onClick={handleClick}>
          <sphereGeometry args={[radius * 0.22, 16, 16]} />
          <meshStandardMaterial color={SCENE.star} emissive={color} emissiveIntensity={0.4} roughness={0.8} />
        </mesh>
        {labelEl}
      </group>
    )
  }

  // ── Debris field: tumbling box fragments ──
  if (isDebris) {
    const pieces: [number, number, number][] = [
      [0, 0, 0], [1.6, 0.9, -0.6], [-1.3, 0.6, 0.9], [0.4, -1.2, 0.7], [-0.5, 1.0, -0.9],
    ]
    return (
      <group position={pos}>
        <group ref={groupRef} onClick={handleClick}>
          {pieces.map(([dx, dy, dz], i) => (
            <mesh key={i} position={[dx, dy, dz]}>
              <boxGeometry args={[
                radius * 0.6 + (i % 3) * 0.3,
                radius * 0.4 + (i % 2) * 0.25,
                radius * 0.5 + (i % 3) * 0.2,
              ]} />
              <meshStandardMaterial color={color} roughness={0.75} metalness={0.05} />
            </mesh>
          ))}
        </group>
        {/* Debris cloud ring */}
        <mesh ref={ringRef} rotation={[Math.PI / 4, 0, 0]}>
          <ringGeometry args={[radius + 1.0, radius + 2.2, 32]} />
          <meshBasicMaterial color={color} transparent opacity={0.3} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        {labelEl}
      </group>
    )
  }

  // ── Asteroid: faceted rock + pulsing ring ──
  return (
    <group position={pos}>
      <mesh onClick={handleClick}>
        <icosahedronGeometry args={[radius, 1]} />
        <meshStandardMaterial color={color} roughness={0.85} metalness={0} flatShading />
      </mesh>
      <mesh ref={ringRef} rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[radius + 1.2, radius + 2.8, 40]} />
        <meshBasicMaterial color={color} transparent opacity={0.4} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      {labelEl}
    </group>
  )
}

// ── Scanning sweep ring ───────────────────────────────────────────────────────

function ScanRing() {
  const ref = useRef<THREE.Group>(null)
  useFrame(({ clock }) => {
    if (ref.current) ref.current.rotation.y = clock.elapsedTime * 1.3
  })
  return (
    <group ref={ref}>
      {[28, 44].map((r, i) => (
        <mesh key={i} rotation={[Math.PI / 2, 0, 0]}>
          <ringGeometry args={[r, r + 1, 64]} />
          <meshBasicMaterial color={C.plum} transparent opacity={i === 0 ? 0.4 : 0.22} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
      ))}
    </group>
  )
}

// ── Direct straight-line path (no avoidance) — ink dashed ────────────────────

function ClassicalPath({ points }: { points: [number, number, number][] }) {
  return (
    <Line points={points} color={C.inkSoft} lineWidth={2} dashed dashScale={0.4} dashSize={2} gapSize={2} transparent opacity={0.9} />
  )
}

// ── QAOA quantum safe-harbor path — pine solid ────────────────────────────────

function RoutePath({ points }: { points: [number, number, number][] }) {
  return (
    <>
      <Line points={points} color={C.pine} lineWidth={10} transparent opacity={0.12} />
      <Line points={points} color={C.pine} lineWidth={3} />
    </>
  )
}

// QAOA picks one lane per stage; A* only draws the connecting legs above.
function WaypointMarkers({ points, onObjectClick }: { points: [number, number, number][]; onObjectClick?: OnObjectClick }) {
  return (
    <>
      {points.slice(1, -1).map((p, i) => (
        <mesh
          key={i}
          position={p}
          onClick={e => {
            e.stopPropagation()
            onObjectClick?.(`QAOA waypoint · stage ${i + 1}`,
              'One of the corridor waypoints QAOA selected (one lane per stage, 12-qubit QUBO). The same choice is checked against an exact brute-force solver. A* only draws the connecting legs between these points with hazard clearance.',
              e.nativeEvent.clientX, e.nativeEvent.clientY)
          }}
        >
          <octahedronGeometry args={[1.6]} />
          <meshStandardMaterial color={C.plum} roughness={0.6} metalness={0.05} flatShading />
        </mesh>
      ))}
    </>
  )
}

// ── Main exported component ───────────────────────────────────────────────────

export default function SpaceGrid({
  shipPosition, targetStar, hazards, route, waypoints, classicalPath,
  scanning = false, travelling = false, onObjectClick,
}: SpaceGridProps) {

  const shipPos  = useMemo(() => to3D(shipPosition.x, shipPosition.y), [shipPosition.x, shipPosition.y])
  const tgtPos   = useMemo(() => targetStar ? to3D(targetStar.x, targetStar.y) : null, [targetStar?.x, targetStar?.y])
  const routePts = useMemo(
    () => route.length >= 2 ? route.map(p => to3D(p.x, p.y)) : null,
    [route],
  )
  const waypointPts = useMemo(
    () => (waypoints?.length ?? 0) > 2 ? waypoints!.map(p => to3D(p.x, p.y)) : null,
    [waypoints],
  )
  const classicalPts = classicalPath && classicalPath.length >= 2
    ? classicalPath.map(p => to3D(p.x, p.y))
    : null

  return (
    <div style={{ position: 'absolute', inset: 0 }}>
      <Canvas
        camera={{ position: [0, 75, 95], fov: 55 }}
        gl={{ antialias: true, alpha: true }}
        flat
        style={{ background: SKY_BG }}
      >
        <fog attach="fog" args={[SCENE.fog, 200, 420]} />
        <DaylightRig keyPos={[-40, 90, 60]} />

        <InkDust count={420} inner={170} outer={260} opacity={0.35} />

        <GridFloor />

        <ShipMesh
          initialPos={shipPos}
          routePoints={routePts ?? []}
          travelling={travelling}
          onObjectClick={onObjectClick}
        />

        {tgtPos && (
          <TargetStarMesh
            pos={tgtPos}
            name={targetStar?.name}
            confidence={targetStar?.confidence}
            onObjectClick={onObjectClick}
          />
        )}

        {hazards.map((h, i) => (
          <HazardMesh
            key={i}
            pos={to3D(h.x, h.y)}
            threat={h.threat}
            label={h.label}
            type={h.type}
            scenario={h.scenario}
            onObjectClick={onObjectClick}
          />
        ))}

        {classicalPts && <ClassicalPath points={classicalPts} />}
        {routePts && <RoutePath points={routePts} />}
        {routePts && waypointPts && <WaypointMarkers points={waypointPts} onObjectClick={onObjectClick} />}

        {scanning && <ScanRing />}

        <OrbitControls
          enablePan
          enableZoom
          enableRotate
          minDistance={15}
          maxDistance={220}
          zoomSpeed={0.35}
          makeDefault
        />
      </Canvas>

      <SceneChrome scanning={scanning} />
    </div>
  )
}

// ═══════════════════════════════════════════════════════════════════════════════
// SOLAR SYSTEM VIEW — immersive 3-D planet-to-planet travel
// ═══════════════════════════════════════════════════════════════════════════════

// ── Origin planet ─────────────────────────────────────────────────────────────

function OriginPlanet({ pos, onObjectClick }: {
  pos: [number, number, number]
  onObjectClick?: OnObjectClick
}) {
  const bodyRef = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    if (bodyRef.current) bodyRef.current.rotation.y = clock.elapsedTime * 0.04
  })
  const handleClick = (e: { stopPropagation: () => void; nativeEvent: MouseEvent }) => {
    e.stopPropagation()
    onObjectClick?.(
      'EARTH OUTPOST — DEPARTURE POINT',
      'Emergency departure point. Comms severed by X-class solar flare at T+00:00. The vessel launched on autonomous quantum navigation — no uplink, no mission control contact. All destination classification and routing handled entirely on-board by the quantum processor.',
      e.nativeEvent.clientX, e.nativeEvent.clientY,
    )
  }
  return (
    <group position={pos}>
      <mesh ref={bodyRef} onClick={handleClick}>
        <sphereGeometry args={[9, 48, 48]} />
        <meshStandardMaterial color={SCENE.planetHome} roughness={0.85} metalness={0} />
      </mesh>
      {/* Cloud wisp */}
      <mesh rotation={[0.25, 0.8, 0]}>
        <sphereGeometry args={[9.35, 24, 24]} />
        <meshBasicMaterial color={C.card} transparent opacity={0.12} depthWrite={false} />
      </mesh>
      {/* Atmosphere */}
      <mesh>
        <sphereGeometry args={[10.4, 32, 32]} />
        <meshBasicMaterial color={SCENE.planetHome} transparent opacity={0.12} side={THREE.BackSide} depthWrite={false} />
      </mesh>
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[13.4, 13.6, 96]} />
        <meshBasicMaterial color={SCENE.orbit} transparent opacity={0.7} side={THREE.DoubleSide} />
      </mesh>
      <Html center position={[0, 14, 0]} zIndexRange={[15, 0]} style={chip(9)}>
        <Dot color={SCENE.planetHome} />EARTH OUTPOST
      </Html>
    </group>
  )
}

// ── Target planet (habitable world) ──────────────────────────────────────────

function TargetPlanetMesh({ pos, name, confidence, onObjectClick }: {
  pos:            [number, number, number]
  name?:          string
  confidence?:    number
  onObjectClick?: OnObjectClick
}) {
  const bodyRef = useRef<THREE.Mesh>(null)
  const atmoRef = useRef<THREE.Mesh>(null)
  useFrame(({ clock }) => {
    if (bodyRef.current) bodyRef.current.rotation.y = clock.elapsedTime * 0.06
    if (atmoRef.current) {
      atmoRef.current.scale.setScalar(1 + Math.sin(clock.elapsedTime * 1.1) * 0.16)
      ;(atmoRef.current.material as THREE.MeshBasicMaterial).opacity =
        0.055 + Math.sin(clock.elapsedTime * 1.1) * 0.03
    }
  })
  const handleClick = (e: { stopPropagation: () => void; nativeEvent: MouseEvent }) => {
    e.stopPropagation()
    const confStr = confidence ? ` with ${Math.round(confidence * 100)}% confidence` : ''
    onObjectClick?.(
      name ?? 'TARGET SYSTEM',
      `Safe-harbor destination: the nearest confirmed exoplanet the habitability model scores as likely habitable${confStr} (trained on NASA Exoplanet Archive data labeled by the PHL Habitable Worlds Catalog). A 4-qubit quantum-kernel SVM gives a second opinion. This is the survival destination.`,
      e.nativeEvent.clientX, e.nativeEvent.clientY,
    )
  }
  return (
    <group position={pos}>
      <mesh ref={bodyRef} onClick={handleClick}>
        <sphereGeometry args={[7, 48, 48]} />
        <meshStandardMaterial color={SCENE.planetTarget} roughness={0.8} metalness={0} />
      </mesh>
      {/* Ocean shimmer ring */}
      <mesh rotation={[0.4, 0, 0]}>
        <sphereGeometry args={[7.2, 24, 24]} />
        <meshBasicMaterial color={C.mint} transparent opacity={0.1} depthWrite={false} />
      </mesh>
      {/* Atmosphere */}
      <mesh ref={atmoRef}>
        <sphereGeometry args={[9.2, 32, 32]} />
        <meshBasicMaterial color={C.leaf} transparent opacity={0.055} side={THREE.BackSide} depthWrite={false} />
      </mesh>
      <Line points={[[-30, 0, 0], [30, 0, 0]]} color={SCENE.orbit} lineWidth={0.8} transparent opacity={0.55} />
      <Line points={[[0, 0, -30], [0, 0, 30]]} color={SCENE.orbit} lineWidth={0.8} transparent opacity={0.55} />
      <Html center position={[0, 13, 0]} zIndexRange={[15, 0]} style={chip(9)}>
        <Dot color={SCENE.planetTarget} />{name ?? 'TARGET SYSTEM'}
      </Html>
    </group>
  )
}

// ── Solar System View (exported) ──────────────────────────────────────────────

export function SolarSystemView({
  shipPosition, targetStar, hazards, route, waypoints, classicalPath,
  scanning = false, travelling = false, onObjectClick,
}: SpaceGridProps) {
  const shipPos  = useMemo(() => to3D(shipPosition.x, shipPosition.y), [shipPosition.x, shipPosition.y])
  const tgtPos   = useMemo(() => targetStar ? to3D(targetStar.x, targetStar.y) : null, [targetStar?.x, targetStar?.y])
  const routePts = useMemo(
    () => route.length >= 2 ? route.map(p => to3D(p.x, p.y)) : null,
    [route],
  )
  const waypointPts = useMemo(
    () => (waypoints?.length ?? 0) > 2 ? waypoints!.map(p => to3D(p.x, p.y)) : null,
    [waypoints],
  )
  const classicalPts = classicalPath && classicalPath.length >= 2
    ? classicalPath.map(p => to3D(p.x, p.y))
    : null

  // Give each hazard a deterministic y-elevation so they float in 3-D space
  const hazardElev = (h: HazardNode, i: number) =>
    Math.sin(h.x * 0.31 + h.y * 0.53 + i * 2.71) * 14

  return (
    <div style={{ position: 'absolute', inset: 0 }}>
      <Canvas
        camera={{ position: [0, 55, 110], fov: 52 }}
        gl={{ antialias: true, alpha: true }}
        flat
        style={{ background: SKY_BG }}
      >
        <fog attach="fog" args={[SCENE.fog, 260, 640]} />
        <DaylightRig keyPos={[-60, 110, 90]} />

        {/* Distant star (sun) */}
        <group position={[140, 10, -260]}>
          <mesh>
            <sphereGeometry args={[13, 32, 32]} />
            <meshBasicMaterial color={SCENE.star} fog={false} />
          </mesh>
          <mesh>
            <sphereGeometry args={[19, 32, 32]} />
            <meshBasicMaterial color={SCENE.star} transparent opacity={0.16} side={THREE.BackSide} depthWrite={false} fog={false} />
          </mesh>
        </group>

        {/* Sparse ink star chart */}
        <InkDust count={900} inner={300} outer={420} opacity={0.4} />

        {/* Origin planet */}
        <OriginPlanet pos={shipPos} onObjectClick={onObjectClick} />

        {/* Ship launches from above the origin planet's surface */}
        <ShipMesh
          initialPos={[shipPos[0], shipPos[1] + 12, shipPos[2]]}
          routePoints={routePts ?? []}
          travelling={travelling}
          onObjectClick={onObjectClick}
        />

        {/* Target habitable planet */}
        {tgtPos && (
          <TargetPlanetMesh
            pos={tgtPos}
            name={targetStar?.name}
            confidence={targetStar?.confidence}
            onObjectClick={onObjectClick}
          />
        )}

        {/* Hazards float at varied 3-D elevations */}
        {hazards.map((h, i) => (
          <HazardMesh
            key={i}
            pos={to3D(h.x, h.y, hazardElev(h, i))}
            threat={h.threat}
            label={h.label}
            type={h.type}
            scenario={h.scenario}
            onObjectClick={onObjectClick}
          />
        ))}

        {classicalPts && <ClassicalPath points={classicalPts} />}
        {routePts && <RoutePath points={routePts} />}
        {routePts && waypointPts && <WaypointMarkers points={waypointPts} onObjectClick={onObjectClick} />}

        {scanning && <ScanRing />}

        <OrbitControls
          enablePan enableZoom enableRotate
          minDistance={20} maxDistance={320}
          zoomSpeed={0.35} makeDefault
        />
      </Canvas>

      <SceneChrome scanning={scanning} />
    </div>
  )
}
