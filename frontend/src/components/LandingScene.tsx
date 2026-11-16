import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Line, Html } from '@react-three/drei'
import { useRef, useMemo, useEffect, useState } from 'react'
import * as THREE from 'three'
import type { OnObjectClick } from './SpaceGrid'
import { OUTCOME_LABEL, sampleFrames, type LandingFrame, type LandingResult } from '../landing'
import { C, MONO, SANS, SHADOW, RADIUS as R, SCENE } from '../theme'

// World units are metres. Sim (x, y) is the catch-pin point; the booster body hangs below it.
// The 3-D look is schematic: the physics is the 2-D Python env, replayed frame by frame.
const BODY_LEN = 70
const PIN_FROM_TOP = 8
const RADIUS = 4.5
const COM_BELOW_PIN = BODY_LEN / 2 - PIN_FROM_TOP            // body centre / CoM, 27 m below the pins
const FIN_AXIAL = 4.5                                          // grid-fin centre above the pins
const FIN_REACH = 6.5                                          // fin tip distance from the axis (= physics outline)
const GROUND_Y = -75
const ARM_OPEN = 0.55
const RCS_SHORT = ['N+60', 'N−60', 'N+30', 'N−30', 'A+60', 'A−60', 'A+30', 'A−30']

interface PlayState { t: number; speed: number; finished: boolean }

// Cream card chip for in-scene labels, keyed by a small colored dot.
const chip = (size = 9): React.CSSProperties => ({
  background: C.card, color: C.ink, border: `1px solid ${C.borderStrong}`, borderRadius: 4,
  padding: '2px 7px', fontFamily: MONO, fontSize: size, fontWeight: 500, letterSpacing: '0.1em',
  whiteSpace: 'nowrap', pointerEvents: 'none', boxShadow: SHADOW.sm,
})

function Dot({ color }: { color: string }) {
  return <span style={{ display: 'inline-block', width: 6, height: 6, borderRadius: '50%', background: color, marginRight: 6, verticalAlign: 1 }} />
}

// ── Static set: ground, launch mount, tower, catch window ──────────────────

function TowerSet({ towerX, halfW, top, onObjectClick }: {
  towerX: number; halfW: number; top: number; onObjectClick?: OnObjectClick
}) {
  const h = top - GROUND_Y
  const bracing = useMemo(() => {
    const pts: [number, number, number][] = []
    for (let y = GROUND_Y; y < top; y += 10) {
      const y2 = Math.min(top, y + 10)
      pts.push([towerX - halfW, y, halfW + 0.05], [towerX + halfW, y2, halfW + 0.05])
      pts.push([towerX + halfW, y, halfW + 0.05], [towerX - halfW, y2, halfW + 0.05])
    }
    return pts
  }, [towerX, halfW, top])
  const grid = useMemo(() => {
    const g = new THREE.GridHelper(800, 80, new THREE.Color(SCENE.groundLine), new THREE.Color(SCENE.groundLine))
    const mats = Array.isArray(g.material) ? g.material : [g.material]
    mats.forEach(m => { m.transparent = true; m.opacity = 0.3 })
    return g
  }, [])

  return (
    <group>
      <primitive object={grid} position={[0, GROUND_Y, 0]} />
      <mesh position={[0, GROUND_Y - 0.6, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[4000, 4000]} />
        <meshStandardMaterial color={SCENE.ground} roughness={0.95} metalness={0} />
      </mesh>
      {/* concrete pad around the mount and tower */}
      <mesh position={[towerX / 2, GROUND_Y - 0.3, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[Math.abs(towerX) / 2 + 30, 64]} />
        <meshStandardMaterial color={SCENE.pad} roughness={0.95} metalness={0} />
      </mesh>
      {/* launch mount */}
      <mesh position={[0, GROUND_Y + 3.5, 0]}>
        <boxGeometry args={[16, 7, 16]} />
        <meshStandardMaterial color={SCENE.pad} roughness={0.85} metalness={0.05} />
      </mesh>
      {/* tower */}
      <mesh
        position={[towerX, GROUND_Y + h / 2, 0]}
        onClick={(e) => {
          e.stopPropagation()
          onObjectClick?.('CATCH TOWER', 'The booster is not landed on legs: the tower’s two "chopstick" arms catch it by its pins. A catch counts only if, when the pins reach the arms, the booster is within ±3 m of the catch point, drifting under 2 m/s sideways, sinking slower than 3 m/s, tilted under 6° and rotating under 0.15 rad/s. Touching the tower is a failure.', e.nativeEvent.clientX, e.nativeEvent.clientY)
        }}
      >
        <boxGeometry args={[halfW * 2, h, halfW * 2]} />
        <meshStandardMaterial color={SCENE.steelDark} metalness={0.15} roughness={0.75} />
      </mesh>
      <Line points={bracing} segments color={C.sage} lineWidth={1.2} />
      <mesh position={[towerX, top + 6, 0]}>
        <cylinderGeometry args={[0.4, 0.4, 12, 8]} />
        <meshStandardMaterial color={SCENE.steel} roughness={0.7} />
      </mesh>
      <mesh position={[towerX, top + 12.4, 0]}>
        <sphereGeometry args={[0.6, 12, 12]} />
        <meshBasicMaterial color={C.terracotta} />
      </mesh>
      <Html center position={[towerX + 4, top + 20, 0]} zIndexRange={[15, 0]} style={chip(9)}>
        <Dot color={SCENE.steelDark} />CATCH TOWER
      </Html>
      {/* catch window: ±3 m around the catch point at arm height */}
      <Line
        points={[[-3, -1.5, 0], [3, -1.5, 0], [3, 1.5, 0], [-3, 1.5, 0], [-3, -1.5, 0]]}
        color={C.pine} lineWidth={1.8} transparent opacity={0.95}
      />
      <Html center position={[-3, -5, 0]} zIndexRange={[15, 0]} style={{ ...chip(8), color: C.pine, borderColor: `${C.pine}66` }}>
        CATCH WINDOW ±3 m
      </Html>
    </group>
  )
}

// ── Booster: body, grid fins, pins, engine flame, RCS puffs ─────────────────

function Booster({ thrusters, groupRef, flameRef, flameLightRef, puffRefs, onObjectClick, controller }: {
  thrusters: LandingResult['scene']['thrusters']
  groupRef: React.RefObject<THREE.Group | null>
  flameRef: React.RefObject<THREE.Group | null>
  flameLightRef: React.RefObject<THREE.PointLight | null>
  puffRefs: React.RefObject<(THREE.Group | null)[]>
  onObjectClick?: OnObjectClick
  controller: LandingResult['controller']
}) {
  const steel = { color: SCENE.booster, metalness: 0.15, roughness: 0.55 }
  return (
    <group ref={groupRef}>
      <mesh
        position={[0, -COM_BELOW_PIN, 0]}
        onClick={(e) => {
          e.stopPropagation()
          onObjectClick?.(
            'BOOSTER — AUTONOMOUS DESCENT',
            controller === 'rl'
              ? 'Flown by the RL autopilot: a PPO-trained network that adds a learned correction to the PID controller\'s commands (residual RL; trained offline in the open-source Gymnasium env, served as a pure-numpy forward pass). Each 0.1 s it sets throttle, engine gimbal and a requested RCS force/torque; the physics is simulated in Python on the server and replayed here.'
              : 'Flown by the tuned PID baseline controller. Each 0.1 s it picks throttle, engine gimbal and a requested RCS force/torque; the physics is simulated in Python on the server and replayed here.',
            e.nativeEvent.clientX, e.nativeEvent.clientY,
          )
        }}
      >
        <cylinderGeometry args={[RADIUS, RADIUS, BODY_LEN, 32]} />
        <meshStandardMaterial {...steel} />
      </mesh>
      {/* hot-staging ring (pine trim) and soot-dark aft skirt */}
      <mesh position={[0, PIN_FROM_TOP - 1.5, 0]}>
        <cylinderGeometry args={[RADIUS + 0.05, RADIUS + 0.05, 3, 32]} />
        <meshStandardMaterial color={SCENE.boosterTrim} metalness={0.1} roughness={0.7} />
      </mesh>
      {/* painted pinstripe — cosmetic only */}
      <mesh position={[0, -5, 0]}>
        <cylinderGeometry args={[RADIUS + 0.03, RADIUS + 0.03, 0.6, 32]} />
        <meshStandardMaterial color={SCENE.boosterTrim} metalness={0.1} roughness={0.7} />
      </mesh>
      <mesh position={[0, -BODY_LEN + PIN_FROM_TOP + 3, 0]}>
        <cylinderGeometry args={[RADIUS + 0.1, RADIUS + 0.3, 6, 32]} />
        <meshStandardMaterial color={SCENE.steel} metalness={0.1} roughness={0.8} />
      </mesh>
      {/* grid fins */}
      {[[1, 0], [-1, 0], [0, 1], [0, -1]].map(([sx, sz], i) => (
        <mesh key={i} position={[sx * (FIN_REACH - 1.2), FIN_AXIAL, sz * (FIN_REACH - 1.2)]} rotation={[0, i < 2 ? 0 : Math.PI / 2, 0]}>
          <boxGeometry args={[2.4, 4, 0.5]} />
          <meshStandardMaterial color={SCENE.steel} metalness={0.15} roughness={0.7} />
        </mesh>
      ))}
      {/* catch pins (the arms grab these) */}
      {[1, -1].map(s => (
        <mesh key={s} position={[0, 0, s * (RADIUS + 0.7)]}>
          <boxGeometry args={[1.4, 1.2, 1.4]} />
          <meshStandardMaterial color={SCENE.star} roughness={0.6} metalness={0.1} />
        </mesh>
      ))}
      {/* engine bells + gimballed flame */}
      <group position={[0, -BODY_LEN + PIN_FROM_TOP, 0]}>
        {[-2, 0, 2].map(x => (
          <mesh key={x} position={[x, -1.2, 0]} rotation={[Math.PI, 0, 0]}>
            <coneGeometry args={[1.1, 2.4, 16, 1, true]} />
            <meshStandardMaterial color={SCENE.steelDark} metalness={0.2} roughness={0.6} side={THREE.DoubleSide} />
          </mesh>
        ))}
        <group ref={flameRef}>
          <mesh position={[0, -12, 0]} rotation={[Math.PI, 0, 0]}>
            <coneGeometry args={[3.2, 24, 20, 1, true]} />
            <meshBasicMaterial color={SCENE.flameOuter} transparent opacity={0.5} depthWrite={false} side={THREE.DoubleSide} />
          </mesh>
          <mesh position={[0, -8, 0]} rotation={[Math.PI, 0, 0]}>
            <coneGeometry args={[1.7, 16, 16, 1, true]} />
            <meshBasicMaterial color={SCENE.flameMid} transparent opacity={0.9} depthWrite={false} side={THREE.DoubleSide} />
          </mesh>
          <mesh position={[0, -4, 0]} rotation={[Math.PI, 0, 0]}>
            <coneGeometry args={[0.9, 8, 12, 1, true]} />
            <meshBasicMaterial color={SCENE.flameCore} transparent opacity={0.95} depthWrite={false} />
          </mesh>
          <pointLight ref={flameLightRef} position={[0, -10, 0]} color={SCENE.flameMid} intensity={40} distance={90} />
        </group>
      </group>
      {/* RCS puffs: exhaust leaves the side opposite to the force it produces */}
      {thrusters.map((th, i) => {
        const big = th.force_N >= 50e3
        const len = big ? 8 : 5
        const y = th.z_m - COM_BELOW_PIN - (big ? 0 : 2.5)
        return (
          <group
            key={th.name}
            ref={el => { puffRefs.current[i] = el }}
            position={[-th.side * RADIUS, y, 0]}
            rotation={[0, 0, -th.side * Math.PI / 2]}
            visible={false}
          >
            <mesh position={[0, -len / 2, 0]}>
              <cylinderGeometry args={[0.35, big ? 2.4 : 1.6, len, 12, 1, true]} />
              <meshBasicMaterial color={SCENE.rcs} transparent opacity={0.55} depthWrite={false} side={THREE.DoubleSide} />
            </mesh>
          </group>
        )
      })}
      <Html center position={[0, PIN_FROM_TOP + 7, 0]} zIndexRange={[15, 0]} style={chip(10)}>
        <Dot color={C.pine} />{controller === 'rl' ? 'RL AUTOPILOT' : 'PID BASELINE'}
      </Html>
    </group>
  )
}

// ── Chopstick arms ──────────────────────────────────────────────────────────

function Arms({ towerX, halfW, armRefs }: {
  towerX: number; halfW: number; armRefs: React.RefObject<(THREE.Group | null)[]>
}) {
  const reach = towerX - halfW + 10
  return (
    <>
      {[1, -1].map((s, i) => (
        <group key={s} ref={el => { armRefs.current[i] = el }} position={[towerX - halfW, 0, s * (RADIUS + 1.6)]} rotation={[0, s * ARM_OPEN, 0]}>
          <mesh position={[-reach / 2, 0, 0]}>
            <boxGeometry args={[reach, 2.6, 1.4]} />
            <meshStandardMaterial color={SCENE.steelDark} metalness={0.15} roughness={0.7} />
          </mesh>
          <mesh position={[-reach + 1, 1.6, 0]}>
            <boxGeometry args={[2, 0.6, 1.6]} />
            <meshStandardMaterial color={C.pine} roughness={0.6} />
          </mesh>
        </group>
      ))}
      <mesh position={[towerX - halfW - 1, 0, 0]}>
        <boxGeometry args={[2, 4, (RADIUS + 1.6) * 2 + 2]} />
        <meshStandardMaterial color={SCENE.steelDark} metalness={0.15} roughness={0.7} />
      </mesh>
    </>
  )
}

// ── Animated content (single useFrame drives everything from the play clock) ─

const STREAKS = 70
const hash = (n: number) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s) }

function SceneContent({ result, playRef, onFinished, onObjectClick }: {
  result: LandingResult
  playRef: React.RefObject<PlayState>
  onFinished: () => void
  onObjectClick?: OnObjectClick
}) {
  const { camera } = useThree()
  const frames = result.frames
  const tower = result.scene.tower
  const lastT = frames[frames.length - 1].t

  const groupRef = useRef<THREE.Group>(null)
  const flameRef = useRef<THREE.Group>(null)
  const flameLightRef = useRef<THREE.PointLight>(null)
  const puffRefs = useRef<(THREE.Group | null)[]>([])
  const armRefs = useRef<(THREE.Group | null)[]>([])
  const trailRef = useRef<THREE.Line>(null)
  const strikeRef = useRef<THREE.Group>(null)
  const streakRef = useRef<THREE.LineSegments>(null)
  const look = useRef(new THREE.Vector3())
  const armAngle = useRef(ARM_OPEN)
  const snapCamera = useRef(true)

  const trailLine = useMemo(() => {
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(frames.flatMap(f => [f.x, f.y, 0])), 3))
    return new THREE.Line(geo, new THREE.LineBasicMaterial({ color: C.pine, transparent: true, opacity: 0.6 }))
  }, [frames])
  const streakPositions = useMemo(() => new Float32Array(STREAKS * 6), [])

  useEffect(() => { snapCamera.current = true; armAngle.current = ARM_OPEN }, [result])

  useFrame(({ clock }, delta) => {
    const p = playRef.current
    const dt = Math.min(delta, 0.1)
    if (p.t === 0) { snapCamera.current = true; armAngle.current = ARM_OPEN }
    if (!p.finished) p.t = Math.min(lastT, p.t + dt * p.speed)
    const { f, i } = sampleFrames(frames, p.t)
    const done = p.t >= lastT
    if (done && !p.finished) { p.finished = true; onFinished() }

    const g = groupRef.current
    if (g) { g.position.set(f.x, f.y, 0); g.rotation.z = -f.theta }

    const fl = flameRef.current
    if (fl) {
      const on = !done
      fl.visible = on
      fl.rotation.z = -f.gimbal
      const flick = 1 + Math.sin(clock.elapsedTime * 47) * 0.06 + Math.sin(clock.elapsedTime * 31) * 0.04
      fl.scale.set(flick, (0.35 + 0.9 * f.throttle) * flick, flick)
      if (flameLightRef.current) flameLightRef.current.intensity = on ? 20 + 50 * f.throttle : 0
    }

    const firing = done ? null : frames[i].rcs
    puffRefs.current.forEach((pf, k) => {
      if (!pf) return
      const fire = !!firing && firing[k] === 1
      pf.visible = fire
      if (fire) pf.scale.setScalar(0.85 + 0.25 * Math.abs(Math.sin(clock.elapsedTime * 25 + k)))
    })

    const target = done && result.success ? 0 : ARM_OPEN
    armAngle.current += (target - armAngle.current) * Math.min(1, dt * 3)
    armRefs.current.forEach((a, k) => { if (a) a.rotation.y = (k === 0 ? 1 : -1) * armAngle.current })

    if (trailRef.current) trailRef.current.geometry.setDrawRange(0, i + 1)

    // the physics stops at first contact; mark where the booster struck the tower
    const st = strikeRef.current
    if (st) {
      st.visible = done
      st.scale.setScalar(1 + 0.25 * Math.sin(clock.elapsedTime * 8))
    }

    // camera follows the booster, widening with altitude
    const yv = Math.max(0, f.y)
    const lx = f.x * 0.7 + 4, ly = yv * 0.85 - 18
    const dist = 125 + 0.22 * yv
    const k = snapCamera.current ? 1 : Math.min(1, dt * 3)
    snapCamera.current = false
    look.current.lerp(new THREE.Vector3(lx, ly, 0), k)
    camera.position.lerp(new THREE.Vector3(look.current.x + 28, look.current.y + 12, dist), k)
    camera.lookAt(look.current)

    // wind streaks drift with the simulated wind (exaggerated 3× so light wind is visible)
    const ls = streakRef.current
    if (ls) {
      const arr = ls.geometry.attributes.position.array as Float32Array
      const w = f.wind
      const span = 2 * dist, hgt = 1.4 * dist
      const len = Math.min(18, 1.2 * Math.abs(w))
      for (let s = 0; s < STREAKS; s++) {
        const base = hash(s) * span + clock.elapsedTime * w * 3
        const x = look.current.x - span / 2 + (((base % span) + span) % span)
        const y = look.current.y - hgt / 2 + hash(s + 99) * hgt
        const z = -30 + hash(s + 7) * 60
        arr.set([x, y, z, x - Math.sign(w) * len, y, z], s * 6)
      }
      ls.geometry.attributes.position.needsUpdate = true
      ;(ls.material as THREE.LineBasicMaterial).opacity = Math.min(0.55, Math.abs(w) / 12)
    }
  })

  return (
    <>
      <TowerSet towerX={tower.x} halfW={tower.half_width} top={tower.top} onObjectClick={onObjectClick} />
      <Arms towerX={tower.x} halfW={tower.half_width} armRefs={armRefs} />
      <Booster
        thrusters={result.scene.thrusters}
        groupRef={groupRef} flameRef={flameRef} flameLightRef={flameLightRef} puffRefs={puffRefs}
        onObjectClick={onObjectClick} controller={result.controller}
      />
      <primitive object={trailLine} ref={trailRef} />
      {result.tower_contact && (
        <group ref={strikeRef} position={[result.tower_contact.x, result.tower_contact.y, 0]} visible={false}>
          <mesh>
            <sphereGeometry args={[2.4, 20, 20]} />
            <meshBasicMaterial color={C.terracotta} transparent opacity={0.55} depthWrite={false} />
          </mesh>
          <mesh>
            <ringGeometry args={[3.2, 3.6, 40]} />
            <meshBasicMaterial color={C.terracotta} transparent opacity={0.8} side={THREE.DoubleSide} depthWrite={false} />
          </mesh>
        </group>
      )}
      <lineSegments ref={streakRef}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[streakPositions, 3]} />
        </bufferGeometry>
        <lineBasicMaterial color={SCENE.orbit} transparent opacity={0} />
      </lineSegments>
    </>
  )
}

// ── HUD (separate component so its 10 Hz re-render never touches the canvas) ─

function Hud({ result, playRef, initialSpeed, compact, onReplay, onSpeed }: {
  result: LandingResult
  playRef: React.RefObject<PlayState>
  initialSpeed: number
  compact: boolean
  onReplay: () => void
  onSpeed: (s: number) => void
}) {
  const [snap, setSnap] = useState<{ f: LandingFrame; i: number; done: boolean; speed: number }>(
    () => ({ f: result.frames[0], i: 0, done: false, speed: initialSpeed }),
  )
  useEffect(() => {
    const id = setInterval(() => {
      const p = playRef.current
      const { f, i } = sampleFrames(result.frames, p.t)
      setSnap({ f, i, done: p.finished, speed: p.speed })
    }, 100)
    return () => clearInterval(id)
  }, [result, playRef])

  const { f, i, done, speed } = snap
  const lim = result.scene.catch_limits
  const fuel0 = result.scene.fuel0_kg
  const rows: [string, string, boolean?][] = [
    ['ALTITUDE',  `${f.y.toFixed(1)} m`],
    ['V-SPEED',   `${f.vy.toFixed(1)} m/s`, f.y < 20 && f.vy < -lim.vy],
    ['OFFSET',    `${f.x.toFixed(1)} m`, f.y < 20 && Math.abs(f.x) > lim.x],
    ['H-SPEED',   `${f.vx.toFixed(2)} m/s`, f.y < 20 && Math.abs(f.vx) > lim.vx],
    ['TILT',      `${(f.theta * 180 / Math.PI).toFixed(2)}°`, Math.abs(f.theta) > lim.theta],
    ['THROTTLE',  `${Math.round(f.throttle * 100)}%`],
    ['GIMBAL',    `${(f.gimbal * 180 / Math.PI).toFixed(1)}°`],
    ['FUEL',      `${(f.fuel / 1000).toFixed(1)} / ${(fuel0 / 1000).toFixed(0)} t`],
    ['WIND',      `${f.wind >= 0 ? '→' : '←'} ${Math.abs(f.wind).toFixed(1)} m/s`],
  ]
  const rcs = done ? null : result.frames[i].rcs
  const cs = result.catch_state

  if (compact) return <CompactHud result={result} f={f} rcs={rcs} done={done} />

  return (
    <>
      <div style={{
        position: 'absolute', left: 16, bottom: 44, zIndex: 20, width: 236,
        background: C.card, border: `1px solid ${C.border}`, borderRadius: R.md,
        padding: '12px 14px', fontFamily: MONO, boxShadow: SHADOW.md,
      }}>
        <div style={{ fontSize: 9, letterSpacing: '0.14em', fontWeight: 600, color: C.pine, marginBottom: 6, paddingBottom: 6, borderBottom: `1px solid ${C.borderStrong}` }}>
          PRONG 4 · {result.controller === 'rl' ? 'RL AUTOPILOT' : 'PID BASELINE'}
        </div>
        {rows.map(([k, v, bad]) => (
          <div key={k} style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, padding: '3px 0', borderBottom: `1px solid ${C.border}` }}>
            <span style={{ color: C.muted, letterSpacing: '0.08em' }}>{k}</span>
            <span style={{ color: bad ? C.ochre : C.ink, fontWeight: bad ? 700 : 500 }}>{v}</span>
          </div>
        ))}
        <div style={{ fontSize: 8, color: C.muted, letterSpacing: '0.12em', margin: '9px 0 4px' }}>RCS FIRINGS (QAOA TABLE LOOKUP)</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 3 }}>
          {RCS_SHORT.map((n, k) => {
            const on = !!rcs && rcs[k] === 1
            return (
              <div key={n} style={{
                fontSize: 8, textAlign: 'center', padding: '2px 0', borderRadius: 3,
                border: `1px solid ${on ? C.plum : C.border}`, color: on ? C.plum : C.muted,
                background: on ? C.plumTint : C.panel, fontWeight: on ? 700 : 400,
              }}>{n}</div>
            )
          })}
        </div>
        <div style={{ fontSize: 9, color: C.muted, marginTop: 8, lineHeight: 1.45, fontFamily: SANS }}>
          Quantum is not in the control loop: firings are looked up in a table QAOA computed offline, checked cell-by-cell against brute force.
        </div>
      </div>

      <div style={{
        position: 'absolute', top: 16, left: '50%', transform: 'translateX(-50%)', zIndex: 20, display: 'flex', gap: 6, alignItems: 'center',
        background: C.card, border: `1px solid ${C.border}`, borderRadius: R.md, padding: '5px 6px 5px 12px', boxShadow: SHADOW.sm,
      }}>
        <span style={{ fontSize: 9, color: C.muted, fontFamily: MONO, letterSpacing: '0.1em', marginRight: 4, whiteSpace: 'nowrap' }}>
          T+{f.t.toFixed(1)} s · PLAYBACK
        </span>
        {[1, 2, 4].map(s => (
          <button key={s} onClick={() => onSpeed(s)} style={btn(speed === s)}>{s}×</button>
        ))}
        <button onClick={onReplay} style={btn(false)}>↺ REPLAY</button>
      </div>

      {done && (
        <div style={{
          position: 'absolute', bottom: 44, left: '50%', transform: 'translateX(-50%)', zIndex: 20,
          background: C.card, border: `1px solid ${C.border}`, borderTop: `3px solid ${result.success ? C.leaf : C.terracotta}`,
          borderRadius: R.md, padding: '10px 18px', textAlign: 'center', fontFamily: MONO,
          boxShadow: SHADOW.lg, animation: 'circuit-fadein 0.4s ease-out',
        }}>
          <div style={{ fontSize: 12, letterSpacing: '0.16em', fontWeight: 700, color: result.success ? C.leaf : C.terracotta }}>
            {result.success ? '✓ ' : '✕ '}{OUTCOME_LABEL[result.outcome]}
          </div>
          <div style={{ fontSize: 9, color: C.ink, marginTop: 5, letterSpacing: '0.04em' }}>
            {cs ? `pins at x ${cs.x.toFixed(2)} m · vx ${cs.vx.toFixed(2)} · vy ${cs.vy.toFixed(2)} m/s · tilt ${cs.theta_deg.toFixed(1)}°` : `t ${result.time.toFixed(1)} s`}
            {result.violations.length > 0 && <span style={{ color: C.ochre, fontWeight: 600 }}> · out of limits: {result.violations.join(', ')}</span>}
          </div>
          <div style={{ fontSize: 9, color: C.muted, marginTop: 3, letterSpacing: '0.04em' }}>
            {result.time.toFixed(1)} s flight · {(result.fuel_used_kg / 1000).toFixed(1)} t fuel · {result.rcs_firings} RCS firings · simulated server-side in {result.compute_ms} ms
          </div>
        </div>
      )}
    </>
  )
}

// Side-by-side layout (Mission Lab): a slim telemetry strip and a short outcome badge.
function CompactHud({ result, f, rcs, done }: { result: LandingResult; f: LandingFrame; rcs: number[] | null; done: boolean }) {
  const ok = result.success
  const cs = result.catch_state
  const cells: [string, string][] = [
    ['T+', `${f.t.toFixed(1)} s`],
    ['ALT', `${f.y.toFixed(0)} m`],
    ['VY', `${f.vy.toFixed(1)}`],
    ['X', `${f.x.toFixed(1)} m`],
    ['TILT', `${(f.theta * 180 / Math.PI).toFixed(1)}°`],
    ['FUEL', `${(f.fuel / 1000).toFixed(1)} t`],
  ]
  return (
    <>
      <div style={{
        position: 'absolute', top: 10, left: 10, right: 10, zIndex: 20, display: 'flex', flexWrap: 'wrap', gap: '4px 12px',
        alignItems: 'center', background: C.card, border: `1px solid ${C.border}`, borderRadius: R.sm,
        padding: '6px 10px', fontFamily: MONO, fontSize: 10, boxShadow: SHADOW.sm,
      }}>
        {cells.map(([k, v]) => (
          <span key={k} style={{ whiteSpace: 'nowrap' }}>
            <span style={{ color: C.muted, letterSpacing: '0.08em' }}>{k} </span><span style={{ color: C.ink, fontWeight: 500 }}>{v}</span>
          </span>
        ))}
        <span style={{ display: 'flex', gap: 2, marginLeft: 'auto' }} title="RCS firings, looked up in the offline QAOA table">
          {RCS_SHORT.map((n, k) => {
            const on = !!rcs && rcs[k] === 1
            return <span key={n} style={{ width: 7, height: 7, borderRadius: 2, boxSizing: 'border-box', background: on ? C.plum : C.sunken, border: `1px solid ${on ? C.plum : C.border}` }} />
          })}
        </span>
      </div>
      {done && (
        <div style={{
          position: 'absolute', bottom: 12, left: '50%', transform: 'translateX(-50%)', zIndex: 20, whiteSpace: 'nowrap',
          background: C.card, border: `1px solid ${C.border}`, borderTop: `3px solid ${ok ? C.leaf : C.terracotta}`, borderRadius: R.sm,
          padding: '6px 12px', fontFamily: MONO, textAlign: 'center', boxShadow: SHADOW.md,
        }}>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: '0.14em', color: ok ? C.leaf : C.terracotta }}>
            {ok ? '✓ ' : '✕ '}{OUTCOME_LABEL[result.outcome]}
          </div>
          <div style={{ fontSize: 9, color: C.ink, marginTop: 3 }}>
            {cs ? `pins ${cs.x.toFixed(2)} m off · sink ${Math.abs(cs.vy).toFixed(2)} m/s · tilt ${cs.theta_deg.toFixed(1)}°` : `ended at T+${result.time.toFixed(1)} s`}
          </div>
        </div>
      )}
    </>
  )
}

function btn(active: boolean): React.CSSProperties {
  return {
    background: active ? C.pine : 'transparent',
    border: `1px solid ${active ? C.pine : C.borderStrong}`,
    borderRadius: R.sm, cursor: 'pointer', color: active ? C.card : C.ink,
    fontFamily: MONO, fontSize: 9, fontWeight: 600, letterSpacing: '0.08em', padding: '4px 9px',
  }
}

// ── Exported scene ──────────────────────────────────────────────────────────

export default function LandingScene({ result, speed = 2, compact = false, replayToken = 0, onComplete, onObjectClick }: {
  result: LandingResult
  /** playback speed (sim seconds per wall second); the full HUD can also change it */
  speed?: number
  /** slim HUD without playback controls, for side-by-side layouts */
  compact?: boolean
  /** change this to restart playback from outside */
  replayToken?: number
  /** called once per result, when playback first reaches the final frame */
  onComplete?: (r: LandingResult) => void
  onObjectClick?: OnObjectClick
}) {
  const playRef = useRef<PlayState>({ t: 0, speed, finished: false })
  const reported = useRef<LandingResult | null>(null)
  const onCompleteRef = useRef(onComplete)
  useEffect(() => { onCompleteRef.current = onComplete }, [onComplete])
  useEffect(() => { playRef.current.t = 0; playRef.current.finished = false }, [result, replayToken])
  useEffect(() => { playRef.current.speed = speed }, [speed])

  const finished = () => {
    if (reported.current === result) return
    reported.current = result
    onCompleteRef.current?.(result)
  }

  return (
    <div style={{ position: 'absolute', inset: 0 }}>
      <Canvas
        camera={{ position: [30, 400, 230], fov: 50, near: 1, far: 3000 }}
        gl={{ antialias: true, alpha: true }}
        flat
        style={{ background: `linear-gradient(180deg, ${SCENE.skyTop} 0%, ${SCENE.skyBottom} 75%)` }}
      >
        <fog attach="fog" args={[SCENE.fog, 300, 1000]} />
        <hemisphereLight args={[SCENE.hemiSky, SCENE.hemiGround, 1.6]} />
        <ambientLight intensity={0.35} />
        <directionalLight position={[-120, 220, 160]} intensity={2.2} color={SCENE.keyLight} />
        <SceneContent result={result} playRef={playRef} onFinished={finished} onObjectClick={onObjectClick} />
      </Canvas>
      <Hud
        result={result}
        playRef={playRef}
        initialSpeed={speed}
        compact={compact}
        onReplay={() => { playRef.current.t = 0; playRef.current.finished = false }}
        onSpeed={(s) => { playRef.current.speed = s }}
      />
      {!compact && (
        <div style={{
          position: 'absolute', bottom: 14, left: '50%', transform: 'translateX(-50%)',
          fontSize: 9, letterSpacing: '0.14em', color: C.muted, fontFamily: MONO, pointerEvents: 'none', whiteSpace: 'nowrap',
          background: `${C.bg}E6`, borderRadius: 999, padding: '3px 10px',
        }}>
          PHYSICS: PYTHON ENV ON THE SERVER · REPLAYED HERE · CLICK BOOSTER OR TOWER FOR INFO
        </div>
      )}
    </div>
  )
}
