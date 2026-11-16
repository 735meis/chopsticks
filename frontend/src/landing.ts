// Client for POST /api/landing/simulate. The Python env is the single source of physics truth;
// the frontend only interpolates and draws the frames it returns.

const API = import.meta.env.VITE_API_URL ?? ''

export type LandingController = 'rl' | 'pid'
export type LandingOutcome = 'caught' | 'missed_catch' | 'tower_collision' | 'lost_control' | 'timeout'

export interface LandingFrame {
  t: number; x: number; y: number; vx: number; vy: number
  theta: number; omega: number; fuel: number
  throttle: number; gimbal: number; wind: number
  rcs: number[]
}

export interface LandingThruster { name: string; side: number; force_N: number; z_m: number }

export interface LandingSceneInfo {
  dt: number; max_time: number; fuel0_kg: number; gimbal_max_rad: number
  tower: { x: number; half_width: number; top: number }
  catch_limits: { x: number; vx: number; vy: number; theta: number; omega: number; theta_deg: number }
  thrusters: LandingThruster[]
  lab_ranges: Record<string, [number, number]>
  coordinates: string
}

export interface LandingResult {
  status: string
  scene: LandingSceneInfo
  controller: LandingController
  allocator: 'qaoa_table' | 'exact' | 'none'
  seed: number
  scenario: Record<string, number>
  outcome: LandingOutcome
  success: boolean
  violations: string[]
  time: number
  fuel_used_kg: number
  rcs_firings: number
  catch_state: { x: number; vx: number; vy: number; theta_deg: number; omega: number } | null
  /** where the booster first touched the tower (physics stops there), else null */
  tower_contact: { x: number; y: number } | null
  n_frames: number
  frame_dt: number
  frames: LandingFrame[]
  compute_ms: number
  notes: string
}

export interface LandingParams {
  controller?: LandingController
  wind?: number
  mass_factor?: number
  x_offset?: number
  gust?: number
  seed?: number
  allocator?: 'qaoa_table' | 'exact' | 'none'
  frame_stride?: number
}

export async function simulateLanding(params: LandingParams): Promise<LandingResult> {
  const res = await fetch(`${API}/api/landing/simulate`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) throw new Error(`API error ${res.status}`)
  const data: LandingResult = await res.json()
  if (!Array.isArray(data.frames) || data.frames.length < 2) throw new Error('empty landing trajectory')
  return data
}

export const OUTCOME_LABEL: Record<LandingOutcome, string> = {
  caught:          'CAUGHT BY THE CHOPSTICKS',
  missed_catch:    'MISSED THE CATCH WINDOW',
  tower_collision: 'HIT THE TOWER',
  lost_control:    'LOST CONTROL',
  timeout:         'TIMED OUT',
}

/** Linear interpolation between recorded frames; rcs/wind come from the earlier frame. */
export function sampleFrames(frames: LandingFrame[], t: number): { f: LandingFrame; i: number } {
  const last = frames.length - 1
  if (t <= frames[0].t) return { f: frames[0], i: 0 }
  if (t >= frames[last].t) return { f: frames[last], i: last }
  let lo = 0, hi = last
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (frames[mid].t <= t) lo = mid; else hi = mid
  }
  const a = frames[lo], b = frames[hi]
  const k = (t - a.t) / Math.max(1e-9, b.t - a.t)
  const mix = (p: number, q: number) => p + (q - p) * k
  return {
    i: lo,
    f: {
      ...a,
      t, x: mix(a.x, b.x), y: mix(a.y, b.y), vx: mix(a.vx, b.vx), vy: mix(a.vy, b.vy),
      theta: mix(a.theta, b.theta), omega: mix(a.omega, b.omega), fuel: mix(a.fuel, b.fuel),
      throttle: mix(a.throttle, b.throttle), gimbal: mix(a.gimbal, b.gimbal),
    },
  }
}
