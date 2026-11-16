"""Starship-style booster "chopstick" catch: a 2D Gymnasium environment.

Coordinates
    x      horizontal offset from the catch point (m, + toward the tower)
    y      height of the booster's catch pins above the chopstick arms (m)
    θ      tilt from vertical (rad, + = nose leaning toward +x); ω = dθ/dt
    fuel   remaining propellant (kg)

Actions (all in [-1, 1])
    a0  main-engine throttle   -> 20 %..100 % of T_MAX (the engine never shuts down)
    a1  engine gimbal          -> ±15°
    a2  requested RCS side force, as a fraction of the 8-thruster maximum
    a3  requested RCS torque,     as a fraction of the 8-thruster maximum
    The RCS request is turned into on/off thruster firings by a pluggable allocator
    (exact 256-case search here; a precomputed table can be plugged in instead).

The episode ends when the catch pins reach the arms (y = 0). It is a catch only if, at that
moment, |x| <= 3 m, |vx| <= 2 m/s, vy >= -3 m/s, |θ| <= 6° and |ω| <= 0.15 rad/s.
Touching the tower ends the episode too: the booster's full side-view outline (70 m body,
engine bells, grid fins, tilted with θ) is checked against the tower and its lightning rod
every physics step, and the final state is bisected back to the moment of first contact.

This is a teaching simulator, not a flight model. Simplifications: rigid 2D body, inertia of
a uniform 70 m rod, fixed quadratic drag coefficients, uniform wind with Ornstein-Uhlenbeck
gusts, no propellant slosh, structural flex, grid fins or engine relight. Masses and thrust are
order-of-magnitude Super Heavy numbers (200 t dry, 30 t landing propellant, ~7 MN from three
engines), not SpaceX data.

The physics core (BoosterSim) only needs numpy, so the API can serve it without training deps.
"""
from __future__ import annotations

import math

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _EnvBase = gym.Env
except ImportError:  # serving without requirements-train.txt
    gym = spaces = None
    _EnvBase = object

# ── vehicle & world ──────────────────────────────────────────────────────────
G = 9.80665
DT = 0.1                          # control period (s)
SUBSTEPS = 2                      # physics steps per control step
MAX_TIME = 45.0                   # s

M_DRY = 200e3                     # kg (scaled by mass_factor)
FUEL0 = 40e3                      # kg of landing propellant
T_MAX = 7.0e6                     # N
THROTTLE_MIN = 0.2
ISP = 330.0                       # s, sea level
GIMBAL_MAX = math.radians(15.0)
GIMBAL_RATE = math.radians(20.0)  # rad/s actuator slew limit
THROTTLE_RATE = 1.5               # throttle fraction per second
L_ENGINE = 22.0                   # gimbal point below the centre of mass (m)
INERTIA_PER_KG = 70.0 ** 2 / 12   # uniform 70 m rod about its centre
RADIUS = 4.5                      # m
ROT_DAMP = 0.05                   # 1/s aerodynamic rotational damping

RHO = 1.225
CD_SIDE, A_SIDE = 1.2, 9.0 * 70.0
CD_AX, A_AX = 1.2, math.pi * RADIUS ** 2
Z_CP = 8.0                        # side-force centre of pressure above the centre of mass (m)
GUST_TAU = 2.0                    # s, gust correlation time

TOWER_X = 18.0                    # tower centreline (m)
TOWER_HALF_W = 3.5
TOWER_TOP = 45.0                  # tower top above the arms (m)
GROUND_Y = -75.0                  # pad level, relative to the arms (m)
ROD_H, ROD_HALF_W = 12.0, 0.4     # lightning rod on the tower top
X_LIMIT, Y_LIMIT, THETA_LIMIT = 300.0, 1200.0, math.radians(45.0)

# Side-view collision outline. The 3-D scene draws exactly these shapes, so contact in the
# physics is contact on screen. Lengths are along the body axis, measured from the catch pins.
BODY_LEN = 70.0                   # nose to aft skirt
PIN_FROM_TOP = 8.0                # pins sit 8 m below the nose
BELL_LEN = 2.4                    # engine bells below the skirt
FIN_AXIAL = 4.5                   # grid-fin centre above the pins
FIN_HALF_SPAN, FIN_HALF_H = 4.5, 2.0   # fins reach 6.5 m from the axis, 4 m tall
TOWER_BOXES = ((TOWER_X - TOWER_HALF_W, TOWER_X + TOWER_HALF_W, GROUND_Y, TOWER_TOP),
               (TOWER_X - ROD_HALF_W, TOWER_X + ROD_HALF_W, TOWER_TOP, TOWER_TOP + ROD_H))
_REACH = BODY_LEN - PIN_FROM_TOP + BELL_LEN + RADIUS     # farthest any part gets from the pins

CATCH_LIMITS = {"x": 3.0, "vx": 2.0, "vy": 3.0, "theta": math.radians(6.0), "omega": 0.15}

# ── RCS thrusters: (name, side ±1 along body +x, force N, axial position above CoM m) ──
RCS_THRUSTERS = [
    ("nose +x 60kN", +1, 60e3, +30.0), ("nose -x 60kN", -1, 60e3, +30.0),
    ("nose +x 30kN", +1, 30e3, +30.0), ("nose -x 30kN", -1, 30e3, +30.0),
    ("aft +x 60kN",  +1, 60e3, -20.0), ("aft -x 60kN",  -1, 60e3, -20.0),
    ("aft +x 30kN",  +1, 30e3, -20.0), ("aft -x 30kN",  -1, 30e3, -20.0),
]
N_RCS = len(RCS_THRUSTERS)
RCS_ISP = 250.0
RCS_FORCE = np.array([s * f for _, s, f, _ in RCS_THRUSTERS])          # N along body +x
RCS_TORQUE = np.array([s * f * z for _, s, f, z in RCS_THRUSTERS])      # N·m, + increases θ
RCS_MDOT = np.array([f / (RCS_ISP * G) for _, _, f, _ in RCS_THRUSTERS])
F_REF = float(RCS_FORCE[RCS_FORCE > 0].sum())                           # 180 kN
TAU_REF = float(RCS_TORQUE[RCS_TORQUE > 0].sum())                       # 4.5 MN·m
B_RCS = np.vstack([RCS_FORCE / F_REF, RCS_TORQUE / TAU_REF])            # 2×8, normalised
RCS_FUEL_W = np.array([f for _, _, f, _ in RCS_THRUSTERS]) / F_REF      # fuel weight per firing
RCS_LAMBDA = 0.05


class ExactAllocator:
    """argmin_x ||B x - u||² + λ·fuel·x over all 2^8 on/off patterns (brute force)."""
    name = "exact"

    def __init__(self, lam: float = RCS_LAMBDA):
        self.lam = lam
        self.patterns = ((np.arange(2 ** N_RCS)[:, None] >> np.arange(N_RCS)) & 1).astype(float)
        self.achieved = self.patterns @ B_RCS.T
        self.fuel = self.patterns @ RCS_FUEL_W

    def costs(self, u) -> np.ndarray:
        return ((self.achieved - np.asarray(u, float)) ** 2).sum(1) + self.lam * self.fuel

    def __call__(self, u) -> np.ndarray:
        return self.patterns[int(np.argmin(self.costs(u)))]


class NoRCS:
    name = "none"

    def __call__(self, u) -> np.ndarray:
        return np.zeros(N_RCS)


# ── scenarios & domain randomisation ─────────────────────────────────────────
NOMINAL = {
    "wind": 0.0, "gust": 0.5, "mass_factor": 1.0, "x_offset": 20.0, "y0": 500.0,
    "vx0": 0.0, "vy0": -65.0, "theta0_deg": 0.0, "omega0": 0.0,
    "thrust_scale": 1.0, "gimbal_bias_deg": 0.0,
}
RANDOMIZATION = {               # training distribution; covers the Mission Lab sliders
    "wind": (-20.0, 20.0), "gust": (0.0, 4.0), "mass_factor": (0.8, 1.3), "x_offset": (-80.0, 80.0),
    "y0": (450.0, 550.0), "vx0": (-5.0, 5.0), "vy0": (-75.0, -55.0), "theta0_deg": (-3.0, 3.0),
    "omega0": (-0.02, 0.02), "thrust_scale": (0.95, 1.05), "gimbal_bias_deg": (-0.5, 0.5),
}
LAB_RANGES = {"wind": (-20.0, 20.0), "mass_factor": (0.8, 1.3), "x_offset": (-80.0, 80.0)}


def make_scenario(rng: np.random.Generator, options: dict | None = None) -> dict:
    """options=None -> fully randomised. Otherwise nominal values overridden by `options`;
    pass {"randomize": True, ...} to randomise everything not given explicitly."""
    opts = dict(options or {})
    randomize = bool(opts.pop("randomize", options is None))
    unknown = set(opts) - set(NOMINAL)
    if unknown:
        raise ValueError(f"unknown scenario keys: {sorted(unknown)}")
    if randomize:
        sc = {k: float(rng.uniform(*r)) for k, r in RANDOMIZATION.items()}
    else:
        sc = dict(NOMINAL)
        if "wind" in opts and "gust" not in opts:
            sc["gust"] = 0.5 + 0.15 * abs(float(opts["wind"]))
    sc.update({k: float(v) for k, v in opts.items()})
    return sc


# ── observation encoding ─────────────────────────────────────────────────────
OBS_NAMES = ("x", "y", "vx", "vy", "theta", "omega", "fuel_frac", "mass_factor", "wind", "throttle", "gimbal")
OBS_SCALE = np.array([50.0, 500.0, 20.0, 80.0, 0.2, 0.2, 1.0, 0.25, 15.0, 0.4, GIMBAL_MAX])
OBS_OFFSET = np.array([0, 0, 0, 0, 0, 0, 0, 1.05, 0, 0.6, 0])
OBS_DIM = len(OBS_NAMES)
# sensor noise (physical units) on x, y, vx, vy, θ, ω and the tower anemometer
NOISE_STD = np.array([0.3, 0.3, 0.1, 0.1, math.radians(0.1), 0.005])
WIND_NOISE = 0.5


def decode_obs(obs) -> dict:
    v = np.asarray(obs, float) * OBS_SCALE + OBS_OFFSET
    d = dict(zip(OBS_NAMES, v.tolist()))
    d["fuel"] = d.pop("fuel_frac") * FUEL0
    return d


def catch_violations(state) -> list[str]:
    x, y, vx, vy, th, om = state
    v = []
    if abs(x) > CATCH_LIMITS["x"]:
        v.append("x")
    if abs(vx) > CATCH_LIMITS["vx"]:
        v.append("vx")
    if vy < -CATCH_LIMITS["vy"]:
        v.append("vy")
    if abs(th) > CATCH_LIMITS["theta"]:
        v.append("theta")
    if abs(om) > CATCH_LIMITS["omega"]:
        v.append("omega")
    return v


# ── booster-vs-tower geometry ────────────────────────────────────────────────
def _pt_box(px: float, py: float, b) -> float:
    return math.hypot(max(b[0] - px, 0.0, px - b[1]), max(b[2] - py, 0.0, py - b[3]))


def _pt_seg(px: float, py: float, a, b) -> float:
    ex, ey = b[0] - a[0], b[1] - a[1]
    t = min(1.0, max(0.0, ((px - a[0]) * ex + (py - a[1]) * ey) / (ex * ex + ey * ey)))
    return math.hypot(px - a[0] - t * ex, py - a[1] - t * ey)


def _seg_crosses_box(a, b, box) -> bool:
    t0, t1 = 0.0, 1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    for p, q in ((-dx, a[0] - box[0]), (dx, box[1] - a[0]), (-dy, a[1] - box[2]), (dy, box[3] - a[1])):
        if p == 0.0:
            if q < 0.0:
                return False
        elif p < 0.0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
        if t0 > t1:
            return False
    return True


def seg_box_distance(a, b, box) -> float:
    """Exact distance between segment ab and an axis-aligned box (x0, x1, y0, y1)."""
    if _seg_crosses_box(a, b, box):
        return 0.0
    corners = ((box[0], box[2]), (box[0], box[3]), (box[1], box[2]), (box[1], box[3]))
    return min(_pt_box(*a, box), _pt_box(*b, box), *(_pt_seg(cx, cy, a, b) for cx, cy in corners))


def booster_outline(x: float, y: float, th: float) -> tuple:
    """Side-view outline as capsules (end a, end b, radius): body + engine bells, grid fins."""
    ux, uy = math.sin(th), math.cos(th)              # body axis, toward the nose
    nx, ny = uy, -ux                                 # body +x
    tail = BODY_LEN - PIN_FROM_TOP + BELL_LEN
    fx, fy = x + FIN_AXIAL * ux, y + FIN_AXIAL * uy
    return (((x + PIN_FROM_TOP * ux, y + PIN_FROM_TOP * uy), (x - tail * ux, y - tail * uy), RADIUS),
            ((fx - FIN_HALF_SPAN * nx, fy - FIN_HALF_SPAN * ny), (fx + FIN_HALF_SPAN * nx, fy + FIN_HALF_SPAN * ny),
             FIN_HALF_H))


def tower_clearance(x: float, y: float, th: float) -> float:
    """Smallest gap (m) between the booster outline and the tower; <= 0 means contact."""
    if abs(x - TOWER_X) > TOWER_HALF_W + _REACH + 1.0 or y - _REACH > TOWER_TOP + ROD_H + 1.0:
        return 1e3
    return min(seg_box_distance(a, b, box) - r for a, b, r in booster_outline(x, y, th) for box in TOWER_BOXES)


def contact_point(x: float, y: float, th: float) -> tuple[float, float]:
    """Point on the tower nearest the booster outline (where the strike is drawn)."""
    best = (1e9, (TOWER_X, TOWER_TOP))
    for a, b, r in booster_outline(x, y, th):
        for k in range(41):
            px, py = a[0] + (b[0] - a[0]) * k / 40, a[1] + (b[1] - a[1]) * k / 40
            for box in TOWER_BOXES:
                d = _pt_box(px, py, box) - r
                if d < best[0]:
                    best = (d, (min(max(px, box[0]), box[1]), min(max(py, box[2]), box[3])))
    return best[1]


# ── physics core ─────────────────────────────────────────────────────────────
class BoosterSim:
    """Numpy-only booster dynamics. Python physics is the single source of truth."""

    def __init__(self, allocator=None, obs_noise: bool = True):
        self.allocator = allocator if allocator is not None else ExactAllocator()
        self.obs_noise = obs_noise
        self.rng = np.random.default_rng()

    def reset(self, rng: np.random.Generator, scenario: dict) -> np.ndarray:
        self.rng, self.sc = rng, dict(scenario)
        self.m_dry = M_DRY * self.sc["mass_factor"]
        self.fuel = FUEL0
        self.s = np.array([self.sc["x_offset"], self.sc["y0"], self.sc["vx0"], self.sc["vy0"],
                           math.radians(self.sc["theta0_deg"]), self.sc["omega0"]], float)
        self.throttle, self.gimbal, self.gust, self.t = 0.5, 0.0, 0.0, 0.0
        self.fired = np.zeros(N_RCS)
        self.rcs_firings = 0
        self.done, self.outcome, self.violations, self.catch_state = False, None, [], None
        self.contact = None
        return self.observe()

    @property
    def wind_now(self) -> float:
        return self.sc["wind"] + self.gust

    def observe(self) -> np.ndarray:
        phys = self.s.copy()
        wind = self.wind_now
        if self.obs_noise:
            phys += self.rng.normal(0.0, NOISE_STD)
            wind += self.rng.normal(0.0, WIND_NOISE)
        v = np.concatenate([phys, [self.fuel / FUEL0, self.sc["mass_factor"], wind, self.throttle, self.gimbal]])
        return np.clip((v - OBS_OFFSET) / OBS_SCALE, -10.0, 10.0)

    def step(self, action) -> np.ndarray:
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        thr_cmd = THROTTLE_MIN + (a[0] + 1.0) / 2.0 * (1.0 - THROTTLE_MIN)
        gim_cmd = a[1] * GIMBAL_MAX
        self.fired = np.asarray(self.allocator(a[2:4]), float) if self.fuel > 0 else np.zeros(N_RCS)
        self.rcs_firings += int(self.fired.sum())
        f_rcs, tau_rcs, mdot_rcs = (float(self.fired @ RCS_FORCE), float(self.fired @ RCS_TORQUE),
                                    float(self.fired @ RCS_MDOT))
        sc, h = self.sc, DT / SUBSTEPS
        bias = math.radians(sc["gimbal_bias_deg"])
        for _ in range(SUBSTEPS):
            self.throttle += float(np.clip(thr_cmd - self.throttle, -THROTTLE_RATE * h, THROTTLE_RATE * h))
            self.gimbal += float(np.clip(gim_cmd - self.gimbal, -GIMBAL_RATE * h, GIMBAL_RATE * h))
            x, y, vx, vy, th, om = self.s
            lit = self.fuel > 0
            thrust = self.throttle * T_MAX * sc["thrust_scale"] if lit else 0.0
            d = self.gimbal + bias
            m = self.m_dry + self.fuel
            st, ct = math.sin(th), math.cos(th)
            fx, fy = thrust * math.sin(th + d), thrust * math.cos(th + d)
            tau = -thrust * math.sin(d) * L_ENGINE
            if lit:
                fx, fy, tau = fx + f_rcs * ct, fy - f_rcs * st, tau + tau_rcs
            rel = self.wind_now - vx
            f_wind = 0.5 * RHO * CD_SIDE * A_SIDE * rel * abs(rel)
            fx += f_wind
            tau += f_wind * ct * Z_CP
            fy += -0.5 * RHO * CD_AX * A_AX * vy * abs(vy) - m * G
            vx += fx / m * h
            vy += fy / m * h
            om += (tau / (INERTIA_PER_KG * m) - ROT_DAMP * om) * h
            prev = self.s
            self.s = np.array([x + vx * h, y + vy * h, vx, vy, th + om * h, om])
            self.fuel = max(0.0, self.fuel - (thrust / (ISP * G) + (mdot_rcs if lit else 0.0)) * h)
            self.gust += (-self.gust / GUST_TAU * h
                          + sc["gust"] * math.sqrt(2 * h / GUST_TAU) * self.rng.standard_normal())
            self.t += h
            if self._check_events(prev, h):
                break
        if not self.done and self.t >= MAX_TIME - 1e-9:
            self._finish("timeout")
        return self.observe()

    def _check_events(self, prev: np.ndarray, h: float) -> bool:
        x, y, _, _, th, _ = self.s
        if tower_clearance(x, y, th) <= 0.0:
            lo, hi = 0.0, 1.0                                       # bisect back to first contact
            for _ in range(12):
                mid = (lo + hi) / 2
                s = prev + mid * (self.s - prev)
                lo, hi = (lo, mid) if tower_clearance(s[0], s[1], s[4]) <= 0.0 else (mid, hi)
            self.s = prev + hi * (self.s - prev)
            self.t -= (1.0 - hi) * h
            self.contact = contact_point(self.s[0], self.s[1], self.s[4])
            self._finish("tower_collision")
        elif y <= 0.0 < prev[1]:
            c = prev + prev[1] / (prev[1] - y) * (self.s - prev)   # state at the arms
            self.catch_state = c
            v = catch_violations(c)
            self._finish("caught" if not v else "missed_catch", v)
        elif abs(x) > X_LIMIT or y > Y_LIMIT or abs(th) > THETA_LIMIT:
            self._finish("lost_control")
        return self.done

    def _finish(self, outcome: str, violations: list[str] | None = None):
        self.done, self.outcome, self.violations = True, outcome, violations or []

    def summary(self) -> dict:
        c = self.catch_state
        return {
            "outcome": self.outcome, "success": self.outcome == "caught", "violations": self.violations,
            "time": round(self.t, 2), "fuel_used_kg": round(FUEL0 - self.fuel, 1),
            "rcs_firings": self.rcs_firings,
            "tower_contact": None if self.contact is None else {
                "x": round(float(self.contact[0]), 2), "y": round(float(self.contact[1]), 2)},
            "catch_state": None if c is None else {
                "x": round(float(c[0]), 3), "vx": round(float(c[2]), 3), "vy": round(float(c[3]), 3),
                "theta_deg": round(math.degrees(c[4]), 3), "omega": round(float(c[5]), 4)},
        }

    def frame(self) -> dict:
        x, y, vx, vy, th, om = (float(v) for v in self.s)
        return {"t": round(self.t, 2), "x": round(x, 3), "y": round(y, 3), "vx": round(vx, 3),
                "vy": round(vy, 3), "theta": round(th, 5), "omega": round(om, 5),
                "fuel": round(float(self.fuel), 1), "throttle": round(float(self.throttle), 4),
                "gimbal": round(float(self.gimbal), 5), "wind": round(float(self.wind_now), 3),
                "rcs": [int(b) for b in self.fired]}


def run_episode(controller, scenario: dict, seed: int, allocator=None, obs_noise: bool = True,
                record: bool = False) -> dict:
    """Fly one episode with any controller exposing reset() and act(obs) -> action."""
    sim = BoosterSim(allocator, obs_noise)
    obs = sim.reset(np.random.default_rng(seed), scenario)
    controller.reset()
    frames = [sim.frame()] if record else None
    while not sim.done:
        obs = sim.step(controller.act(obs))
        if record:
            frames.append(sim.frame())
    out = sim.summary()
    if record:
        out["frames"] = frames
    return out


# ── Gymnasium wrapper (training) ─────────────────────────────────────────────
class BoosterLandingEnv(_EnvBase):
    """Gymnasium env around BoosterSim with a shaped reward (used for RL in a later step)."""
    metadata = {"render_modes": []}

    def __init__(self, allocator=None, obs_noise: bool = True, scenario_options: dict | None = None):
        if spaces is None:
            raise ImportError("BoosterLandingEnv needs gymnasium: pip install -r requirements-train.txt")
        self.sim = BoosterSim(allocator, obs_noise)
        self.scenario_options = scenario_options
        self.observation_space = spaces.Box(-10.0, 10.0, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)

    def _potential(self) -> float:
        x, y, vx, vy, th, om = self.sim.s
        return -(100 * math.hypot(x / 50, max(y, 0.0) / 500) + 100 * math.hypot(vx / 20, vy / 80)
                 + 60 * abs(th) / 0.2 + 20 * abs(om) / 0.2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        sc = make_scenario(self.np_random, options if options is not None else self.scenario_options)
        obs = self.sim.reset(self.np_random, sc)
        self._phi = self._potential()
        return obs.astype(np.float32), {"scenario": sc}

    def step(self, action):
        fuel_before = self.sim.fuel
        obs = self.sim.step(action)
        phi = self._potential()
        reward = phi - self._phi - 0.3 * (fuel_before - self.sim.fuel) / 1000.0
        self._phi = phi
        info = {}
        if self.sim.done:
            o = self.sim.outcome
            if o == "caught":
                reward += 100.0 + 20.0 * (1 - abs(self.sim.catch_state[0]) / CATCH_LIMITS["x"])
            elif o == "missed_catch":
                reward -= 50.0 + 10.0 * len(self.sim.violations)
            else:
                reward -= 100.0
            info = self.sim.summary()
        return obs.astype(np.float32), float(reward), self.sim.done, False, info
