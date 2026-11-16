"""Classical baseline for the booster catch: a cascaded PID controller with feedforward.

It sees exactly what the RL policy sees (the noisy observation vector) and outputs the same
4 actions. Structure:
    vertical   braking profile vy_ref = -sqrt(2·a·(y - floor)). The floor is a "gate" altitude
               above which no part of the 70 m booster can touch the tower or its lightning rod;
               the booster stays above it until its lateral position and speed have settled over
               the catch point, then commits (latched) to the final descent to the arms.
               PI on vy + gravity, profile and drag feedforward -> thrust magnitude
    lateral    P on x -> vx_ref (limited by altitude and by stopping distance), PI on vx +
               wind-drag feedforward -> ax
    attitude   point the thrust vector at atan2(ax, ay); PD on θ -> gimbal, overflow torque
               and side-force trim go to the RCS allocator
    commit     the decision to descend below the gate is taken just above it, and latched
    tower      while the tail is alongside the tower, leaning away from it is capped so the
               engines (64 m below the pins) cannot swing into the lattice; the side force the
               cap removes is handed to the RCS thrusters instead
Gains: random search (ml/tune_pid.py) on 160 "tuning" scenarios (rng seeds 777.., randomized plus
oversampled hard corners), top candidates re-checked on 300 separate "validation" scenarios (seeds
31000..). The evaluation set in eval_landing.py uses different seeds again.
"""
from __future__ import annotations

import math

import numpy as np

from ml.landing_env import (A_AX, A_SIDE, BELL_LEN, BODY_LEN, CD_AX, CD_SIDE, DT, F_REF, G, GIMBAL_MAX,
                            INERTIA_PER_KG, L_ENGINE, M_DRY, PIN_FROM_TOP, RADIUS, RHO, ROD_H, T_MAX, TAU_REF,
                            THROTTLE_MIN, TOWER_HALF_W, TOWER_TOP, TOWER_X, Z_CP, decode_obs)

TAIL = BODY_LEN - PIN_FROM_TOP + BELL_LEN          # pins -> bottom of the engine bells
# Wind acts Z_CP above the centre of mass; the gimbal that holds attitude against it sits L_ENGINE below,
# so its counter-torque adds a side push in the wind's direction of Z_CP/L_ENGINE times the wind force.
WIND_FF = 1.0 + Z_CP / L_ENGINE
FACE = TOWER_X - TOWER_HALF_W                      # near face of the tower
TAIL_ALONGSIDE = TOWER_TOP + ROD_H + TAIL + RADIUS  # below this pin height the tail is beside the tower

DEFAULTS = {
    "a_brake": 3.153, "vy_touch": 1.19, "gate_margin": 11.717, "cone": 0.045, "settle_x": 3.695,
    "settle_vx": 1.024, "settle_th_deg": 3.327, "ay_min": 6.983, "tilt_final_deg": 4.093,
    "commit_band": 38.796, "k_x": 0.238, "a_lat": 1.011, "vx_max": 15.743, "x_aim": 0.193, "k_vx": 0.539,
    "ki_vx": 0.039, "k_vy": 1.734, "ki_vy": 0.134, "tilt_max_deg": 16.54, "k_th": 2.268, "k_om": 3.461,
    "rcs_alt": 148.807, "rcs_share": 0.316, "tail_margin": 0.5, "lookahead": 0.673, "x_lead": 0.414,
    "x_wind": 1.424, "boost": 0.907,
}


class PIDLander:
    name = "pid"

    def __init__(self, **gains):
        unknown = set(gains) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown PID gains: {sorted(unknown)}")
        g = {**DEFAULTS, **gains}
        self.gains = g
        self.a_brake, self.vy_touch, self.cone = g["a_brake"], g["vy_touch"], g["cone"]
        self.gate = TAIL_ALONGSIDE + g["gate_margin"]
        self.settle_x, self.settle_vx = g["settle_x"], g["settle_vx"]
        self.settle_th = math.radians(g["settle_th_deg"])
        self.ay_min, self.tilt_final = g["ay_min"], math.radians(g["tilt_final_deg"])
        self.commit_band = g["commit_band"]
        self.a_lat, self.x_aim = g["a_lat"], g["x_aim"]
        self.k_x, self.vx_max, self.k_vx, self.ki_vx = g["k_x"], g["vx_max"], g["k_vx"], g["ki_vx"]
        self.k_vy, self.ki_vy = g["k_vy"], g["ki_vy"]
        self.tilt_max = math.radians(g["tilt_max_deg"])
        self.k_th, self.k_om = g["k_th"], g["k_om"]
        self.rcs_alt, self.rcs_share, self.tail_margin = g["rcs_alt"], g["rcs_share"], g["tail_margin"]
        self.lookahead, self.x_lead = g["lookahead"], g["x_lead"]
        self.x_wind, self.boost = g["x_wind"], g["boost"]
        self.reset()

    def reset(self):
        self.i_vy = 0.0
        self.i_vx = 0.0
        self.committed = False
        self.wind_f = None

    def act(self, obs) -> np.ndarray:
        s = decode_obs(obs)
        x, y, vx, vy, th, om = s["x"], s["y"], s["vx"], s["vy"], s["theta"], s["omega"]
        m = M_DRY * s["mass_factor"] + s["fuel"]

        # vertical: brake along sqrt(2·a·h) toward a floor. Until the lateral approach has settled
        # over the catch point the floor is the "gate" (no part of the booster can reach the tower
        # or its rod from above it); once settled the commitment is latched and the floor drops to
        # the arms.
        # aim the pins away from the tower in proportion to the (filtered) tower-ward wind, within the
        # catch tolerance, so a gust has room to push before any part reaches the tower
        self.wind_f = s["wind"] if self.wind_f is None else self.wind_f + (s["wind"] - self.wind_f) * DT / 2.0
        dx = x - (self.x_aim - self.x_wind * float(np.clip(self.wind_f / 20.0, 0.0, 1.0)))
        if (not self.committed and y < self.gate + self.commit_band and abs(dx) < self.settle_x
                and abs(vx) < self.settle_vx and abs(th) < self.settle_th):
            self.committed = True
        floor = (0.0 if self.committed else self.gate) + self.cone * max(abs(dx) - 1.0, 0.0)
        h = y - floor
        v_prof = math.sqrt(2 * self.a_brake * max(h, 0.0))
        if h >= 0.0:
            vy_ref = -max(self.vy_touch, v_prof) if self.committed else -v_prof
        else:
            vy_ref = min(2.0, -0.5 * h)                                  # below the floor: climb back
        on_profile = h > 0.0 and v_prof > self.vy_touch
        e_vy = vy_ref - vy
        self.i_vy = float(np.clip(self.i_vy + e_vy * DT, -10, 10))
        drag_up = 0.5 * RHO * CD_AX * A_AX * vy * abs(vy) / m          # thrust saved/needed vs drag
        ay = G + self.k_vy * e_vy + self.ki_vy * self.i_vy + (self.a_brake if on_profile else 0.0) + drag_up
        ay = max(ay, self.ay_min)        # engines only push; a floor on thrust keeps gimbal authority

        # lateral: position -> velocity -> acceleration
        vx_lim = float(np.clip(0.04 * y + 1.0, 1.0, self.vx_max))
        vx_lim = min(vx_lim, math.sqrt(2 * self.a_lat * abs(dx)) + 0.3)       # can still stop in time
        vx_ref = float(np.clip(-self.k_x * dx, -vx_lim, vx_lim))
        e_vx = vx_ref - vx
        self.i_vx = float(np.clip(self.i_vx + e_vx * DT, -5, 5))
        rel = s["wind"] - vx
        wind_acc = WIND_FF * 0.5 * RHO * CD_SIDE * A_SIDE * rel * abs(rel) / m
        ax = self.k_vx * e_vx + self.ki_vx * self.i_vx - wind_acc

        # tail clearance: leaning away from the tower (θ < 0) swings the engines toward it. The cap
        # starts before the tail is alongside (lookahead on vy) and uses the predicted x.
        lo = -(self.tilt_final if self.committed else self.tilt_max)
        tail_capped = False
        if y - self.lookahead * max(-vy, 0.0) < TAIL_ALONGSIDE and x < TOWER_X:
            xp = x + self.x_lead * max(vx, 0.0)
            room = (FACE - RADIUS - self.tail_margin - xp) / TAIL
            cap = -math.asin(float(np.clip(room, 0.0, 1.0)))
            tail_capped = cap > lo
            lo = max(lo, cap)

        # RCS takes the side force near the arms, and whatever the tilt cap removes
        use_rcs = self.committed or y < self.rcs_alt
        ax_rcs = float(np.clip(self.rcs_share * ax, -F_REF / m, F_REF / m)) if use_rcs else 0.0
        ax_tilt = ax - ax_rcs
        phi_raw = math.atan2(ax_tilt, ay)
        phi = float(np.clip(phi_raw, lo, self.tilt_max))
        if phi != phi_raw:
            if tail_capped and phi_raw < lo < 0.0:
                # tail cap binding: more thrust at the allowed tilt buys back side force
                short = ax - ay * math.tan(lo) + F_REF / m
                if short < 0.0:
                    ay = min(ay + short / math.tan(lo), max(ay, G + self.boost))
            ax_tilt = ay * math.tan(phi)
            ax_rcs = float(np.clip(ax - ax_tilt, -F_REF / m, F_REF / m))
        thrust = m * math.hypot(ax_tilt, ay)
        throttle = float(np.clip(thrust / T_MAX, THROTTLE_MIN, 1.0))

        # attitude: PD on θ; gimbal provides torque, overflow goes to RCS
        alpha = self.k_th * (phi - th) - self.k_om * om
        inertia = INERTIA_PER_KG * m
        t_now = throttle * T_MAX
        alpha_g_max = t_now * L_ENGINE * math.sin(GIMBAL_MAX) / inertia
        alpha_g = float(np.clip(alpha, -alpha_g_max, alpha_g_max))
        gimbal = -math.asin(float(np.clip(alpha_g * inertia / (t_now * L_ENGINE), -1, 1)))
        tau_rcs = (alpha - alpha_g) * inertia

        return np.array([
            (throttle - THROTTLE_MIN) / (1 - THROTTLE_MIN) * 2 - 1,
            float(np.clip(gimbal / GIMBAL_MAX, -1, 1)),
            float(np.clip(m * ax_rcs / F_REF, -1, 1)),
            float(np.clip(tau_rcs / TAU_REF, -1, 1)),
        ])
