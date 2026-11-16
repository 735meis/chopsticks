"""Prong 4 serving layer: booster catch simulation + the precomputed QAOA thruster table.

Numpy only at request time: the RL policy runs as a numpy MLP (ml/rl_policy.py) and the RCS
allocator is a nearest-cell lookup in quantum/artifacts/thruster_table.json. No torch and no
quantum simulation run inside a request; the quantum work happened offline when the table was built.
The Python physics in ml/landing_env.py is the single source of truth for every frame the UI draws.
"""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache

import numpy as np

from ml.landing_env import (CATCH_LIMITS, DT, FUEL0, GIMBAL_MAX, LAB_RANGES, MAX_TIME, NOMINAL, TOWER_HALF_W,
                            TOWER_TOP, TOWER_X, ExactAllocator, NoRCS, make_scenario, run_episode)
from ml.pid_controller import PIDLander
from ml.rl_policy import POLICY_PATH, RLLander
from quantum.thruster_allocation import TABLE_PATH, TableAllocator

CONTROLLERS = ("rl", "pid")
ALLOCATORS = ("qaoa_table", "exact", "none")


@lru_cache(maxsize=1)
def thruster_table() -> dict:
    return json.loads(TABLE_PATH.read_text())


@lru_cache(maxsize=1)
def _policy_weights() -> dict:
    with np.load(POLICY_PATH) as d:
        return {k: d[k] for k in d.files if k != "meta"}


@lru_cache(maxsize=1)
def policy_meta() -> dict:
    with np.load(POLICY_PATH) as d:
        return json.loads(str(d["meta"])) if "meta" in d.files else {}


def _controller(name: str):
    if name == "rl":
        return RLLander(weights=_policy_weights())
    if name == "pid":
        return PIDLander()
    raise ValueError(f"controller must be one of {CONTROLLERS}")


def _allocator(name: str):
    if name == "qaoa_table":
        return TableAllocator(thruster_table(), source="qaoa")
    if name == "exact":
        return ExactAllocator()
    if name == "none":
        return NoRCS()
    raise ValueError(f"allocator must be one of {ALLOCATORS}")


def scene() -> dict:
    """Static geometry and limits the frontend needs to draw the catch."""
    tbl = thruster_table()
    return {
        "dt": DT, "max_time": MAX_TIME, "fuel0_kg": FUEL0, "gimbal_max_rad": GIMBAL_MAX,
        "tower": {"x": TOWER_X, "half_width": TOWER_HALF_W, "top": TOWER_TOP},
        "catch_limits": {**CATCH_LIMITS, "theta_deg": round(math.degrees(CATCH_LIMITS["theta"]), 2)},
        "thrusters": tbl["thrusters"],
        "lab_ranges": LAB_RANGES,
        "coordinates": "x: m from the catch point (+ toward the tower); y: m above the chopstick arms; "
                       "theta: rad from vertical (+ leans toward +x); rcs: on/off per thruster",
    }


def simulate(controller: str = "rl", wind: float = 0.0, mass_factor: float = 1.0, x_offset: float = 20.0,
             seed: int = 0, allocator: str = "qaoa_table", gust: float | None = None,
             frame_stride: int = 1) -> dict:
    opts = {"wind": float(wind), "mass_factor": float(mass_factor), "x_offset": float(x_offset)}
    if gust is not None:
        opts["gust"] = float(gust)
    sc = make_scenario(None, opts)
    t0 = time.perf_counter()
    res = run_episode(_controller(controller), sc, int(seed), allocator=_allocator(allocator), record=True)
    sim_ms = (time.perf_counter() - t0) * 1e3
    frames = res.pop("frames")
    stride = max(1, int(frame_stride))
    if stride > 1:
        frames = frames[::stride] + ([frames[-1]] if (len(frames) - 1) % stride else [])
    return {
        "controller": controller,
        "allocator": allocator,
        "seed": int(seed),
        "scenario": sc,
        **res,
        "n_frames": len(frames),
        "frame_dt": round(DT * stride, 3),
        "frames": frames,
        "compute_ms": round(sim_ms, 1),
        "notes": ("Thruster firings come from a lookup in a table precomputed offline with QAOA and checked "
                  "against brute force; no quantum computation runs in the control loop."
                  if allocator == "qaoa_table" else None),
    }


def nominal_defaults() -> dict:
    return {k: NOMINAL[k] for k in ("wind", "mass_factor", "x_offset")}
