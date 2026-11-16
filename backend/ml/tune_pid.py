"""Gain tuning for the PID baseline (ml/pid_controller.py) by random search + local refinement.

The baseline deserves a fair tune: the RL policy is compared against it, so a badly tuned PID
would flatter the RL numbers.

    tuning set      240 scenarios, rng/episode seeds 777..: full randomisation, hard corners
                    (strong wind + big offset + heavy booster) and Mission-Lab-style scenarios
    validation set  300 scenarios, seeds 31000..: same mix, used only to pick among the finalists
    evaluation      eval_landing.py, seeds 2026_0000.. (never seen here)

    python -m ml.tune_pid [--candidates 160] [--refine 80]
The chosen gains are written to artifacts/landing/pid_tuning.json; copy them into DEFAULTS.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from ml.landing_env import LAB_RANGES, make_scenario, run_episode
from ml.pid_controller import DEFAULTS, PIDLander

OUT = Path(__file__).resolve().parent / "artifacts" / "landing" / "pid_tuning.json"
TUNE_SEED, VAL_SEED = 777, 31_000

# (low, high, log-scale) search box per gain
SPACE = {
    "a_brake": (2.5, 6.0, False), "vy_touch": (1.0, 2.5, False), "gate_margin": (3.0, 15.0, False),
    "cone": (0.0, 2.0, False), "settle_x": (1.0, 4.0, False), "settle_vx": (0.5, 2.5, False),
    "settle_th_deg": (1.0, 6.0, False), "ay_min": (4.0, 9.0, False), "tilt_final_deg": (2.0, 8.0, False),
    "commit_band": (5.0, 80.0, False),
    "k_x": (0.1, 0.6, True), "a_lat": (0.5, 2.5, True), "vx_max": (6.0, 16.0, False),
    "x_aim": (-2.0, 0.5, False), "k_vx": (0.2, 1.2, True), "ki_vx": (0.0, 0.3, False),
    "k_vy": (0.6, 3.0, True), "ki_vy": (0.0, 0.6, False), "tilt_max_deg": (8.0, 18.0, False),
    "k_th": (1.0, 6.0, True), "k_om": (1.5, 8.0, True), "rcs_alt": (20.0, 150.0, False),
    "rcs_share": (0.3, 1.0, False), "tail_margin": (0.5, 4.0, False), "lookahead": (0.5, 3.0, False),
    "x_lead": (0.0, 2.5, False), "x_wind": (0.0, 2.5, False), "boost": (0.0, 5.0, False),
}
assert set(SPACE) == set(DEFAULTS), set(SPACE) ^ set(DEFAULTS)


def scenario_set(seed: int, n_rand: int, n_hard: int, n_lab: int) -> list[tuple[dict, int]]:
    rng = np.random.default_rng(seed)
    out = [make_scenario(rng) for _ in range(n_rand)]
    for _ in range(n_hard):
        out.append(make_scenario(rng, {
            "randomize": True, "wind": rng.choice([-1.0, 1.0]) * rng.uniform(12, 20),
            "x_offset": rng.choice([-1.0, 1.0]) * rng.uniform(50, 80), "mass_factor": rng.uniform(1.0, 1.3)}))
    for _ in range(n_lab):
        out.append(make_scenario(rng, {k: float(rng.uniform(*r)) for k, r in LAB_RANGES.items()}))
    return [(sc, seed + i) for i, sc in enumerate(out)]


def _job(args):
    gains, chunk = args
    res = []
    for sc, seed in chunk:
        r = run_episode(PIDLander(**gains), sc, seed)
        res.append((r["outcome"] == "caught", r["fuel_used_kg"]))
    return res


def evaluate(pool, cands: list[dict], scen: list, n_chunks: int) -> list[dict]:
    k = math.ceil(len(scen) / n_chunks)
    chunks = [scen[i:i + k] for i in range(0, len(scen), k)]
    out = pool.map(_job, [(g, c) for g in cands for c in chunks], chunksize=1)
    scores = []
    for i, g in enumerate(cands):
        rows = [r for part in out[i * len(chunks):(i + 1) * len(chunks)] for r in part]
        ok = np.array([r[0] for r in rows])
        fuel = float(np.mean([r[1] for r in rows if r[0]])) if ok.any() else 1e9
        scores.append({"gains": g, "success": float(ok.mean()), "fuel": fuel})
    return scores


def sample(rng, centre: dict | None, sigma: float) -> dict:
    g = {}
    for k, (lo, hi, log) in SPACE.items():
        if centre is None:
            v = math.exp(rng.uniform(math.log(lo), math.log(hi))) if log else rng.uniform(lo, hi)
        elif log:
            v = centre[k] * math.exp(rng.normal(0, sigma))
        else:
            v = centre[k] + rng.normal(0, sigma) * (hi - lo) / 2
        g[k] = round(float(np.clip(v, lo, hi)), 3)
    return g


def key(s):
    return (s["success"], -s["fuel"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, default=160)
    ap.add_argument("--refine", type=int, default=80)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(TUNE_SEED)
    tune = scenario_set(TUNE_SEED, 120, 80, 40)
    val = scenario_set(VAL_SEED, 150, 100, 50)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        cands = [dict(DEFAULTS)] + [sample(rng, None, 0) for _ in range(a.candidates)]
        scored = evaluate(pool, cands, tune, a.workers)
        print(f"random search: best {max(scored, key=key)['success']:.1%} ({time.time() - t0:.0f}s)", flush=True)
        for rnd in range(4):
            top = sorted(scored, key=key, reverse=True)[:5]
            sigma = 0.25 / (rnd + 1)
            new = [sample(rng, top[i % len(top)]["gains"], sigma) for i in range(a.refine // 4)]
            scored += evaluate(pool, new, tune, a.workers)
            print(f"refine {rnd}: best {max(scored, key=key)['success']:.1%} ({time.time() - t0:.0f}s)", flush=True)
        finalists = sorted(scored, key=key, reverse=True)[:6]
        checked = evaluate(pool, [f["gains"] for f in finalists], val, a.workers)
    for f, v in zip(finalists, checked):
        f["val_success"], f["val_fuel"] = v["success"], v["fuel"]
        print(f"  tune {f['success']:.1%}  val {v['success']:.1%}  fuel {v['fuel']:.0f} kg")
    best = max(finalists, key=lambda f: (f["val_success"], -f["val_fuel"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "method": "random search + 4 rounds of local refinement; finalists re-checked on a separate validation set",
        "tuning_set": {"seed": TUNE_SEED, "n": len(tune), "mix": "120 randomized, 80 hard corners, 40 lab-style"},
        "validation_set": {"seed": VAL_SEED, "n": len(val), "mix": "150 randomized, 100 hard corners, 50 lab-style"},
        "candidates_evaluated": len(scored),
        "chosen": {"gains": best["gains"], "tune_success": best["success"], "val_success": best["val_success"],
                   "val_fuel_kg": round(best["val_fuel"], 1)},
        "finalists": [{k: f[k] for k in ("success", "val_success", "val_fuel")} for f in finalists],
        "search_space": {k: [lo, hi] for k, (lo, hi, _) in SPACE.items()},
    }, indent=2))
    print("chosen gains:", json.dumps(best["gains"]))
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
