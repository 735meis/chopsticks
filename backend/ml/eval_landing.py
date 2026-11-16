"""Evaluate a landing controller on held-out scenarios and write a JSON report.

    python -m ml.eval_landing                    # PID baseline -> ml/artifacts/landing/pid_baseline.json
    python -m ml.eval_landing --controller rl    # trained policy -> ml/artifacts/landing/rl_eval.json
    python -m ml.eval_landing --episodes 200     # quicker

Suites (all seeds differ from the PID tuning/validation seeds):
    nominal      NOMINAL scenario, different sensor-noise/gust seeds
    lab_grid     Mission Lab slider grid: wind × mass × start offset, a few seeds per cell
    randomized   full training distribution (RANDOMIZATION), the headline success rate
    no_rcs       the randomized suite again with the RCS thrusters disabled (ablation)
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ml.landing_env import CATCH_LIMITS, LAB_RANGES, ExactAllocator, NoRCS, make_scenario, run_episode

ART = Path(__file__).resolve().parent / "artifacts" / "landing"
EVAL_SEED = 2026_0000
OUT_NAMES = {"pid": "pid_baseline.json", "rl": "rl_eval.json"}
LAB_GRID = {"wind": [-20.0, -10.0, 0.0, 10.0, 20.0], "mass_factor": [0.8, 1.05, 1.3],
            "x_offset": [-80.0, -40.0, 0.0, 40.0, 80.0]}


def make_controller(name: str):
    if name == "pid":
        from ml.pid_controller import PIDLander
        return PIDLander()
    if name == "rl":
        from ml.rl_policy import RLLander
        return RLLander()
    raise ValueError(f"unknown controller {name!r}")


def _run(job):
    name, scenario, seed, rcs = job
    return run_episode(make_controller(name), scenario, seed, allocator=ExactAllocator() if rcs else NoRCS())


def _pool_map(jobs, workers):
    if workers <= 1:
        return [_run(j) for j in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_run, jobs, chunksize=8)


def summarize(results: list[dict]) -> dict:
    n = len(results)
    ok = [r for r in results if r["success"]]
    outcomes = collections.Counter(r["outcome"] for r in results)
    violations = collections.Counter(v for r in results for v in r["violations"])
    out = {
        "episodes": n,
        "success_rate": round(len(ok) / n, 4),
        "success_ci95": _wilson(len(ok), n),
        "outcomes": dict(outcomes.most_common()),
        "catch_violations": dict(violations.most_common()),
        "fuel_used_kg_mean": round(float(np.mean([r["fuel_used_kg"] for r in results])), 1),
        "time_s_mean": round(float(np.mean([r["time"] for r in results])), 2),
    }
    if ok:
        cs = [r["catch_state"] for r in ok]
        ax = np.abs([c["x"] for c in cs])
        out["caught"] = {
            "abs_x_m_mean": round(float(ax.mean()), 3), "abs_x_m_p95": round(float(np.percentile(ax, 95)), 3),
            "vy_ms_mean": round(float(np.mean([c["vy"] for c in cs])), 3),
            "abs_vx_ms_mean": round(float(np.mean(np.abs([c["vx"] for c in cs]))), 3),
            "abs_theta_deg_mean": round(float(np.mean(np.abs([c["theta_deg"] for c in cs]))), 3),
            "fuel_used_kg_mean": round(float(np.mean([r["fuel_used_kg"] for r in ok])), 1),
            "rcs_firings_mean": round(float(np.mean([r["rcs_firings"] for r in ok])), 1),
        }
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 4), round(float(c + h), 4)]


def evaluate(name: str, episodes: int, nominal: int, lab_seeds: int, workers: int) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(EVAL_SEED)
    rand_sc = [make_scenario(rng) for _ in range(episodes)]
    nominal_sc = make_scenario(None, {})
    cells = [{"wind": w, "mass_factor": m, "x_offset": o}
             for w in LAB_GRID["wind"] for m in LAB_GRID["mass_factor"] for o in LAB_GRID["x_offset"]]

    jobs = ([(name, nominal_sc, EVAL_SEED + 100_000 + i, True) for i in range(nominal)]
            + [(name, make_scenario(None, c), EVAL_SEED + 200_000 + 100 * j + k, True)
               for j, c in enumerate(cells) for k in range(lab_seeds)]
            + [(name, sc, EVAL_SEED + 300_000 + i, True) for i, sc in enumerate(rand_sc)]
            + [(name, sc, EVAL_SEED + 300_000 + i, False) for i, sc in enumerate(rand_sc)])
    res = _pool_map(jobs, workers)
    a, b, c = nominal, nominal + len(cells) * lab_seeds, nominal + len(cells) * lab_seeds + episodes
    nom, lab, rnd, norcs = res[:a], res[a:b], res[b:c], res[c:]

    grid = []
    for j, cell in enumerate(cells):
        rs = lab[j * lab_seeds:(j + 1) * lab_seeds]
        grid.append({**cell, "success_rate": round(sum(r["success"] for r in rs) / lab_seeds, 3),
                     "outcomes": dict(collections.Counter(r["outcome"] for r in rs))})

    def by_bin(key, edges):
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [r for sc, r in zip(rand_sc, rnd) if lo <= sc[key] < hi or (hi == edges[-1] and sc[key] == hi)]
            if sel:
                rows.append({"range": [lo, hi], "episodes": len(sel),
                             "success_rate": round(sum(r["success"] for r in sel) / len(sel), 3)})
        return rows

    return {
        "controller": name,
        "catch_limits": {**CATCH_LIMITS, "theta": round(float(np.degrees(CATCH_LIMITS["theta"])), 2),
                         "units": "m, m/s, m/s (max descent), deg, rad/s"},
        "lab_ranges": LAB_RANGES,
        "seeds": {"eval_base": EVAL_SEED, "note": "disjoint from PID tuning (777..) and validation (31000..) seeds"},
        "nominal": summarize(nom),
        "lab_grid": {"seeds_per_cell": lab_seeds, **summarize(lab), "cells": grid},
        "randomized": {**summarize(rnd),
                       "by_wind": by_bin("wind", [-20, -10, -3, 3, 10, 20]),
                       "by_x_offset": by_bin("x_offset", [-80, -40, -10, 10, 40, 80]),
                       "by_mass_factor": by_bin("mass_factor", [0.8, 0.95, 1.1, 1.3])},
        "no_rcs": summarize(norcs),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="pid", choices=sorted(OUT_NAMES))
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--nominal", type=int, default=50)
    ap.add_argument("--lab-seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() - 1)))
    args = ap.parse_args()

    rep = evaluate(args.controller, args.episodes, args.nominal, args.lab_seeds, args.workers)
    ART.mkdir(parents=True, exist_ok=True)
    out = ART / OUT_NAMES[args.controller]
    out.write_text(json.dumps(rep, indent=1))

    def line(tag, s):
        lo, hi = s["success_ci95"]
        print(f"{tag:<11} success {s['success_rate']:.1%} (95% CI {lo:.1%}–{hi:.1%}) n={s['episodes']}  "
              f"fuel {s['fuel_used_kg_mean'] / 1000:.1f} t  outcomes {s['outcomes']}")
    print(f"controller={args.controller}  ({rep['wall_time_s']} s)")
    for k in ("nominal", "lab_grid", "randomized", "no_rcs"):
        line(k, rep[k])
    if "caught" in rep["randomized"]:
        print("caught (randomized):", rep["randomized"]["caught"])
    print("violations (randomized):", rep["randomized"]["catch_violations"])
    worst = sorted(rep["lab_grid"]["cells"], key=lambda c: c["success_rate"])[:5]
    print("hardest lab cells:", [(c["wind"], c["mass_factor"], c["x_offset"], c["success_rate"]) for c in worst])
    other = ART / OUT_NAMES["pid"]
    if args.controller != "pid" and other.exists():
        base = json.loads(other.read_text())
        print("vs PID:", {k: f"{rep[k]['success_rate']:.1%} vs {base[k]['success_rate']:.1%}"
                          for k in ("nominal", "lab_grid", "randomized", "no_rcs")})
    print("wrote", out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out)


if __name__ == "__main__":
    main()
