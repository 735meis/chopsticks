"""
Benchmark the Prong 3 router: QAOA corridor choice vs. the exact brute-force optimum.

Runs the scripted demo scenario plus random hazard fields, and also reports a classical
"random guessing" baseline that draws the same number of uniform samples (1,024) as QAOA.

    cd backend && .venv/bin/python -m quantum.route_benchmark [--n 50]

Writes quantum/artifacts/route_benchmark.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

import prong3_router as pr

OUT = Path(__file__).resolve().parent / "artifacts" / "route_benchmark.json"
DEMO = {
    "name": "demo (3 scripted blockers + 5 field hazards)",
    "start": {"x": 10, "y": 50}, "target": {"x": 90, "y": 85},
    "hazards": [{"x": 34, "y": 61, "threat_weight": 9}, {"x": 50, "y": 68, "threat_weight": 9},
                {"x": 66, "y": 75, "threat_weight": 9}, {"x": 40, "y": 30, "threat_weight": 5},
                {"x": 70, "y": 55, "threat_weight": 2}, {"x": 25, "y": 80, "threat_weight": 5},
                {"x": 80, "y": 30, "threat_weight": 2}, {"x": 55, "y": 92, "threat_weight": 2}],
}


def random_scenario(rng: np.random.Generator, idx: int) -> dict:
    start = {"x": float(rng.uniform(5, 20)), "y": float(rng.uniform(20, 80))}
    target = {"x": float(rng.uniform(80, 95)), "y": float(rng.uniform(15, 90))}
    hazards = []
    for t in (0.3, 0.5, 0.7):  # obstacles near the direct line, like the demo
        if rng.random() < 0.7:
            hazards.append({"x": start["x"] + t * (target["x"] - start["x"]) + float(rng.normal(0, 4)),
                            "y": start["y"] + t * (target["y"] - start["y"]) + float(rng.normal(0, 4)),
                            "threat_weight": int(rng.choice([5, 9]))})
    for _ in range(int(rng.integers(5, 13))):
        hazards.append({"x": float(rng.uniform(5, 95)), "y": float(rng.uniform(5, 95)),
                        "threat_weight": int(rng.choice([2, 5, 9]))})
    return {"name": f"random-{idx}", "start": start, "target": target, "hazards": hazards}


def random_sampling_hits(energies: np.ndarray, best_bits: int, rng, shots: int = pr.SHOTS) -> tuple[bool, bool]:
    """Classical baseline: draw `shots` uniform bitstrings, keep the best valid corridor."""
    samples = rng.integers(0, len(energies), size=shots)
    valid = [int(b) for b in samples if pr.decode(int(b)) is not None]
    if not valid:
        return False, False
    best = min(valid, key=lambda b: energies[b])
    return True, bool(np.isclose(energies[best], energies[best_bits], atol=1e-6))


def run(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    scenarios = [DEMO] + [random_scenario(rng, i) for i in range(n)]
    rows = []
    for sc in scenarios:
        t0 = time.perf_counter()
        r = pr.plan_route(sc["start"], sc["target"], sc["hazards"])
        _, lin, quad, _, qubo, _ = pr.build_problem(sc["start"], sc["target"], sc["hazards"])
        exact = pr.solve_exact(qubo, lin, quad)
        corridor_costs = sorted(pr.corridor_cost(c, lin, quad) for c in
                                itertools.product(range(pr.N_LANES), repeat=pr.N_STAGES))
        q, a = r["quantum"], r["agreement"]
        rank = 1 + sum(c < q["cost"] - 1e-9 for c in corridor_costs)
        found_valid, rand_hit = random_sampling_hits(exact["energies"], exact["best_bits"], rng)
        direct = [sc["start"], sc["target"]]
        rows.append({
            "scenario": sc["name"], "hazards": len(sc["hazards"]),
            "optimal": a["optimal"], "same_corridor": a["same_corridor"], "cost_gap": a["cost_gap"], "relative_gap": a["relative_gap"],
            "qaoa_rank_of_corridors": rank, "tied_optima": a["optimal_corridors"], "p_optimal": q["p_optimal"],
            "p_optimal_uniform": q["p_optimal_uniform"], "amplification": q["amplification"],
            "p_valid_corridor": q["p_valid_corridor"], "iterations": q["iterations"],
            "qaoa_seconds": q["seconds"], "exact_seconds": r["classical_exact"]["seconds"],
            "random_1024_found_valid": found_valid, "random_1024_found_optimum": rand_hit,
            "min_clearance_route": r["connection"]["min_clearance"],
            "min_clearance_direct": pr.min_clearance(direct, sc["hazards"]),
            "legs_without_clear_path": r["connection"]["legs_without_clear_path"],
            "keep_out_violations": r["connection"]["keep_out_violations"],
            "hazards_at_endpoints": r["connection"]["hazards_at_endpoints"],
            "wall_seconds": round(time.perf_counter() - t0, 3),
        })
        print(f'{sc["name"]:<46} optimal={a["optimal"]!s:<5} gap={a["cost_gap"]:<7} '
              f'p_opt={q["p_optimal"]:.4f} (x{q["amplification"]}) qaoa={q["seconds"]}s '
              f'clear={rows[-1]["min_clearance_route"]} vs direct {rows[-1]["min_clearance_direct"]}')

    rand_rows = rows[1:]
    f = lambda key, rs=rows: [r[key] for r in rs]
    summary = {
        "scenarios": len(rows), "random_scenarios": len(rand_rows), "seed": seed,
        "qubits": pr.N_QUBITS, "qaoa_reps": pr.QAOA_REPS, "shots": pr.SHOTS,
        "qaoa_match_rate": round(float(np.mean(f("optimal"))), 4),
        "qaoa_identical_lanes_rate": round(float(np.mean(f("same_corridor"))), 4),
        "scenarios_with_tied_optima": int(sum(r["tied_optima"] > 1 for r in rows)),
        "mean_cost_gap": round(float(np.mean(f("cost_gap"))), 5),
        "mean_relative_gap": round(float(np.mean(f("relative_gap"))), 5),
        "max_relative_gap": round(float(np.max(f("relative_gap"))), 5),
        "median_p_optimal": round(float(np.median(f("p_optimal"))), 5),
        "median_p_optimal_uniform": round(float(np.median(f("p_optimal_uniform"))), 6),
        "median_amplification": round(float(np.median(f("amplification"))), 1),
        "median_p_valid_corridor": round(float(np.median(f("p_valid_corridor"))), 4),
        "p_valid_uniform": round(pr.N_LANES ** pr.N_STAGES / 2 ** pr.N_QUBITS, 4),
        "random_sampling_1024_match_rate": round(float(np.mean(f("random_1024_found_optimum"))), 4),
        "median_qaoa_seconds": round(float(np.median(f("qaoa_seconds"))), 3),
        "median_exact_seconds": round(float(np.median(f("exact_seconds"))), 5),
        "median_iterations": int(np.median(f("iterations"))),
        "legs_without_clear_path_total": int(np.sum(f("legs_without_clear_path"))),
        "keep_out_violations_total": int(np.sum(f("keep_out_violations"))),
        "min_min_clearance_route": round(float(np.min([v for v in f("min_clearance_route") if v is not None])), 2),
        "median_min_clearance_route": round(float(np.median([v for v in f("min_clearance_route") if v is not None])), 2),
        "median_min_clearance_direct": round(float(np.median([v for v in f("min_clearance_direct") if v is not None])), 2),
        "honest_note": ("Exact Statevector simulation of a 12-qubit QAOA. The exact brute-force solver is "
                        "faster at this size and dynamic programming solves this chain exactly; the "
                        "benchmark shows the quantum formulation agrees with the exact optimum, not a speed-up."),
    }
    return {"summary": summary, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="number of random scenarios (plus the demo one)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    out = run(args.n, args.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    print(f"wrote {OUT.relative_to(Path.cwd()) if OUT.is_relative_to(Path.cwd()) else OUT}")


if __name__ == "__main__":
    main()
