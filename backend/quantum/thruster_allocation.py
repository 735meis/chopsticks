"""RCS thruster allocation as a QUBO, solved offline with QAOA and checked against brute force.

The booster has 8 on/off RCS thrusters (ml/landing_env.py). For a commanded normalised
(side force, torque) u, pick firings x ∈ {0,1}^8 minimising

    ||B x − u||² + λ · wᵀx          B: 2×8 firing -> (force, torque),  w: fuel per firing

With x_i² = x_i this is a QUBO: linear_i = (BᵀB)_ii − 2(Bᵀu)_i + λw_i, quadratic_ij = 2(BᵀB)_ij.

Honesty notes
- 2^8 = 256 patterns: brute force takes microseconds, QAOA (simulated) takes ~0.1-1 s. Quantum
  gives no speed-up here; this is the same QUBO formulation that a larger thruster set would need.
- "Match" = the lowest-cost pattern among the sampled shots equals the exact optimum. With 256
  patterns, enough uniform random guesses also find it, so shot_budget_match_rate reports both.
- QAOA runs OFFLINE over a grid of commands. Every cell is compared with the exact optimum and the
  result is frozen into artifacts/thruster_table.json. At runtime the controller does a nearest-cell
  table lookup (TableAllocator, numpy only): no quantum computer in the real-time control loop.

    python -m quantum.thruster_allocation               # 17×17 grid, closed-loop check -> artifacts/
    python -m quantum.thruster_allocation --grid 9      # quicker
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ml.landing_env import B_RCS, N_RCS, RCS_FUEL_W, RCS_LAMBDA, RCS_THRUSTERS, ExactAllocator

ART = Path(__file__).resolve().parent / "artifacts"
TABLE_PATH = ART / "thruster_table.json"
QAOA_REPS = 2
SHOTS = 1024
COBYLA_MAXITER = 150
SEED = 7


def qubo_terms(u, lam: float = RCS_LAMBDA):
    """(constant, linear[8], quadratic[8,8] upper-triangular) of ||Bx − u||² + λ wᵀx."""
    u = np.asarray(u, float)
    G = B_RCS.T @ B_RCS
    lin = np.diag(G) - 2 * B_RCS.T @ u + lam * RCS_FUEL_W
    quad = np.triu(2 * G, k=1)
    return float(u @ u), lin, quad


def build_qubo(u, lam: float = RCS_LAMBDA):
    from qiskit_optimization import QuadraticProgram
    const, lin, quad = qubo_terms(u, lam)
    qp = QuadraticProgram("rcs_allocation")
    for i in range(N_RCS):
        qp.binary_var(f"x{i}")
    qp.minimize(constant=const, linear=lin.tolist(),
                quadratic={(f"x{i}", f"x{j}"): float(quad[i, j]) for i in range(N_RCS) for j in range(i + 1, N_RCS)
                           if quad[i, j] != 0.0})
    return qp


def qubo_energies(qp) -> np.ndarray:
    """Objective of every bitstring b (x_j = bit j of b, Qiskit little-endian)."""
    b = np.arange(2 ** N_RCS)
    X = ((b[:, None] >> np.arange(N_RCS)) & 1).astype(float)
    Q = qp.objective.quadratic.to_array()
    return qp.objective.constant + X @ qp.objective.linear.to_array() + np.einsum("bi,ij,bj->b", X, Q, X)


def qaoa_circuit(u, lam: float = RCS_LAMBDA, reps: int = QAOA_REPS):
    """Unbound QAOA ansatz for command u -> (qp, circuit, betas, gammas, scale). Cost Hamiltonian is scaled to max |coeff| = 1."""
    from qiskit.circuit.library import qaoa_ansatz
    qp = build_qubo(u, lam)
    op, _ = qp.to_ising()
    scale = float(np.max(np.abs(op.coeffs)))
    circuit = qaoa_ansatz(op / scale, reps=reps).decompose(reps=3)
    params = list(circuit.parameters)                  # β[0..p-1], γ[0..p-1]
    return qp, circuit, params[:reps], params[reps:], scale


def bind_angles(circuit, betas, gammas, theta):
    reps = len(betas)
    return circuit.assign_parameters(dict(zip(betas, theta[:reps])) | dict(zip(gammas, theta[reps:])))


def solve_cell(job) -> dict:
    """QAOA (p=QAOA_REPS) for one command u + exact brute-force reference."""
    from qiskit import transpile
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2
    from scipy.optimize import minimize

    idx, u, lam, reps, shots = job
    exact = ExactAllocator(lam)
    t0 = time.perf_counter()
    E = exact.costs(u)
    best_exact = int(np.argmin(E))
    exact_s = time.perf_counter() - t0
    n_opt = int(np.sum(E - E[best_exact] < 1e-9))

    t0 = time.perf_counter()
    qp, circuit, betas, gammas, scale = qaoa_circuit(u, lam, reps)
    E_qp = qubo_energies(qp)
    assert np.allclose(E_qp, E), "QUBO expansion disagrees with the allocation cost"
    E_norm = (E - E.min()) / scale

    def bind(theta):
        return bind_angles(circuit, betas, gammas, theta)

    nfev = 0

    def objective(theta):
        nonlocal nfev
        nfev += 1
        return float(Statevector(bind(theta)).probabilities() @ E_norm)

    ramp = (np.arange(reps) + 0.5) / reps
    x0 = np.concatenate([(1 - ramp) * 0.75, ramp * 0.75])
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": COBYLA_MAXITER, "rhobeg": 0.3})
    probs = Statevector(bind(res.x)).probabilities()

    # readout: shots on the Aer simulator, keep the lowest-cost sampled pattern
    sim = AerSimulator(seed_simulator=SEED + idx)
    qc = bind(res.x)
    qc.measure_all()
    counts = SamplerV2(seed=SEED + idx).run([transpile(qc, sim, seed_transpiler=SEED)], shots=shots) \
        .result()[0].data.meas.get_counts()
    sampled = {int(k, 2): v for k, v in counts.items()}
    best_q = min(sampled, key=lambda b: E[b])
    top_q = max(sampled, key=sampled.get)
    qaoa_s = time.perf_counter() - t0

    return {
        "i": idx, "u": [round(float(v), 4) for v in u],
        "exact_bits": best_exact, "qaoa_bits": int(best_q), "qaoa_top_bits": int(top_q),
        "exact_cost": round(float(E[best_exact]), 6), "qaoa_cost": round(float(E[best_q]), 6),
        "match": bool(E[best_q] - E[best_exact] < 1e-9), "top_match": bool(E[top_q] - E[best_exact] < 1e-9),
        "gap": round(float(E[best_q] - E[best_exact]), 6), "n_optimal": n_opt,
        "p_optimal": round(float(probs[E - E[best_exact] < 1e-9].sum()), 5),
        "distinct_sampled": len(sampled), "iterations": nfev, "angles": [round(float(v), 4) for v in res.x],
        "qaoa_s": round(qaoa_s, 4), "exact_s": exact_s,
    }


def circuit_stats(u=(0.4, -0.3), lam: float = RCS_LAMBDA, reps: int = QAOA_REPS) -> dict:
    from qiskit import transpile
    from qiskit.circuit.library import qaoa_ansatz
    op, _ = build_qubo(u, lam).to_ising()
    c = qaoa_ansatz(op / float(np.max(np.abs(op.coeffs))), reps=reps).decompose(reps=3)
    c = c.assign_parameters(np.linspace(0.3, 0.7, c.num_parameters))   # nonzero angles so nothing folds away
    hw = transpile(c, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1, seed_transpiler=SEED)
    return {"qubits": c.num_qubits, "reps": reps, "pauli_terms": len(op), "depth": hw.depth(),
            "two_qubit_gates": int(hw.count_ops().get("cx", 0))}


def _bits(b: int) -> list[int]:
    return [(b >> j) & 1 for j in range(N_RCS)]


def build_table(grid: int, reps: int, shots: int, workers: int, lam: float = RCS_LAMBDA) -> dict:
    axis = np.linspace(-1.0, 1.0, grid)
    jobs = [(k, (f, t), lam, reps, shots) for k, (f, t) in enumerate((f, t) for f in axis for t in axis)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool:
        cells = pool.map(solve_cell, jobs, chunksize=4)
    wall = time.perf_counter() - t0
    n = len(cells)
    gaps = np.array([c["gap"] for c in cells])
    summary = {
        "cells": n,
        "match_rate": round(sum(c["match"] for c in cells) / n, 4),
        "top_sample_match_rate": round(sum(c["top_match"] for c in cells) / n, 4),
        "mean_gap": round(float(gaps.mean()), 6),
        "max_gap": round(float(gaps.max()), 6),
        "mean_p_optimal": round(float(np.mean([c["p_optimal"] / c["n_optimal"] for c in cells])), 5),
        "uniform_p_optimal": round(1 / 2 ** N_RCS, 5),
        "mean_qaoa_s_per_cell": round(float(np.mean([c["qaoa_s"] for c in cells])), 3),
        "mean_exact_s_per_cell": float(f"{np.mean([c['exact_s'] for c in cells]):.2e}"),
        "mean_cobyla_iterations": round(float(np.mean([c["iterations"] for c in cells])), 1),
        "wall_s": round(wall, 1),
    }
    summary["amplification"] = round(summary["mean_p_optimal"] / summary["uniform_p_optimal"], 1)
    # Best-of-k-samples only means something next to a no-quantum baseline: with 256 patterns, k uniform
    # random guesses also find the optimum often. Expected hit rate for k shots, QAOA vs. uniform random:
    summary["shot_budget_match_rate"] = {
        str(k): {"qaoa": round(float(np.mean([1 - (1 - c["p_optimal"]) ** k for c in cells])), 4),
                 "uniform_random": round(float(np.mean([1 - (1 - c["n_optimal"] / 2 ** N_RCS) ** k
                                                        for c in cells])), 4)}
        for k in (8, 32, 128, shots)}
    return {
        "description": "Offline QAOA solutions of the 8-thruster RCS allocation QUBO on a grid of normalised "
                       "(force, torque) commands, each checked against 256-pattern brute force. Runtime uses a "
                       "nearest-cell lookup; no quantum hardware or simulation in the control loop.",
        "objective": "||B x - u||^2 + lambda * fuel^T x", "lambda": lam,
        "thrusters": [{"name": n, "side": s, "force_N": f, "z_m": z} for n, s, f, z in RCS_THRUSTERS],
        "B": np.round(B_RCS, 6).tolist(), "fuel_weight": np.round(RCS_FUEL_W, 6).tolist(),
        "solver": {"algorithm": f"QAOA p={reps}", "angle_optimizer": f"COBYLA (maxiter {COBYLA_MAXITER}) on exact "
                   "statevector expectation", "readout": f"{shots} shots on qiskit-aer AerSimulator, "
                   "lowest-cost sampled pattern", "circuit": circuit_stats(lam=lam, reps=reps)},
        "grid": {"n": grid, "force": axis.round(4).tolist(), "torque": axis.round(4).tolist()},
        "summary": summary,
        "table": [{"u": c["u"], "qaoa": _bits(c["qaoa_bits"]), "exact": _bits(c["exact_bits"]),
                   "match": c["match"], "gap": c["gap"], "p_optimal": c["p_optimal"]} for c in cells],
    }


class TableAllocator:
    """Runtime allocator: nearest grid cell of the precomputed table (numpy only, ~µs)."""

    def __init__(self, table: dict | str | Path | None = None, source: str = "qaoa"):
        if not isinstance(table, dict):
            table = json.loads(Path(table or TABLE_PATH).read_text())
        self.name = f"table_{source}"
        self.n = table["grid"]["n"]
        self.patterns = np.array([c[source] for c in table["table"]], float)

    def __call__(self, u) -> np.ndarray:
        f, t = np.clip(np.asarray(u, float), -1.0, 1.0)
        i = int(round((f + 1) / 2 * (self.n - 1)))
        j = int(round((t + 1) / 2 * (self.n - 1)))
        return self.patterns[i * self.n + j]


def _closed_loop_job(job):
    from ml.landing_env import run_episode
    from ml.pid_controller import PIDLander
    alloc_name, table, sc, seed = job
    alloc = ExactAllocator() if alloc_name == "exact" else TableAllocator(table, alloc_name.split("_", 1)[1])
    return run_episode(PIDLander(), sc, seed, allocator=alloc)["success"]


def closed_loop_check(table: dict, episodes: int, workers: int) -> dict:
    """PID on held-out randomized scenarios with the exact allocator vs. the table lookups."""
    from ml.eval_landing import EVAL_SEED
    from ml.landing_env import make_scenario
    rng = np.random.default_rng(EVAL_SEED)
    scen = [make_scenario(rng) for _ in range(episodes)]
    out = {"controller": "pid", "episodes": episodes}
    with mp.get_context("spawn").Pool(workers) as pool:
        for name in ("exact", "table_exact", "table_qaoa"):
            jobs = [(name, table, sc, EVAL_SEED + 300_000 + i) for i, sc in enumerate(scen)]
            out[name] = round(float(np.mean(pool.map(_closed_loop_job, jobs, chunksize=8))), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=17)
    ap.add_argument("--reps", type=int, default=QAOA_REPS)
    ap.add_argument("--shots", type=int, default=SHOTS)
    ap.add_argument("--episodes", type=int, default=500, help="closed-loop landing check")
    ap.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() - 1)))
    args = ap.parse_args()

    table = build_table(args.grid, args.reps, args.shots, args.workers)
    table["closed_loop"] = closed_loop_check(table, args.episodes, args.workers)
    ART.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.write_text(json.dumps(table, separators=(",", ":")))

    s, c, cl = table["summary"], table["solver"]["circuit"], table["closed_loop"]
    print(f"grid {args.grid}x{args.grid} = {s['cells']} commands, QAOA p={args.reps}, {c['qubits']} qubits, "
          f"depth {c['depth']}, {c['two_qubit_gates']} CX")
    print(f"QAOA vs exact: match {s['match_rate']:.1%} (most-frequent sample {s['top_sample_match_rate']:.1%}), "
          f"mean gap {s['mean_gap']:.5f}, max gap {s['max_gap']:.5f}")
    print(f"P(optimal) {s['mean_p_optimal']:.4f} vs uniform {s['uniform_p_optimal']:.4f} (x{s['amplification']})")
    print("expected match vs shots (QAOA | uniform random):",
          {k: f"{v['qaoa']:.1%} | {v['uniform_random']:.1%}" for k, v in s["shot_budget_match_rate"].items()})
    print(f"time/cell: QAOA {s['mean_qaoa_s_per_cell']} s vs brute force {s['mean_exact_s_per_cell']} s; "
          f"wall {s['wall_s']} s")
    print(f"closed loop PID success (n={cl['episodes']}): exact {cl['exact']:.1%}, exact table "
          f"{cl['table_exact']:.1%}, QAOA table {cl['table_qaoa']:.1%}")
    print("wrote", TABLE_PATH, f"({TABLE_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
