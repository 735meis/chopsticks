"""
Prong 3 — safe-corridor routing as a QUBO, solved with QAOA and checked against an exact solver.

Formulation
  The start→target axis is split into N_STAGES stages. At each stage the ship can take one of
  N_LANES lateral lanes (left detour, direct, right detour). Binary x[i,k] = 1 means "stage i uses lane k".
  * one-hot constraint per stage: sum_k x[i,k] = 1           (penalty term in the QUBO)
  * cost of every leg = LENGTH_W·length + Σ_hazards threat·HAZARD_W·max(0, 1 − d/R)²
    where d is the closest distance from the leg to the hazard.
  Legs touching the start or target give linear terms; legs between stages give quadratic terms.
  4 stages × 3 lanes = 12 qubits, 81 valid corridors out of 4,096 bitstrings.

Solvers
  * QAOA: Qiskit `qaoa_ansatz` (p = QAOA_REPS), simulated exactly with `Statevector`, angles
    optimised by COBYLA on the exact energy expectation, answer = best of SHOTS samples.
  * Exact: brute force over all 2^12 QUBO bitstrings (and, as a cross-check, all 81 corridors).
  This chain-structured instance is also solvable exactly by classical dynamic programming,
  so **no quantum speed-up is claimed**; the response reports agreement, gap, time and qubits.

Display
  The QAOA-selected waypoints define the route. A* on a 5-unit grid only connects consecutive
  waypoints while keeping CLEARANCE from every hazard; it never chooses the corridor.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import math
import time

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import Statevector
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

N_STAGES = 4
LANE_OFFSETS = (-22.0, 0.0, 22.0)    # perpendicular offset of each lane, grid units
LANE_NAMES = ("right", "direct", "left")  # relative to the direction of travel on the y-up grid
N_LANES = len(LANE_OFFSETS)
N_QUBITS = N_STAGES * N_LANES
LENGTH_W = 0.1                        # cost per grid unit flown
HAZARD_W = 4.0                        # cost per unit threat weight for a direct hit
HAZARD_R = 15.0                       # proximity cost fades to zero at this distance
QAOA_REPS = 2
COBYLA_MAXITER = 200
SHOTS = 1024
SEED = 7

GRID_STEP = 5                         # A* lattice for connecting waypoints
CLEARANCE = 8.0                       # every route segment keeps at least this far from hazards


# ── geometry ─────────────────────────────────────────────────────────────────

def _pt(p) -> tuple[float, float]:
    return (float(p["x"]), float(p["y"])) if isinstance(p, dict) else (float(p[0]), float(p[1]))


def segment_distance(a, b, c) -> float:
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / L2))
    return math.hypot(ax + t * dx - cx, ay + t * dy - cy)


def lane_points(start, target) -> list[list[tuple[float, float]]]:
    """pts[i][k] = waypoint of stage i on lane k."""
    (sx, sy), (tx, ty) = _pt(start), _pt(target)
    dx, dy = tx - sx, ty - sy
    L = math.hypot(dx, dy) or 1.0
    px, py = -dy / L, dx / L
    pts = []
    for i in range(N_STAGES):
        t = (i + 1) / (N_STAGES + 1)
        ax, ay = sx + t * dx, sy + t * dy
        pts.append([(min(max(ax + o * px, 2.0), 97.0), min(max(ay + o * py, 2.0), 97.0)) for o in LANE_OFFSETS])
    return pts


def leg_cost(a, b, hazards: list[dict]) -> float:
    c = LENGTH_W * math.hypot(b[0] - a[0], b[1] - a[1])
    for h in hazards:
        d = segment_distance(a, b, (h["x"], h["y"]))
        if d < HAZARD_R:
            c += h["threat_weight"] * HAZARD_W * (1.0 - d / HAZARD_R) ** 2
    return c


# ── QUBO ─────────────────────────────────────────────────────────────────────

def _var(i: int, k: int) -> str:
    return f"x_{i}_{k}"


def build_problem(start, target, hazards: list[dict]):
    pts = lane_points(start, target)
    s, t = _pt(start), _pt(target)
    lin = {(0, k): leg_cost(s, pts[0][k], hazards) for k in range(N_LANES)}
    for k in range(N_LANES):
        key = (N_STAGES - 1, k)
        lin[key] = lin.get(key, 0.0) + leg_cost(pts[-1][k], t, hazards)
    quad = {(i, k, k2): leg_cost(pts[i][k], pts[i + 1][k2], hazards)
            for i in range(N_STAGES - 1) for k in range(N_LANES) for k2 in range(N_LANES)}

    qp = QuadraticProgram("chopsticks_corridor")
    for i in range(N_STAGES):
        for k in range(N_LANES):
            qp.binary_var(_var(i, k))
    qp.minimize(linear={_var(i, k): v for (i, k), v in lin.items()},
                quadratic={(_var(i, k), _var(i + 1, k2)): v for (i, k, k2), v in quad.items()})
    for i in range(N_STAGES):
        qp.linear_constraint({_var(i, k): 1 for k in range(N_LANES)}, "==", 1, f"one_lane_{i}")

    # Dropping stage i removes at most its own (non-negative) terms, so this penalty keeps every
    # infeasible bitstring above the best corridor. Verified exactly by the brute force below.
    bound = 0.0
    for i in range(N_STAGES):
        for k in range(N_LANES):
            b = lin.get((i, k), 0.0)
            if i > 0:
                b += max(quad[(i - 1, k0, k)] for k0 in range(N_LANES))
            if i < N_STAGES - 1:
                b += max(quad[(i, k, k2)] for k2 in range(N_LANES))
            bound = max(bound, b)
    penalty = 1.1 * bound + 1.0
    qubo = QuadraticProgramToQubo(penalty=penalty).convert(qp)
    return pts, lin, quad, qp, qubo, penalty


def corridor_cost(lanes, lin, quad) -> float:
    c = lin[(0, lanes[0])] + lin[(N_STAGES - 1, lanes[-1])]
    return c + sum(quad[(i, lanes[i], lanes[i + 1])] for i in range(N_STAGES - 1))


def all_energies(qubo: QuadraticProgram) -> np.ndarray:
    """QUBO value of every bitstring; index b ↔ x_j = bit j of b (Qiskit little-endian)."""
    n = qubo.get_num_vars()
    b = np.arange(2 ** n)
    X = ((b[:, None] >> np.arange(n)) & 1).astype(float)
    Q = qubo.objective.quadratic.to_array()
    c = qubo.objective.linear.to_array()
    return qubo.objective.constant + X @ c + np.einsum("bi,ij,bj->b", X, Q, X)


def decode(bits: int) -> list[int] | None:
    lanes = []
    for i in range(N_STAGES):
        on = [k for k in range(N_LANES) if bits >> (i * N_LANES + k) & 1]
        if len(on) != 1:
            return None
        lanes.append(on[0])
    return lanes


def solve_exact(qubo, lin, quad) -> dict:
    t0 = time.perf_counter()
    E = all_energies(qubo)
    best = int(np.argmin(E))
    qubo_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    paths = {lanes: corridor_cost(lanes, lin, quad) for lanes in itertools.product(range(N_LANES), repeat=N_STAGES)}
    best_path = min(paths, key=paths.get)
    path_s = time.perf_counter() - t1
    lanes = decode(best)
    # Ties are possible (lanes clipped to the same point at the grid edge), so compare costs.
    assert lanes is not None and abs(E[best] - paths[best_path]) < 1e-6, "QUBO optimum is not the best corridor"
    n_optimal = sum(abs(c - paths[best_path]) < 1e-6 for c in paths.values())
    return {"energies": E, "best_bits": best, "lanes": lanes, "cost": float(E[best]),
            "n_bitstrings": len(E), "n_corridors": len(paths), "n_optimal_corridors": n_optimal,
            "seconds": qubo_s, "corridor_enum_seconds": path_s}


# ── QAOA ─────────────────────────────────────────────────────────────────────

def solve_qaoa(qubo, energies: np.ndarray, reps: int = QAOA_REPS, seed: int = SEED) -> dict:
    t0 = time.perf_counter()
    op, offset = qubo.to_ising()
    scale = float(np.max(np.abs(op.coeffs)))
    circuit = qaoa_ansatz(op / scale, reps=reps).decompose(reps=3)
    params = list(circuit.parameters)                # β[0..p-1], γ[0..p-1]
    betas, gammas = params[:reps], params[reps:]
    E_norm = (energies - energies.min()) / scale     # same ordering as the cost operator

    def state(theta):
        bind = dict(zip(betas, theta[:reps])) | dict(zip(gammas, theta[reps:]))
        return Statevector(circuit.assign_parameters(bind)).probabilities()

    nfev = 0

    def objective(theta):
        nonlocal nfev
        nfev += 1
        return float(state(theta) @ E_norm)

    # Linear-ramp ("trotterised annealing") start: γ grows, β shrinks across layers.
    dt = 0.75
    ramp = (np.arange(reps) + 0.5) / reps
    x0 = np.concatenate([(1 - ramp) * dt, ramp * dt])
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": COBYLA_MAXITER, "rhobeg": 0.3})
    probs = state(res.x)

    rng = np.random.default_rng(seed)
    samples = rng.choice(len(probs), size=SHOTS, p=probs / probs.sum())
    feasible = [int(b) for b in np.unique(samples) if decode(int(b)) is not None]
    best = min(feasible, key=lambda b: energies[b]) if feasible else int(np.argmax(probs))
    seconds = time.perf_counter() - t0

    hw = transpile(circuit.assign_parameters(res.x), basis_gates=["cx", "rz", "sx", "x"],
                   optimization_level=1, seed_transpiler=seed)
    feas_mask = np.array([decode(b) is not None for b in range(len(probs))])
    return {
        "best_bits": best, "lanes": decode(best), "cost": float(energies[best]),
        "probs": probs, "p_feasible": float(probs[feas_mask].sum()),
        "iterations": nfev, "seconds": seconds, "angles": [round(float(v), 4) for v in res.x],
        "circuit_depth": hw.depth(), "two_qubit_gates": int(hw.count_ops().get("cx", 0)),
        "pauli_terms": len(op), "ising_offset": float(offset),
    }


# ── A* connection between chosen waypoints ───────────────────────────────────

Zone = tuple[float, float, float]          # (x, y, keep-out radius)


def _zones(hazards: list[dict], start, target) -> list[Zone]:
    """One keep-out circle per hazard. A hazard already closer than CLEARANCE to the start or
    target gets a circle just inside that distance, so the route never moves closer to it."""
    out = []
    for h in hazards:
        c = (h["x"], h["y"])
        out.append((c[0], c[1], min(CLEARANCE, 0.99 * min(math.dist(c, start), math.dist(c, target)))))
    return out


def _blocked(x: float, y: float, zones: list[Zone]) -> bool:
    return (x < 0 or x > 99 or y < 0 or y > 99 or
            any((x - zx) ** 2 + (y - zy) ** 2 < r * r for zx, zy, r in zones))


def _edge_ok(a, b, zones: list[Zone]) -> bool:
    return all(segment_distance(a, b, (zx, zy)) >= r for zx, zy, r in zones)


def _snap(p, zones: list[Zone], hop_from_p: bool) -> tuple[tuple[int, int], bool]:
    """Nearest free grid node to p (within 30 units). For the true start/target the straight hop
    between p and the node is flown too, so it must be clear as well."""
    gx, gy = (int(round(c / GRID_STEP)) * GRID_STEP for c in p)
    span = range(-30, 31, GRID_STEP)
    for n in sorted(((gx + dx, gy + dy) for dx in span for dy in span), key=lambda n: math.dist(n, p)):
        if not _blocked(*n, zones) and (not hop_from_p or _edge_ok(p, n, zones)):
            return n, True
    return (min(max(gx, 0), 95), min(max(gy, 0), 95)), False


def _astar(a: tuple[int, int], b: tuple[int, int], zones: list[Zone]) -> list[tuple[int, int]] | None:
    dirs = [(dx, dy) for dx in (-GRID_STEP, 0, GRID_STEP) for dy in (-GRID_STEP, 0, GRID_STEP) if dx or dy]
    a_free, b_free = not _blocked(*a, zones), not _blocked(*b, zones)
    g = {a: 0.0}
    prev: dict = {a: None}
    heap = [(math.dist(a, b), a)]
    while heap:
        _, cur = heapq.heappop(heap)
        if cur == b:
            path = []
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            return path[::-1]
        for dx, dy in dirs:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt != b and _blocked(*nxt, zones):
                continue
            # every edge is checked, unless it touches a node that could not be snapped clear
            if not _edge_ok(cur, nxt, zones) and (a_free or cur != a) and (b_free or nxt != b):
                continue
            ng = g[cur] + math.hypot(dx, dy)
            if ng < g.get(nxt, math.inf):
                g[nxt], prev[nxt] = ng, cur
                heapq.heappush(heap, (ng + math.dist(nxt, b), nxt))
    return None


def connect_waypoints(waypoints: list[tuple[float, float]], hazards: list[dict]) -> tuple[list[dict], int]:
    """Returns (route, pieces that could not keep clearance)."""
    s, t = waypoints[0], waypoints[-1]
    zones = _zones(hazards, s, t)
    snapped = [_snap(p, zones, hop_from_p=i in (0, len(waypoints) - 1)) for i, p in enumerate(waypoints)]
    nodes = [n for n, _ in snapped]
    unclear = sum(not ok for _, ok in snapped)
    path: list[tuple[int, int]] = [nodes[0]]
    for a, b in zip(nodes[:-1], nodes[1:]):
        leg = _astar(a, b, zones) if a != b else [a]
        if leg is None:
            leg, unclear = [a, b], unclear + 1
        path.extend(leg[1:])
    pinned = {0, len(path) - 1} | {i for i, p in enumerate(path) if p in set(nodes)}
    for _ in range(3):                               # light smoothing, never into a keep-out zone
        for i in range(1, len(path) - 1):
            if i in pinned:
                continue
            m = (round((path[i - 1][0] + path[i + 1][0]) / 2), round((path[i - 1][1] + path[i + 1][1]) / 2))
            if not _blocked(*m, zones) and _edge_ok(path[i - 1], m, zones) and _edge_ok(m, path[i + 1], zones):
                path[i] = m
    out = [{"x": float(x), "y": float(y)} for x, y in path]
    if (out[0]["x"], out[0]["y"]) != s:
        out.insert(0, {"x": s[0], "y": s[1]})
    if (out[-1]["x"], out[-1]["y"]) != t:
        out.append({"x": t[0], "y": t[1]})
    return out, unclear


def keep_out_violations(route: list[dict], hazards: list[dict]) -> int:
    """Route segments that cut into a hazard's keep-out circle (should be 0)."""
    zones = _zones(hazards, _pt(route[0]), _pt(route[-1]))
    return sum(segment_distance(_pt(a), _pt(b), (zx, zy)) < r - 1e-9
               for a, b in zip(route[:-1], route[1:]) for zx, zy, r in zones)


def hazards_at_endpoints(route: list[dict], hazards: list[dict]) -> list[dict]:
    """Hazards already within CLEARANCE of the start or target: no route can keep clear of them."""
    ends = (_pt(route[0]), _pt(route[-1]))
    return [h for h in hazards if any(math.dist(e, (h["x"], h["y"])) < CLEARANCE for e in ends)]


def min_clearance(route: list[dict], hazards: list[dict], skip_endpoint_hazards: bool = True) -> float | None:
    if skip_endpoint_hazards and len(route) >= 2:
        crowding = hazards_at_endpoints(route, hazards)
        hazards = [h for h in hazards if h not in crowding]
    if not hazards or len(route) < 2:
        return None
    segs = list(zip(route[:-1], route[1:]))
    return round(min(segment_distance(_pt(a), _pt(b), (h["x"], h["y"])) for a, b in segs for h in hazards), 2)


def _length(route: list[dict]) -> float:
    return sum(math.dist(_pt(a), _pt(b)) for a, b in zip(route[:-1], route[1:]))


# ── public entry point ───────────────────────────────────────────────────────

def plan_route(start: dict, target: dict, hazards: list[dict]) -> dict:
    t_total = time.perf_counter()
    pts, lin, quad, qp, qubo, penalty = build_problem(start, target, hazards)
    exact = solve_exact(qubo, lin, quad)
    try:
        q = solve_qaoa(qubo, exact["energies"])
        lanes, solver, qaoa_error = q["lanes"], "qaoa", None
        if lanes is None:
            raise RuntimeError("QAOA returned no valid corridor")
    except Exception as exc:  # keep the demo flying, but say so
        logger.warning("QAOA failed, using exact solver: %s", exc)
        q, lanes, solver, qaoa_error = None, exact["lanes"], "exact_fallback", str(exc)

    waypoints = [_pt(start)] + [pts[i][k] for i, k in enumerate(lanes)] + [_pt(target)]
    route, straight_legs = connect_waypoints(waypoints, hazards)

    lane_name = dict(enumerate(LANE_NAMES))
    n = N_QUBITS
    resp = {
        "route": route,
        "waypoints": [{"x": round(x, 2), "y": round(y, 2)} for x, y in waypoints],
        "solver": solver,
        "total_distance": round(_length(route), 2),
        "qaoa_iterations": q["iterations"] if q else 0,
        "formulation": {
            "type": "QUBO", "stages": N_STAGES, "lanes_per_stage": N_LANES, "lane_offsets": list(LANE_OFFSETS),
            "qubits": n, "valid_corridors": exact["n_corridors"], "bitstrings": exact["n_bitstrings"],
            "one_hot_penalty": round(penalty, 3),
            "cost": "0.1·length + Σ threat·4·max(0, 1 − d/15)² per leg",
        },
        "classical_exact": {
            "method": f"brute force over all 2^{n} QUBO bitstrings",
            "lanes": [lane_name[k] for k in exact["lanes"]], "cost": round(exact["cost"], 4),
            "seconds": round(exact["seconds"], 5),
            "note": "This chain-shaped instance is also solved exactly by classical dynamic programming; "
                    "no quantum speed-up is claimed.",
        },
        "connection": {
            "method": f"A* on a {GRID_STEP}-unit grid between consecutive chosen waypoints "
                      f"(clearance {CLEARANCE:g}); it does not choose the corridor",
            "legs_without_clear_path": straight_legs,
            "keep_out_violations": keep_out_violations(route, hazards),
            "min_clearance": min_clearance(route, hazards),
            "hazards_at_endpoints": len(hazards_at_endpoints(route, hazards)),
            "min_clearance_note": "closest approach to any hazard, excluding hazards that already sit "
                                  f"within {CLEARANCE:g} units of the start or target",
        },
    }
    if q:
        opt_mask = np.isclose(exact["energies"], exact["cost"], atol=1e-6)
        p_opt = float(q["probs"][opt_mask].sum())
        uni = float(opt_mask.sum()) / 2 ** n
        resp["quantum"] = {
            "algorithm": f"QAOA p={QAOA_REPS}", "simulator": "Qiskit Statevector (exact, noiseless)",
            "optimizer": "COBYLA", "iterations": q["iterations"], "seconds": round(q["seconds"], 3),
            "qubits": n, "circuit_depth": q["circuit_depth"], "two_qubit_gates": q["two_qubit_gates"],
            "readout": f"lowest-cost valid corridor among {SHOTS} samples",
            "lanes": [lane_name[k] for k in q["lanes"]], "cost": round(q["cost"], 4),
            "p_optimal": round(p_opt, 5), "p_optimal_uniform": round(uni, 6),
            "amplification": round(p_opt / uni, 1), "p_valid_corridor": round(q["p_feasible"], 4),
            "p_valid_uniform": round(exact["n_corridors"] / 2 ** n, 4),
            "p_hit_optimal_in_shots": round(1 - (1 - p_opt) ** SHOTS, 4),
            "p_hit_optimal_in_shots_random": round(1 - (1 - uni) ** SHOTS, 4),
        }
        gap = q["cost"] - exact["cost"]
        resp["agreement"] = {"optimal": abs(gap) < 1e-6, "same_corridor": q["lanes"] == exact["lanes"],
                             "optimal_corridors": exact["n_optimal_corridors"], "cost_gap": round(gap, 4),
                             "relative_gap": round(gap / exact["cost"], 4) if exact["cost"] else 0.0}
    else:
        resp["quantum"] = {"error": qaoa_error}
        resp["agreement"] = None
    resp["seconds_total"] = round(time.perf_counter() - t_total, 3)
    return resp


def calculate_quantum_path(start: dict, target: dict, hazards: list[dict]) -> list[dict]:
    """Backward-compatible helper: just the displayed route."""
    return plan_route(start, target, hazards)["route"]
