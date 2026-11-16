"""Stretch: run ONE thruster-allocation QAOA circuit on a real IBM quantum computer (free Open Plan).

The QAOA angles are optimised offline on the noiseless simulator, using the same code that built
artifacts/thruster_table.json. Then a single bound circuit goes to a QPU and every measured
bitstring is scored with the exact QUBO cost. It is compared with:
  ideal    noiseless simulator, same angles (exact probabilities)
  random   uniform guessing over the 256 firing patterns
  exact    256-case brute force (the ground truth)

    python -m quantum.ibm_hardware --fake                   # noisy simulation of a real IBM device; no account
    IBM_QUANTUM_TOKEN=... python -m quantum.ibm_hardware    # real QPU (least busy); skips cleanly without a token
    python -m quantum.ibm_hardware --job-id <id>            # fetch and score a job that was already submitted

The token comes from IBM_QUANTUM_TOKEN (or QISKIT_IBM_TOKEN) in the shell or backend/.env, or from an
account saved with QiskitRuntimeService.save_account(). IBM_QUANTUM_INSTANCE optionally selects the
instance (CRN). One run uses a few seconds of the Open Plan's 10 free QPU minutes per 28 days.

Nothing here is used at runtime: the booster still reads the precomputed table, and quantum
hardware is never in the control loop.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

from local_env import load_env_file
from ml.landing_env import N_RCS, RCS_LAMBDA, ExactAllocator
from quantum.thruster_allocation import ART, QAOA_REPS, SEED, SHOTS, bind_angles, qaoa_circuit, solve_cell

DEFAULT_U = (0.75, -0.375)        # interior grid cell, unique optimum, 3 thrusters firing
QPU_OUT = ART / "ibm_qpu_run.json"
FAKE_OUT = ART / "ibm_fake_device_run.json"


def score(probs: dict[int, float], E: np.ndarray) -> dict:
    """probs: bitstring -> probability (measured frequencies or exact). Scored against brute force."""
    opt = E.min()
    is_opt = E - opt < 1e-9
    b = np.array(list(probs), dtype=int)
    p = np.array(list(probs.values()), dtype=float)
    p = p / p.sum()
    mean_cost = float(p @ E[b])
    opt_ranks = np.nonzero(is_opt[b[np.argsort(-p, kind="stable")]])[0]
    return {
        "p_optimal": round(float(p[is_opt[b]].sum()), 5),
        "optimal_rank": int(opt_ranks[0]) + 1 if len(opt_ranks) else None,     # 1 = most frequent pattern
        "top_pattern_is_optimal": bool(is_opt[b[np.argmax(p)]]),
        "best_seen_is_optimal": bool(is_opt[b].any()),
        "mean_cost": round(mean_cost, 5),
        # 0 = no better than uniform guessing, 1 = always the optimum
        "quality_vs_random": round(float((E.mean() - mean_cost) / (E.mean() - opt)), 4),
    }


def _bits(b: int) -> str:
    return "".join(str((b >> j) & 1) for j in range(N_RCS))      # thruster 0 first


def _two_qubit_gates(qc) -> int:
    return sum(1 for ins in qc.data if ins.operation.num_qubits == 2 and ins.operation.name not in ("barrier",))


def _service(instance: str | None):
    """Authenticated QiskitRuntimeService, or None if no credentials are available."""
    token = os.environ.get("IBM_QUANTUM_TOKEN") or os.environ.get("QISKIT_IBM_TOKEN")
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        if token:
            print("qiskit-ibm-runtime is not installed: pip install -r requirements-ibm.txt")
        return None
    if token:
        return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)
    try:
        return QiskitRuntimeService(instance=instance)          # saved account, if any
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--u", type=float, nargs=2, default=DEFAULT_U, metavar=("FORCE", "TORQUE"),
                    help="normalised RCS command in [-1, 1]^2 (default: %(default)s)")
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--fake", nargs="?", const="fake_fez", default=None, metavar="DEVICE",
                    help="noisy local simulation of an IBM device snapshot (fake_fez, fake_torino, fake_marrakesh)")
    ap.add_argument("--backend", default=None, help="IBM backend name (default: least busy with >= 8 qubits)")
    ap.add_argument("--job-id", default=None, help="score an already-submitted job instead of submitting a new one")
    ap.add_argument("--out", default=None, help="output JSON (default: artifacts/ibm_qpu_run.json or ibm_fake_device_run.json)")
    args = ap.parse_args(argv)
    load_env_file()
    lam, reps, u = RCS_LAMBDA, QAOA_REPS, tuple(args.u)

    service = None
    if args.fake is None:
        try:
            service = _service(os.environ.get("IBM_QUANTUM_INSTANCE") or None)
        except Exception as exc:                             # bad token, network, no instance access
            print(f"IBM Quantum login failed ({type(exc).__name__}). Check IBM_QUANTUM_TOKEN / IBM_QUANTUM_INSTANCE.")
            return 1
        if service is None:
            print("SKIPPED: no IBM Quantum credentials. Set IBM_QUANTUM_TOKEN (free Open Plan at "
                  "https://quantum.cloud.ibm.com) in the shell or backend/.env, or run with --fake for a noisy "
                  "simulation of a real device. Nothing was written.")
            return 0

    # 1) ground truth + QAOA angles from the noiseless simulator (same routine as the committed table)
    t0 = time.perf_counter()
    E = ExactAllocator(lam).costs(u)
    exact_s = time.perf_counter() - t0
    best = int(np.argmin(E))
    n_opt = int(np.sum(E - E[best] < 1e-9))
    cell = solve_cell((0, u, lam, reps, SHOTS))
    theta = np.array(cell["angles"])
    _, circuit, betas, gammas, _ = qaoa_circuit(u, lam, reps)
    qc = bind_angles(circuit, betas, gammas, theta)

    from qiskit.quantum_info import Statevector
    ideal_p = Statevector(qc).probabilities()
    ideal = score({b: ideal_p[b] for b in range(2 ** N_RCS) if ideal_p[b] > 0}, E)
    random_ = {"p_optimal": round(n_opt / 2 ** N_RCS, 5), "optimal_rank": None, "top_pattern_is_optimal": None,
               "best_seen_is_optimal": None, "mean_cost": round(float(E.mean()), 5), "quality_vs_random": 0.0}

    # 2) device + ISA transpilation
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2
    if args.fake:
        from qiskit_ibm_runtime import fake_provider
        cls = "Fake" + "".join(w.capitalize() for w in args.fake.removeprefix("fake_").split("_"))
        backend = getattr(fake_provider, cls)()
    elif args.job_id:
        job = service.job(args.job_id)
        backend = job.backend()
    elif args.backend:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=N_RCS)

    meas = qc.copy()
    meas.measure_all()
    isa = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=SEED).run(meas)
    layout = isa.layout.final_index_layout() if isa.layout else None
    circ_stats = {"logical_qubits": N_RCS, "qaoa_reps": reps, "angles": [round(float(v), 4) for v in theta],
                  "logical_two_qubit_gates": _two_qubit_gates(qc), "transpiled_depth": isa.depth(),
                  "transpiled_two_qubit_gates": _two_qubit_gates(isa), "physical_qubits": layout}

    # 3) run (or fetch) and score
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = args.shots
    if args.fake:
        sampler.options.simulator.seed_simulator = SEED
    else:
        sampler.options.dynamical_decoupling.enable = True
    if not args.job_id:
        print(f"submitting to {backend.name}: {circ_stats['transpiled_two_qubit_gates']} two-qubit gates, "
              f"depth {circ_stats['transpiled_depth']}, {args.shots} shots ...")
        job = sampler.run([isa])
        if not args.fake:
            print(f"job id {job.job_id()} (queued; if you stop waiting, rerun later with --job-id {job.job_id()})")
    t0 = time.perf_counter()
    counts = job.result()[0].data.meas.get_counts()
    wall_s = time.perf_counter() - t0
    shots = sum(counts.values())
    measured = score({int(k, 2): v for k, v in counts.items()}, E)
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]

    qpu_s, calibration, ibm_times = None, None, None
    if args.fake:
        try:
            calibration = backend.properties().last_update_date.isoformat()
        except Exception:
            pass
    else:
        for _ in range(12):                      # IBM finalizes the billed seconds shortly after the result arrives
            try:
                qpu_s = job.usage()
            except Exception:
                qpu_s = None
            if qpu_s:
                break
            time.sleep(5)
        try:
            ibm_times = job.metrics().get("timestamps")
        except Exception:
            pass

    real = args.fake is None
    report = {
        "description": ("One RCS-allocation QAOA circuit run on real IBM quantum hardware." if real else
                        "Noisy LOCAL simulation of one RCS-allocation QAOA circuit, using the calibration snapshot of "
                        f"{backend.name}. This is NOT a quantum-hardware run.")
                       + " Scored against 256-case brute force. Not used at runtime; the controller reads the precomputed table.",
        "is_real_hardware": real,
        "backend": backend.name, "backend_qubits": backend.num_qubits, "calibration_snapshot": calibration,
        "job_id": job.job_id() if real else None, "qpu_seconds": qpu_s, "ibm_timestamps": ibm_times,
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command_u": list(u), "lambda": lam, "shots": shots,
        "exact": {"pattern": _bits(best), "cost": round(float(E[best]), 6), "n_optimal": n_opt,
                  "solve_s": exact_s},
        "circuit": circ_stats,
        "results": {"ideal_simulator": ideal, "device" if real else "noisy_device_simulation": measured,
                    "uniform_random": random_},
        "top_patterns": [{"pattern": _bits(int(k, 2)), "count": v, "cost": round(float(E[int(k, 2)]), 5),
                          "optimal": bool(E[int(k, 2)] - E[best] < 1e-9)} for k, v in top],
        "wait_s": round(wall_s, 2),
        "distinct_patterns_measured": len(counts),
    }
    out = args.out or (QPU_OUT if real else FAKE_OUT)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    dev = "QPU" if real else "noisy sim"
    print(f"\n{backend.name} ({'REAL QPU' if real else 'noisy simulation, not hardware'}), u={list(u)}, {shots} shots")
    print(f"exact optimum {_bits(best)} cost {E[best]:.4f} ({n_opt} optimal of 256)")
    print(f"circuit: 8 qubits -> depth {circ_stats['transpiled_depth']}, {circ_stats['transpiled_two_qubit_gates']} two-qubit gates on {layout}")
    print(f"{'':12s}{'P(optimal)':>11s}{'mean cost':>11s}{'quality':>9s}  optimum rank")
    for name, r in (("ideal sim", ideal), (dev, measured), ("random", random_)):
        print(f"{name:12s}{r['p_optimal']:11.4f}{r['mean_cost']:11.4f}{r['quality_vs_random']:9.3f}  {r['optimal_rank']}")
    if qpu_s is not None:
        print(f"QPU usage: {qpu_s} s")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
