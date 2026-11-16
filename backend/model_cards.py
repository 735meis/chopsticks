"""Model cards for GET /api/models, built from the metrics files the training/eval scripts write.

Nothing here is typed in by hand: every number is read from an artifact, so retraining updates the
cards. Each card has the same shape so the frontend can render all of them with one component:

    {id, title, prong, kind: "ml"|"quantum", task, production, evaluation, data,
     headline: {metric, value, baseline_name, baseline_value},
     table: {columns: [{key, label, format}], rows: [{name, role, values, std?}]},
     notes: [...], links: {code, metrics, card?}}

format is one of "num" (0..1 score), "pct" (rate), "s" (seconds), "t" (tonnes), "m" (metres), "x" (ratio).
role is "production" | "baseline" | "quantum" | "classical" | "exact" | "reference".
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_URL = "https://github.com/vaishnavhi_adobe/chopsticks"
BLOB = f"{REPO_URL}/blob/main/backend/"


def _load(rel: str) -> dict | None:
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def _col(key, label, fmt):
    return {"key": key, "label": label, "format": fmt}


def _row(name, role, values, std=None):
    r = {"name": name, "role": role, "values": values}
    if std:
        r["std"] = std
    return r


def _cv_row(name, role, m: dict, keys=("pr_auc", "roc_auc", "recall", "precision")):
    cv = m["cv"]
    keys = [k for k in keys if k in cv]
    return _row(name, role, {k: cv[k]["mean"] for k in keys}, {k: cv[k]["std"] for k in keys})


def _unavailable(cid, title, prong, kind, script):
    return {"id": cid, "title": title, "prong": prong, "kind": kind, "available": False,
            "notes": [f"artifact missing; run `python -m {script}` in backend/"]}


def habitability_card() -> dict:
    m = _load("ml/artifacts/habitability/metrics.json")
    if m is None:
        return _unavailable("habitability", "Exoplanet habitability classifier", 1, "ml", "ml.train_habitability")
    M, q = m["models"], m.get("qsvm_final", {})
    cols = [_col("pr_auc", "PR-AUC", "num"), _col("roc_auc", "ROC-AUC", "num"),
            _col("recall", "Recall", "num"), _col("precision", "Precision", "num")]
    rows = [_cv_row("Gradient boosting (calibrated)", "production", M["hgb"]),
            _cv_row("Logistic regression", "baseline", M["logreg"]),
            _cv_row("Approximate HWC rule (0.25-1.78 S_earth flux band + size cut)", "baseline", M["rule"]),
            _cv_row(f"Quantum-kernel SVM ({q.get('qubits', 4)} qubits)", "quantum", M["qsvm"]),
            _cv_row("Classical RBF-SVM (same 4 PCA inputs)", "classical", M["rbf_svm"]),
            _row("Random scorer (prevalence)", "reference", {"pr_auc": m["prevalence"], "roc_auc": 0.5})]
    return {
        "id": "habitability", "title": "Exoplanet habitability classifier", "prong": 1, "kind": "ml",
        "available": True, "task": "Rank real confirmed exoplanets by P(listed as potentially habitable)",
        "production": "HistGradientBoosting, class-weighted, sigmoid-calibrated",
        "evaluation": m["cv"],
        "data": {"source": "NASA Exoplanet Archive pscomppars (TAP)", "labels": m["label_source"],
                 "n": m["n_labeled"], "positives": m["n_positive"], "prevalence": m["prevalence"],
                 "features": m["features"]},
        "headline": {"metric": "PR-AUC", "value": M["hgb"]["cv"]["pr_auc"]["mean"],
                     "baseline_name": "logistic regression", "baseline_value": M["logreg"]["cv"]["pr_auc"]["mean"]},
        "table": {"columns": cols, "rows": rows},
        "notes": [
            f"Only {m['n_positive']} positives ({m['prevalence']:.1%}), so PR-AUC is the headline metric, not accuracy.",
            "The quantum-kernel SVM is compared with a classical RBF-SVM on exactly the same 4 PCA inputs; "
            "it does not beat it here.",
            "Distance is excluded as a feature; it is only used to pick the nearest candidate.",
        ],
        "links": {"code": BLOB + "ml/train_habitability.py", "metrics": BLOB + "ml/artifacts/habitability/metrics.json",
                  "card": BLOB + "ml/artifacts/habitability/MODEL_CARD.md"},
    }


def hazard_card() -> dict:
    m = _load("ml/artifacts/hazard/metrics.json")
    if m is None:
        return _unavailable("hazard", "Near-Earth object hazard classifier", 2, "ml", "ml.train_hazard")
    M, B, R = m["models"], m["baselines"], m["references_using_excluded_columns"]
    cols = [_col("pr_auc", "PR-AUC", "num"), _col("roc_auc", "ROC-AUC", "num")]
    pick = lambda d: {k: d[k] for k in ("pr_auc", "roc_auc")}   # noqa: E731
    rows = [_cv_row("Gradient boosting", "production", M["hgb"], ("pr_auc", "roc_auc")),
            _cv_row("Logistic regression", "baseline", M["logreg"], ("pr_auc", "roc_auc")),
            _row("Physics heuristic (perihelion/aphelion near 1 AU)", "baseline",
                 {k: B["physics_heuristic"]["cv"][k]["mean"] for k in ("pr_auc", "roc_auc")}),
            _row("Random scorer (prevalence)", "reference", pick(B["prevalence"])),
            _row("Reference only: -H (excluded, leaks the label)", "reference", pick(R["h_only"])),
            _row("Reference only: -MOID (excluded, leaks the label)", "reference", pick(R["moid_only"]))]
    th = m["threat_thresholds"]
    return {
        "id": "hazard", "title": "Near-Earth object hazard classifier", "prong": 2, "kind": "ml", "available": True,
        "task": m["task"], "production": "HistGradientBoosting on 7 orbital elements (exported to pure-numpy trees)",
        "evaluation": m["cv"],
        "data": {"source": m["dataset"]["source"], "n": m["n"], "positives": m["n_positive"],
                 "prevalence": m["prevalence"], "features": m["features"],
                 "excluded_features": m["excluded_features"]},
        "headline": {"metric": "PR-AUC", "value": M["hgb"]["cv"]["pr_auc"]["mean"],
                     "baseline_name": "logistic regression", "baseline_value": M["logreg"]["cv"]["pr_auc"]["mean"]},
        "table": {"columns": cols, "rows": rows},
        "notes": [
            "PHA is defined as H <= 22 and MOID <= 0.05 AU, so H, MOID and anything derived from them "
            "(diameter, survey-arc fields) are excluded to avoid label leakage.",
            "Orbits alone cannot see object size, which caps achievable PR-AUC; the score is a "
            "moderate signal, not a detector.",
            f"Threat levels: high if p >= {th['high']['threshold']} (precision {th['high']['precision']:.0%}), "
            f"medium if p >= {th['medium_or_high']['threshold']} (recall {th['medium_or_high']['recall']:.0%}).",
        ],
        "links": {"code": BLOB + "ml/train_hazard.py", "metrics": BLOB + "ml/artifacts/hazard/metrics.json",
                  "card": BLOB + "ml/artifacts/hazard/MODEL_CARD.md"},
    }


def landing_card() -> dict:
    rl, pid = _load("ml/artifacts/landing/rl_eval.json"), _load("ml/artifacts/landing/pid_baseline.json")
    tc = _load("ml/artifacts/landing/training_curves.json")
    if rl is None or pid is None or tc is None:
        return _unavailable("landing", "RL booster-catch policy", 4, "ml", "ml.train_landing")
    cols = [_col("nominal", "Nominal", "pct"), _col("randomized", "Randomized", "pct"),
            _col("lab_grid", "Lab slider grid", "pct"), _col("no_rcs", "No RCS (ablation)", "pct"),
            _col("fuel_t", "Fuel used", "t"), _col("abs_x_m", "Catch |x|", "m")]

    def vals(r):
        return {**{k: r[k]["success_rate"] for k in ("nominal", "randomized", "lab_grid", "no_rcs")},
                "fuel_t": round(r["randomized"]["fuel_used_kg_mean"] / 1000, 2),
                "abs_x_m": r["randomized"]["caught"]["abs_x_m_mean"]}
    sel, n = tc["selected"], rl["randomized"]["episodes"]
    residual = tc.get("mode") == "residual"
    if residual:
        production = (f"PPO residual on top of the PID, checkpoint at {sel.get('ppo_timesteps', 0):,} steps"
                      if sel.get("source") == "residual ppo" else "Zero residual (PPO did not improve on the PID)")
        production += f"; a = clip(PID + {tc['config'].get('res_scale', 0.5)} × MLP), numpy at runtime"
        rl_label = "RL (PPO residual on PID)"
    else:
        production = ("PID clone (DAgger) fine-tuned with PPO, checkpoint at "
                      f"{sel.get('ppo_timesteps', 0):,} steps" if sel.get("source") == "bc+ppo" else
                      "Behaviour clone of the PID (PPO did not improve it)") + "; 11-256-256-4 MLP, numpy at runtime"
        rl_label = "RL (PPO, DAgger warm start)"
    return {
        "id": "landing", "title": "RL booster-catch policy", "prong": 4, "kind": "ml", "available": True,
        "task": "Fly a Starship-style booster into the tower's chopstick arms (2D sim, wind + domain randomisation)",
        "production": production,
        "evaluation": f"Held-out seeds, identical for both controllers: {rl['nominal']['episodes']} nominal, "
                      f"{rl['lab_grid']['episodes']} lab-grid, {n} fully randomised episodes",
        "data": {"training": tc["method"], "ppo_steps": tc["config"].get("ppo_steps"),
                 "validation": tc["config"].get("validation"),
                 "validation_success": {"rl": sel["val_success"], "pid": tc["pid_validation"]["val_success"]},
                 "catch_limits": rl["catch_limits"]},
        "headline": {"metric": "Catch rate (randomized)", "value": rl["randomized"]["success_rate"],
                     "baseline_name": "tuned PID", "baseline_value": pid["randomized"]["success_rate"]},
        "table": {"columns": cols, "rows": [_row(rl_label, "production", vals(rl)),
                                            _row("Cascaded PID (tuned)", "baseline", vals(pid))]},
        "ci95": {"rl": rl["randomized"]["success_ci95"], "pid": pid["randomized"]["success_ci95"]},
        "notes": [
            "Same scenarios and seeds for RL and PID; the PID was tuned on separate seeds.",
            ("The RL policy is a learned correction on the PID, so the two fail in similar places; compare the "
             "confidence intervals before calling either one better." if residual else
             "RL leans harder on the RCS thrusters, so it does worse than PID when they are disabled."),
            "Teaching simulator (rigid 2D body, simple aero), not a flight model or SpaceX data.",
            sel.get("note", ""),
        ],
        "links": {"code": BLOB + "ml/train_landing.py", "metrics": BLOB + "ml/artifacts/landing/rl_eval.json",
                  "curves": BLOB + "ml/artifacts/landing/training_curves.json"},
    }


def thruster_card() -> dict:
    t = _load("quantum/artifacts/thruster_table.json")
    if t is None:
        return _unavailable("thruster_qubo", "RCS thruster allocation (QUBO)", 4, "quantum",
                            "quantum.thruster_allocation")
    s, c, cl = t["summary"], t["solver"]["circuit"], t["closed_loop"]
    sb = s["shot_budget_match_rate"]
    cols = [_col("match_rate", "Matches exact optimum", "pct"), _col("mean_gap", "Mean cost gap", "num"),
            _col("s_per_cell", "Time per command", "s")]
    rows = [_row(f"QAOA p={c['reps']}, {c['qubits']} qubits, 1024 shots (simulated)", "quantum",
                 {"match_rate": s["match_rate"], "mean_gap": s["mean_gap"], "s_per_cell": s["mean_qaoa_s_per_cell"]}),
            _row("Exact brute force (256 patterns)", "exact",
                 {"match_rate": 1.0, "mean_gap": 0.0, "s_per_cell": s["mean_exact_s_per_cell"]}),
            _row("Uniform random sampling, 1024 shots", "reference", {"match_rate": sb["1024"]["uniform_random"]})]
    return {
        "id": "thruster_qubo", "title": "RCS thruster allocation (QUBO)", "prong": 4, "kind": "quantum",
        "available": True, "task": "Choose which of 8 on/off RCS thrusters to fire for a requested force + torque",
        "production": "Lookup table precomputed offline with QAOA (17x17 command grid)",
        "evaluation": f"Every one of the {s['cells']} grid cells checked against 256-case brute force",
        "data": {"objective": t["objective"], "lambda": t["lambda"], "circuit": c,
                 "p_optimal": {"qaoa": s["mean_p_optimal"], "uniform": s["uniform_p_optimal"],
                               "amplification": s["amplification"]},
                 "shot_budget_match_rate": sb, "closed_loop_success": cl},
        "headline": {"metric": "Matches exact optimum", "value": s["match_rate"],
                     "baseline_name": "uniform random sampling, same 1024 shots",
                     "baseline_value": sb["1024"]["uniform_random"]},
        "table": {"columns": cols, "rows": rows},
        "notes": [
            f"No speedup claim: brute force is {s['mean_qaoa_s_per_cell'] / s['mean_exact_s_per_cell']:,.0f}x "
            "faster at 8 thrusters. QAOA is shown as a QUBO formulation that scales to larger thruster sets, "
            "always checked against the exact answer.",
            "With 1024 shots even random guessing usually finds the best of 256 patterns; QAOA's advantage "
            f"shows at small shot budgets (128 shots: {sb['128']['qaoa']:.1%} vs {sb['128']['uniform_random']:.1%}).",
            "Quantum is not in the real-time loop: the table is computed offline and looked up in microseconds.",
            f"Closed loop (PID, {cl['episodes']} episodes): exact {cl['exact']:.1%}, QAOA table {cl['table_qaoa']:.1%}.",
        ],
        "links": {"code": BLOB + "quantum/thruster_allocation.py",
                  "metrics": BLOB + "quantum/artifacts/thruster_table.json"},
    }


def route_card() -> dict:
    b = _load("quantum/artifacts/route_benchmark.json")
    if b is None:
        return _unavailable("route_qaoa", "Safe-corridor routing (QAOA)", 3, "quantum", "quantum.route_benchmark")
    s = b["summary"]
    cols = [_col("match_rate", "Matches exact optimum", "pct"), _col("mean_gap", "Mean cost gap", "num"),
            _col("seconds", "Median time", "s")]
    rows = [_row(f"QAOA p={s['qaoa_reps']}, {s['qubits']} qubits, {s['shots']} shots (simulated)", "quantum",
                 {"match_rate": s["qaoa_match_rate"], "mean_gap": s["mean_cost_gap"],
                  "seconds": s["median_qaoa_seconds"]}),
            _row("Exact brute force", "exact", {"match_rate": 1.0, "mean_gap": 0.0,
                                                "seconds": s["median_exact_seconds"]}),
            _row(f"Uniform random sampling, {s['shots']} shots", "reference",
                 {"match_rate": s["random_sampling_1024_match_rate"]})]
    return {
        "id": "route_qaoa", "title": "Safe-corridor routing (QAOA)", "prong": 3, "kind": "quantum",
        "available": True, "task": "Pick the safest waypoint corridor around live hazards (QUBO)",
        "production": "QAOA picks the waypoints; A* only connects them with hazard clearance",
        "evaluation": f"{s['scenarios']} scenarios (seed {s['seed']}), each checked against brute force",
        "data": {"p_optimal_median": s["median_p_optimal"], "p_optimal_uniform": s["median_p_optimal_uniform"],
                 "amplification": s["median_amplification"], "keep_out_violations": s["keep_out_violations_total"]},
        "headline": {"metric": "Matches exact optimum", "value": s["qaoa_match_rate"],
                     "baseline_name": "uniform random sampling", "baseline_value": s["random_sampling_1024_match_rate"]},
        "table": {"columns": cols, "rows": rows},
        "notes": [s["honest_note"]],
        "links": {"code": BLOB + "prong3_router.py", "metrics": BLOB + "quantum/artifacts/route_benchmark.json"},
    }


@lru_cache(maxsize=1)
def all_cards() -> dict:
    return {
        "repo": REPO_URL,
        "principles": [
            "Every model is compared with a simple baseline on held-out data.",
            "Quantum results are always checked against an exact classical solver; no speedup is claimed.",
            "Quantum computation is never in the real-time control loop.",
        ],
        "cards": [habitability_card(), hazard_card(), route_card(), landing_card(), thruster_card()],
    }
