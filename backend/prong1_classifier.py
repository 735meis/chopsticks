"""
Prong 1: Emergency destination selection from real exoplanet data.

Ranks confirmed exoplanets (NASA Exoplanet Archive) by a calibrated habitability
probability learned from the PHL Habitable Worlds Catalog, then picks the nearest
high-probability planet. A 4-qubit quantum-kernel SVM gives an independent second
opinion on the chosen planet, evaluated live (Qiskit Statevector simulation).

All numbers come from artifacts produced by `python -m ml.train_habitability`.
Nothing is hardcoded; if the artifacts are missing the endpoint says so.
"""

from __future__ import annotations

import json
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

import mission

ART = Path(__file__).resolve().parent / "ml" / "artifacts" / "habitability"
SAFE_THRESHOLD = 0.5          # calibrated probability needed to count as a safe harbor
N_CANDIDATES = 5
PC_TO_LY = 3.26156

# The 2D navigation grid is a schematic. The chosen planet occupies the mission's destination
# slot (drawn from the mission seed, see mission.py); its real sky position is under `sky`.


@lru_cache(maxsize=1)
def _artifacts() -> dict | None:
    try:
        return {
            "candidates": json.loads((ART / "candidates.json").read_text())["planets"],
            "metrics": json.loads((ART / "metrics.json").read_text()),
            "qsvm": json.loads((ART / "qsvm.json").read_text()),
        }
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"[CHOPSTICKS | PRONG 1] habitability artifacts unavailable: {exc}")
        return None


@lru_cache(maxsize=1)
def _feature_map():
    from qiskit.circuit.library import zz_feature_map
    q = _artifacts()["qsvm"]
    reps = int(q["feature_map"].split("reps=")[1].split(",")[0])
    return zz_feature_map(q["n_qubits"], reps=reps, entanglement="linear")


def _planet_features(p: dict) -> np.ndarray:
    """Same feature order as ml.train_habitability.FEATURES."""
    def lg(v):
        return math.log10(v) if v is not None and v > 0 else np.nan

    def num(v):
        return np.nan if v is None else float(v)

    insol = None if p.get("pl_insol") is None else max(p["pl_insol"], 1e-4)
    return np.array([lg(p.get("pl_rade")), lg(p.get("pl_bmasse")), num(p.get("pl_eqt")),
                     lg(insol), num(p.get("st_teff")), lg(p.get("st_rad"))])


def quantum_second_opinion(planet: dict) -> dict:
    """Encode one planet into the 4-qubit feature-map circuit, simulate its statevector and
    score it against the stored support-vector states (fidelity kernel SVM)."""
    from qiskit.quantum_info import Statevector

    q = _artifacts()["qsvm"]
    t0 = time.perf_counter()
    x = _planet_features(planet)
    x = np.where(np.isnan(x), q["impute_median"], x)
    z = (x - q["scaler1_mean"]) / np.array(q["scaler1_scale"])
    z = (z - q["pca_mean"]) @ np.array(q["pca_components"]).T
    z = (z - q["scaler2_mean"]) / np.array(q["scaler2_scale"])
    angles = z * q["alpha"]
    psi = Statevector(_feature_map().assign_parameters(angles)).data
    sv = np.array(q["sv_state_real"]) + 1j * np.array(q["sv_state_imag"])
    kernel_row = np.abs(sv.conj() @ psi) ** 2
    decision = float(kernel_row @ np.array(q["dual_coef"]) + q["intercept"])
    prob = 1.0 / (1.0 + math.exp(-(q["platt_w"] * decision + q["platt_c"])))
    return {
        "probability": round(prob, 4),
        "decision": round(decision, 4),
        "label": "potentially habitable" if prob >= 0.5 else "not flagged (calibrated p < 0.5)",
        "svm_margin_positive": decision > 0,
        "qubits": q["n_qubits"],
        "circuit_depth": _feature_map().depth(),
        "pca_angles": [round(float(a), 4) for a in angles],
        "support_vectors": q["n_support"],
        "seconds": round(time.perf_counter() - t0, 4),
        "simulator": "qiskit.quantum_info.Statevector (exact)",
    }


def _classification(p: float) -> str:
    if p >= 0.9:
        return "Potentially Habitable (high confidence)"
    if p >= SAFE_THRESHOLD:
        return "Potentially Habitable"
    return "Not flagged as habitable"


def _summary(p: dict) -> dict:
    return {
        "name": p["pl_name"], "host": p["hostname"],
        "distance_pc": p["sy_dist"],
        "distance_ly": None if p["sy_dist"] is None else round(p["sy_dist"] * PC_TO_LY, 2),
        "p_habitable": p["p_habitable"], "p_source": p["p_source"], "catalog_label": p["hwc_label"],
        "radius_earth": p["pl_rade"], "mass_earth": p["pl_bmasse"],
        "insolation_earth": p["pl_insol"], "eq_temp_k": p["pl_eqt"], "star_teff_k": p["st_teff"],
    }


def get_safe_star_coordinate(seed: int | None = None) -> dict:
    art = _artifacts()
    if art is None:
        return {"status": "unavailable", "mode": "untrained",
                "detail": "Habitability model artifacts missing. Run: python -m ml.train_habitability"}

    safe = [p for p in art["candidates"] if p["p_habitable"] >= SAFE_THRESHOLD and p["sy_dist"] is not None]
    if not safe:
        return {"status": "unavailable", "mode": "no-candidate",
                "detail": f"No planet with p_habitable >= {SAFE_THRESHOLD}"}
    safe.sort(key=lambda p: p["sy_dist"])
    target = safe[0]
    hgb = art["metrics"]["models"]["hgb"]["cv"]
    qsvm = art["metrics"]["models"]["qsvm"]["cv"]

    try:
        quantum = quantum_second_opinion(target)
    except Exception as exc:  # noqa: BLE001 — the classical answer stands if the simulator fails
        quantum = {"error": str(exc)}

    lay = mission.layout(mission.new_seed() if seed is None else seed)
    return {
        "status": "success",
        "target_star": lay["target"],
        "mission": lay,
        "star_name": target["pl_name"],
        "classification": _classification(target["p_habitable"]),
        "confidence": target["p_habitable"],
        "confidence_source": f"calibrated gradient-boosting probability ({target['p_source']})",
        "quantum_depth": quantum.get("circuit_depth", 0),
        "qubits_used": quantum.get("qubits", 0),
        "mode": "ml+qsvm" if "error" not in quantum else "ml",
        "planet": _summary(target),
        "sky": {"ra_deg": target["ra"], "dec_deg": target["dec"], "distance_pc": target["sy_dist"]},
        "grid_note": "Grid position is a schematic destination slot drawn from the mission seed; `sky` has the real location.",
        "selection_rule": f"nearest planet with calibrated p_habitable >= {SAFE_THRESHOLD}",
        "quantum_second_opinion": quantum,
        "candidates": [_summary(p) for p in safe[:N_CANDIDATES]],
        "model": {
            "name": "HistGradientBoosting (class-weighted, sigmoid-calibrated)",
            "cv_pr_auc": hgb["pr_auc"]["mean"], "cv_recall": hgb["recall"]["mean"],
            "qsvm_cv_pr_auc": qsvm["pr_auc"]["mean"],
            "prevalence_pr_auc": art["metrics"]["baselines"]["prevalence_pr_auc"],
            "label_source": art["metrics"]["label_source"],
            "caveat": "Emulates a catalog's habitability criterion; it does not confirm a planet is habitable.",
        },
    }


def get_quantum_proof() -> dict:
    """The real QSVM feature-map circuit plus its training metadata."""
    art = _artifacts()
    if art is None:
        return {"status": "unavailable", "training_complete": False,
                "detail": "Run: python -m ml.train_habitability"}
    q, m = art["qsvm"], art["metrics"]
    fm = _feature_map()
    return {
        "circuit_diagram": str(fm.draw(output="text", fold=-1)),
        "cobyla_iterations": 0,
        "qubits": q["n_qubits"],
        "circuit_depth": fm.depth(),
        "feature_map": q["feature_map"],
        "ansatz": "none (kernel method: SVM on |<φ(x)|φ(x')>|² state fidelities)",
        "backend": "Qiskit Statevector (exact local simulation)",
        "optimizer": f"libsvm SVC dual (convex, no variational loop), C={q['C']}, α={q['alpha']}",
        "training_samples": q["train_size"],
        "training_complete": True,
        "support_vectors": q["n_support"],
        "pca_explained_variance": m["qsvm_final"]["pca_explained_variance"],
        "cv_pr_auc": {k: m["models"][k]["cv"]["pr_auc"]["mean"] for k in ["qsvm", "rbf_svm", "hgb"]},
        "honesty_note": ("4 qubits are exactly simulable on a laptop; no quantum advantage is claimed. "
                         "On held-out folds the classical RBF-SVM on the same inputs scores higher."),
    }
