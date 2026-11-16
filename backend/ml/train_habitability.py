"""
Train and evaluate the exoplanet habitability classifiers (Prong 1).

Models, all evaluated with the same stratified 5-fold outer CV on the labeled set:
  * hgb      : HistGradientBoosting (class_weight=balanced) on 6 physical features,
               sigmoid-calibrated (inner 3-fold) -> calibrated probabilities. Production model.
  * logreg   : class-weighted logistic regression on the same 6 features (simple baseline).
  * rbf_svm  : classical RBF-SVM on 4 PCA components (fair classical twin of the QSVM).
  * qsvm     : quantum-kernel SVM. ZZFeatureMap(4 qubits, reps=2, linear) fidelity kernel
               |<phi(x)|phi(x')>|^2, simulated exactly with Qiskit Statevector, on the same
               4 PCA components. Bandwidth and C chosen by inner CV.
  * rule     : an approximation of the HWC selection criterion (fixed flux band + size cut)
               applied to Archive values (reference, not a trained model).
  * prevalence: PR-AUC of a random scorer (= positive rate).

Feature choice: distance to Earth is NOT a feature (it says nothing about habitability);
it is only used later to pick the nearest candidate.

Outputs (backend/ml/artifacts/habitability/):
  metrics.json     all CV metrics + pooled PR curves
  candidates.json  ranked real planets with calibrated probabilities
                   (out-of-fold for labeled planets, final model for unlabeled ones)
  qsvm.json        final QSVM (support-vector statevectors, dual coefs, PCA, Platt) for live scoring
  MODEL_CARD.md    generated from metrics.json

Usage (from backend/):  python -m ml.train_habitability
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.data.build_exoplanets import OUT_CSV, OUT_META, build, rule_label

SEED = 42
ART = Path(__file__).resolve().parent / "artifacts" / "habitability"
FEATURES = ["log_radius", "log_mass", "eq_temp", "log_insol", "st_teff", "log_st_rad"]
N_QUBITS = 4
FM_REPS = 2
ALPHAS = [0.1, 0.25, 0.5, 1.0]       # quantum-kernel bandwidth (input scaling)
CS = [0.1, 1.0, 10.0]


# ── data ──────────────────────────────────────────────────────────────────────

def load() -> pd.DataFrame:
    if not OUT_CSV.exists():
        build()
    df = pd.read_csv(OUT_CSV)
    df["log_radius"] = np.log10(df["pl_rade"])
    df["log_mass"] = np.log10(df["pl_bmasse"])
    df["eq_temp"] = df["pl_eqt"]
    df["log_insol"] = np.log10(df["pl_insol"].clip(lower=1e-4))
    df["log_st_rad"] = np.log10(df["st_rad"])
    return df


# ── quantum kernel ───────────────────────────────────────────────────────────

def feature_map():
    from qiskit.circuit.library import zz_feature_map
    return zz_feature_map(N_QUBITS, reps=FM_REPS, entanglement="linear")


def _sv_chunk(Z: np.ndarray) -> np.ndarray:
    from qiskit.quantum_info import Statevector
    fm = feature_map()
    return np.array([Statevector(fm.assign_parameters(z)).data for z in Z])


def statevectors(Z: np.ndarray, n_jobs: int = -1) -> np.ndarray:
    chunks = np.array_split(Z, max(1, len(Z) // 400))
    out = Parallel(n_jobs=n_jobs)(delayed(_sv_chunk)(c) for c in chunks)
    return np.vstack(out)


def fidelity_kernel(Sa: np.ndarray, Sb: np.ndarray) -> np.ndarray:
    return np.abs(Sa @ Sb.conj().T) ** 2


def _pca_pipe() -> object:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PCA(N_QUBITS, random_state=SEED), StandardScaler())


# ── metrics ──────────────────────────────────────────────────────────────────

def _fold_metrics(y, score, pred, prob=None) -> dict:
    m = {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
    if prob is not None:
        m["brier"] = brier_score_loss(y, prob)
    return m


def _summarize(folds: list[dict]) -> dict:
    keys = folds[0].keys()
    return {k: {"mean": round(float(np.mean([f[k] for f in folds])), 4),
                "std": round(float(np.std([f[k] for f in folds])), 4)} for k in keys}


def _pr_curve(y, score, n=40) -> list[list[float]]:
    p, r, _ = precision_recall_curve(y, score)
    idx = np.unique(np.linspace(0, len(p) - 1, n).astype(int))
    return [[round(float(r[i]), 4), round(float(p[i]), 4)] for i in idx]


# ── models ───────────────────────────────────────────────────────────────────

def make_hgb():
    base = HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                          learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=SEED)
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def make_logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))


def fit_qsvm(Z_tr, y_tr, inner_seed: int):
    """Inner-CV selection of bandwidth alpha and C. Returns (alpha, C, states_by_alpha)."""
    inner = StratifiedKFold(3, shuffle=True, random_state=inner_seed)
    best, states = (-1.0, None, None), {}
    for a in ALPHAS:
        S = statevectors(Z_tr * a)
        K = fidelity_kernel(S, S)
        states[a] = S
        for C in CS:
            aps = []
            for itr, iva in inner.split(Z_tr, y_tr):
                clf = SVC(kernel="precomputed", C=C, class_weight="balanced")
                clf.fit(K[np.ix_(itr, itr)], y_tr[itr])
                aps.append(average_precision_score(y_tr[iva], clf.decision_function(K[np.ix_(iva, itr)])))
            if np.mean(aps) > best[0]:
                best = (float(np.mean(aps)), a, C)
    return best[1], best[2], states


def main() -> None:
    t_all = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    df = load()
    lab = df[df["label"].notna()].reset_index(drop=True)
    unl = df[df["label"].isna()].reset_index(drop=True)
    X, y = lab[FEATURES].to_numpy(float), lab["label"].to_numpy(int)
    print(f"[habitability] labeled={len(lab)} positives={y.sum()} ({y.mean():.2%}) unlabeled={len(unl)}")

    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    names = ["hgb", "logreg", "rbf_svm", "qsvm", "rule"]
    folds = {k: [] for k in names}
    oof = {k: np.zeros(len(y)) for k in names}
    timing = {k: 0.0 for k in names}
    chosen = {"qsvm": [], "rbf_svm": []}
    rule = rule_label(lab).to_numpy()

    for f, (tr, te) in enumerate(outer.split(X, y)):
        print(f"[habitability] fold {f + 1}/5")
        # production model
        t = time.time(); m = make_hgb().fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        timing["hgb"] += time.time() - t
        oof["hgb"][te] = p; folds["hgb"].append(_fold_metrics(y[te], p, p >= 0.5, p))
        # baseline
        t = time.time(); m = make_logreg().fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        timing["logreg"] += time.time() - t
        oof["logreg"][te] = p; folds["logreg"].append(_fold_metrics(y[te], p, p >= 0.5, p))
        # shared 4-D PCA space for the SVM twins (fit on outer-train only)
        pipe = _pca_pipe().fit(X[tr]); Z_tr, Z_te = pipe.transform(X[tr]), pipe.transform(X[te])
        # classical twin
        t = time.time()
        gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"),
                          {"gamma": [0.05, 0.1, 0.25, 0.5, 1.0], "C": CS},
                          scoring="average_precision", cv=StratifiedKFold(3, shuffle=True, random_state=SEED + f))
        gs.fit(Z_tr, y[tr]); d = gs.decision_function(Z_te)
        timing["rbf_svm"] += time.time() - t
        chosen["rbf_svm"].append(gs.best_params_)
        oof["rbf_svm"][te] = d; folds["rbf_svm"].append(_fold_metrics(y[te], d, d > 0))
        # quantum kernel
        t = time.time()
        a, C, states = fit_qsvm(Z_tr, y[tr], SEED + f)
        clf = SVC(kernel="precomputed", C=C, class_weight="balanced")
        clf.fit(fidelity_kernel(states[a], states[a]), y[tr])
        d = clf.decision_function(fidelity_kernel(statevectors(Z_te * a), states[a]))
        timing["qsvm"] += time.time() - t
        chosen["qsvm"].append({"alpha": a, "C": C})
        oof["qsvm"][te] = d; folds["qsvm"].append(_fold_metrics(y[te], d, d > 0))
        # published rule
        r = rule[te]; oof["rule"][te] = r; folds["rule"].append(_fold_metrics(y[te], r, r >= 0.5))
        print("   " + "  ".join(f"{k}:PR-AUC={folds[k][-1]['pr_auc']:.3f}" for k in names))

    pooled = {k: {"pr_auc": round(float(average_precision_score(y, oof[k])), 4),
                  "roc_auc": round(float(roc_auc_score(y, oof[k])), 4)} for k in names}

    # ── final production model on all labeled data, score unlabeled planets ──
    final = make_hgb().fit(X, y)
    p_unl = final.predict_proba(unl[FEATURES].to_numpy(float))[:, 1] if len(unl) else np.array([])

    # ── final QSVM for live scoring ──
    pipe = _pca_pipe().fit(X); Z = pipe.transform(X)
    a, C, states = fit_qsvm(Z, y, SEED)
    qsvm = SVC(kernel="precomputed", C=C, class_weight="balanced")
    qsvm.fit(fidelity_kernel(states[a], states[a]), y)
    # Platt scaling on out-of-fold decision values (same idea as CalibratedClassifierCV, ensemble=False)
    platt = LogisticRegression(C=1e6).fit(oof["qsvm"].reshape(-1, 1), y)
    sv = qsvm.support_
    imp, sc1, pca, sc2 = (pipe.named_steps[k] for k in
                         ["simpleimputer", "standardscaler-1", "pca", "standardscaler-2"])
    qsvm_art = {
        "features": FEATURES, "n_qubits": N_QUBITS, "feature_map": f"zz_feature_map({N_QUBITS}, reps={FM_REPS}, entanglement='linear')",
        "alpha": a, "C": C,
        "impute_median": imp.statistics_.tolist(), "scaler1_mean": sc1.mean_.tolist(), "scaler1_scale": sc1.scale_.tolist(),
        "pca_components": pca.components_.tolist(), "pca_mean": pca.mean_.tolist(),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
        "scaler2_mean": sc2.mean_.tolist(), "scaler2_scale": sc2.scale_.tolist(),
        "sv_state_real": states[a][sv].real.round(7).tolist(), "sv_state_imag": states[a][sv].imag.round(7).tolist(),
        "dual_coef": qsvm.dual_coef_[0].tolist(), "intercept": float(qsvm.intercept_[0]),
        "platt_w": float(platt.coef_[0, 0]), "platt_c": float(platt.intercept_[0]),
        "probability": "P = 1 / (1 + exp(-(platt_w * decision + platt_c))), fit on out-of-fold decisions",
        "n_support": int(len(sv)), "train_size": int(len(y)),
    }
    # self-check: stored artifact reproduces sklearn decision values
    d_art = (fidelity_kernel(states[a][:50], states[a][sv]) @ qsvm.dual_coef_[0]) + qsvm.intercept_[0]
    assert np.allclose(d_art, qsvm.decision_function(fidelity_kernel(states[a][:50], states[a]))), "QSVM artifact mismatch"
    p_art = 1.0 / (1.0 + np.exp(-(qsvm_art["platt_w"] * d_art + qsvm_art["platt_c"])))
    p_skl = platt.predict_proba(d_art.reshape(-1, 1))[:, 1]
    assert np.allclose(p_art, p_skl, atol=1e-6), "QSVM Platt calibration mismatch"
    (ART / "qsvm.json").write_text(json.dumps(qsvm_art))

    # ── candidates: real planets ranked by calibrated probability ──
    cols = ["pl_name", "hostname", "sy_dist", "ra", "dec", "pl_rade", "pl_bmasse", "pl_insol",
            "pl_eqt", "st_teff", "st_rad", "discoverymethod", "disc_year"]
    c_lab = lab[cols].assign(p_habitable=oof["hgb"], p_source="out-of-fold", hwc_label=y,
                             qsvm_decision=oof["qsvm"])
    c_unl = unl[cols].assign(p_habitable=p_unl, p_source="final-model (newer than HWC snapshot)",
                             hwc_label=None, qsvm_decision=None)
    cand = pd.concat([c_lab, c_unl], ignore_index=True).sort_values("p_habitable", ascending=False)
    cand = cand[cand["p_habitable"] >= 0.02].head(300)
    cand = cand.astype(object).where(cand.notna(), None)
    for c in ["sy_dist", "ra", "dec", "pl_rade", "pl_bmasse", "pl_insol", "pl_eqt", "st_teff", "st_rad", "p_habitable", "qsvm_decision"]:
        cand[c] = cand[c].map(lambda v: None if v is None else round(float(v), 4))
    (ART / "candidates.json").write_text(json.dumps({"planets": cand.to_dict(orient="records")}, indent=1))

    meta = json.loads(OUT_META.read_text())
    metrics = {
        "task": "Exoplanet potential-habitability classification",
        "label_source": meta["label_source"], "hwc_last_update": meta.get("hwc_last_update"),
        "n_labeled": int(len(y)), "n_positive": int(y.sum()), "prevalence": round(float(y.mean()), 4),
        "n_unlabeled_scored": int(len(unl)),
        "features": FEATURES, "excluded_features": {"sy_dist": "distance does not affect habitability; used only to pick the nearest candidate"},
        "cv": "stratified 5-fold, seed 42; PCA/scaler/imputer and hyper-parameters fit inside each training fold",
        "models": {k: {"cv": _summarize(folds[k]), "pooled_oof": pooled[k], "train_eval_seconds": round(timing[k], 2)} for k in names},
        "baselines": {"prevalence_pr_auc": round(float(y.mean()), 4)},
        "chosen_hyperparameters": chosen,
        "qsvm_final": {"alpha": a, "C": C, "n_support": int(len(sv)), "qubits": N_QUBITS,
                       "pca_explained_variance": float(np.sum(pca.explained_variance_ratio_).round(4)),
                       "circuit_depth": int(feature_map().decompose().depth())},
        "pr_curves": {k: _pr_curve(y, oof[k]) for k in ["hgb", "logreg", "rbf_svm", "qsvm"]},
        "top_candidates": cand.head(10)[["pl_name", "sy_dist", "p_habitable", "p_source"]].to_dict(orient="records"),
        "total_seconds": round(time.time() - t_all, 1),
    }
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_model_card(metrics)
    print(json.dumps({k: {"pr_auc": v["cv"]["pr_auc"], "recall": v["cv"]["recall"],
                          "precision": v["cv"]["precision"]} for k, v in metrics["models"].items()}, indent=1))
    print(f"[habitability] prevalence PR-AUC={metrics['baselines']['prevalence_pr_auc']}  total={metrics['total_seconds']}s")


def write_model_card(m: dict) -> None:
    def row(k, label):
        c = m["models"][k]["cv"]
        brier = f"{c['brier']['mean']:.3f}" if "brier" in c else "n/a"
        return (f"| {label} | {c['pr_auc']['mean']:.3f} ± {c['pr_auc']['std']:.3f} | {c['roc_auc']['mean']:.3f} | "
                f"{c['recall']['mean']:.3f} | {c['precision']['mean']:.3f} | {brier} | {m['models'][k]['train_eval_seconds']:.1f}s |")

    q = m["qsvm_final"]
    card = f"""# Model card — Exoplanet habitability classifier (Prong 1)

_Generated by `backend/ml/train_habitability.py` from `metrics.json`. Do not edit numbers by hand._

## What it does
Ranks real confirmed exoplanets (NASA Exoplanet Archive `pscomppars`) by the probability that
the **PHL Habitable Worlds Catalog** would list them as potentially habitable. Chopsticks uses the
ranking to pick the nearest high-probability "safe harbor" for the demo.

## Data
- Features: {", ".join(m["features"])} (radius, mass, insolation and stellar radius are log10-scaled).
- Labels: {m["label_source"]}, catalog snapshot {m["hwc_last_update"]}.
- {m["n_labeled"]} labeled planets, {m["n_positive"]} positive (prevalence {m["prevalence"]:.2%}).
  {m["n_unlabeled_scored"]} newer Archive planets have no catalog label; they are scored but never trained on.
- Distance to Earth is deliberately **not** a feature; it is only used to choose the nearest candidate.

## Evaluation
{m["cv"]}. Recall/precision at threshold 0.5 (probabilities) or 0 (SVM decision values).

| Model | PR-AUC | ROC-AUC | Recall | Precision | Brier | CV time |
|---|---|---|---|---|---|---|
{row("hgb", "**Gradient boosting, calibrated (production)**")}
{row("logreg", "Logistic regression (baseline)")}
{row("rbf_svm", "Classical RBF-SVM, 4 PCA features")}
{row("qsvm", f"Quantum-kernel SVM, {q['qubits']} qubits")}
{row("rule", "Approximate HWC rule on Archive values (fixed 0.25–1.78 S⊕ flux band + size cut)")}
| Random scorer (prevalence) | {m["baselines"]["prevalence_pr_auc"]:.3f} | 0.500 | – | – | – | – |

### Quantum vs classical, same inputs
The QSVM and the RBF-SVM see exactly the same 4 PCA components
({q["pca_explained_variance"]:.1%} of feature variance). The quantum kernel is a
ZZFeatureMap ({q["qubits"]} qubits, reps={FM_REPS}, depth {q["circuit_depth"]}) fidelity kernel simulated exactly with
Qiskit `Statevector`; final bandwidth α={q["alpha"]}, C={q["C"]}, {q["n_support"]} support vectors.
Its live probability is Platt-scaled on the out-of-fold decision values, so it is calibrated to the
{m["prevalence"]:.1%} base rate and is usually lower than the gradient-boosting probability.
**No quantum advantage is claimed.** Four qubits are trivially simulable, and the comparison above is the
honest result on this dataset. The QSVM is included to show the formulation on real data and to give a
second, independently-built opinion on the selected destination.

## Intended use and limitations
- The labels encode a published rule of thumb (habitable-zone flux plus a rocky/water-world size cut),
  so the model learns to **emulate the catalog's criterion**. A high score means "the catalog would likely
  flag this planet", not "this planet is habitable". Atmospheres, tidal locking and stellar activity are unknown.
- Archive values (our features) and catalog values (the labels) can disagree slightly, and the HWC uses a
  star-temperature-dependent habitable zone, which is why the fixed-band rule above is not perfect.
- The 70 positives make every metric noisy; see the ± fold standard deviations.
- Probabilities shown for labeled planets are **out-of-fold** (the model never saw that planet's label).
"""
    (ART / "MODEL_CARD.md").write_text(card)


if __name__ == "__main__":
    main()
