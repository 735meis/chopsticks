"""
Train and evaluate the near-Earth-asteroid hazard classifier (Prong 2).

Task    : P(object is a JPL Potentially Hazardous Asteroid | orbital elements only).
Label   : JPL `pha` flag, which is *defined* as H <= 22 and Earth MOID <= 0.05 AU.
Features: osculating orbital elements a, e, i, om, w, q, ad (see FEATURES).
Leakage : H, MOID, diameter and survey-quality fields are excluded (see EXCLUDED).

Models (stratified 5-fold CV, same folds for all):
  * HistGradientBoosting (production)  - unweighted, so probabilities stay calibrated
  * Logistic regression (baseline)     - scaled, with sin/cos of the angles
  * Physics heuristic (no training)    - -min(|q - 1|, |Q - 1|): how close perihelion or aphelion is to 1 AU
  * Prevalence                         - random scorer
Reference rows (use the *excluded* columns, for context only): MOID alone, H alone.

Artifacts (ml/artifacts/hazard/):
  metrics.json      CV metrics, diagnostics, threat thresholds
  hgb_trees.json    final model exported for a pure-numpy forward pass (no sklearn at serve time)
  oof_lookup.json.gz out-of-fold probability for every catalogued NEA, keyed by name
  MODEL_CARD.md

Usage (from backend/):  python -m ml.train_hazard
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ml.data.build_neos import OUT_CSV, OUT_META, build

SEED = 42
ART = Path(__file__).resolve().parent / "artifacts" / "hazard"
FEATURES = ["a", "e", "i", "om", "w", "q", "ad"]
EXCLUDED = {
    "H (absolute magnitude)": "half of the PHA definition (H <= 22)",
    "moid (Earth MOID)": "the other half of the PHA definition (MOID <= 0.05 AU)",
    "diameter / albedo": "diameter is mostly estimated from H, so it encodes H",
    "data_arc, n_obs_used, condition_code, first_obs": "survey-quality fields; brighter (lower H) objects are found earlier and observed more, so these proxy H",
    "ma, tp, epoch": "epoch-dependent position along the orbit, not orbit shape",
    "engineered node distances / MOID approximations": "would hand-build the excluded MOID; the model only gets raw elements",
}
HGB_PARAMS = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                  n_iter_no_change=25, random_state=SEED)
HIGH_MIN_PRECISION = 0.5    # "high" threat: at least half of flagged objects are real PHAs
MEDIUM_MIN_RECALL = 0.9     # "medium" or above catches 90% of PHAs


# ── data / models ────────────────────────────────────────────────────────────

def load() -> pd.DataFrame:
    if not OUT_CSV.exists():
        build()
    return pd.read_csv(OUT_CSV)


def _angles(X: np.ndarray) -> np.ndarray:
    a, e, i, om, w, q, ad = X.T
    r = np.radians
    return np.column_stack([a, e, i, q, ad, np.sin(r(om)), np.cos(r(om)), np.sin(r(w)), np.cos(r(w))])


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**HGB_PARAMS)


def make_logreg():
    return make_pipeline(FunctionTransformer(_angles), StandardScaler(), LogisticRegression(max_iter=3000))


def heuristic_score(df: pd.DataFrame) -> np.ndarray:
    return -np.minimum(np.abs(df["q"].to_numpy() - 1.0), np.abs(df["ad"].to_numpy() - 1.0))


# ── metrics ──────────────────────────────────────────────────────────────────

def _fold_metrics(y, prob) -> dict:
    pred = (prob >= 0.5).astype(int)
    return {
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "brier": brier_score_loss(y, prob),
    }


def _rank_metrics(y, score) -> dict:
    return {"pr_auc": round(float(average_precision_score(y, score)), 4),
            "roc_auc": round(float(roc_auc_score(y, score)), 4)}


def _summarize(folds: list[dict]) -> dict:
    return {k: {"mean": round(float(np.mean([f[k] for f in folds])), 4),
                "std": round(float(np.std([f[k] for f in folds])), 4)} for k in folds[0]}


def _pr_curve(y, score, n=40) -> list[list[float]]:
    p, r, _ = precision_recall_curve(y, score)
    idx = np.unique(np.linspace(0, len(p) - 1, n).astype(int))
    return [[round(float(r[i]), 4), round(float(p[i]), 4)] for i in idx]


def _threat_thresholds(y, p) -> dict:
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]                     # align with thr
    hi_ok = np.where(prec >= HIGH_MIN_PRECISION)[0]
    t_high = float(thr[hi_ok[0]]) if len(hi_ok) else 0.5
    med_ok = np.where(rec >= MEDIUM_MIN_RECALL)[0]
    t_med = float(thr[med_ok[-1]]) if len(med_ok) else 0.1
    t_high, t_med = round(t_high, 3), round(min(t_med, t_high), 3)

    def at(t):
        flag = p >= t
        return {"threshold": t, "precision": round(float(y[flag].mean()), 4) if flag.any() else 0.0,
                "recall": round(float(flag[y == 1].mean()), 4), "share_of_neas_flagged": round(float(flag.mean()), 4)}
    return {"rule": f"high: OOF precision >= {HIGH_MIN_PRECISION}; medium: OOF recall >= {MEDIUM_MIN_RECALL}",
            "high": at(t_high), "medium_or_high": at(t_med)}


# ── export ───────────────────────────────────────────────────────────────────

def export_hgb(model: HistGradientBoostingClassifier) -> dict:
    trees = []
    for (pred,) in model._predictors:
        n = pred.nodes
        assert not n["is_categorical"].any()
        trees.append({
            "f": np.where(n["is_leaf"], -1, n["feature_idx"]).astype(int).tolist(),
            "t": n["num_threshold"].astype(float).tolist(),
            "m": n["missing_go_to_left"].astype(int).tolist(),
            "l": n["left"].astype(int).tolist(),
            "r": n["right"].astype(int).tolist(),
            "v": n["value"].astype(float).tolist(),
        })
    return {"features": FEATURES, "baseline": float(np.ravel(model._baseline_prediction)[0]),
            "link": "logistic", "trees": trees}


def predict_exported(exp: dict, X: np.ndarray) -> np.ndarray:
    """Pure-numpy forward pass; mirrored in prong2_hazards.py."""
    raw = np.full(len(X), exp["baseline"])
    for t in exp["trees"]:
        f, thr, m, left, right, v = (np.asarray(t[k]) for k in "ftmlrv")
        node = np.zeros(len(X), dtype=int)
        active = f[node] >= 0
        while active.any():
            idx = np.where(active)[0]
            nd = node[idx]
            x = X[idx, f[nd]]
            go_left = np.where(np.isnan(x), m[nd] == 1, x <= thr[nd])
            node[idx] = np.where(go_left, left[nd], right[nd])
            active = f[node] >= 0
        raw += v[node]
    return 1.0 / (1.0 + np.exp(-raw))


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    df = load()
    meta = json.loads(OUT_META.read_text())
    X = df[FEATURES].to_numpy(float)
    y = df["label"].to_numpy(int)
    print(f"[hazard] {len(df)} NEAs, {y.sum()} PHAs ({y.mean():.2%}), features={FEATURES}")

    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = {k: np.zeros(len(y)) for k in ("hgb", "logreg")}
    folds = {k: [] for k in oof}
    secs = {k: 0.0 for k in oof}
    n_iters = []
    for f, (tr, va) in enumerate(outer.split(X, y)):
        for k, make in (("hgb", make_hgb), ("logreg", make_logreg)):
            t0 = time.perf_counter()
            mdl = make().fit(X[tr], y[tr])
            oof[k][va] = mdl.predict_proba(X[va])[:, 1]
            secs[k] += time.perf_counter() - t0
            folds[k].append(_fold_metrics(y[va], oof[k][va]))
            if k == "hgb":
                n_iters.append(int(mdl.n_iter_))
        print(f"  fold {f}: hgb PR-AUC={folds['hgb'][-1]['pr_auc']:.3f}  logreg={folds['logreg'][-1]['pr_auc']:.3f}")

    heur = heuristic_score(df)
    heur_folds = [_rank_metrics(y[va], heur[va]) for _, va in outer.split(X, y)]

    # Context: what the excluded columns alone would score (never used as features).
    has = df["H"].notna() & df["moid"].notna()
    references = {
        "moid_only": {"score": "-MOID", **_rank_metrics(y[has], -df.loc[has, "moid"])},
        "h_only": {"score": "-H", **_rank_metrics(y[has], -df.loc[has, "H"])},
        "n": int(has.sum()),
    }

    # Diagnostics: separate the orbit half of the label from the size half.
    bright = (df["H"] <= 22).to_numpy()
    low_moid = (df["moid"] <= 0.05).to_numpy()
    diagnostics = {
        "orbit_half": {
            "description": "Among H <= 22 objects (size criterion already met), PHA <=> MOID <= 0.05. "
                           "This isolates how well orbital elements recover the close-approach geometry.",
            "n": int(bright.sum()), "prevalence": round(float(y[bright].mean()), 4),
            **_rank_metrics(y[bright], oof["hgb"][bright]),
        },
        "size_half": {
            "description": "Objects with MOID <= 0.05 AU that are NOT PHAs only because H > 22 (too small). "
                           "Orbital elements cannot see size, so this part of the label is invisible to the model "
                           "except through survey selection effects.",
            "n_low_moid": int(low_moid.sum()),
            "n_low_moid_too_faint": int((low_moid & ~bright).sum()),
            "share_low_moid_too_faint": round(float((low_moid & ~bright).sum() / max(low_moid.sum(), 1)), 4),
            "mean_p_low_moid_pha": round(float(oof["hgb"][low_moid & bright].mean()), 4),
            "mean_p_low_moid_too_faint": round(float(oof["hgb"][low_moid & ~bright].mean()), 4),
        },
        "calibration_bins": [],
    }
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (oof["hgb"] >= lo) & (oof["hgb"] < hi)
        if sel.any():
            diagnostics["calibration_bins"].append({"bin": [lo, round(min(hi, 1.0), 2)], "n": int(sel.sum()),
                                                    "mean_p": round(float(oof["hgb"][sel].mean()), 4),
                                                    "observed_rate": round(float(y[sel].mean()), 4)})

    thresholds = _threat_thresholds(y, oof["hgb"])

    # Final model on all data + export.
    t0 = time.perf_counter()
    final = make_hgb().fit(X, y)
    fit_s = time.perf_counter() - t0
    exp = export_hgb(final)
    p_sklearn = final.predict_proba(X)[:, 1]
    p_numpy = predict_exported(exp, X)
    max_err = float(np.max(np.abs(p_sklearn - p_numpy)))
    assert max_err < 1e-9, f"numpy export disagrees with sklearn: {max_err}"
    X_nan = X[:200].copy()
    X_nan[::3, 2] = np.nan
    assert np.allclose(final.predict_proba(X_nan)[:, 1], predict_exported(exp, X_nan), atol=1e-9)
    (ART / "hgb_trees.json").write_text(json.dumps(exp, separators=(",", ":")))

    # Permutation importance on the last CV fold's held-out data (model never saw it).
    tr, va = list(outer.split(X, y))[-1]
    imp = permutation_importance(make_hgb().fit(X[tr], y[tr]), X[va], y[va], scoring="average_precision",
                                 n_repeats=5, random_state=SEED)
    importance = sorted(({"feature": f, "drop_in_pr_auc": round(float(m), 4)}
                         for f, m in zip(FEATURES, imp.importances_mean)), key=lambda d: -d["drop_in_pr_auc"])

    lookup = {"key": "name (SBDB full_name, whitespace-normalised; equals NASA NeoWs `name`)",
              "scale": 1000, "names": df["name"].tolist(),
              "p": np.rint(oof["hgb"] * 1000).astype(int).tolist(),
              "pha": y.tolist()}
    with gzip.open(ART / "oof_lookup.json.gz", "wt") as fh:
        json.dump(lookup, fh, separators=(",", ":"))

    prev = float(y.mean())
    metrics = {
        "task": "P(JPL PHA flag | orbital elements)",
        "dataset": meta,
        "features": FEATURES,
        "excluded_features": EXCLUDED,
        "n": int(len(y)), "n_positive": int(y.sum()), "prevalence": round(prev, 4),
        "cv": "Stratified 5-fold CV (seed 42), identical folds for every model",
        "models": {
            "hgb": {"cv": _summarize(folds["hgb"]), "pooled_oof": _rank_metrics(y, oof["hgb"]),
                    "train_eval_seconds": round(secs["hgb"], 2), "params": HGB_PARAMS,
                    "trees_per_fold": n_iters, "pr_curve": _pr_curve(y, oof["hgb"])},
            "logreg": {"cv": _summarize(folds["logreg"]), "pooled_oof": _rank_metrics(y, oof["logreg"]),
                       "train_eval_seconds": round(secs["logreg"], 2), "pr_curve": _pr_curve(y, oof["logreg"])},
        },
        "baselines": {
            "physics_heuristic": {"score": "-min(|q-1|, |Q-1|) in AU", "cv": _summarize(heur_folds),
                                  "pooled": _rank_metrics(y, heur), "pr_curve": _pr_curve(y, heur)},
            "prevalence": {"pr_auc": round(prev, 4), "roc_auc": 0.5, "brier": round(prev * (1 - prev), 4)},
        },
        "references_using_excluded_columns": references,
        "diagnostics": diagnostics,
        "permutation_importance_fold4": importance,
        "threat_thresholds": thresholds,
        "final_model": {"n_trees": len(exp["trees"]), "n_nodes": sum(len(t["f"]) for t in exp["trees"]),
                        "fit_seconds": round(fit_s, 2), "export_max_abs_error": max_err},
    }
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=1))
    write_model_card(metrics)

    h, lr = metrics["models"]["hgb"]["cv"], metrics["models"]["logreg"]["cv"]
    print(f"[hazard] HGB     PR-AUC {h['pr_auc']['mean']:.3f}±{h['pr_auc']['std']:.3f} ROC {h['roc_auc']['mean']:.3f} "
          f"Brier {h['brier']['mean']:.4f}")
    print(f"[hazard] LogReg  PR-AUC {lr['pr_auc']['mean']:.3f}±{lr['pr_auc']['std']:.3f} ROC {lr['roc_auc']['mean']:.3f}")
    print(f"[hazard] Heuristic PR-AUC {metrics['baselines']['physics_heuristic']['pooled']['pr_auc']:.3f}  "
          f"prevalence {prev:.3f}")
    print(f"[hazard] references: {json.dumps(references)}")
    print(f"[hazard] orbit half: {json.dumps({k: v for k, v in diagnostics['orbit_half'].items() if k != 'description'})}")
    print(f"[hazard] size half : {json.dumps({k: v for k, v in diagnostics['size_half'].items() if k != 'description'})}")
    print(f"[hazard] thresholds: {json.dumps(thresholds)}")
    print(f"[hazard] importance: {importance}")
    print(f"[hazard] export: {metrics['final_model']}")
    for p in sorted(ART.iterdir()):
        print(f"  {p.name:22s} {p.stat().st_size / 1024:8.1f} KB")


def write_model_card(m: dict) -> None:
    def row(k, label):
        c = m["models"][k]["cv"]
        return (f"| {label} | {c['pr_auc']['mean']:.3f} ± {c['pr_auc']['std']:.3f} | {c['roc_auc']['mean']:.3f} | "
                f"{c['recall']['mean']:.3f} | {c['precision']['mean']:.3f} | {c['brier']['mean']:.4f} |")

    b, ref, d, t = m["baselines"], m["references_using_excluded_columns"], m["diagnostics"], m["threat_thresholds"]
    hc = b["physics_heuristic"]["cv"]
    excluded = "\n".join(f"| {k} | {v} |" for k, v in m["excluded_features"].items())
    calib = "\n".join(f"| {c['bin'][0]:.2f}–{c['bin'][1]:.2f} | {c['n']} | {c['mean_p']:.3f} | {c['observed_rate']:.3f} |"
                      for c in d["calibration_bins"])
    imp = ", ".join(f"{i['feature']} ({i['drop_in_pr_auc']:+.3f})" for i in m["permutation_importance_fold4"])
    o, s = d["orbit_half"], d["size_half"]
    card = f"""# Model card — Near-Earth asteroid hazard classifier (Prong 2)

_Generated by `backend/ml/train_hazard.py` from `metrics.json`. Do not edit numbers by hand._

## What it does
Estimates the probability that a near-Earth asteroid is a JPL **Potentially Hazardous Asteroid (PHA)**
from its **orbital elements alone**. Chopsticks uses it to turn each object in NASA's live 7-day NeoWs
close-approach feed into a high / medium / low threat on the navigation grid. It replaces the old
hand-written "diameter × velocity" score.

## Data
- Source: {m["dataset"]["source"]}, downloaded {m["dataset"]["downloaded"]}.
- {m["n"]} near-Earth asteroids with a PHA flag and complete elements; {m["n_positive"]} PHAs
  (prevalence {m["prevalence"]:.2%}).
- Features: `{"`, `".join(m["features"])}` (semi-major axis, eccentricity, inclination, node,
  argument of perihelion, perihelion and aphelion distance).

## Label leakage: what is excluded and why
JPL defines a PHA as **H ≤ 22 and Earth MOID ≤ 0.05 AU**. That rule reproduces the catalog flag for
{m["dataset"]["definition_rule_agreement"]:.2%} of objects, so any feature carrying H or MOID would let
the model read the answer off the definition.

| Excluded | Why |
|---|---|
{excluded}

The orbital elements do geometrically determine MOID, so the model has to *learn* that geometry
instead of reading a column. No input measures size; orbit shape carries only indirect size information
through survey selection effects (see *Size half* below).

## Evaluation
{m["cv"]}. Recall/precision are at p ≥ 0.5, which is a poor operating point for a
{m["prevalence"]:.1%}-prevalence label; the thresholds the app actually uses are under *Threat levels* below.

| Model | PR-AUC | ROC-AUC | Recall | Precision | Brier |
|---|---|---|---|---|---|
{row("hgb", "**Gradient boosting (production)**")}
{row("logreg", "Logistic regression (baseline)")}
| Physics heuristic, −min(\\|q−1\\|, \\|Q−1\\|) (no training) | {hc["pr_auc"]["mean"]:.3f} ± {hc["pr_auc"]["std"]:.3f} | {hc["roc_auc"]["mean"]:.3f} | – | – | – |
| Random scorer (prevalence) | {b["prevalence"]["pr_auc"]:.3f} | 0.500 | – | – | {b["prevalence"]["brier"]:.4f} |

**For context only** (these use the excluded columns, so they are not candidates):
MOID alone scores PR-AUC {ref["moid_only"]["pr_auc"]:.3f}, H alone {ref["h_only"]["pr_auc"]:.3f}.
Neither half of the definition ranks PHAs well by itself, because each half is only a necessary condition.

The intuitive physics heuristic (orbit passes near 1 AU) scores **below random**: most objects on
Earth-approaching orbits are small, so they fail the size half of the definition.

### Where the errors come from
- **Orbit half.** Among the {o["n"]} objects bright enough to qualify (H ≤ 22), PHA status depends only
  on MOID. There the model reaches PR-AUC {o["pr_auc"]:.3f} (ROC-AUC {o["roc_auc"]:.3f}) against a
  {o["prevalence"]:.1%} base rate, so it recovers part, not all, of the close-approach geometry from raw elements.
- **Size half.** {s["n_low_moid_too_faint"]} of the {s["n_low_moid"]} objects with MOID ≤ 0.05 AU
  ({s["share_low_moid_too_faint"]:.0%}) are not PHAs only because they are too small. Orbits cannot see size,
  so the model gives these an average p = {s["mean_p_low_moid_too_faint"]:.3f} versus {s["mean_p_low_moid_pha"]:.3f}
  for the real PHAs on similar orbits. What separation exists comes from survey selection effects
  (small objects are mostly discovered when they pass close to Earth), not from the physics of the label.
  This is also why the model can beat MOID alone without seeing MOID.
- Permutation importance (drop in PR-AUC, held-out fold): {imp}.

### Calibration (pooled out-of-fold)
| p bin | n | mean p | observed PHA rate |
|---|---|---|---|
{calib}

## Threat levels used in the app
Thresholds are chosen on out-of-fold probabilities: {t["rule"]}.
- **High**: p ≥ {t["high"]["threshold"]} (precision {t["high"]["precision"]:.2f}, recall {t["high"]["recall"]:.2f},
  {t["high"]["share_of_neas_flagged"]:.1%} of NEAs).
- **Medium**: {t["medium_or_high"]["threshold"]} ≤ p < {t["high"]["threshold"]} (medium-or-high recall
  {t["medium_or_high"]["recall"]:.2f}, {t["medium_or_high"]["share_of_neas_flagged"]:.1%} of NEAs flagged).
- **Low**: everything else.

## Serving
- Objects already in the catalog snapshot get their **out-of-fold** probability (`oof_lookup.json.gz`), so the
  app never shows a probability from a model that trained on that object's label.
- Objects newer than the snapshot get their elements from the JPL SBDB API and are scored with the final
  model ({m["final_model"]["n_trees"]} trees), exported to `hgb_trees.json` and evaluated in pure numpy
  (max error vs. sklearn {m["final_model"]["export_max_abs_error"]:.1e}).
- If both lookups fail, the app falls back to the old size × velocity heuristic and labels the hazard
  `threat_source: "heuristic"`.

## Intended use and limitations
- This is a **triage model for a demo**, not a planetary-defense tool. JPL computes PHA status exactly from
  H and MOID; this model shows how much of that status is predictable from orbit shape alone.
- PHA status is a long-term orbital property. It says nothing about a specific close approach, and the
  NeoWs miss distance is not used.
- Elements are osculating at the SBDB epoch; long-term perturbations are ignored.
"""
    (ART / "MODEL_CARD.md").write_text(card)


if __name__ == "__main__":
    main()
