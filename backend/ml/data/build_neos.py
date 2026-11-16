"""
Build the labeled near-Earth-asteroid (NEA) hazard dataset.

Source : JPL Small-Body Database Query API (sbdb_query.api), all asteroids in the NEO group.
Label  : JPL's `pha` flag (Potentially Hazardous Asteroid).

PHA is *defined* as absolute magnitude H <= 22 AND Earth MOID <= 0.05 AU. Training on H,
MOID, or anything derived from them (estimated diameter, MOID in lunar distances) would let
a model read the answer off the definition. Those columns are kept in the cached CSV only
to verify the definition and analyse the label; ml/train_hazard.py never uses them as
features. See FEATURES / EXCLUDED in that script.

Usage (from backend/):
    python -m ml.data.build_neos            # uses cache if present
    python -m ml.data.build_neos --refresh  # re-download (~43k rows, a few MB)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent / "cache"
RAW_JSON = CACHE / "sbdb_neos.json"
OUT_CSV = CACHE / "neos_labeled.csv"
OUT_META = CACHE / "neos_labeled.meta.json"

SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
ORBIT_FIELDS = ["a", "e", "i", "om", "w", "q", "ad"]
LEAKY_FIELDS = ["H", "moid", "diameter"]
FIELDS = ["spkid", "full_name", "pdes", "pha", *LEAKY_FIELDS, *ORBIT_FIELDS, "first_obs"]


def name_key(name: str) -> str:
    """Join key shared with NASA NeoWs: SBDB full_name and NeoWs name match once trimmed."""
    return " ".join(str(name).split())


def fetch(refresh: bool) -> dict:
    if refresh or not RAW_JSON.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"[neos] SBDB query -> {SBDB_URL}")
        r = requests.get(SBDB_URL, params={"fields": ",".join(FIELDS), "sb-kind": "a", "sb-group": "neo"},
                         timeout=180)
        r.raise_for_status()
        RAW_JSON.write_text(r.text)
    return json.loads(RAW_JSON.read_text())


def build(refresh: bool = False) -> pd.DataFrame:
    raw = fetch(refresh)
    df = pd.DataFrame(raw["data"], columns=raw["fields"])
    for c in [*LEAKY_FIELDS, *ORBIT_FIELDS]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["name"] = df["full_name"].map(name_key)
    df["first_obs_year"] = pd.to_datetime(df["first_obs"], errors="coerce").dt.year
    df["label"] = df["pha"].map({"Y": 1, "N": 0})

    n_total = len(df)
    df = df[df["label"].notna() & df[ORBIT_FIELDS].notna().all(axis=1)].copy()
    df["label"] = df["label"].astype(int)

    # The definition check: H <= 22 and MOID <= 0.05 AU should reproduce JPL's flag.
    has_hm = df["H"].notna() & df["moid"].notna()
    rule = (df["H"] <= 22.0) & (df["moid"] <= 0.05)
    agree = float((rule[has_hm].astype(int) == df.loc[has_hm, "label"]).mean())

    df = df.drop(columns=["full_name", "first_obs"])
    df.to_csv(OUT_CSV, index=False)
    meta = {
        "source": "JPL SBDB Query API (sb-kind=a, sb-group=neo)",
        "downloaded": dt.datetime.fromtimestamp(RAW_JSON.stat().st_mtime, dt.timezone.utc).isoformat(timespec="seconds"),
        "sbdb_count": int(raw.get("count", n_total)),
        "n_rows": int(len(df)),
        "n_dropped_no_label_or_orbit": int(n_total - len(df)),
        "n_pha": int(df["label"].sum()),
        "prevalence": round(float(df["label"].mean()), 4),
        "definition_rule_agreement": round(agree, 5),
        "definition": "PHA = (H <= 22) and (MOID <= 0.05 AU)",
        "moid_ok_but_too_faint": int(((df["moid"] <= 0.05) & (df["H"] > 22)).sum()),
        "moid_ok": int((df["moid"] <= 0.05).sum()),
    }
    OUT_META.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    build(ap.parse_args().refresh)
