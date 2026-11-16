"""
Build the labeled exoplanet habitability dataset.

Features : NASA Exoplanet Archive `pscomppars` (one row per confirmed planet), via TAP.
Labels   : PHL Habitable Worlds Catalog (HWC), column P_HABITABLE
           (0 = not potentially habitable, 1 = conservative sample, 2 = optimistic sample).
           A planet is positive if P_HABITABLE >= 1.

Planets in the Archive that are newer than the HWC snapshot have no label. They are
kept in the output with label = NaN so they can be scored, but never trained on.

If the HWC is unreachable, `--label-source rule` labels planets with the published
criterion the HWC itself is built on (optimistic habitable zone of Kopparapu et al.
2013/2014, expressed as stellar flux, plus a rocky/water-world size cut). The output
records which label source was used.

Usage:
    python -m ml.data.build_exoplanets            # from backend/
    python -m ml.data.build_exoplanets --refresh  # re-download
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent / "cache"
OUT_CSV = CACHE / "exoplanets_labeled.csv"
OUT_META = CACHE / "exoplanets_labeled.meta.json"

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
ARCHIVE_COLUMNS = [
    "pl_name", "hostname", "discoverymethod", "disc_year",
    "pl_rade", "pl_bmasse", "pl_eqt", "pl_insol", "pl_orbsmax", "pl_orbper", "pl_orbeccen",
    "st_teff", "st_rad", "st_mass", "sy_dist", "ra", "dec",
]
HWC_URLS = [
    "https://www.hpcf.upr.edu/~abel/phl/hwc/data/hwc.csv",
]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def fetch_archive(refresh: bool) -> pd.DataFrame:
    path = CACHE / "pscomppars.csv"
    if refresh or not path.exists():
        query = f"select {','.join(ARCHIVE_COLUMNS)} from pscomppars"
        print(f"[exoplanets] TAP query -> {TAP_URL}")
        r = requests.get(TAP_URL, params={"query": query, "format": "csv"}, timeout=120)
        r.raise_for_status()
        path.write_text(r.text)
    df = pd.read_csv(path)
    print(f"[exoplanets] archive rows: {len(df)}")
    return df


def fetch_hwc(refresh: bool) -> pd.DataFrame | None:
    path = CACHE / "hwc.csv"
    if refresh or not path.exists():
        for url in HWC_URLS:
            try:
                print(f"[exoplanets] HWC download -> {url}")
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                pd.read_csv(io.StringIO(r.text), nrows=2)  # sanity parse
                path.write_text(r.text)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"[exoplanets] HWC unavailable from {url}: {exc}")
    if not path.exists():
        return None
    return pd.read_csv(path)


def rule_label(df: pd.DataFrame) -> pd.Series:
    """Fallback label: optimistic HZ (Kopparapu 2014 'recent Venus'/'early Mars' fluxes,
    approximated as 0.25 <= S <= 1.78 S_earth) and size 0.5–2.5 R_earth (or 0.1–10 M_earth
    when radius is unknown). Mirrors the HWC's own published selection criterion."""
    s = df["pl_insol"]
    in_hz = (s >= 0.25) & (s <= 1.78)
    r, m = df["pl_rade"], df["pl_bmasse"]
    size_ok = np.where(r.notna(), (r >= 0.5) & (r <= 2.5), (m >= 0.1) & (m <= 10))
    lab = (in_hz & size_ok).astype(float)
    lab[s.isna() | (r.isna() & m.isna())] = 0.0
    return lab


def build(refresh: bool = False, label_source: str = "hwc") -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    arc = fetch_archive(refresh)
    arc["key"] = arc["pl_name"].map(_norm)

    meta: dict = {"archive_rows": int(len(arc)), "archive_table": "pscomppars"}
    hwc = fetch_hwc(refresh) if label_source == "hwc" else None

    if hwc is not None:
        hwc = hwc[["P_NAME", "P_HABITABLE", "P_UPDATE"]].copy()
        hwc["key"] = hwc["P_NAME"].map(_norm)
        hwc = hwc.drop_duplicates("key")
        df = arc.merge(hwc[["key", "P_HABITABLE"]], on="key", how="left")
        df["label"] = (df["P_HABITABLE"] >= 1).astype(float)
        df.loc[df["P_HABITABLE"].isna(), "label"] = np.nan
        meta.update({
            "label_source": "PHL Habitable Worlds Catalog (P_HABITABLE >= 1)",
            "hwc_rows": int(len(hwc)),
            "hwc_last_update": str(hwc["P_UPDATE"].max()),
            "hwc_positive": int((hwc["P_HABITABLE"] >= 1).sum()),
            "matched_rows": int(df["label"].notna().sum()),
            "unmatched_hwc_positive": sorted(
                set(hwc.loc[hwc["P_HABITABLE"] >= 1, "key"]) - set(arc["key"])
            ),
        })
        df = df.drop(columns=["P_HABITABLE"])
    else:
        print("[exoplanets] using published-criterion fallback labels")
        df = arc.copy()
        df["label"] = rule_label(df)
        meta.update({"label_source": "rule: optimistic HZ flux + size cut (HWC criterion)",
                     "matched_rows": int(len(df))})

    labeled = df["label"].notna()
    meta.update({
        "labeled_rows": int(labeled.sum()),
        "positives": int((df["label"] == 1).sum()),
        "unlabeled_rows": int((~labeled).sum()),
        "missing_fraction": {c: round(float(df.loc[labeled, c].isna().mean()), 3)
                             for c in ["pl_rade", "pl_bmasse", "pl_eqt", "pl_insol",
                                       "st_teff", "st_rad", "sy_dist"]},
    })
    df.drop(columns=["key"]).to_csv(OUT_CSV, index=False)
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "unmatched_hwc_positive"}, indent=2))
    print(f"[exoplanets] HWC positives not found in archive: {len(meta.get('unmatched_hwc_positive', []))}")
    print(f"[exoplanets] wrote {OUT_CSV}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--label-source", choices=["hwc", "rule"], default="hwc")
    a = ap.parse_args()
    build(refresh=a.refresh, label_source=a.label_source)
    sys.exit(0)
