from __future__ import annotations
import requests
import gzip
import json
import math
import os
import random
import datetime
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

import mission
from local_env import load_env_file

logger = logging.getLogger(__name__)

# Get a free key at https://api.nasa.gov. DEMO_KEY works but is heavily rate-limited.
# Set it in the shell or in backend/.env (gitignored); the shell wins.
load_env_file()
NASA_API_KEY = os.environ.get("NASA_API_KEY") or "DEMO_KEY"
NASA_BASE_URL = "https://api.nasa.gov/neo/rest/v1/feed"
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
GRID_SIZE = 100
HAZARD_ART = Path(__file__).resolve().parent / "ml" / "artifacts" / "hazard"
MAX_LIVE_SBDB = 12          # cap on per-request SBDB lookups for objects newer than the snapshot
_LEVEL_WEIGHT = {"high": 9, "medium": 5, "low": 2}

# ── A-2: Raw API fetch ────────────────────────────────────────────────────────

def fetch_nasa_neos() -> list:
    today = datetime.date.today()
    end_date = (today + datetime.timedelta(days=7)).isoformat()
    try:
        resp = requests.get(
            NASA_BASE_URL,
            params={"start_date": today.isoformat(), "end_date": end_date, "api_key": NASA_API_KEY},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        raw: list = []
        for date_neos in data["near_earth_objects"].values():
            raw.extend(date_neos)
        return raw
    except Exception as exc:
        logger.warning("NASA NeoWs fetch failed: %s — using fallback hazards", exc)
        return []

# ── A-3: Extract key fields per NEO ──────────────────────────────────────────

def parse_neo(neo: dict) -> dict | None:
    try:
        close_approaches = neo.get("close_approach_data", [])
        if not close_approaches:
            return None

        diam = neo["estimated_diameter"]["kilometers"]
        diameter_km = (diam["estimated_diameter_min"] + diam["estimated_diameter_max"]) / 2
        velocity_kmh = float(close_approaches[0]["relative_velocity"]["kilometers_per_hour"])

        return {
            "id": neo["id"],
            "name": neo["name"],
            "diameter_km": diameter_km,
            "velocity_kmh": velocity_kmh,
            "nasa_pha": bool(neo.get("is_potentially_hazardous_asteroid", False)),
        }
    except (KeyError, ValueError, IndexError) as exc:
        logger.warning("Skipping malformed NEO record (%s): %s", neo.get("id"), exc)
        return None

# ── A-4: Normalize to threat weight 1–10 ─────────────────────────────────────

def compute_threat_weight(diameter_km: float, velocity_kmh: float) -> int:
    """Legacy size × velocity heuristic. Only used if the ML model cannot score an object."""
    # Log-normalize diameter over [0.001, 10] km → [0, 1]
    # Formula: (log10(d) - log10(0.001)) / (log10(10) - log10(0.001)) = (log10(d) + 3) / 4
    d = max(0.001, min(diameter_km, 10.0))
    norm_d = (math.log10(d) + 3.0) / 4.0
    norm_d = max(0.0, min(norm_d, 1.0))

    # Linear-normalize velocity over [0, 100 000] km/h → [0, 1]
    norm_v = min(velocity_kmh, 100_000.0) / 100_000.0

    raw = (norm_d * 0.4 + norm_v * 0.6) * 9 + 1
    return min(max(round(raw), 1), 10)

# ── A-4b: ML hazard model (ml/train_hazard.py) ───────────────────────────────

def _name_key(name: str) -> str:
    return " ".join(str(name).split())


@lru_cache(maxsize=1)
def _hazard_model() -> dict | None:
    try:
        trees = json.loads((HAZARD_ART / "hgb_trees.json").read_text())
        metrics = json.loads((HAZARD_ART / "metrics.json").read_text())
        with gzip.open(HAZARD_ART / "oof_lookup.json.gz", "rt") as fh:
            lk = json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("Hazard model artifacts unavailable (%s) — using heuristic", exc)
        return None
    for t in trees["trees"]:
        for k in "ftmlrv":
            t[k] = np.asarray(t[k])
    th = metrics["threat_thresholds"]
    return {
        "trees": trees,
        "lookup": {n: p / lk["scale"] for n, p in zip(lk["names"], lk["p"])},
        "t_high": th["high"]["threshold"],
        "t_medium": th["medium_or_high"]["threshold"],
        "snapshot": metrics["dataset"]["downloaded"],
    }


def predict_pha(exp: dict, x: np.ndarray) -> float:
    """Pure-numpy forward pass of the exported HistGradientBoosting model (one object)."""
    raw = exp["baseline"]
    for t in exp["trees"]:
        node = 0
        while t["f"][node] >= 0:
            v = x[t["f"][node]]
            left = bool(t["m"][node]) if math.isnan(v) else v <= t["t"][node]
            node = t["l"][node] if left else t["r"][node]
        raw += t["v"][node]
    return 1.0 / (1.0 + math.exp(-raw))


def fetch_sbdb_elements(neo_id: str) -> np.ndarray | None:
    """Orbital elements for one object from JPL SBDB (accepts the NeoWs id)."""
    try:
        resp = requests.get(SBDB_URL, params={"sstr": neo_id, "full-prec": "1"}, timeout=6)
        resp.raise_for_status()
        el = {e["name"]: e["value"] for e in resp.json()["orbit"]["elements"]}
        return np.array([float(el[k]) if el.get(k) is not None else np.nan
                         for k in ("a", "e", "i", "om", "w", "q", "ad")])
    except Exception as exc:
        logger.warning("SBDB lookup failed for %s: %s", neo_id, exc)
        return None


def _level(p: float, model: dict) -> str:
    if p >= model["t_high"]:
        return "high"
    if p >= model["t_medium"]:
        return "medium"
    return "low"


def score_neos(parsed: list[dict]) -> list[dict]:
    """
    Attach p_pha, threat level and threat_source to each parsed NeoWs object.
    model_oof  : out-of-fold probability from the catalog snapshot (model never saw this label)
    model_live : object newer than the snapshot, elements fetched from SBDB, scored by the final model
    heuristic  : model unavailable, legacy size × velocity score
    """
    model = _hazard_model()
    misses: list[dict] = []
    for neo in parsed:
        p = model["lookup"].get(_name_key(neo["name"])) if model else None
        if p is not None:
            neo.update(p_pha=p, threat_source="model_oof")
        else:
            misses.append(neo)

    if model and misses:
        batch = misses[:MAX_LIVE_SBDB]
        with ThreadPoolExecutor(max_workers=6) as pool:
            elements = list(pool.map(lambda n: fetch_sbdb_elements(n["id"]), batch))
        for neo, x in zip(batch, elements):
            if x is not None:
                neo.update(p_pha=predict_pha(model["trees"], x), threat_source="model_live")

    for neo in parsed:
        if "p_pha" in neo:
            neo["p_pha"] = round(float(neo["p_pha"]), 3)
            neo["threat"] = _level(neo["p_pha"], model)
            neo["threat_weight"] = _LEVEL_WEIGHT[neo["threat"]]
        else:
            neo.update(p_pha=None, threat_source="heuristic",
                       threat_weight=compute_threat_weight(neo["diameter_km"], neo["velocity_kmh"]))
    return parsed


def hazard_model_summary(hazards: list[dict]) -> dict:
    """How the live asteroid threats were scored, and how they line up with NASA's own PHA flag."""
    model = _hazard_model()
    ast = [h for h in hazards if h.get("type") == "asteroid" and "threat_source" in h]
    scored = [h for h in ast if h.get("p_pha") is not None]
    nasa = [h for h in scored if h.get("nasa_pha")]
    sources: dict[str, int] = {}
    levels: dict[str, int] = {}
    for h in ast:
        sources[h["threat_source"]] = sources.get(h["threat_source"], 0) + 1
        if "threat" in h:
            levels[h["threat"]] = levels.get(h["threat"], 0) + 1
    return {
        "model": "HistGradientBoosting on orbital elements (no H / MOID / diameter)",
        "catalog_snapshot": model["snapshot"] if model else None,
        "thresholds": {"high": model["t_high"], "medium": model["t_medium"]} if model else None,
        "n_asteroids": len(ast),
        "threat_source_counts": sources,
        "threat_level_counts": levels,
        "nasa_pha_in_feed": len(nasa),
        "nasa_pha_rated_medium_or_high": sum(h["threat"] in ("high", "medium") for h in nasa),
        "mean_p_nasa_pha": round(float(np.mean([h["p_pha"] for h in nasa])), 3) if nasa else None,
        "mean_p_not_pha": round(float(np.mean([h["p_pha"] for h in scored if not h.get("nasa_pha")])), 3)
        if len(scored) > len(nasa) else None,
    }

# ── A-5: Grid placement, seeded by (mission seed, object ID) ─────────────────
# The 100×100 grid is a schematic, so positions are drawn per mission: the same seed always gives
# the same layout, a new run gives a new one.

def map_to_grid(neo_id: str, seed: int) -> tuple[int, int]:
    return mission.place(f"neo:{neo_id}", seed)

# ── A-6: Orbital debris clusters (synthetic Kessler-syndrome, seeded per mission) ─

_DEBRIS_NAMES = [
    "Soyuz-MR Fragment", "Iridium-33 Cluster", "Fengyun-1C Remnant",
    "Cosmos-954 Shard",  "DMSP-5D Debris",     "Envisat Fragment",
    "NOAA-16 Shard",     "ISS Debris Field",   "Cosmos-2251 Piece",
]

def generate_debris_hazards(seed: int) -> list[dict]:
    """Synthetic orbital debris clusters (clearly labelled as such), laid out per mission seed."""
    rng = random.Random(f"debris:{seed}")

    hazards: list[dict] = []
    for i in range(rng.randint(2, 3)):          # 2-3 clusters
        cx, cy = mission.place(f"debris-cluster:{i}", seed, 15, 82)
        for j in range(rng.randint(2, 4)):       # 2-4 pieces per cluster
            for _ in range(16):
                x = max(5, min(95, cx + rng.randint(-10, 10)))
                y = max(5, min(95, cy + rng.randint(-10, 10)))
                if mission.clear_of_endpoints(x, y, seed):
                    break
            else:
                x, y = cx, cy
            hazards.append({
                "id":           f"DEB{seed}{i}{j}",
                "name":         rng.choice(_DEBRIS_NAMES),
                "x":            x,
                "y":            y,
                "threat_weight": rng.randint(3, 6),
                "type":         "debris",
            })
    return hazards


# ── A-7: Solar flare zones from NOAA DONKI (no API key required) ──────────────

_FLARE_CLASS = {"X": 9, "M": 6, "C": 3, "B": 1, "A": 1}

def fetch_solar_flares(seed: int) -> list[dict]:
    """Fetch recent solar flare events from NOAA DONKI — no API key needed."""
    try:
        start = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()
        end   = datetime.date.today().isoformat()
        resp  = requests.get(
            "https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/FLR",
            params={"startDate": start, "endDate": end},
            timeout=10,
        )
        resp.raise_for_status()
        flares = resp.json()
        if not isinstance(flares, list):
            return []

        hazards: list[dict] = []
        for flare in flares:
            ct    = (flare.get("classType") or "C1.0").strip()
            base  = _FLARE_CLASS.get(ct[0].upper(), 3) if ct else 3
            try:
                tw = min(10, base + int(float(ct[1:]) / 3))
            except (ValueError, IndexError):
                tw = base

            flr_id = flare.get("flrID", "unknown")
            x, y   = mission.place(f"flare:{flr_id}", seed)
            hazards.append({
                "id":           flr_id,
                "name":         f"Solar Flare {ct}",
                "x":            x,
                "y":            y,
                "threat_weight": tw,
                "type":         "solar_flare",
            })
        return hazards
    except Exception as exc:
        logger.warning("DONKI solar flare fetch failed: %s — omitting solar data", exc)
        return []


# ── A-8: Public entry point ───────────────────────────────────────────────────

_FALLBACK_HAZARDS = [
    {"id": "FB001", "name": "Fallback-Alpha",   "x": 25, "y": 30, "threat_weight": 8, "type": "asteroid"},
    {"id": "FB002", "name": "Fallback-Beta",    "x": 55, "y": 20, "threat_weight": 6, "type": "asteroid"},
    {"id": "FB003", "name": "Fallback-Gamma",   "x": 40, "y": 60, "threat_weight": 9, "type": "asteroid"},
    {"id": "FB004", "name": "Fallback-Delta",   "x": 70, "y": 45, "threat_weight": 5, "type": "asteroid"},
    {"id": "FB005", "name": "Fallback-Epsilon", "x": 60, "y": 75, "threat_weight": 7, "type": "asteroid"},
]

def get_active_hazards(seed: int) -> list[dict]:
    raw_neos = fetch_nasa_neos()
    parsed = score_neos([p for p in map(parse_neo, raw_neos) if p is not None])

    asteroid_hazards: list[dict] = []
    for neo in parsed:
        x, y = map_to_grid(neo["id"], seed)
        h = {
            "id":            neo["id"],
            "name":          neo["name"],
            "x":             x,
            "y":             y,
            "threat_weight": neo["threat_weight"],
            "type":          "asteroid",
            "p_pha":         neo["p_pha"],
            "threat_source": neo["threat_source"],
            "nasa_pha":      neo["nasa_pha"],
        }
        if "threat" in neo:
            h["threat"] = neo["threat"]
        asteroid_hazards.append(h)

    if not asteroid_hazards:
        asteroid_hazards = [{**h, "threat_source": "fallback"} for h in _FALLBACK_HAZARDS]
        for h in asteroid_hazards:
            h["x"], h["y"] = map_to_grid(h["id"], seed)

    return asteroid_hazards + generate_debris_hazards(seed) + fetch_solar_flares(seed)
