"""
Chopsticks: FastAPI Backend
Exposes all pipeline endpoints to the React frontend.
Prong 1 (habitability), Prong 2 (hazards), Prong 3 (QAOA route) and Prong 4 (booster catch) are live.
"""

from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import landing_api
import mission
from model_cards import all_cards

from prong1_classifier import get_safe_star_coordinate, get_quantum_proof
from prong2_hazards import get_active_hazards, hazard_model_summary
from prong3_router import plan_route

app = FastAPI(
    title="Chopsticks API",
    description="Quantum Emergency Space-Grid Router — Mission Control Backend",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check():
    return {"status": "Chopsticks online", "version": "2.0.0"}


# ── Prong 1: Exoplanet habitability classifier ────────────────────────────────

@app.get("/api/classify-star")
def classify_star(seed: int | None = Query(None, ge=0, le=mission.SEED_MAX)):
    """
    Ranks real exoplanets with the trained habitability model and returns the nearest likely-habitable
    one, its model probability, and the quantum-kernel SVM's second opinion. `seed` fixes the mission's
    grid layout (start + destination slot); a random one is drawn and returned when omitted.
    """
    result = get_safe_star_coordinate(seed)
    if result["status"] != "success":
        raise HTTPException(status_code=500, detail="Quantum classifier failed")
    return result


@app.get("/api/quantum-circuit")
def quantum_circuit():
    """Returns the quantum-kernel circuit diagram and its held-out PR-AUC next to the classical models."""
    return get_quantum_proof()


# ── Prong 2: NASA Hazard Mapping ──────────────────────────────────────────────

def _threat_level(weight: int) -> str:
    if weight >= 8:
        return "high"
    if weight >= 4:
        return "medium"
    return "low"

@app.get("/api/get-hazards")
def get_hazards(seed: int | None = Query(None, ge=0, le=mission.SEED_MAX)):
    """
    Fetches live asteroid data from NASA NeoWs, scores each object with the
    orbital-element PHA classifier, and maps it onto the 100x100 sector grid.
    Grid positions are drawn from the mission `seed` (random when omitted, and returned).
    """
    seed = mission.new_seed() if seed is None else seed
    try:
        raw = get_active_hazards(seed)
        hazards = []
        for h in raw:
            item = {
                "x":      h["x"],
                "y":      h["y"],
                "threat": h.get("threat") or _threat_level(h["threat_weight"]),
                "label":  h["name"],
                "type":   h.get("type", "asteroid"),
            }
            for k in ("p_pha", "threat_source", "nasa_pha"):
                if k in h:
                    item[k] = h[k]
            hazards.append(item)
        return {"status": "success", "hazards": hazards, "asteroid_model": hazard_model_summary(raw),
                "mission": mission.layout(seed)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Prong 3: QAOA Route Optimization ─────────────────────────────────────────

class RouteRequest(BaseModel):
    start:   dict
    target:  dict
    hazards: list

_THREAT_TO_WEIGHT = {"high": 9, "medium": 5, "low": 2}

@app.post("/api/get-route")
def get_route(req: RouteRequest):
    """
    Picks the safe corridor with QAOA (12-qubit QUBO, exact Statevector simulation), checks it
    against an exact brute-force solver, then connects the chosen waypoints with A* for display.
    Returns real timings, qubit count, circuit size and quantum-vs-exact agreement.
    """
    try:
        # the router needs a numeric threat_weight; the frontend sends the threat string
        normalized_hazards = [
            {**h, "threat_weight": h.get("threat_weight") or _THREAT_TO_WEIGHT.get(h.get("threat", "medium"), 5)}
            for h in req.hazards
        ]
        return {"status": "success", **plan_route(req.start, req.target, normalized_hazards)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Prong 4: Booster catch (RL policy + precomputed QAOA thruster table) ─────

class LandingRequest(BaseModel):
    controller:  Literal["rl", "pid"] = "rl"
    wind:        float = Field(0.0, ge=-20.0, le=20.0, description="steady crosswind, m/s (+ pushes toward the tower)")
    mass_factor: float = Field(1.0, ge=0.8, le=1.3, description="booster dry-mass multiplier")
    x_offset:    float = Field(20.0, ge=-80.0, le=80.0, description="start offset from the catch point, m")
    gust:        float | None = Field(None, ge=0.0, le=4.0, description="gust strength, m/s (default scales with wind)")
    seed:        int = Field(0, ge=0, le=2**31 - 1, description="sensor-noise and gust seed")
    allocator:   Literal["qaoa_table", "exact", "none"] = "qaoa_table"
    frame_stride: int = Field(1, ge=1, le=10, description="return every n-th 0.1 s frame")


@app.post("/api/landing/simulate")
def landing_simulate(req: LandingRequest):
    """
    Flies one booster catch in the Python physics sim (the single source of truth for the UI) with the
    RL policy or the PID baseline. RCS firings come from the precomputed QAOA table by default.
    """
    return {"status": "success", "scene": landing_api.scene(), **landing_api.simulate(**req.model_dump())}


@app.get("/api/thruster-table")
def get_thruster_table():
    """The 17x17 RCS allocation table solved offline with QAOA, each cell checked against brute force."""
    return {"status": "success", **landing_api.thruster_table()}


# ── Model cards ───────────────────────────────────────────────────────────────

@app.get("/api/models")
def get_models():
    """Model cards for every ML model and quantum solver, with held-out metrics and baselines."""
    return {"status": "success", **all_cards()}
