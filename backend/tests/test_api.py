"""Endpoint response shapes (offline: network calls are stubbed)."""
import math

import pytest
from fastapi.testclient import TestClient

import main
import prong2_hazards

client = TestClient(main.app)
FRAME_KEYS = {"t", "x", "y", "vx", "vy", "theta", "omega", "fuel", "throttle", "gimbal", "wind", "rcs"}
OUTCOMES = {"caught", "missed_catch", "tower_collision", "lost_control", "timeout"}


def test_health():
    r = client.get("/")
    assert r.status_code == 200 and r.json()["version"] == "2.0.0"


def test_models():
    body = client.get("/api/models").json()
    assert body["status"] == "success" and body["principles"]
    cards = {c["id"]: c for c in body["cards"]}
    assert set(cards) == {"habitability", "hazard", "route_qaoa", "landing", "thruster_qubo"}
    for c in cards.values():
        assert c["available"] and c["kind"] in ("ml", "quantum") and c["prong"] in (1, 2, 3, 4)
        h = c["headline"]
        assert isinstance(h["value"], float) and isinstance(h["baseline_value"], float)
        cols = {col["key"] for col in c["table"]["columns"]}
        roles = {r["role"] for r in c["table"]["rows"]}
        assert all(set(r["values"]) <= cols for r in c["table"]["rows"])
        assert c["links"]["code"].startswith("https://github.com/")
        # every ML model is compared with a baseline, every quantum solver with an exact solver
        assert ("baseline" in roles) if c["kind"] == "ml" else ("exact" in roles)


def test_thruster_table():
    body = client.get("/api/thruster-table").json()
    assert body["status"] == "success"
    n = body["grid"]["n"]
    assert len(body["table"]) == n * n and len(body["thrusters"]) == 8
    assert {"u", "qaoa", "exact", "match", "gap"} <= set(body["table"][0])
    assert 0.0 <= body["summary"]["match_rate"] <= 1.0


@pytest.mark.parametrize("controller", ["rl", "pid"])
def test_landing_simulate(controller):
    body = client.post("/api/landing/simulate", json={"controller": controller}).json()
    assert body["status"] == "success" and body["controller"] == controller
    assert body["allocator"] == "qaoa_table" and body["outcome"] in OUTCOMES
    assert body["n_frames"] == len(body["frames"]) > 10
    assert FRAME_KEYS <= set(body["frames"][0]) and len(body["frames"][0]["rcs"]) == 8
    assert {"tower", "catch_limits", "thrusters", "dt"} <= set(body["scene"])
    assert body["success"] == (body["outcome"] == "caught")


def test_landing_simulate_params_and_stride():
    req = {"controller": "rl", "wind": -15, "mass_factor": 1.2, "x_offset": -60, "seed": 3}
    full = client.post("/api/landing/simulate", json=req).json()
    thin = client.post("/api/landing/simulate", json={**req, "frame_stride": 5}).json()
    assert full["scenario"]["wind"] == -15 and full["scenario"]["x_offset"] == -60
    assert thin["outcome"] == full["outcome"] and thin["frames"][-1] == full["frames"][-1]
    assert thin["n_frames"] < full["n_frames"] / 4


@pytest.mark.parametrize("bad", [{"wind": 50}, {"mass_factor": 0.1}, {"x_offset": 500}, {"controller": "magic"},
                                 {"allocator": "qpu"}])
def test_landing_simulate_rejects_out_of_range(bad):
    assert client.post("/api/landing/simulate", json=bad).status_code == 422


def test_classify_star():
    body = client.get("/api/classify-star").json()
    assert body["status"] == "success"
    assert body["mission"]["target"] == body["target_star"]


def test_mission_seed_controls_layout(monkeypatch):
    """Same seed -> same grid layout (replayable); different seeds -> different layouts."""
    monkeypatch.setattr(prong2_hazards, "fetch_nasa_neos", lambda: [])
    monkeypatch.setattr(prong2_hazards, "fetch_solar_flares", lambda seed: [])

    def layout(seed):
        body = client.get("/api/get-hazards", params={"seed": seed}).json()
        return body["mission"], [(h["x"], h["y"]) for h in body["hazards"]]
    assert layout(11) == layout(11)
    layouts = [layout(s) for s in (1, 2, 3, 4)]
    assert len({str(m["start"]) + str(m["target"]) for m, _ in layouts}) == 4
    assert len({str(pts) for _, pts in layouts}) == 4
    for m, pts in layouts:
        for x, y in pts:
            for p in (m["start"], m["target"]):
                assert math.dist((x, y), (p["x"], p["y"])) >= 10
    star = client.get("/api/classify-star", params={"seed": 11}).json()
    assert star["target_star"] == layout(11)[0]["target"]


def test_get_hazards_offline(monkeypatch):
    neo = {"id": "2099942", "name": "99942 Apophis (2004 MN4)", "is_potentially_hazardous_asteroid": True,
           "estimated_diameter": {"kilometers": {"estimated_diameter_min": 0.3, "estimated_diameter_max": 0.4}},
           "close_approach_data": [{"relative_velocity": {"kilometers_per_hour": "30000"}}]}
    monkeypatch.setattr(prong2_hazards, "fetch_nasa_neos", lambda: [neo])
    monkeypatch.setattr(prong2_hazards, "fetch_solar_flares", lambda seed: [])
    monkeypatch.setattr(prong2_hazards, "fetch_sbdb_elements", lambda _id: None)
    body = client.get("/api/get-hazards").json()
    assert body["status"] == "success"
    ast = [h for h in body["hazards"] if h["type"] == "asteroid"]
    assert ast and ast[0]["threat_source"] == "model_oof" and 0.0 <= ast[0]["p_pha"] <= 1.0
    assert ast[0]["threat"] in ("low", "medium", "high")
    assert all({"x", "y", "threat", "label", "type"} <= set(h) for h in body["hazards"])


def test_get_route_reports_quantum_vs_exact():
    hazards = [{"x": 40, "y": 40, "threat": "high"}, {"x": 60, "y": 70, "threat": "medium"}]
    body = client.post("/api/get-route", json={"start": {"x": 5, "y": 5}, "target": {"x": 90, "y": 85},
                                               "hazards": hazards}).json()
    assert body["status"] == "success" and body["solver"] == "qaoa"
    assert body["route"][0] == {"x": 5.0, "y": 5.0} and body["route"][-1] == {"x": 90.0, "y": 85.0}
    q, exact = body["quantum"], body["classical_exact"]
    assert q["qubits"] == 12 and q["seconds"] > 0 and exact["seconds"] > 0
    assert q["cost"] >= exact["cost"] - 1e-6                                # exact solver is the reference
    assert body["connection"]["keep_out_violations"] == 0
