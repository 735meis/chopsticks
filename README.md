# Chopsticks: Self-Landing Rocket Code at Anyone's Fingertips

> **Bay Valley Hacks 2026 · Theme: *Elevate the Ordinary* · Track: Best AI/ML**
> An open-source autonomy stack: an RL autopilot that catches a Starship-style booster with the tower's "chopsticks", ML models trained on real NASA data, and quantum optimization that is always checked against an exact classical solver.

Up until now, only the elite, the cream of the crop of aerospace, had the code that makes a rocket land itself. **What if any ordinary person could have that code at their fingertips?**

Chopsticks is named after the tower arms that catch a returning booster. It runs on a laptop and in a browser. Open the **Mission Lab**, turn up the wind, and race a trained reinforcement-learning autopilot against a classical PID controller. The physics, the training scripts, the trained weights and their model cards are all in this repo.

> **Honesty first.** This is a teaching simulator (a rigid 2D booster with simple aerodynamics), not SpaceX flight software or SpaceX data. Every quantum result in the app comes from circuits simulated on a CPU (one optional circuit was also run once on a real IBM quantum computer, outside the app; see below). At these problem sizes the exact classical solvers are faster, so **no quantum speedup is claimed**. Quantum is **never in the real-time control loop**: the booster reads a thruster table that was precomputed offline. Every metric below is measured on held-out data or held-out simulation seeds against a simple baseline.

---

## What's new at Bay Valley Hacks

*This extends an earlier three-stage quantum route-planning prototype. Everything below was built at Bay Valley Hacks 2026.*

- **Prong 4: Booster catch.** A Gymnasium environment for a Starship-style booster catch (wind gusts, domain randomization, a chopstick catch zone), a full-body tower-collision model, a tower-aware PID baseline, and an RL autopilot (PPO residual on top of the PID) that is trained, evaluated on held-out seeds and served as a pure-numpy network.
- **Quantum thruster allocation.** Choosing which of 8 RCS thrusters to fire is written as a QUBO and solved offline by QAOA over a 17×17 command grid. All 289 cells are verified against 256-case brute force.
- **A real habitability model (Prong 1).** This replaces the 12 synthetic training points and the hardcoded 94% confidence. The model is trained on 5,565 real exoplanets from the NASA Exoplanet Archive, labeled with the PHL Habitable Worlds Catalog. A 4-qubit quantum-kernel SVM is shown as a second opinion next to its classical twin.
- **A real hazard model (Prong 2).** This replaces the hand-written diameter × velocity formula. The model is trained on 42,966 near-Earth asteroids from JPL, with the label-leaking features (H, MOID, diameter) removed.
- **Honest routing (Prong 3).** The waypoints chosen by QAOA now drive the displayed route (A\* only connects them), and every run is checked against an exact brute-force solver. Each run is a new seeded mission (start, destination slot and hazard layout change), so repeated runs give different corridors.
- **Mission Lab (`/#/lab`).** Sliders for wind, mass and start offset; RL vs. PID side by side; an RCS on/off toggle; and links to the code and models.
- **Model cards (`GET /api/models`).** Generated from the metrics files. No number in them is typed by hand.
- **Quantum vs. Classical panel.** This replaces the old "speedup factor" panel. It shows the quantum answer next to the exact answer: cost, gap, time and qubits.
- **Housekeeping.** The NASA key now comes from the `NASA_API_KEY` env var (the hardcoded key is gone), the dependency lists are fixed, there is a pinned lockfile, and there are 47 pytest tests.
- **One real quantum-hardware run.** A script sends one thruster QUBO to a real IBM quantum computer on the free plan and scores it against brute force. It skips cleanly without an account. It ran once on IBM's 156-qubit `ibm_marrakesh` (3 s of QPU time): noise cut the chance of reading the optimal firing pattern from 9.1% to 2.4%, still about 6× random guessing (see [below](#optional-one-qubo-on-real-ibm-quantum-hardware)).

Presenting? Use the [1.5-minute slideshow script](docs/SLIDESHOW_SCRIPT.md) and the [75-second live demo script](docs/LIVE_DEMO_SCRIPT.md); for a recorded walkthrough, use the [2-minute website video script](docs/VIDEO_SCRIPT.md). [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) has a prep checklist and honest answers to likely judge questions.

---

## Results (held-out)

| Model | Task | Production model | Baseline(s) | Data |
|---|---|---|---|---|
| **RL booster catch** (Prong 4) | Catch the booster within the limits, without touching the tower | **99.2%** caught (95% CI 98.4–99.6%) | Tuned PID: 99.4% (CI 98.7–99.7%). A statistical tie | 1,000 fully randomized held-out episodes, same seeds for both |
| | Mission Lab slider grid | 92.7% | PID: 93.7% | 300 episodes. Both miss most often at wind +20 m/s with a light booster |
| | Nominal conditions | 100% | PID: 100% | 50 episodes |
| | Ablation: RCS thrusters disabled | 83.1% | PID: 83.6% | 1,000 episodes |
| **Habitability** (Prong 1) | P(listed as potentially habitable) | Gradient boosting, PR-AUC **0.919** (recall 0.79, precision 0.92) | Logistic 0.459 · HWC flux/size rule 0.707 · random 0.013 | 5,565 planets, 70 positives (1.3%), stratified 5-fold CV |
| | Quantum second opinion | Quantum-kernel SVM, PR-AUC 0.571 | RBF-SVM on the same 4 PCA inputs: **0.656** (classical wins) | same folds |
| **NEO hazard** (Prong 2) | P(JPL PHA flag \| orbit) | Gradient boosting, PR-AUC **0.240**, ROC-AUC 0.829 | Logistic 0.138 / 0.750 · random 0.059 | 42,966 NEAs, 2,552 PHAs, stratified 5-fold CV |
| **Route QAOA** (Prong 3) | Pick the safest corridor (12 qubits) | Matched the exact optimum in **51/51** scenarios | Uniform random sampling with the same 1,024 shots: 23.5% | median 2.05 s for QAOA vs. 1.2 ms for brute force |
| **Thruster QAOA** (Prong 4) | Pick RCS firings (8 qubits) | Matched brute force in **289/289** cells | Random sampling with 1,024 shots: 98.2%; with 128 shots, QAOA 97.5% vs. random 39.6% | 0.83 s per cell for QAOA vs. 26 µs for brute force |

Closed-loop check: a PID controller flying with the QAOA table caught 98.8% of 500 held-out episodes, vs. 99.0% with the exact brute-force allocator.

A catch counts when the booster reaches the arms with |x| ≤ 3 m, |vx| ≤ 2 m/s, descent ≤ 3 m/s, tilt ≤ 6° and |ω| ≤ 0.15 rad/s. Full model cards: [habitability](backend/ml/artifacts/habitability/MODEL_CARD.md), [hazard](backend/ml/artifacts/hazard/MODEL_CARD.md), or `GET /api/models` for all five.

---

## How it works: four prongs

```mermaid
flowchart LR
  B["⚠ Comms blackout"] --> P1["Prong 1 · Habitability ML<br/>ranks 5,565 real exoplanets"]
  P1 --> P2["Prong 2 · Threat field<br/>NeoWs + hazard model, NOAA flares, debris"]
  P2 --> P3["Prong 3 · Corridor QUBO<br/>QAOA, checked by brute force, A* legs"]
  P3 --> P4["Prong 4 · Booster catch<br/>RL autopilot + QAOA thruster table"]
```

### Prong 1: Exoplanet habitability classifier
- **Data:** NASA Exoplanet Archive `pscomppars` via TAP (radius, mass, equilibrium temperature, insolation, stellar temperature and radius). **Labels:** the PHL Habitable Worlds Catalog (`P_HABITABLE ≥ 1`). If the catalog is unreachable, `--label-source rule` applies the Kopparapu habitable-zone criterion that the catalog is built on.
- **Model:** class-weighted, sigmoid-calibrated HistGradientBoosting on 6 physical features. Distance is not a feature; it is only used to pick the **nearest** likely-habitable planet.
- **Quantum:** a ZZFeatureMap fidelity-kernel SVM on 4 PCA components, simulated exactly with Qiskit, compared against an RBF-SVM on the same inputs. The UI shows it as a second opinion and says plainly that the classical model is better.

### Prong 2: Threat field
- **Asteroids:** live NASA NeoWs close approaches. Each object gets P(PHA) from a gradient-boosting model trained on JPL SBDB orbital elements (a, e, i, Ω, ω, q, Q). Objects in the training snapshot get their *out-of-fold* probability; newer objects are scored live from SBDB elements. Threat levels: high if p ≥ 0.466 (50% precision), medium if p ≥ 0.035 (90% recall).
- **Leakage control:** PHA is *defined* as H ≤ 22 and MOID ≤ 0.05 AU, so H, MOID, diameter (estimated from H) and survey-quality fields are excluded. The model card lists each excluded field and the reason. Because orbits alone can't reveal size, this is a moderate signal (PR-AUC 0.24), not a detector.
- **Also:** NOAA DONKI solar flares (class X/M/C → blackout zones) and synthetic orbital-debris clusters. If a feed is down, it is skipped or replaced with labeled fallback data.

### Prong 3: Safe-corridor routing
- The flight is split into 4 stages × 3 lanes. "One lane per stage, stay away from hazards" becomes a 12-qubit QUBO (4,096 bitstrings, 81 valid corridors).
- QAOA (p = 2, COBYLA, exact Statevector simulation, best valid corridor among 1,024 samples) picks the lanes. **The same QUBO is solved by brute force on every request**, and the response reports both costs, the gap, both timings and the circuit size.
- A\* only draws the legs between the chosen waypoints, with 8 units of clearance. It does not choose the corridor.
- **Seeded missions** (`backend/mission.py`): every run gets a fresh seed that places the ship, the destination slot and each hazard on the schematic 100×100 grid, so two runs give different obstacle fields and corridors. Pass the same seed to replay a run exactly. The hazard data (NeoWs objects, model probabilities, DONKI flares) is live and does not depend on the seed; the grid is a schematic, not a sky map.

### Prong 4: Booster catch
- **Environment** (`ml/landing_env.py`): state (x, y, vx, vy, θ, ω, fuel); actions are main throttle (20–100%), gimbal (±15°) and a requested RCS side force and torque. Wind gusts, sensor noise and randomized mass, thrust, gimbal bias and start state are included. The Mission Lab slider ranges (wind ±20 m/s, mass ×0.8–1.3, offset ±80 m) are part of the training distribution. The booster carries 40 t of landing fuel and the tower stands 18 m from the catch point (about 10 m of clearance to the booster's skin); earlier versions used 30 t, which a heavy booster could run out of, and 15 m.
- **Tower collision:** the whole booster outline (body, fins and engines) is checked against the tower every physics step, and the flight stops at the first contact (`tower_collision`). The replay marks the contact point. The booster can no longer pass through the tower.
- **RCS allocation is pluggable:** exact brute force, the QAOA table, or disabled. The requested force and torque go to the nearest cell of the 17×17 table that QAOA solved offline. The table is a microsecond lookup at runtime.
- **PID baseline:** a tower-aware cascaded PID with wind feedforward that sees the same noisy observations and outputs the same 4 actions. Its 28 gains were tuned by random search plus local refinement on separate seeds (`ml/tune_pid.py`).
- **RL policy:** residual policy learning. The PID keeps flying and a PPO network (stable-baselines3) adds a bounded correction: `action = clip(PID + 0.5 × MLP([obs, PID action]))`. The network's output layer starts at zero, so training starts exactly at the PID. It was trained for 1.5M steps with a curriculum and domain randomization, and the 300k-step checkpoint was selected on 650 separate validation scenarios. The actor is a 15-256-256-4 MLP exported to `policy.npz` and served with numpy, so there is no torch at serve time.
- **Why residual:** after the PID became tower-aware it carries internal state (filtered wind, integrators, commit flags). A feed-forward clone could not infer that from one noisy observation: the earlier DAgger + PPO recipe (`--mode dagger`) peaked at 47% validation when cloning, and PPO from there collapsed. The learned corrections are small (mean change about 1% of each action's range), so the RL autopilot flies almost like the PID and does not beat it on held-out data.
- **Single source of truth:** `/api/landing/simulate` runs the Python physics and returns every frame. The browser only replays them.

### Where quantum is used, and where it isn't

| Where | Quantum piece | Checked against | Outcome | When it runs |
|---|---|---|---|---|
| Prong 1 | 4-qubit quantum-kernel SVM | RBF-SVM, same inputs | 0.571 vs. 0.656 PR-AUC: classical better | trained offline |
| Prong 3 | 12-qubit QAOA (p = 2) | brute force over 2¹² | 51/51 optimal; exact solver faster | every route request (simulated) |
| Prong 4 | 8-qubit QAOA (p = 2) | brute force over 256 patterns | 289/289 optimal; exact solver faster | **offline only**; runtime is a table lookup |
| Optional | the same QAOA, one cell, on a real IBM QPU | brute force over 256 patterns | real `ibm_marrakesh`: P(optimal) 9.1% ideal → 2.4% on hardware (random 0.4%); optimum only 6th most frequent | run once, offline; never at runtime |

**Why quantum at all?** Routing and thruster choices are written as QUBOs, the input format that quantum optimizers accept. Brute force doubles with every added variable, so it cannot keep up with much larger versions of these problems. Whether QAOA then beats good classical heuristics is an open research question, so we show agreement with the exact solver, not a speedup.

---

## Architecture

```
chopsticks/
├── backend/
│   ├── main.py                      FastAPI app (all endpoints)
│   ├── prong1_classifier.py         ranks real exoplanets (trained model + QSVM second opinion)
│   ├── prong2_hazards.py            NeoWs + hazard model, NOAA DONKI, debris
│   ├── prong3_router.py             corridor QUBO → QAOA + exact brute force → A* legs
│   ├── mission.py                   seeded per-mission grid layout (start, destination, hazards)
│   ├── landing_api.py               Prong 4 serving: numpy RL policy, PID, thruster-table lookup
│   ├── model_cards.py               /api/models, built from the metrics artifacts
│   ├── local_env.py                 loads backend/.env (copy .env.example; gitignored)
│   ├── ml/
│   │   ├── data/build_exoplanets.py NASA Exoplanet Archive (TAP) + PHL HWC labels
│   │   ├── data/build_neos.py       JPL SBDB NEO orbits + PHA flag
│   │   ├── train_habitability.py    gradient boosting + baselines + quantum-kernel SVM
│   │   ├── train_hazard.py          gradient boosting + logistic + heuristic (no H/MOID)
│   │   ├── landing_env.py           Gymnasium booster-catch environment
│   │   ├── pid_controller.py        tower-aware cascaded PID baseline
│   │   ├── tune_pid.py              PID gain search (random search + refinement)
│   │   ├── train_landing.py         PPO residual on top of the PID
│   │   ├── eval_landing.py          held-out evaluation suites
│   │   ├── rl_policy.py             numpy forward pass (no torch at serve time)
│   │   └── artifacts/               trained models, metrics, model cards (committed, < 1 MB)
│   ├── quantum/
│   │   ├── thruster_allocation.py   RCS QUBO, QAOA table builder, brute-force check
│   │   ├── route_benchmark.py       QAOA vs. exact on 51 route scenarios
│   │   ├── ibm_hardware.py          optional: one thruster QUBO on a real IBM QPU (or --fake)
│   │   └── artifacts/               thruster_table.json, route_benchmark.json, ibm_qpu_run.json, ibm_fake_device_run.json
│   ├── tests/                       47 pytest tests
│   ├── requirements.txt             serving dependencies (requirements.lock = pinned, Python 3.12)
│   ├── requirements-train.txt       + gymnasium, stable-baselines3, torch, pandas, pytest
│   └── requirements-ibm.txt         + qiskit-ibm-runtime (optional hardware run)
├── api/index.py                     Vercel entry point wrapping backend/main.py
├── docs/                            SLIDESHOW_SCRIPT.md (1.5 min), LIVE_DEMO_SCRIPT.md (75 s), VIDEO_SCRIPT.md (2 min), DEMO_SCRIPT.md (prep + Q&A)
└── frontend/src/
    ├── main.tsx                     HashRouter: /  ·  /#/demo  ·  /#/lab
    ├── LandingPage.tsx              pitch + measured results
    ├── App.tsx                      mission control: 4-prong pipeline, Quantum vs. Classical panel
    ├── MissionLab.tsx               fly it yourself: RL vs. PID
    ├── landing.ts, modelCards.ts    API clients
    └── components/
        ├── SpaceGrid.tsx            2D grid + 3D solar-system view
        ├── LandingScene.tsx         3D booster, chopstick tower, gimbal flame, RCS puffs
        ├── ModelCards.tsx           model-card panel
        └── StatusLog.tsx            mission log
```

**Stack:** Python 3.12 · FastAPI · Qiskit (+ Aer, machine-learning, optimization) · scikit-learn · Gymnasium · Stable-Baselines3/PyTorch (training only) · React 19 · TypeScript · Vite · React Three Fiber · Tailwind v4.

---

## Run it locally

### Backend
```bash
cd backend
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt            # or requirements.lock for exact pins
cp .env.example .env                       # then put your free key from https://api.nasa.gov in .env
uvicorn main:app --port 8000
curl http://localhost:8000/                # {"status":"Chopsticks online","version":"2.0.0"}
```
Serving needs no training dependencies. The trained artifacts are committed. `backend/.env` is gitignored and loaded at startup; a variable exported in your shell takes precedence. Without a key, the rate-limited `DEMO_KEY` is used.

### Frontend
```bash
cd frontend
npm ci
VITE_API_URL=http://localhost:8000 npm run dev    # http://localhost:5173
```
- `/`: landing page
- `/#/demo`: mission control. Press **⚠ Simulate Comms Blackout**.
- `/#/lab`: Mission Lab

### Tests
```bash
cd backend && pip install -r requirements-train.txt && python -m pytest -q   # 47 tests
```
The tests cover the thruster QUBO vs. brute force (including the committed table), landing-env stepping and termination, nominal catches by PID and RL (also with the QAOA table), the numpy-only RL runtime, the shape of every API response, `backend/.env` loading, and the IBM script's skip path and noisy-device scoring (the latter is skipped if `qiskit-ibm-runtime` is not installed).

---

## Retrain everything

All commands run from `backend/` after `pip install -r requirements-train.txt`. Raw downloads go to `ml/data/cache/`, which is git-ignored; add `--refresh` to re-download. Each script overwrites its artifacts, and the model cards pick up the new numbers automatically.

```bash
# Prong 1: habitability
python -m ml.data.build_exoplanets        # NASA Exoplanet Archive + PHL HWC  (--label-source rule if HWC is down)
python -m ml.train_habitability           # → ml/artifacts/habitability/{metrics.json, MODEL_CARD.md, ...}

# Prong 2: NEO hazard
python -m ml.data.build_neos              # JPL SBDB, ~43k near-Earth asteroids
python -m ml.train_hazard                 # → ml/artifacts/hazard/

# Prong 3: route benchmark
python -m quantum.route_benchmark --n 50  # → quantum/artifacts/route_benchmark.json

# Prong 4: thruster table + landing
python -m quantum.thruster_allocation     # QAOA over the 17×17 grid, brute-force check → thruster_table.json
python -m ml.tune_pid                     # PID gains → pid_tuning.json (copy into DEFAULTS)
python -m ml.eval_landing                 # PID baseline → ml/artifacts/landing/pid_baseline.json
python -m ml.train_landing                # PPO residual on the PID → policy.npz, training_curves.json
python -m ml.eval_landing --controller rl # → rl_eval.json
```
For quick smoke runs, use `--grid 9` (thruster table), `--ppo-steps 200000` (RL) or `--episodes 200` (evaluation).

---

## Optional: one QUBO on real IBM quantum hardware

`quantum/ibm_hardware.py` sends **one** thruster-allocation QAOA circuit to a real IBM quantum computer and scores every measured firing pattern against the 256-case brute force. The angles are optimized on the noiseless simulator first, so the hardware job is a single circuit. It uses a few seconds of the free Open Plan's 10 QPU minutes per 28 days. Nothing here is used at runtime.

```bash
cd backend
pip install -r requirements-ibm.txt
# put IBM_QUANTUM_TOKEN=... in backend/.env (API key from https://quantum.cloud.ibm.com, free Open Plan)
python -m quantum.ibm_hardware                 # least-busy real QPU → quantum/artifacts/ibm_qpu_run.json
python -m quantum.ibm_hardware --job-id <id>   # queues can be long: fetch and score a submitted job later
python -m quantum.ibm_hardware --fake          # no account needed: noisy simulation of IBM Fez → ibm_fake_device_run.json
```
Without credentials the script prints `SKIPPED` and exits cleanly, writing nothing. `--u FORCE TORQUE` picks another command, and `--backend NAME` picks a specific device. `IBM_QUANTUM_INSTANCE` (an instance CRN) is optional.

**Measured on real hardware, once.** Command u = (0.75, −0.375), which has a unique optimum; 4,096 shots; angles optimized on the noiseless simulator. Job `dbt7h8req3sc73evfkl0` ran on IBM's 156-qubit `ibm_marrakesh` on 2026-11-16 (UTC) after 20 minutes in the free-plan queue, and was billed **3 seconds** of QPU time. The full result is in `quantum/artifacts/ibm_qpu_run.json`.

| | P(optimal pattern) | Optimum's rank by frequency | Mean cost | Quality vs. random* |
|---|---|---|---|---|
| Ideal simulator (same angles) | 9.1% | 1st | 0.217 | 0.85 |
| **Real `ibm_marrakesh` QPU** | **2.4%** | **6th** of 254 seen | **0.515** | **0.54** |
| Noisy simulation, `ibm_marrakesh` 2025 calibration snapshot | 6.5% | 1st | 0.307 | 0.76 |
| Noisy simulation, `ibm_fez` 2025 calibration snapshot | 5.3% | 2nd | 0.354 | 0.71 |
| Uniform random guessing | 0.39% | – | 1.036 | 0 |

\*Quality measures how far the mean cost moves from random guessing (0) toward always optimal (1).

Mapping the 8-qubit circuit onto the device's heavy-hex qubit layout grows it from 112 to 203 two-qubit gates (depth 346). On the real chip, noise cut the chance of reading the optimum from 9.1% to 2.4%, and the optimum fell to the 6th most frequent pattern, so reading only the top answer would have picked a worse firing. The hardware did still carry signal: the optimum came up about 6× more often than random guessing, the 10 cheapest patterns took 23% of shots (random: 3.9%), and the mean cost was half of random. The noise simulations were too optimistic: Marrakesh's own (older) calibration snapshot predicted 6.5%. None of this touches the booster: its thruster table was built on the noiseless simulator and verified against brute force.

---

## API reference

| Method | Endpoint | Returns |
|---|---|---|
| `GET` | `/` | health check |
| `GET` | `/api/classify-star` | nearest likely-habitable exoplanet: `planet`, `confidence` (model probability), `quantum_second_opinion`, grid coordinate |
| `GET` | `/api/quantum-circuit` | the quantum-kernel circuit diagram, its size, and CV PR-AUC for QSVM vs. RBF-SVM vs. production model |
| `GET` | `/api/get-hazards` | `hazards[]` with `threat`, `p_pha`, `threat_source` (`model_oof`/`model_live`/`heuristic`/`fallback`), plus an `asteroid_model` summary |
| `POST` | `/api/get-route` | `{start, target, hazards}` → `route`, `waypoints`, `formulation`, `quantum`, `classical_exact`, `agreement`, `connection` |
| `POST` | `/api/landing/simulate` | `{controller: rl\|pid, wind, mass_factor, x_offset, gust?, seed, allocator: qaoa_table\|exact\|none}` → `outcome`, `success`, `catch_state`, `frames[]`, `rcs_firings` |
| `GET` | `/api/thruster-table` | the 17×17 QAOA table, thruster geometry, solver details and the brute-force agreement summary |
| `GET` | `/api/models` | model cards for all five models and solvers |

```bash
curl -s -X POST localhost:8000/api/landing/simulate -H 'content-type: application/json' \
  -d '{"controller":"rl","wind":-12,"mass_factor":1.0,"x_offset":-40,"seed":1}' | jq '.outcome, .catch_state'
```

## Deploy

`vercel.json` builds the frontend and routes `/api/*` to `api/index.py`, which wraps `backend/main.py`. Set `NASA_API_KEY` in the project's environment variables, and set `VITE_API_URL` only if the API is hosted elsewhere. The v2 deploy has not been re-tested on Vercel.

## Limitations

- A teaching simulator: a rigid 2D body, simple drag and wind, and no engine dynamics or structural loads. The success rates describe this sim, not a real vehicle.
- Every quantum result in the app comes from simulated circuits, and at these sizes classical solvers are faster. One optional circuit was run once on a real IBM QPU, where noise cut P(optimal) from 9.1% to 2.4%; the app does not use that run.
- The habitability labels contain only 70 positives, and planets newer than the catalog snapshot are scored but never trained on.
- The hazard model sees orbits only, so it is a moderate ranking signal, not a PHA detector.
- The RL autopilot does not beat the tuned PID: its corrections are small and the held-out results are a statistical tie. Both catch only 25–50% of held-out seeds in the hardest Mission Lab corner (wind +20 m/s, light booster), where the wind pushes the booster toward the tower.

## Data and credits

NASA Exoplanet Archive · PHL Habitable Worlds Catalog (UPR Arecibo) · JPL Small-Body Database · NASA NeoWs · NOAA/NASA DONKI · Qiskit · Gymnasium · Stable-Baselines3 · scikit-learn · React Three Fiber.
