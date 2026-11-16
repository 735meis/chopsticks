# Chopsticks: 2-minute demo script

Bay Valley Hacks 2026 · "Elevate the Ordinary" · Best AI/ML track

About 330 spoken words (roughly 165 per minute; trim the Prong 2 leakage sentence if you run long). Every number below is a held-out metric from `backend/ml/artifacts/`
(served live at `GET /api/models`). Do not round them up on stage.

## Before you go on (5 minutes)

1. Start the API: `cd backend && .venv/bin/python -m uvicorn main:app --port 8000` (with your key in `backend/.env`)
2. Start the web app: `cd frontend && VITE_API_URL=http://localhost:8000 npm run dev`
3. Warm up: open `/#/demo` and run **SIMULATE COMMS BLACKOUT** once. The first QAOA run loads Qiskit, so
   later runs are faster. Then open `/#/lab` and click **Nominal** once.
4. Leave Mission Lab at seed **7**, the default. Every preset outcome quoted below was checked at seed 7.
5. Keep three tabs open, in order: `/#/` (landing), `/#/demo`, and `/#/lab`.

If the venue Wi-Fi is down, the demo still runs. Live NASA asteroid data is replaced by a built-in sample
set, and NOAA space weather is left out. If anyone asks, say "offline sample data". Everything else runs
locally.

## Timeline

| Time | Screen | Action |
|---|---|---|
| 0:00–0:15 | Landing page hero | none |
| 0:15–0:35 | `/#/demo` | Click **SIMULATE COMMS BLACKOUT**; Prong 1 lights up |
| 0:35–0:55 | `/#/demo` | Prong 2 hazards appear on the grid |
| 0:55–1:15 | `/#/demo` | Prong 3 route; point at the **Quantum vs Classical** panel |
| 1:15–1:35 | `/#/demo` | Prong 4 booster descends; **BOOSTER CAUGHT** |
| 1:35–1:55 | `/#/lab` | Click **Crosswind**, then **Hardest corner**; scroll to **MODEL CARDS** |
| 1:55–2:00 | `/#/lab` | Close |

## What to say

**0:00 · Hook (landing page)**
> Until now, only the elite (SpaceX, NASA, a handful of labs) had code that lands a rocket by itself.
> What if any ordinary person had that code at their fingertips? That's Chopsticks, named after the tower arms that catch the booster.

**0:15 · Prong 1: where to go (click SIMULATE COMMS BLACKOUT)**
> Comms are cut, so the ship has to decide on its own. First: where is safe? We trained a classifier on
> 5,565 real planets from the NASA Exoplanet Archive. On held-out data it scores a PR-AUC of 0.92;
> the logistic-regression baseline scores 0.46.

**0:35 · Prong 2: what's dangerous**
> Second: what's in the way? Live asteroids from NASA's feed are scored by a model trained on 43,000 real
> orbits from JPL. We deliberately removed brightness and orbit distance, because they *define* the
> hazard label, so leaving them in would be cheating. Without them it's harder: 0.24 PR-AUC versus 0.14
> for the baseline, and four times better than chance.

**0:55 · Prong 3: the route, and quantum, honestly**
> Third: the route. We write it as an optimization problem and solve it with a quantum algorithm, QAOA,
> on a simulator. Every run is a new seeded mission, so the obstacles and the corridor change each time
> (*click **↻ RUN A NEW MISSION** if there is time*). Every run is checked against an exact classical solver. Look: same answer. The
> classical solver is actually faster at this size. We claim no speedup; the point is a formulation
> that scales to bigger problems.

**1:15 · Prong 4: the catch**
> Fourth: the landing. A reinforcement-learning autopilot flies the booster into the tower's chopsticks.
> The small side thrusters use a firing table precomputed by quantum optimization. It matched the exact
> answer in 289 of 289 cases. Quantum is never in the real-time loop. The autopilot is a PID controller
> plus a reinforcement-learning correction trained with PPO. Over 1,000 randomized landings it catches
> 99.2%, and the PID alone catches 99.4%: a tie, and we say so. If it touches the tower, that counts as a crash.

**1:35 · Mission Lab: the fingertips part (switch to `/#/lab`)**
> And here's the point: anyone can fly it. Set the wind, the booster mass, and how far off course it starts,
> then race the AI against the classic controller on identical physics. *(Click Crosswind.)* Both catch it.
> *(Click Hardest corner.)* Here a 20 m/s wind shoves a light booster toward the tower, and both arrive
> just outside the 3-meter limit. Both catch only 1 of 4 test seeds here. Every model ships with its
> card, its baseline, and its failures.

**1:55 · Close**
> Real data, honest baselines, open code. Elevate the ordinary.

## Backup moves

- **Prong 3 seems slow:** route QAOA takes about 2 s, so keep talking. If the API is unreachable, the
  mission log shows an error and the route is drawn by a plain A* fallback that the UI labels as not
  QUBO-based. Mission Lab needs the API too, so restart uvicorn before switching tabs.
- **Short on time:** skip Prong 2's leakage sentence and go straight from Prong 1 to the catch.
- **The hardest-corner preset catches** (for example, someone changed the seed): say "that's a good seed;
  over four test seeds both catch only one here", and click **Crosswind** again. If it hits the tower instead,
  point at the red contact marker: the whole body is collision-checked, so it cannot pass through the tower.

## Likely judge questions (honest answers)

**"Is the quantum part actually faster?"**
No. At these sizes the exact classical solver wins: about 1 ms versus about 2 s for route QAOA. We use QAOA
because the QUBO formulation scales, and we show agreement (51/51 routes, 289/289 thruster cells) instead
of claiming speed.

**"Did you run on real quantum hardware?"**
Not for anything in the demo: every result you see comes from Qiskit's Aer simulator, and the booster reads
a precomputed table. Separately, we sent one thruster QUBO to IBM's 156-qubit Marrakesh quantum computer on
the free plan (3 seconds of QPU time). On the real chip the optimal firing pattern came up in 2.4% of shots,
versus 9.1% in the ideal simulator. That is about 6× better than random guessing, but noise pushed the best
answer down to only the 6th most common. That is exactly why quantum stays out of the control loop.

**"Is this real SpaceX data?"**
No. The booster is a 2D teaching simulator in Gymnasium with wind gusts and domain randomization. The
physics is simplified on purpose. The exoplanet and asteroid data are real (NASA Exoplanet Archive and
JPL SBDB).

**"Where does the quantum classifier stand?"**
It's a 4-qubit quantum-kernel SVM, shown as a second opinion. It scores 0.57 PR-AUC, below a classical
RBF-SVM's 0.66 on the same 4 features. We report that rather than hide it.

**"Where does the RL agent fail?"**
On the lab grid (75 slider settings spanning every range, 4 seeds each), RL catches 92.7% and PID 93.7%,
within each other's confidence intervals. 20 of RL's 22 failures are at wind +20 m/s, which pushes the booster
toward the tower: 12 arrive just outside a limit (mostly sideways position) and 10 hit the tower. With the side
thrusters switched off, RL drops to 83.1% and PID to 83.6%.

**"So what does the RL add?"**
Honestly, not much yet. It is residual RL: PPO learns a small correction on top of the PID (about 1% of each
control's range on average), and on held-out landings the two are statistically tied. We tried cloning the PID
into a pure network first; it plateaued at 47% because the PID keeps internal state the network can't see. The
training pipeline, curriculum and evaluation harness are the reusable part.

**"Why is hazard PR-AUC so low?"**
Because we removed the two features that define the label. With them, the score would look great and
mean nothing. 0.24 is still about 4× the 5.9% base rate.

**"How would someone else use this?"**
Clone the repo and follow the README. The trained policy is a small `.npz` that runs in pure numpy, with
no GPU or torch at serve time, and every training script re-creates its artifacts from public data.
