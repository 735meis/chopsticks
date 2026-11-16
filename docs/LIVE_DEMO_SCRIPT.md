# Live demo: operator cues and spoken script

Target: about 2 minutes. Follow the visible phases, not a stopwatch; API and animation timing varies.
Never promise that a randomly seeded mission will catch the booster.

## Before presenting

After following the repository's installation instructions, keep the API running on port 8000.
Do not launch a second copy if it is already running.

```bash
# Terminal 1, if the API is not already running
cd backend
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2, from the repository root
cd frontend
VITE_API_URL=http://localhost:8000 npm run dev -- --host 127.0.0.1 --port 5180 --strictPort
```

Keep these Chrome tabs ready:

- Slides: `http://localhost:5180/deck/index.html#11`
- Mission: `http://localhost:5180/#/demo`
- Mission Lab: `http://localhost:5180/#/lab`

Warm up the full mission once before judging. In Mission Lab, keep seed **7**, select **Nominal**,
and wait for both results. A preset starts a simulation immediately; manually changing a slider or
seed requires **Fly both autopilots**. At the end of warm-up, reload the mission tab.
Use **Grid 2D** if the 3D view is slow on the presentation machine.

## 1. Trigger the mission - roughly 0:00-0:15

**Do:** Open the mission tab and click **Simulate comms blackout**.

> We lose communications, so the mission has to make its own decisions.
> Watch the four stages across the top: destination, hazards, route and catch.

## 2. Destination and hazards - roughly 0:15-0:40

**Do:** Point at the selected world and the hazard tiles as they appear.

> First, a model ranks real exoplanets. Then another scores asteroid risk using live NASA data
> when the feed is available. The model cards show held-out metrics against simple baselines.
> Demo blockers are marked as simulated; we're not pretending every obstacle is a live asteroid.

## 3. Route and evidence - roughly 0:40-1:00

**Do:** Point at the route and the quantum-versus-classical comparison.

> QAOA proposes a corridor, and an exact classical solver checks the same optimization problem.
> The route matches the exact answer; classical is faster at this size.
> Each mission uses a new seeded layout.

If Prong 3 is still computing, finish this explanation before advancing.

## 4. Catch attempt - roughly 1:00-1:20

**Do:** Let the booster animation finish. Read the actual outcome.

> The autopilot is a tower-aware PID plus a learned PPO correction.
> Side-thruster firings come from a table computed offline and checked cell by cell.
> No quantum computation runs during control, and touching the tower counts as a crash.

**If caught:** "That's a catch on this seed."

**If missed:** "That's a recorded failure, not a hidden reset. Let's compare controllers under
controlled conditions in the lab."

## 5. Put it at their fingertips - roughly 1:20-1:50

**Do:** Switch to Mission Lab, keep seed **7**, and click **Crosswind**.
Point at the side-by-side runs; use **4x** playback if time is short.

> Here anyone can change the wind, mass and start offset. Both controllers get the same physics
> and the same random seed. This is one sample, not our headline success rate.
> Across 1,000 randomized held-out episodes, RL catches 99.2 percent and PID 99.4 percent:
> statistically tied.

**Optional, only with spare time:** Click **Hardest corner**.

> This is a difficult wind-and-offset combination. Across four held-out seeds,
> both controllers catch only one. We publish the failures too.

Do not call a preset before the previous result is ready if you want the audience to see its outcome.

## 6. Close - roughly 1:50-2:00

**Do:** Return to the slides, then advance from slide 11 to slide 12.

> The point isn't that AI beats every baseline. It's that the whole experiment is inspectable:
> real data, honest comparisons, and rocket-catching code at your fingertips.

## Recovery lines

**Feed unavailable:** "This run uses the built-in asteroid sample. I'll label it as sample data,
not live telemetry." NOAA data may be absent.

**Route API error:** "The app is showing its labeled classical A* fallback, not a successful QAOA run."

**Backend unavailable:** "The API is unavailable, so I won't present this as a successful live run."
Show slide 8's held-out results, not invented live outcomes. The static slideshow works independently.

**Quantum question:** "Route QAOA matched 51 of 51 optima; the thruster table matched 289 of 289 cells.
Neither establishes speedup. The one IBM hardware experiment was separate from this demo."
