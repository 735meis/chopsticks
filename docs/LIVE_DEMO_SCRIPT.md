# Live demo: operator cues and spoken script (2 minutes)

About 205 spoken words, leaving pauses for clicks and animation. Times come from a measured run: the mission takes about 45 seconds
(destination about 2 s, NASA hazard fetch 5-25 s, QAOA route about 3 s, catch animation about 11 s),
and each Mission Lab preset replays in about 11 s at the default 2x. Speech runs slightly behind the
visuals; the cards stay on screen. Never promise that a randomly seeded mission will catch the booster.

## Before presenting

Keep the API running on port 8000; do not launch a second copy.

```bash
# Terminal 1, if the API is not already running
cd backend
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2, from the repository root
cd frontend
VITE_API_URL=http://localhost:8000 npm run dev -- --host 127.0.0.1 --port 5180 --strictPort
```

Chrome tabs: slides `http://localhost:5180/deck/index.html#11`, mission `http://localhost:5180/#/demo`,
lab `http://localhost:5180/#/lab`. Run one full mission and one lab preset as a warm-up, then reload
the mission tab. Use **Grid 2D** if 3D is slow.

## 1. Trigger - 0:00-0:08

**Do:** On the mission tab, click **Simulate comms blackout**.

> A solar flare just cut our link to Earth. From here the ship decides everything itself.

## 2. Destination and hazards - 0:08-0:28

**Do:** Point at **Destination**, then the **Threat matrix** as it fills (the NASA fetch is the slow step).

> First, a model ranked about 5,500 real exoplanets and picked this one; it doubles its baseline's PR-AUC.
> Now it's scoring today's near-Earth asteroids from NASA. We removed brightness and orbit distance,
> the two inputs that define "hazardous," so the model can't cheat. Debris and blockers are simulated and labeled.

## 3. Route - 0:28-0:40

**Do:** Point at the route, then the **QAOA route** card.

> QAOA picks a corridor, and an exact solver checks every possible answer. Same answer,
> but classical is faster at this size, and we say so. Every run gets a new seed.

## 4. Catch - 0:40-0:55

**Do:** Let the booster animation finish. Read the actual outcome.

> The booster returns to the tower. A PPO network corrects a classical PID controller, and the side
> thrusters use a table QAOA computed offline. Touching the tower counts as a crash.

**If caught:** "That's a catch on this seed." **If missed:** "That's a recorded failure, not a hidden reset."

## 5. The evidence - 0:55-1:05

**Do:** Scroll to **Quantum vs. classical**.

> Every quantum result sits next to its classical check, including where classical wins.

## 6. Mission Lab - 1:05-1:45

**Do:** Click **Mission Lab**. Keep seed **7**, click **Crosswind** (both catch), then **Hardest corner** (both miss).
Wait for each result before clicking the next preset.

> Here anyone can change the wind, mass and offset, and race both autopilots on identical physics.
> Over a thousand held-out episodes, the learned autopilot catches 99.2 percent and PID 99.4: a statistical tie.
> On the hardest corner, both miss. We publish the failures too.

## 7. Close - 1:45-2:00

**Do:** Switch to the slides tab; press **Right Arrow** to slide 12 and give its closing line.

> So the point isn't that AI beats everything. It's that rocket-catching code is open, honest,
> and finally at your fingertips.

## Recovery lines

**Feed unavailable:** "This run uses the built-in asteroid sample, labeled as sample data." NOAA data may be absent.

**Route API error:** "The app is showing its labeled classical A* fallback, not a successful QAOA run."

**Backend unavailable:** "The API is down, so I won't present this as a live run." Show slide 8's held-out results.

**Quantum question:** "Route QAOA matched 51 of 51 optima; the thruster table matched 289 of 289 cells.
Neither shows speedup. The one IBM hardware run was separate from this demo."
