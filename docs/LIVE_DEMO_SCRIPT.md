# Live demo: operator cues and spoken script (75 seconds)

About 131 spoken words, said fast, with pauses for clicks. Measured timings: the mission takes about 45 seconds
(the NASA hazard fetch is the slow step, 5-25 s), and a Mission Lab preset replays in about 11 s at the default 2x.
Never promise that a randomly seeded mission will catch the booster.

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

Chrome tabs: slides `http://localhost:5180/deck/index.html#12`, mission `http://localhost:5180/#/demo`,
lab `http://localhost:5180/#/lab` (seed **7**). Run one full mission and one lab preset as a warm-up, then reload
the mission tab. Use **Grid 2D** if 3D is slow.

## 1. Trigger - 0:00

**Do:** On the mission tab, click **Simulate comms blackout**.

> Solar flare, comms are down. Now the ship decides everything itself.

## 2. Destination and hazards - 0:05

**Do:** Point at **Destination**, then the **Threat matrix** as it fills.

> Our first version guessed from 12 made-up points. This one ranks 5,500 real NASA exoplanets and picks the best.
> Now it scores today's real asteroids, with the cheat inputs hidden, so it truly learns what's dangerous.

## 3. Route - 0:22

**Do:** Point at the route, then the **QAOA route** card.

> Version one ignored its quantum answer. Now QAOA, a quantum optimizer, picks the safest corridor,
> and an exact solver confirms it every run.

## 4. Catch - 0:32

**Do:** Let the booster animation finish. Read the actual outcome.

> Version one couldn't land at all. Now an AI autopilot, trained by trial and reward, steers the booster into the tower.

**If caught:** "Caught." **If missed:** "A real miss, recorded, not hidden."

## 5. Mission Lab - 0:47

**Do:** Click **Mission Lab**, keep seed **7**, click **Crosswind** (both autopilots catch).

> Here anyone can change the wind and race our AI against an expert-tuned controller.
> Over a thousand unseen flights it catches 99 percent, learned, not hand-coded.

## 6. Close - 1:05

**Do:** Switch to the slides tab; press **Right Arrow** to slide 13.

> Real data, real AI, a real upgrade, at your fingertips. Chopsticks: elevate the ordinary.

## Recovery lines

**Feed unavailable:** "This run uses the built-in asteroid sample, labeled as sample data."

**Route API error:** "The app is showing its labeled classical fallback route."

**Backend unavailable:** "The API is down, so here are the tested results instead." Show slide 9.

**Quantum question:** "QAOA matched the exact best route 51 of 51 times and the thruster table 289 of 289.
It plans offline and is never in the real-time control loop; we don't claim a speedup."

**RL vs PID question:** "Over 1,000 unseen episodes, AI 99.2 percent, expert PID 99.4: the AI learned to match an expert."
