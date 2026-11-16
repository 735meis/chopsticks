# Website video script (2 minutes)

About 330 spoken words: a brisk pace, roughly 165 words per minute. Website only: landing page, mission demo, Mission Lab.
**Recording tips:** run one mission beforehand to warm up the API. Cut the NASA hazard wait (5-25 s) in editing.
In Mission Lab, wait for each preset to finish before clicking the next one.

## 0:00-0:15 Landing page hero

**Screen:** Open `/#/`. Hold on the hero, then scroll slowly.

> Until now, only elite aerospace teams had code that lands a rocket by itself. Chopsticks puts that code
> at anyone's fingertips. It's named after the tower arms that catch a returning booster, and it all runs
> in your browser, backed by real NASA data.

## 0:15-0:30 Measured results

**Screen:** Scroll through the results section.

> Every number on this page is a held-out result shown next to a simple baseline.
> When the simpler method wins or ties, we say so, right on the page.

## 0:30-0:40 Start the mission

**Screen:** Click **Full mission demo**, then **Simulate comms blackout**.

> Let's fly a mission. A solar flare cuts our link to Earth, so the ship has to decide everything itself,
> in four stages you can see across the top.

## 0:40-0:55 Destination and hazards

**Screen:** Point the cursor at **Destination**, then the **Threat matrix**.

> Stage one: a gradient-boosting model ranks about five and a half thousand real exoplanets and picks a destination.
> Stage two: it pulls today's near-Earth asteroids from NASA and scores each one. We removed brightness and
> orbit distance, the two inputs that define "hazardous," so the model can't cheat.

## 0:55-1:10 Route

**Screen:** Point at the route, then scroll to **Quantum vs. classical**.

> Stage three: QAOA, a quantum optimization algorithm, picks a safe corridor, and an exact classical solver
> checks every possible answer. They agree, the classical solver is faster at this size, and the panel says so.
> Every run gets a new random layout.

## 1:10-1:25 Booster catch

**Screen:** Let the catch animation play. Show the outcome card.

> Stage four: the booster returns to the tower. A neural network trained with reinforcement learning corrects a
> classical PID controller. Side thrusters use a table computed offline, so quantum never runs in the control loop.
> And touching the tower counts as a crash.

## 1:25-1:50 Mission Lab

**Screen:** Click **Mission Lab**. Keep seed 7. Click **Crosswind** (both catch), then **Hardest corner** (both miss). Use **4x** playback.

> In Mission Lab, anyone can change the wind, the mass and the starting offset, and race both autopilots on
> identical physics. Over a thousand held-out flights, the learned autopilot catches 99.2 percent and PID
> 99.4: a statistical tie. On the hardest corner, both miss. We show the failures too.

## 1:50-2:00 Close

**Screen:** Scroll to the clone snippet, or return to the landing hero.

> Real data, honest baselines, and code you can clone and retrain on a laptop in about six minutes.
> Chopsticks: elevate the ordinary.
