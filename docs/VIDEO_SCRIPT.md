# Website video script (2 minutes)

About 340 spoken words, which is 2:00 at a fast pace. Website only: landing page, mission demo, Mission Lab.
Every line matches what is on screen at that moment.

**Recording tips:** run one mission beforehand to warm up the API. Cut the NASA hazard wait (5-25 s) in editing.
In Mission Lab, keep seed 7 and wait for each preset to finish before clicking the next one.

## 0:00-0:12 Hero

**On screen:** `/#/`. Masthead "Once for the cream of the crop". Headline "Self-landing rocket code, at anyone's fingertips."

> Up until now, only the elite, the cream of the crop of aerospace, had the code that makes a rocket land itself.
> Chopsticks puts that code at anyone's fingertips: open source, running right in your browser.

## 0:12-0:27 Plate I: the booster diagram

**On screen:** Hover the booster side-elevation drawing. Move the cursor over callouts 1 to 4.

> Here's the booster. A reinforcement-learning autopilot sets the throttle and engine gimbal.
> Eight side thrusters fire from a table that quantum optimization solved offline. To count as a catch,
> it must land within three meters of the chopsticks, sinking under three meters per second,
> tilted less than six degrees, through randomized wind.

## 0:27-0:40 § 01 The system

**On screen:** Scroll to "Four prongs. One caught booster." and the four prong cards.

> Four prongs make one mission: pick a habitable world, map asteroid threats, plan a safe route,
> and catch the booster. Trained models make the decisions, and every quantum step is checked against an exact solver.

## 0:40-0:52 § 02 Results

**On screen:** Scroll to "Measured, not promised." and the results cards.

> Every result is measured on data the model never saw, next to a simple baseline.
> Habitability scores 0.919, against 0.459 for logistic regression. And where classical wins,
> like against our quantum-kernel SVM, the page says so.

## 0:52-1:00 Start the mission

**On screen:** Click **Launch the demo**, then **Simulate comms blackout**. The four prong cards across the top start completing one by one.

> Let's launch the demo and hit Simulate Comms Blackout. A solar flare cuts the link to Earth,
> so the ship has to decide everything on its own.

## 1:00-1:12 Destination and threats

**On screen:** The **Destination** card shows the chosen planet and its confidence. The **Threat matrix** fills with high, medium and low counts.

> Prong one locks a destination from real exoplanets. Prong two pulls today's asteroids from NASA's live feed
> and scores each one, without the two inputs that define "hazardous," so the model can't cheat.

## 1:12-1:24 Route and the quantum panel

**On screen:** The corridor draws on the map. Scroll to **Quantum vs. classical**: "SAME ANSWER" and "exact solver faster."

> Prong three runs QAOA on 12 qubits to pick a safe corridor, and brute force checks all 4,096 answers.
> Same answer, and the panel admits the classical solver is faster.

## 1:24-1:36 Booster catch

**On screen:** The booster descends into the tower arms. The **Booster catch** card shows the outcome, the miss distance and the RCS firings.

> Prong four brings the booster home. Touching the tower counts as a crash. The quantum thruster table
> is precomputed, so quantum never runs in the control loop.

## 1:36-1:52 Mission Lab

**On screen:** Click **Mission Lab**. Click **Crosswind**: both boosters land side by side. Then **Hardest corner**: both read "NOT CAUGHT". Use **4x**.

> In Mission Lab, crank the wind, mass and offset, and race the RL autopilot against the PID side by side
> on identical physics. Over a thousand held-out flights: 99.2 versus 99.4 percent, a statistical tie.
> On the hardest corner, both miss, and we show it.

## 1:52-2:00 Close

**On screen:** Back on the landing page, scroll to "Ready to fly it yourself?" and hover **Read the code on GitHub**.

> No account, no lab badge. Real data, honest baselines, code you can run.
> Chopsticks: elevate the ordinary.
