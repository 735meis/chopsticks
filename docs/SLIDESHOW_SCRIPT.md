# Slideshow presenter script

About 3 minutes, excluding the live demo. Speak naturally; do not read every number on screen.
The project is Chopsticks, named after the tower arms that catch the booster; the private release repository is named `chopsticks`.

Open `http://localhost:5180/deck/index.html#1`. Press **Home** to reset, **F** for fullscreen,
and **Right Arrow** to advance. Leave autoplay off while speaking; **A** toggles it.
**B** opens the two appendix slides for questions.

## 1. Chopsticks - 0:00

> What if the code that helps a rocket land itself were at anyone's fingertips?
> This is Chopsticks: a mission-control playground built for "Elevate the Ordinary."

## 2. The problem - 0:12

> A booster catch looks like magic. Understanding the guidance, optimization and control behind it
> usually means specialist tools and aerospace expertise. We wanted to lower that barrier.

## 3. The pitch - 0:25

> Give an ordinary person a laptop and let them experiment. Change the wind, fly the booster,
> inspect the models, and see exactly where the system succeeds and fails.
> This is an open teaching simulator, not flight-certified rocket software.

## 4. Four prongs - 0:42

> Our mission brain answers four questions: Where should we go? What's dangerous?
> Which route should we take? And how do we catch the returning booster?

## 5. Habitability - 0:55

> First, real NASA exoplanet data. Our habitability model scores 0.919 PR-AUC on held-out folds,
> versus 0.459 for logistic regression. A quantum-kernel SVM is a second opinion, not the winner:
> the comparable classical SVM scores higher.

## 6. Hazard prediction - 1:15

> Next, near-Earth asteroids. Gradient boosting scores 0.240 PR-AUC versus 0.138 for logistic regression.
> We removed the two inputs that define the hazard label, so this measures a real prediction task,
> not label leakage.

## 7. Route planning - 1:32

> We formulate a corridor as a QUBO and solve it with simulated QAOA.
> Across 51 test scenarios, it matches the exact optimum every time.
> Each mission gets a new seeded layout. The classical solver is faster at this size:
> we're showing agreement, not claiming quantum speedup.

## 8. The booster catch - 1:52

> A tower-aware PID controller flies the booster; a PPO-trained network learns a correction on top.
> Across 1,000 randomized held-out episodes, RL catches 99.2 percent and PID catches 99.4 percent.
> That's a statistical tie, and we report it.
> The side thrusters use a QAOA table computed offline. Quantum is never in the control loop.

## 9. Honest metrics - 2:17

> Every result has a baseline. Sometimes ML improves the score; sometimes the simpler method wins.
> We show both, including the failures, so users can judge the evidence themselves.

## 10. Quantum, honestly - 2:30

> Separately, we ran one small problem on a real IBM quantum computer.
> Hardware noise reduced the optimal-answer rate. That experiment is not the live controller,
> and it does not demonstrate a speed advantage.

## 11. Live demo - 2:44

> Now let's put it at your fingertips: trigger a mission, then change the conditions
> and race both autopilots on the same scenario.

Switch to the demo tab and follow [LIVE_DEMO_SCRIPT.md](./LIVE_DEMO_SCRIPT.md).
The presentation clock pauses here. Return to this slide afterward and press **Right Arrow** once.

## 12. Close - 2:53

> Real data. Honest baselines. Code you can inspect and run yourself.
> Chopsticks: elevate the ordinary.

## Appendix prompts

**A1 - Full metrics:** "These are held-out results, not the outcome of the single run you just saw.
The Mission Lab grid is 92.7 percent RL versus 93.7 percent PID; neither controller wins everywhere."

**A2 - Sources and limits:** "The planet and asteroid training data are real.
The booster physics is a simplified 2D simulator; debris and demonstration blockers are simulated.
The live quantum calculations use a CPU simulator."
