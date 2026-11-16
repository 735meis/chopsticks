# Slideshow presenter script (1 minute)

About 150 spoken words: 55 seconds before the live demo, 5 seconds after it.
The live demo is a separate 2 minutes ([LIVE_DEMO_SCRIPT.md](./LIVE_DEMO_SCRIPT.md)), so the whole talk runs 3 minutes.

Open `http://localhost:5180/deck/index.html#1`. Press **Home** to reset, **F** for fullscreen,
and **Right Arrow** to advance. Keep autoplay off (**A** toggles it). **B** opens the appendix for questions.
Advance on the last word of each line; some slides only get a beat.

## 1. Chopsticks - 0:00

> Until now, only elite aerospace teams had code that lands rockets by themselves.
> Chopsticks puts that code at anyone's fingertips.

## 2-3. Problem and pitch - 0:07

> An open teaching simulator: change the wind, fly the booster, and see where every model fails.

## 4. Four prongs - 0:14

> Four prongs: where to go, what's dangerous, which route, and how to catch the booster.

## 5-6. Habitability and hazard - 0:20

> On real NASA data, our habitability model beats its baseline, 0.919 to 0.459 PR-AUC.
> The asteroid model does too, without label leakage.

## 7. Route - 0:30

> QAOA matched the exact route in 51 of 51 scenarios. Classical is faster; we claim agreement, not speedup.

## 8. The catch - 0:37

> Our learned autopilot catches 99.2 percent of boosters; the PID controller gets 99.4.
> That's a tie, and we say so. Quantum never runs in the control loop.

## 9-10. Honest metrics and quantum - 0:47

> Every number has a baseline, and our one IBM hardware run is labeled as an experiment.

## 11. Hand-off - 0:53

> Let's put it at your fingertips.

Switch to the demo tab and run [LIVE_DEMO_SCRIPT.md](./LIVE_DEMO_SCRIPT.md) (2:00). Come back and press **Right Arrow** once.

## 12. Close - 0:55 (after the demo)

> Real data, honest baselines, code you can run. Chopsticks: elevate the ordinary.

## Appendix prompts (questions only)

**A1 - Full metrics:** "These are held-out results, not the single run you just saw.
The Mission Lab grid is 92.7 percent RL versus 93.7 percent PID; neither controller wins everywhere."

**A2 - Sources and limits:** "The planet and asteroid training data are real.
The booster physics is a simplified 2D simulator; debris and demonstration blockers are simulated.
The live quantum calculations use a CPU simulator."
