# Slideshow presenter script (1 minute)

About 200 spoken words, which is 1 minute at a fast pace. Every line matches what is on that slide.
Open `http://localhost:5180/deck/index.html#1`. **Home** resets, **F** is fullscreen, **Right Arrow** advances,
**A** toggles autoplay (keep it off), and **B** opens the appendix for questions.
Advance on the last word of each line. If you run the live demo, it goes between slides 11 and 12
([LIVE_DEMO_SCRIPT.md](./LIVE_DEMO_SCRIPT.md)).

## 1. Title - 0:00

**On screen:** "CHOPSTICKS" in huge type, with "Self-landing rocket code. At anyone's fingertips."

> Bay Valley Hacks, Elevate the Ordinary. This is Chopsticks: self-landing rocket code, at anyone's fingertips.

## 2. The problem - 0:05

**On screen:** "Up until now, only the elite had this code."

> Up until now, only the elite, the cream of the crop, had code that makes rockets land themselves:
> closed code, costly tools, years of expertise.

## 3. The pitch - 0:12

**On screen:** "What if anyone had it at their fingertips?" "the elite · the cream of the crop" → "any ordinary person, with a laptop."

> What if any ordinary person with a laptop had it? Chopsticks is a full mission brain, right in the browser.

## 4. The pipeline - 0:18

**On screen:** "Comms go dark. The ship decides." Four cards: Habitability, NEO hazard, Route, Booster catch.

> Comms go dark, and the ship decides through four prongs: pick a world, dodge asteroids,
> plan a route, catch the booster.

## 5. Prong 1 · Habitability - 0:24

**On screen:** 5,565 exoplanets, 70 positives. Bars: gradient boosting 0.919, published rule 0.707, logistic 0.459, random 0.013.

> Prong one ranks 5,565 real exoplanets: 0.919 PR-AUC, beating the published rule's 0.707.
> Our quantum kernel loses to classical, and we say so.

## 6. Prong 2 · NEO hazard - 0:31

**On screen:** 42,966 asteroids from JPL. PR-AUC bars. The note "H & MOID excluded" and "A moderate signal, not a detector."

> Prong two scores about 43,000 asteroids, with H and MOID, the inputs that define the label, excluded.
> A moderate signal, not a detector.

## 7. Prong 3 · QAOA route - 0:37

**On screen:** "12 qubits", "51/51 matched the exact brute-force optimum", "2.05 s vs 1.2 ms brute force. No speedup."

> Prong three: 12-qubit QAOA matched the exact optimum 51 of 51 times. Brute force is faster: no speedup.

## 8. Prong 4 · Booster catch - 0:42

**On screen:** "Catch it with chopsticks." RL 99.2% vs PID 99.4% with 95% confidence intervals, "Statistical tie."

> Prong four: a PPO residual corrects a tower-aware PID. 99.2 versus 99.4 percent: a statistical tie.

## 9. Honest metrics - 0:47

**On screen:** A table with every model next to its best simple baseline.

> Every model sits next to its baseline.

## 10. Quantum, honestly - 0:49

**On screen:** "No speedup claimed." "One QUBO, run once on real IBM hardware": P(optimal), still about 6x better than random.

> Quantum never touches the control loop. One run on real IBM hardware was noisy, but beat random six to one.

## 11. Try it - 0:54

**On screen:** "Your turn at the controls." with the three site links and run commands.

> Your turn at the controls.

(Live demo here, if presenting.)

## 12. Close - 0:56

**On screen:** "Elevate the ordinary." The particle cloud forms "CHOP / STICKS" above github.com/735meis/chopsticks.

> Real NASA data, honest baselines. Chopsticks: elevate the ordinary.

## Appendix prompts (questions only)

**A1 - Full metrics:** "These are held-out results. The Mission Lab grid is 92.7 percent RL versus 93.7 percent PID;
neither controller wins everywhere."

**A2 - Sources and limits:** "The planet and asteroid data are real. The booster physics is a simplified 2D simulator;
debris and demo blockers are simulated. The live quantum calculations use a CPU simulator."
