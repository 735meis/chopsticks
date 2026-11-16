# Slideshow presenter script (about 1.5 minutes)

About 300 spoken words, roughly 1.5 minutes at a fast pace (about 200 words a minute). Every line matches what is on
that slide, and every technical term is explained in plain English the first time it is said.
Open `http://localhost:5180/deck/index.html#1`. **Home** resets, **F** is fullscreen, **Right Arrow** advances,
**A** toggles autoplay (keep it off), and **B** opens the appendix for questions.
Advance on the last word of each line. If you run the live demo, it goes between slides 12 and 13
([LIVE_DEMO_SCRIPT.md](./LIVE_DEMO_SCRIPT.md)).

## 1. Title - 0:00

**On screen:** "CHOPSTICKS" in huge type, with "Self-landing rocket code. At anyone's fingertips."

> Bay Valley Hacks, Elevate the Ordinary. This is Chopsticks: self-landing rocket code, at anyone's fingertips.

## 2. The problem - 0:05

**On screen:** "Up until now, only the elite had this code."

> Up until now, only the elite, the cream of the crop, had code that makes rockets land themselves.

## 3. The pitch - 0:11

**On screen:** "What if anyone had it at their fingertips?" → "any ordinary person, with a laptop."

> What if any ordinary person with a laptop had it? Chopsticks is a full mission brain in the browser.

## 4. The pipeline - 0:17

**On screen:** "Comms go dark. The ship decides." Four cards: Habitability, NEO hazard, Route, Booster catch.

> Comms go dark, so the ship decides for itself with four AI prongs: pick a world, dodge asteroids,
> plan a route, catch the booster.

## 5. Prong 1 · Habitability - 0:25

**On screen:** 5,565 exoplanets. Gradient boosting 0.919 vs the published rule's 0.707. Definitions of PR-AUC and gradient boosting.

> Prong one ranks 5,565 real NASA exoplanets with gradient boosting: hundreds of small decision trees voting.
> Its PR-AUC, how well it finds the rare habitable worlds, is 0.919, beating the published rule.

## 6. Prong 2 · NEO hazard - 0:35

**On screen:** 42,966 asteroids. "No cheating: brightness (H) & closest orbit distance (MOID) hidden." "1.7× better than the baseline."

> Prong two scores 43,000 real asteroids. We hide brightness and closest-orbit distance, which define the answer,
> so it has to really learn. It is 1.7 times better than the baseline.

## 7. Prong 3 · QAOA route - 0:44

**On screen:** "QUBO = route as a yes/no puzzle", "51/51", and "QAOA: a quantum algorithm that finds the best combination."

> Prong three writes the route as a QUBO, a yes-or-no puzzle, and solves it with QAOA, a quantum algorithm
> that finds the best combination. It found the exact best route 51 out of 51 times.

## 8. Prong 4 · Booster catch - 0:56

**On screen:** "PID (classic feedback control) flies; PPO adds small fixes." 99.2% caught. "Learned, not hand-coded."

> Prong four: PID, a classic feedback controller, flies, and PPO, reinforcement learning by trial and reward,
> adds small fixes. 99.2 percent caught, learned, not hand-coded.

## 9. Honest metrics - 1:04

**On screen:** A table with every model next to its best simple baseline.

> Every model beats or matches its baseline, tested on data it never saw.

## 10. Then vs now - 1:08

**On screen:** "From a demo to the real thing." Original vs Chopsticks: 12 made-up points → 48,000 real objects,
hard-coded 0.94 → real tested confidence, quantum result ignored → quantum picks the route, no landing → 99.2% catch, 0 → 47 tests.

> Our original version used 12 made-up points and a hard-coded score. Now it is 48,000 real objects,
> quantum actually picks the route, an AI catches the booster, and 47 tests prove it.

## 11. Why AI/ML, why it elevates the ordinary - 1:18

**On screen:** "AI makes every call. Anyone can run it."

> That is AI/ML at its core: trained models decide where to go, what to dodge and how to land.
> And it elevates the ordinary: code only rocket companies had now runs in any browser and retrains on a laptop in six minutes.

## 12. Try it - 1:32

**On screen:** "Your turn at the controls." with the three site links and run commands.

> Your turn at the controls.

(Live demo here, if presenting.)

## 13. Close - 1:34

**On screen:** "Elevate the ordinary." The particle cloud forms "CHOP / STICKS" above github.com/735meis/chopsticks.

> Real NASA data, real AI. Chopsticks: elevate the ordinary.

## Appendix prompts (questions only)

**A1 - Full metrics:** "These are held-out results, meaning the models were tested on data they never trained on."

**A2 - Sources and limits:** "The planet and asteroid data are real. The booster physics is a simplified 2D simulator.
Quantum plans offline and is checked against an exact solver every run; it is never in the real-time control loop."
