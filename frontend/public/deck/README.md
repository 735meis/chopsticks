# Chopsticks · hackathon deck

An animated slideshow for Bay Valley Hacks 2026 ("Elevate the Ordinary", Best AI/ML). It's self-contained: static HTML, CSS and ES modules, with no build step.

All the visuals come from one WebGL point cloud of 60,000 particles. It morphs between shapes on curved, staggered paths. On top of it sits an HTML text layer with timed reveals. Both are a pure function of (slide, time).

## Open it

```bash
cd frontend/public/deck
python3 -m http.server 5181
# open http://localhost:5181/
```

It is also served by the Vite dev server at `http://localhost:5173/deck/index.html` (`cd frontend && npm run dev`).

[Presenter script](../../../docs/SLIDESHOW_SCRIPT.md) covers all thirteen slides.
[Live demo script](../../../docs/LIVE_DEMO_SCRIPT.md) pairs spoken lines with the actual controls.
For the prepared local presentation, use port 5180 as shown in the demo script.

three.js r0.184 is vendored in `vendor/` (MIT, see `vendor/three.LICENSE`). Fonts load from Google Fonts: Bebas Neue, DM Sans, Instrument Serif and JetBrains Mono. When offline, the deck falls back to system fonts.

## Controls

| Key | Action |
| --- | --- |
| `→` `Space` `PageDown` `Enter` / left click | next slide |
| `←` `PageUp` `Backspace` / right click | previous slide |
| `F` | fullscreen |
| `A` | autoplay on/off (a progress bar shows at the bottom) |
| `B` | appendix (full metrics, data sources, limitations) |
| `Home` / `End` | first / last slide |

The URL hash holds the slide number, so `#5` opens slide 5. A few query options:
- `?autoplay` starts in autoplay.
- `?static&slide=N&t=T` renders one deterministic frame of slide N at T seconds, for screenshots.
- `?render&t=T` renders the whole timeline at global time T.

## Files

- `index.html`: the stage, importmap and font links
- `style.css`: the cream and green palette, plus typography
- `main.js`: navigation, autoplay and the static/render modes
- `engine.js`: the particle renderer, morph shader and text reveal animations
- `shapes.js`: point-cloud generators (planet, booster, catch tower, text, charts)
- `slides.js`: slide content

## Numbers

Every figure on the slides comes from the repo README, `docs/DEMO_SCRIPT.md` and `backend/ml/artifacts/*`.

The booster-catch results all live in one object, `LANDING`, at the top of `slides.js`:
- RL residual vs tuned PID: 99.2% vs 99.4% on 1,000 randomized held-out episodes (95% CIs included)
- Mission Lab grid, nominal and no-RCS rates
- Closed-loop QAOA thruster table vs the exact allocator
- The catch window

The deck presents RL vs PID as a statistical tie and never claims that RL beats PID. If you re-run `ml.eval_landing`, edit `LANDING` and every slide that shows those numbers (08, 09, A1) updates.
