# Status, 22 Dec 2026
Measurements, cross-checks, simulations and the report page (`report/index.html`) are done. Reports: `measurement_reports.json`, `crosscheck_reports.json`, `page_review.json`, `page_recheck.json`.

## Main result
85 mm frames (1dx, spiral): camera swinging sideways at 20 / 19 Hz, shown by the stars and the skyline. 24 mm frames (6194, 4861): most likely
camera vibration at 17 Hz, not proven (rivals: warm air at the lens, glowing gas from a spinning body). Turbulence is 3-5 times too weak even for
an unusually large wiggle on the worst night tried. Satellite trails are Starlinks:
T1 = mount ringing at 9.3 Hz, T2 = turbulence plus a weak 72 Hz line.

## Corrections that must not be undone
- DATE-OBS is the END of the exposure; T1 = STARLINK-6278, T2 = STARLINK-30387. `BRIEF.md` lists the others.
- 1D X clock 49.7 s fast, site 40.6942 N 117.1790 E; spiral was taken 33.3 s before 1dx.
- sim_D covers only upright waves; the wider limit (6-8 arcsec sideways) is in `analysis/attack_atmosphere.json`.
- "Late light" in spiral (`loose_ends.json`): my repeat confirms the inner tail, not the time direction (`delayed_light_check.json`).

- The flat-layer test rules out level layers for 1dx and spiral only; for the 24 mm frames it leans slightly towards a layer.
- Shadow bands in the simulation have no true spacing; it follows the detector size.

## Open
- What drove the 85 mm camera; whether a lens heater was used on the 6D; telescope aperture (279 mm is inferred).
- (Done 22 Dec 2026: `literature/literature_review.md`.)

## General study (TwistLab), reviewed 23 Dec 2026. Full account: `REVIEW.md`
- Air CAN twist a meteor, but rarely: billows on a calm inversion, step at least 4 K (85 mm lens), meteor within about 12 deg of the horizon and mostly moving sideways.
  Favourable corner: 9.8 % of streaks twist at 85 mm, 15 % at 200 mm. Random nights with billows in view: 0.5 % and 2.9 %. Turbulence alone: 0 of 3,571.
- Estimated rate: 1 air-made twist per about 64,000 photographed meteors at 85 mm (11,000 to 640,000); reported wavy streaks are about 200 times more common.
- Photos: largest regular wave billows give in their geometry is 6.1 / 6.7 / 1.1 / 1.0 arcsec (A / B / C / D) against 20 / 28 / 21 / 11 measured.
- Random turbulence is jagged at any strength and has NO beat (the earlier "10-20 Hz beat" claim was withdrawn: it was the middle of a wide band).
- Fingerprint: air draws out LOW stars up and down, unevenly with height, and leaves high stars and the skyline sharp; a camera smears everything alike.
  ("Stars stay sharp" was withdrawn: billows drift during a multi-second exposure.)

## Fixed bugs to remember
- The path through a layer must follow each ray's own elevation, on a round Earth (tests "level layer ...").
- Turbulence must NOT be inside the image solve (it cannot converge near the horizon); it is added in one pass.
- The wave search needs about 6 trial waves per cycle of resolution, never shorter than 2.2 samples, and must allow waves that bunch towards one end.
- Cold ground: the heat the wind can carry down has a maximum (at L = 100 m / ln(10 m / z0)); beyond it the model keeps that state.
- Do not put a `#` comment in the middle of a one-line statement chain when patching these dense files: it swallows the rest of the line.

## Still open
- No measurement exists of how far a billowing layer moves a star within 10 deg of the horizon; the share of night with billows (0.3-3 %) rests on two sites.
- One Richardson number (0.10), box of two wavelengths; calm-night ground turbulence is a guess.

## Pages and repository, 23 Dec 2026
- Both pages are bilingual (EN / 中文): edit `body.html` AND `body.zh.html`, then `report/check_i18n.py`. Chart labels: `zh.json` files.
- Public repository `exoplanet5/twisted-meteors`, GitHub Pages from `main` (root). Originals (`twisted_meteors_images/`, `satellite_trails_fits/`) are deliberately NOT in it.
- FITS-header files (`analysis/wcs/*.wcs`) are fixed-length: never run a text replace of different length on them.

## Report page made figure-first, 24 Dec 2026
- At the user's request ("more figures, less words"): 20 figures instead of 12, visible text cut by 44 %. No result, number or verdict changed.
- Every old paragraph and caption is kept word for word in a collapsed "Details and cautions" block under its section; the visible text above it is a short summary.
  When a result changes, edit both the summary and the block.
- The recorder idea now comes before the five tests; the causes table follows them under its own heading.
- New diagrams are drawn by `report/illus.js` (labels through `zh.json`). They are schematic unless their caption says "measured" or "simulated".
  The grid "what each test says" is a summary written by hand from the five test sections: keep it in step with them.
- The isometric recorder: `node report/recorder/build.mjs` writes `report/recorder.json` (needs the Anatomy kit in `~/.claude/skills/anatomy`);
  `report/recorder_live.js` moves it. `build.py` only reads the JSON, so `./rebuild.sh` does not need node.

## TwistLab page made figure-first, 24 Dec 2026
- Same treatment as the report page, at the user's request: 18 figures instead of 9, visible text cut by nearly half. No result, number or verdict changed.
  Every old paragraph and caption is kept word for word in a collapsed "Details and cautions" block; edit both when a result changes.
- New diagrams are drawn by `lab/page/illus.js`; `lab/page/build.py` passes them the extra data (`tone`, `band`, `passed`, `odds`, `photo4` in `D`).
  Real data: the two streaks at the top (browser engine, presets shared through `LAB` in `app.js`), the billow fields, the frequency bands,
  the pass rates, the odds and the two photograph charts. Schematic: the three "signs" frames, the catching scene and the model flow.
- The "before the review" column of the table in the review section is copied by hand from `notes/REVIEW.md`; the "after" column comes from the results.
- The page build alone takes about 15 s: `python lab/page/build.py`.

## Report wording aligned with the general study, 24 Dec 2026
At the user's request the case-study page was reworded where it lagged behind TwistLab. Measurements and verdicts for A, B and the satellites are unchanged.
- The report now quotes TwistLab's numbers through placeholders `{{lab_...}}`: `report/build.py` reads `lab/page/values.json` with the prefix `lab_`.
  Rebuild the report after the lab page whenever lab results change.
- Layers: the swing a billowing layer gives in the photographs' geometry is now TwistLab's (6.1 / 6.7 / 1.1 / 1.0 arcsec), no longer "up to 8, about 2 higher up".
  The older 6 to 8 arcsec estimate of `analysis/attack_atmosphere.json` is still mentioned in the details of test 5.
- "Only within about 8 deg of the horizon" became "about 12 deg with 85 mm, about 27 deg with 200 mm, mostly for sideways meteors".
- "Air" was replaced by "turbulence" where only turbulence is meant; a billowing layer draws out low stars up and down and leaves the skyline sharp.
- Warm air at the lens for C and D: "not excluded" became "unlikely". Reason: TwistLab finds about 0.3 arcsec per kelvin for regular eddies in front of
  a 24 mm lens (`lab/results/near.json`), so swings of 21 and 11 arcsec need air about 70 and 35 K warmer, and the camera was about 11 K warmer than the air.
  These two numbers (70 and 35 K) are typed into the text by hand. The case study's own figure of 2 to 3 W assumed a free path length through the warm air.
  The verdicts on C and D (moderate, low) were left as they were; the remaining rival is glowing gas from a spinning body.
