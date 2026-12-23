# Review of the twisted-meteor study, 22–23 December 2026

Scope: the case study of the four photographs (`report/`) and the general study with TwistLab (`lab/`), from assumptions through theory and analysis logic to simulation accuracy, plus what was missing. Every finding below was tested, fixed where it could be, and the studies were rerun with the corrected code. Two independent reviewers helped: one audited the physics code without being told my conclusions, one checked constants and claims against the literature.

## Verdict

**What stands**
- The four photographs were not twisted by the air. The 85 mm frames show a camera swinging sideways; the 24 mm frames are most likely vibration too.
- Turbulence cannot draw a regular twist at any strength.
- A calm, billowing inversion can, close to the horizon.

**What changed**
- The air-made twist is rarer than the first version implied, and needs a different test to recognise.
- Two statements of the general study were wrong and are withdrawn: "ground turbulence beats at 10–20 Hz" and "a calm layer leaves the stars sharp".
- Most percentages changed, because the test for a twist, the search ranges, the billow fields and the ray solver all changed.

| Result | Before | After |
|---|---|---|
| Twisted streaks in the favourable corner, 85 mm / 200 mm | 2.3 % / 15 % | 9.8 % / 15 % |
| Twisted streaks on random nights with billows, 85 mm / 200 mm | 0 % / 0.7 % | 0.5 % / 2.9 % |
| Largest regular wave in the geometry of A / B / C / D | 3.7″ / not done / 1.5″ / not done | 6.1″ / 6.7″ / 1.1″ / 1.0″ (measured 20 / 28 / 21 / 11″) |
| How often an air-made twist is photographed | not estimated | about 1 in 64,000 meteors at 85 mm (range 11,000 to 640,000); reports are about 200 times more common |
| Turbulence alone passing the twist test | "at most 2 %" | 0 of 3,571 search nights; at most 4.4 % in the extreme-heat sweep (400 mm lens), 0 % with six waves or more |

## 1. Assumptions

| Finding | Effect | What was done |
|---|---|---|
| The test for "twisted" was never checked against the photographs. Photo A failed it (regularity 0.47, true value 0.81) and photo C failed the one-pixel size limit (0.7 px). | Twist rates understated; the 24 mm lens excluded by construction. | Thresholds now set by the photographs: regular, and at least 0.7 px from crest to trough. Tests assert that A, B, C pass and D ("nearly undetectable") does not. |
| The search covered thin steps up to 5 K/m within 500 m of the ground. Measured gradients are 0.1–0.3 K/m, up to about 1; the strongest steps are capping inversions 0.5–2 km up. | Wrong part of nature sampled. | Ranges re-anchored on the literature: step 0.5–15 K, gradient 0.03–1 K/m, height 10 m–2 km. 85 % of the 200 mm twists now come from layers above 300 m. |
| Flat Earth for layers. | 17 % too much bending for a layer 1.5 km up seen at 2°. | Round Earth in the ray tracer, with a test. |
| Billows drifted at an arbitrary 1 m/s. Their speed is tied to the shear that makes them. | Hid the fact that stars smear during the exposure. | Drift set from the shear; star study rewritten. |
| Straight (2-D) billows at their best stage stood for all billows. | An upper limit presented as typical. | Search now uses 3-D quiet-night billows at random moments of their life. |
| Calm-night ground turbulence. | See section 4: it was almost switched off by a faulty limit. | Fixed; still a guess, because similarity theory fails in very stable air. |
| Left out: colour spread near the horizon, the meteor's finite distance, air density at the layer's height, humidity. | Each a few per cent to 12 %. | The first three are now in the code; humidity is stated as a limit. |

## 2. Theory

- **Withdrawn: "turbulence near the ground beats at 10–20 Hz".** That figure was the middle of a band whose limits are set by the streak's duration and line width. Two thirds of the motion spreads over a factor of 24 to 60 in frequency. The photographs' pure tone therefore counts against air again.
- **Withdrawn: "a calm layer leaves stars sharp but displaced".** True only for exposures much shorter than a billow takes to drift past (tens of seconds). In the example, an 8 s exposure draws a low star out by 17″ on average and a 45 s one by 47″. The usable test is low stars against high stars and the skyline: air acts only near the horizon, unevenly, mostly up and down.
- **Confirmed:** swing = 0.21″ × step × geometric gain, independent of billow size. Refined: the gain belongs to the angle at which the ray meets the layer, which on a round Earth is √(e² + 2H/R).
- **Constants checked against opened sources.** The surface-layer functions, the free-convection coefficient (2.67–2.7), the inner scale (7.4), the image-motion coefficient (0.170) and the billow wavelength (6–11 thicknesses) all hold. Slips: the stable-air form is Wyngaard (1973) with Andreas's constants, not the 1971 paper; the dissipation constants mix two von Kármán conventions (effect a few per cent).

## 3. Analysis logic

- **Too coarse a wave search.** 120 trial waves could miss a 12-wave pattern between two trials. Now 6 trials per resolvable step, never shorter than 2.2 samples (shorter ones were aliases counted with false wave numbers).
- **The regularity test could not accept a level layer in the geometry of A and B.** Such a layer draws waves that bunch towards the horizon (almost twice as short at the low end), so "no regular wave found" was guaranteed. The test now allows bunching; with it, A and B still reach only 6–7″.
- **Photos B and D had not been searched.** All four are now, with their exact measured geometry.
- **No rate, no baseline.** Added an occurrence estimate with stated ranges, and a baseline run of the same nights without billows (0 false twists in 3,571).
- **The case study's logic holds.** Its star test is strong: the smear is sideways, equal at every height from 5° to 13°, and shared by the wall towers. Pixel-grid artefacts for the sub-pixel 24 mm wiggles had been tested (at most 0.03 px against 0.23–0.40 px measured). One sentence added there to undo the beat claim.
- **Page statements corrected:** "correlation 0.998" was after a shift (0.985 without); "within 7 %" was 7.2 %.

## 4. Simulation accuracy

| Finding (C = confirmed by the independent audit) | Effect | Fix |
|---|---|---|
| Image solve stopped after 2–3 passes. | Swing 3–7 % low in the example. | Runs until the image is still, with an adaptive step; cases with a caustic are flagged and set aside. |
| C: the image solve ran through turbulence, where it cannot converge near the horizon. | Residuals of 1–6″, as large as the turbulence itself. Twist flags were unaffected in a sample of 57. | Turbulence is added in one pass along the solved path; in the search, per lens with its own aperture. |
| C: the cold-ground model sat on a faulty limiter and was discontinuous. | Ground layer nearly off on every billow night (0.26″ where the model's own physics gives 0.72″). | Replaced by the largest heat flux the wind can carry; continuous, tested. |
| C: the "turbulent night" 3-D run never formed billows; its seeded turbulence mixed the layer first. | "Turbulence costs 70–80 %" was right as an outcome, wrong as an explanation. | Text corrected. A quiet-night 3-D run was added: it keeps 83–150 % of the straight-billow gain after roll-up, and about 60 % late in its life. |
| C: the flow solver's temperature scheme is second order, not third as its comment said. | Under a few per cent on billow gain. | Comment corrected; fields not regenerated. |
| C: the plume simulation carries about half the temperature contrast of theory. | "Plumes bend 0.1–0.5″" understates by perhaps 1.5×; the conclusion is unchanged. | Stated on the page. |
| C: eddies shed near the lens were wrong above about 30°. | Published numbers (9°) unaffected. | Fixed, tested. |
| Stale-result check. | None: stored results reproduced bit for bit before any change. | — |
| Speed. | The converging solver was 10× slower. | Steps are vectorised in chunks (0.002″ difference); 3-D fields are shared between cases. |

Tests after the review: 59 checks in five suites and the report's own test, all passing. The second ray integrator agrees within 2 % in size (correlation 0.985, 0.999 after a 2-sample shift). The browser tool agrees with the full tool within 9 %.

## 5. Added to complete the project

- `literature/literature_review.md`: the written review that was missing (101 of 289 sources cited, corrections from the second reading applied).
- `lab/study_rate.py`, `study_stars.py`, `study_3d_quiet.py`, `study_baseline.py`; searches for all four photographs.
- Reproducible example scenarios taken from the search (`lab/make_scenarios.py`).
- `./rebuild.sh lab` rebuilds the whole general study.
- Both pages rebuilt; TwistLab lists the changes at its end.

## 6. Still open

- No one has measured how far a billowing layer moves a star within 10° of the horizon. The central result is a calculation until someone does.
- The share of night with billows in view (taken as 0.3–3 %) rests on two sites. The rate could be wrong by ten either way.
- One Richardson number, one box of two wavelengths. Billows that pair or bend over longer distances are not covered.
- Calm-night ground turbulence remains a guess.
- For photos C and D the camera explanation is likely but not proven. A lens heater on the 6D and the telescope aperture are still unanswered questions.
- The decisive observation is unchanged: two cameras on separate tripods on the same low meteor.
