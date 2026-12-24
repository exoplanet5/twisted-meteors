# Twisted meteor research

Question: does turbulent air make some meteor streaks look twisted? Two self-contained pages, each in English and Chinese (switch at the top right, or add `?lang=zh` / `?lang=en` to the address). Online: https://exoplanet5.github.io/twisted-meteors/ . Locally, open them in a browser:
- **`lab/index.html`**: the general study and the interactive TwistLab. When can air twist a meteor?
- **`report/index.html`**: the case study of four photographs and one satellite frame.

## TwistLab
```bash
./twistlab template > my_night.json     # every setting, ready to edit
./twistlab run my_night.json            # picture, numbers and offsets in lab/results/runs/
./twistlab stats my_night.json          # statistics of random turbulence
./twistlab regimes                      # ground conditions and what they give
./rebuild.sh lab                        # tests, all studies, blind searches and the page (about 40 minutes)
```
Solid structures for a scenario: `billow3d` (quiet-night billows in three dimensions, any stage of their life), `billow` (straight billows),
`plumes` (all three from the flow solver), `wave` (wavy inversion), `street` (eddies shed near the lens). Examples in `lab/scenarios/`;
those named `natural_twist_*` come from the blind search (`lab/make_scenarios.py`).

Code: `src/twist/` `ground` (surface-layer theory), `raytrace`, `coherent`, `les` (flow solver), `lab`, `cli`.
Studies: `lab/study_*.py` (`scales`, `ground`, `plumes`, `near`, `billows`, `3d`, `3d_quiet`, `stars`, `search`, `baseline`, `rate`), each with a log in `lab/results/`.
Flow runs: `lab/run_billow.py`, `lab/run_billow3d.py [quiet]`, `lab/run_plumes.py`. Do not run them while a study is running.
Checks: `src/tests_raytrace.py`, `src/tests_lab.py`, `lab/page/test_engine.py`, and `lab/check_independent.py` (a second ray integrator).
Page: `lab/page/build.py`. Measured geometry of the four photographs for the simulations: `lab/photo_geometry.json`.

**Review.** `notes/REVIEW.md` lists what a review of the whole study found and changed (23 Dec 2026). The page repeats the main points at its end.

## Layout
| Folder | Content |
|---|---|
| `report/` | the page and its build scripts |
| `src/twist/` | the physics: `atmosphere` (Cn², wind, seeing), `aoa` (image motion for a sweeping line of sight), `waves` (billows, inversions), `camera` (image formation), `vibration`, `wiggle` (streak analysis), `geometry` (meteor time axis), `weather` (soundings, ERA5), `limits`, `shadowbands` |
| `sims/` | simulations `sim_A` … `sim_K`; inputs `observed.json` (from the measurements, by `make_observed.py`), `brightness_obs.json`; results `sim_*.json`; output in `log_*.txt` |
| `analysis/meteor`, `analysis/satellite`, `analysis/weather` | measurements, each with its script, tables and diagnostic plots |
| `analysis/attack_*.json` | independent attempts to break the conclusions |
| `literature/` | `literature_review.md` (written review, built by `make_review.py` from `review_body.md`); source notes `F1`–`F6.json` and their verification `V_*.json` |
| `notes/` | brief, status, review (`REVIEW.md`), full measurement reports |
| `twisted_meteors_images/`, `satellite_trails_fits/` | originals, never modified. Not in the repository (the photographs carry camera metadata, the FITS frames are 52 MB each); the measurement scripts in `analysis/` expect them here |

## Two languages
Each page holds both texts: `body.html` (English) and `body.zh.html` (Chinese) in `report/` and `lab/page/`. Chart labels are translated through
`report/zh.json` and `lab/page/zh.json` by `report/i18n.js`. After editing a text, change both files and run `report/check_i18n.py` (same structure and
placeholders in both); `report/find_untranslated.py` lists chart labels that are still English.

The explanatory diagrams are drawn by `report/illus.js` (case study) and `lab/page/illus.js` (TwistLab). Its strip-chart recorder is built by `node report/recorder/build.mjs`
into `report/recorder.json` (this step needs the Anatomy isometric kit; the page build itself only reads the JSON).

## Rerun
`./rebuild.sh` runs the checks and all simulations of the case study and rebuilds its page (about half a minute). It does not repeat the measurements. `./rebuild.sh lab` does the same for the general study.

The measurement scripts in `analysis/` keep their results here. `reconcile.py`, `ridge_B.py`, `stars_control.py`, `satellite.py`, `attack_satellite.py` and `attack_stars.py` also read star catalogues, orbit lists or intermediate files from a temporary folder of the original session; if that is gone, they must be fetched again.

## Licence
Code, text, simulation results and pages: MIT, see `LICENSE`. The photographs and the cut-outs made from them (in `report/assets/`, the pages and the
diagnostic plots in `analysis/` and `notes/`) are not covered; they remain with their photographers.
The report page and `report/recorder.json` include the Anatomy isometric drawing kit (MIT, Copyright (c) 2026 Ryan).

## Data credits
Orbits: Space-Track.org. Soundings: NOAA IGRA, University of Wyoming. Reanalysis: ERA5 via Open-Meteo. Stars: Gaia, Tycho-2.
