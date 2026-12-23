"""The browser simulator must agree with the Python engine. It assumes wind along the track (exact for fast targets;
for slow ones the across-track wiggle is up to ~25 % smaller when the wind blows across the track)."""
import sys, os, json, subprocess, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, wiggle as wg
cases = {"85mm meteor": dict(elev=9.3, seeing=2, omega=14000, D=0.0708, L=9030, psf=18.6), "24mm meteor": dict(elev=36, seeing=2, omega=33000, D=0.0086, L=19250, psf=40), "Starlink 616mm": dict(elev=44, seeing=2, omega=1610, D=0.13, L=6237, psf=1.9), "GNSS 616mm": dict(elev=44, seeing=2, omega=32.2, D=0.13, L=6237, psf=1.9)}
js = json.loads(subprocess.run(["node", R + "/report/test_sim.js", json.dumps(cases)], capture_output=True, text=True, check=True).stdout); base = A.standard_cases()["Beijing winter 2.0in"]; rng = np.random.default_rng(0); ok = True
base.wspd = 5 + 45 * np.exp(-((base.h - 9400) / 4800) ** 2)
for k, p in cases.items():
    a = base.scaled_to_seeing(p["seeing"]); T = p["L"] / p["omega"]; dt = min(5e-3, 0.2 * p["psf"] / p["omega"]); _, y = aoa.realise(a, p["D"], p["elev"], p["omega"] / ARCSEC, T, dt, rng, motion_pa_deg=90, n=60); s, q = wg.observed_series(y, dt, p["omega"], p["psf"], p["L"] / 900)
    r = float(np.sqrt((wg.detrend(s, q) ** 2).mean())); d = js[k] / r - 1; ok &= abs(d) < 0.12; print(f"{k:16s} python {r:.3f}\"  browser {js[k]:.3f}\"  ({100*d:+.0f}%)")
print("OK" if ok else "MISMATCH")
