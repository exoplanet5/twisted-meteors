"""When can a camera record a twist? Atmosphere: rms wiggle after the camera's own blur, for many focal lengths, seeing values and elevations."""
import sys, json, os, time, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, camera as cm, wiggle as wg
t0 = time.time(); rng = np.random.default_rng(11); base = A.standard_cases()["Beijing winter 2.0in"]
cams = [("14mm f/2.8", 14, 2.8, 6.0), ("24mm f/2.8", 24, 2.8, 6.55), ("35mm f/1.8", 35, 1.8, 6.0), ("50mm f/2", 50, 2.0, 6.0), ("85mm f/1.2", 85, 1.2, 6.95), ("135mm f/2", 135, 2.0, 5.9), ("200mm f/2.8", 200, 2.8, 4.3), ("300mm f/4", 300, 4, 4.3), ("400mm f/2.8", 400, 2.8, 4.3), ("616mm f/2.2", 616, 2.2, 3.76), ("1000mm f/8", 1000, 8, 3.76), ("2000mm f/10", 2000, 10, 3.76)]
out = {"cams": [], "seeing": [0.7, 1, 1.5, 2, 3, 4, 6, 10, 20, 40, 80], "elev": [7, 10, 20, 30, 45, 70]}
for name, f, N, p in cams:
    c = cm.Camera(f, N, p, 0.9); fov = np.degrees(36.0 / f) * 3600 * 0.6; rec = dict(name=name, f=f, D_mm=c.D * 1e3, scale=c.scale, rms_px={}, rms_as={}, period_px={})
    for e in out["elev"]:
        rng_km = 100.0 / np.sin(np.radians(e)) if e > 15 else {7: 560.0, 10: 455.0}[e]; om = 35.0 * 0.8 / rng_km * ARCSEC       # Geminid-like speed, 53 deg from the radiant
        L = min(6 * 3600.0, fov); T = L / om; dt = min(5e-4, 0.25 * c.psf_px * c.scale / om)
        fwhm_long = base.seeing(e); r = []
        _, ac = aoa.realise(base, c.D, e, om / ARCSEC, T, dt, rng, n=40)
        blur = np.hypot(c.psf_px * c.scale, 0.0); s, y = wg.observed_series(ac, dt, om, blur, c.scale); a = wg.analyse(s, y, 4 * c.scale, nper=120)
        rec["rms_as"][e] = float(np.median(a["rms"])); rec["rms_px"][e] = rec["rms_as"][e] / c.scale; rec["period_px"][e] = float(np.median(a["period"]) / c.scale)
    out["cams"].append(rec); print(f"{name:12s} D {c.D*1e3:5.1f} mm  scale {c.scale:6.2f}\"/px   rms at 2\" seeing, by elevation: " + "  ".join(f"{e}deg {rec['rms_as'][e]:.2f}\"={rec['rms_px'][e]:.3f}px" for e in out["elev"]))
# seeing scales as rms^(6/5): seeing needed for 0.3 px and 1 px rms
for r in out["cams"]:
    r["seeing_for_0p3px"] = {e: float(2.0 * (0.3 / r["rms_px"][e]) ** 1.2) for e in out["elev"]}; r["seeing_for_1px"] = {e: float(2.0 * (1.0 / r["rms_px"][e]) ** 1.2) for e in out["elev"]}
print("\nzenith seeing needed for a 0.3 px rms wiggle:"); [print(f"  {r['name']:12s}", {e: round(v, 1) for e, v in r["seeing_for_0p3px"].items()}) for r in out["cams"]]
json.dump(out, open(R + "/sims/sim_B.json", "w"), indent=1); print(f"{time.time()-t0:.1f}s")
