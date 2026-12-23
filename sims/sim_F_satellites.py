"""Satellite trails through the 616 mm telescope (279 mm aperture inferred): what seeing alone and seeing + mount leave on LEO, MEO and GEO trails.
Calibration: seeing 3 arcsec along the line of sight (T1, T2); star images allow 1.2-1.4 arcsec rms of total image motion in 300 s, so the slow
mount/guiding part is sqrt(1.3^2 - seeing part^2); ringing 9.26 Hz, 1.67 arcsec, decay 1.3 s after sudden steps (as in T1); 72 Hz line 0.2 arcsec."""
import sys, json, os, time, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, wiggle as wg, vibration as vb, weather as W
t0 = time.time(); rng = np.random.default_rng(5); scale, D, e, L, sig = 1.2566, 0.279, 44.4, 6237.0, 1.25; out = {"cases": {}}
prof = json.load(open(R + "/sims/sim_I.json"))["profiles"]["2024-03-14 00 UTC"]; h = np.array(prof["z"]) - prof["site"]; w = np.array(prof["wspd"])
atm = A.Atmosphere.from_model(lambda x: A.hufnagel_valley(x), wind=lambda x: np.maximum(np.interp(x, h, w), 2.0), wdir=290.0, name="HV shape, balloon wind"); atm = atm.scaled_to_seeing(3.0 * np.sin(np.radians(e)) ** 0.6)
tilt = np.sqrt(sum(aoa.tilt_variance(D, J, 25.0) for J in atm.slant(e)[1])) * ARCSEC; slow_rms = np.sqrt(1.3 ** 2 - tilt ** 2); out.update(tilt_total=float(tilt), slow_mount_rms=float(slow_rms)); print(f"tilt {tilt:.2f}\" rms, slow mount motion needed by the star images {slow_rms:.2f}\" rms")
for name, om in (("LEO", 1617.0), ("MEO", 32.0), ("GEO", 15.04)):
    T = min(300.0, L / om); dt = min(0.004, 0.2 * sig / om); n = 200 if name == "LEO" else 30; nt = int(round(T / dt)); t = np.arange(nt) * dt
    _, ac = aoa.realise(atm, D, e, om / ARCSEC, T, dt, rng, motion_pa_deg=212, view_az_deg=295, n=n); slow = vb.resonant_noise(nt, dt, 0.25, 0.7, slow_rms, rng, n=n, corner=0.05)
    rate = 2 / 3.85 if name == "LEO" else 0.05; ring = np.zeros((n, nt))                       # MEO/GEO: one kick every 20 s
    for i in range(n):
        for tk in rng.uniform(0, T, rng.poisson(rate * T) if name != "LEO" else 1): ring[i] += vb.ring_down(t, 9.26, 1 / (2 * np.pi * 9.26 * 1.3), 1.67, 0.0, tk)
    line = 0.2 * np.sin(2 * np.pi * 72.0 * t + rng.uniform(0, 6.28, (n, 1))); r = {}
    for lab, y in (("seeing", ac), ("mount", slow + ring + line), ("both", ac + slow + ring + line)):
        s, o = wg.observed_series(y, dt, om, sig, scale); a = wg.analyse(s, o, 4 * scale, nper=200); r[lab] = dict(rms_as=float(np.median(a["rms"])), lo=float(np.percentile(a["rms"], 5)), hi=float(np.percentile(a["rms"], 95)), rms_px=float(np.median(a["rms"]) / scale))
    atten = lambda f: float(np.exp(-0.5 * (2 * np.pi * f * sig / om) ** 2)); r.update(omega=om, seconds_in_field=T, ring_left=atten(9.26), line_left=atten(72.0), f_max=om / (4 * sig)); out["cases"][name] = r
    s, o1 = wg.observed_series(ac[:1], dt, om, sig, scale); _, o2 = wg.observed_series((ac + slow + ring + line)[:1], dt, om, sig, scale); np.save(R + f"/sims/sim_F_{name}.npy", np.stack([s, wg.detrend(s, o1)[0], wg.detrend(s, o2)[0]]).astype(np.float32))
    print(f"{name}: seeing alone {r['seeing']['rms_as']:.2f}\" ({r['seeing']['lo']:.2f}-{r['seeing']['hi']:.2f}) = {r['seeing']['rms_px']:.2f} px; mount {r['mount']['rms_as']:.2f}\"; both {r['both']['rms_as']:.2f}\" = {r['both']['rms_px']:.2f} px; share of a 9.26 Hz ringing that survives the blur {100*r['ring_left']:.1f}%, of 72 Hz {100*r['line_left']:.1f}%")
for k in ("T1", "T2"):
    d = pd.read_csv(R + f"/analysis/satellite/{k}_series.csv"); d = d[d.masked == 0] if "masked" in d else d; y = d.off_arcsec.values; s = d.s_arcsec.values; m = np.isfinite(y); r = wg.detrend(s[m], y[m]).std(); out[k + "_measured_rms"] = float(r); print(f"measured {k}: {r:.2f}\" rms (per-sample noise {np.nanmedian(d.off_err_arcsec):.2f}\")")
json.dump(out, open(R + "/sims/sim_F.json", "w"), indent=1); print(f"{time.time()-t0:.1f}s")
