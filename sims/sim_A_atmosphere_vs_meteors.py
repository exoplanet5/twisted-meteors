"""What can turbulence do to each of the four meteors? Exact geometry, six atmospheres, 400 realisations each."""
import sys, json, os, time, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, camera as cm, wiggle as wg
t0 = time.time(); obs = json.load(open(R + "/sims/observed.json")); cases = A.standard_cases(); rng = np.random.default_rng(7); out = {}
for k, o in obs.items():
    cam = cm.CAMERAS[o["camera"]]; om = o["omega_as"]; T = o["length_as"] / om; dt = min(5e-4, 0.2 * cam.psf_px * cam.scale / om); out[k] = {}
    print(f"\n{k}: D={cam.D*1e3:.0f} mm, elevation {o['elev']} deg, {om/3600:.1f} deg/s, observed rms {o['rms']:.0f}\", R2 {o['R2']:.2f}, period {o['period']/60:.1f}'")
    for n, a in cases.items():
        _, ac = aoa.realise(a, cam.D, o["elev"], om / ARCSEC, T, dt, rng, n=400); s, y = wg.observed_series(ac, dt, om, cam.psf_px * cam.scale, cam.scale)
        r = wg.analyse(s, y, 4 * cam.scale); q = lambda x: [float(v) for v in np.percentile(x, [5, 50, 95])]
        out[k][n] = dict(seeing_zenith=float(a.seeing()), seeing_los=float(a.seeing(o["elev"])), rms=q(r["rms"]), R2=q(r["R2"]), period=q(r["period"]), factor_needed=float((o["rms"] / np.median(r["rms"]))),
                         seeing_needed=float(a.seeing() * (o["rms"] / np.median(r["rms"])) ** (6 / 5)), p_R2=float((r["R2"] >= o["R2"]).mean()))
        w = out[k][n]; print(f"  {n:22s} seeing {w['seeing_zenith']:.1f}\" (line of sight {w['seeing_los']:.1f}\")  wiggle rms {w['rms'][1]:.2f}\" [{w['rms'][0]:.2f}-{w['rms'][2]:.2f}] = {w['rms'][1]/cam.scale:.3f} px   needs x{w['factor_needed']:.0f} -> zenith seeing {w['seeing_needed']:.0f}\"   R2 median {w['R2'][1]:.2f}, P(R2>=obs) {w['p_R2']:.3f}")
json.dump(out, open(R + "/sims/sim_A.json", "w"), indent=1); print(f"{time.time()-t0:.1f}s")
