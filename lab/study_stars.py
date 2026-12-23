"""What the stars do in the frame of an air-made twist. The meteor crosses the billows in about a second, but the stars are exposed for seconds
while the billows drift, so their images are drawn out. How far, for which exposure, and how that changes with height above the horizon.
A star is followed while one whole billow drifts past; shorter exposures are windows of that record, averaged over all starting moments."""
import sys, os, json, numpy as np, torch; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src"); torch.set_num_threads(4)
from twist import lab, raytrace as rt, ARCSEC
name = sys.argv[1] if len(sys.argv) > 1 else "natural_twist_85mm"; sc = json.load(open(R + f"/lab/scenarios/{name}.json")); b = dict(sc["solids"][0]); make = lab.SOLIDS[b.pop("type")]; e0 = sc["meteor"]["elev_deg"]
dU = float(np.sqrt(9.81 / 268 * b["dT"] * b["thick"] / 0.10)); lam = 7 * b["thick"]; c0 = dU / 2      # billows travel with the air in the middle of the sheared layer: half the shear if the air below is at rest, faster otherwise
o = lab.run(dict(sc), nt=600, turbulence=False, lens_rays=1, iters=60); px = o["scale"]; n = 600; g = make(**{**b, "drift": c0}); t = np.linspace(0, lam / c0, n, endpoint=False)
def star(alt): src = np.tile([0.0, np.radians(alt - e0)], (n, 1)); return (rt.trace(src, t, e0, None, (g,), iters=60)[:, 0] - src) * ARCSEC
def window(y, frac):                                                              # mean range of y over windows covering `frac` of the wave, all starting moments
    w = int(np.clip(round(frac * n), 1, n)); yy = np.concatenate([y, y]); r = [np.ptp(yy[i:i + w + 1]) for i in range(0, n, 4)]; return float(np.mean(r)), float(np.mean(np.array(r) > 0.5 * np.ptp(y)))
out = dict(scenario=name, elev=e0, shear=dU, wavelength_m=lam, drift=c0, period_s=lam / c0, meteor_pp=o["m"]["pp"], meteor_s=o["T"], px=px, exposures=[1, 2, 4, 8, 15, 30, 60], by_drift={}, by_height=[])
print(f"{name}: {b['dT']:.1f} K over {b['thick']:.0f} m, {b['zi']:.0f} m up. Shear {dU:.1f} m/s, wavelength {lam:.0f} m, drift at least {c0:.1f} m/s: one wave passes in {lam/c0:.0f} s or less. Meteor: {o['m']['pp']:.0f}\" peak to peak in {o['T']:.2f} s")
im = star(e0); print(f"star at the meteor's height ({e0:.1f} deg): full range up and down {np.ptp(im[:,1]):.0f}\", sideways {np.ptp(im[:,0]):.0f}\"\n  mean range up and down during an exposure [arcsec] (share of starting moments with more than half of the full range)")
for c in (c0, 2 * c0, 3 * c0):
    row = [window(im[:, 1], T * c / lam) for T in out["exposures"]]; out["by_drift"][f"{c:.1f}"] = row; print(f"  drift {c:4.1f} m/s: " + "  ".join(f"{T:>2d}s {v:3.0f} ({100*s_:3.0f}%)" for T, (v, s_) in zip(out["exposures"], row)))
print("stars at other heights in the same frame, exposed while one whole wave passes: range [arcsec]")
for alt in sorted({round(e0, 1), 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 45}):
    im = star(alt); out["by_height"].append(dict(alt=alt, vertical=float(np.ptp(im[:, 1])), horizontal=float(np.ptp(im[:, 0])), v90=float(np.subtract(*np.percentile(im[:, 1], [95, 5]))), h90=float(np.subtract(*np.percentile(im[:, 0], [95, 5]))), lift=float(im[:, 1].mean())))
    print(f"  {alt:5.1f} deg: up and down {np.ptp(im[:,1]):5.1f}\" (90 % of the light within {out['by_height'][-1]['v90']:4.1f}\")  sideways {np.ptp(im[:,0]):5.1f}\" ({out['by_height'][-1]['h90']:4.1f}\")  mean lift {im[:,1].mean():5.1f}\"")
json.dump(out, open(R + "/lab/results/stars.json", "w"))
