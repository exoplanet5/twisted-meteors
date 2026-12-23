"""(1) Eddies shed just in front of the lens: swing per kelvin and beat. (2) Glow time: how much of a twist survives if each point of the trail glows for tau seconds."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, coherent as co, raytrace as rt, ground as gr, lab, aoa, wiggle as wg
out = {"street": [], "glow": {}}; print("eddies shed by an upright obstacle 0.5 m in front of the lens, core excess 1 K")
for size in (0.02, 0.05, 0.1, 0.2, 0.5):
    for D, nm in ((0.0086, "24 mm"), (0.071, "85 mm")):
        V = 4.0; s = co.VortexStreet(size=size, V=V, dT=1.0, dist=0.5); t = np.linspace(0, 12 / s.f, 700); im = rt.trace(np.zeros((700, 2)), t, 9.0, None, (s,), pup=rt.pupil(D, 19), iters=1).mean(1) * ARCSEC; r = wg.analyse(t, im[:, 0], t[-1] / 60); a, R2 = float(r["amp"][0]), float(r["R2"][0]); out["street"].append(dict(size=size, lens=nm, swing_per_K=a, beat_over_V=2 * s.f / V, R2=R2)); print(f"  size {100*size:4.0f} cm, {nm}: swing {a:6.3f}\" per K (regularity {R2:.2f}), beat {2*s.f:5.1f} Hz at {V:.0f} m/s; for 20\" need {20/max(a,1e-9):7.0f} K; wind for a 20 Hz beat {20/(2*s.f/V):.1f} m/s")
print("\nglow time: share of the wiggle left when each point glows for tau (85 mm, 9 deg)")
tau = np.array([0.01, 0.03, 0.1, 0.3, 1, 3, 10])
for reg in ("clear night, windy", "warm lake, freezing air"):
    H, U, z0, T, _ = gr.REGIMES[reg]; k, D, sf, col, _ = lab.build(lab.merged({"ground": {"H": H, "U10": U, "z0": z0, "T": T}})); rows = []
    for a, b in ((0, 10), (10, 100), (100, 1000), (1000, 20000), (0, 20000)):
        m = (col.z >= a) & (col.z < b); q = []
        for ta in tau:                                                          # a fixed point of the trail: only the wind moves the air; eddy lifetimes are longer than the wind time at these sizes
            f = np.geomspace(0.003, 500, 500); S = aoa.spectrum(col, D, k.e, 1e-9, f, per_layer=True)[m].sum(0); q.append(float(np.sqrt(np.trapezoid(S * np.sinc(f * ta) ** 2, f) / np.trapezoid(S, f))))
        rows.append(dict(band=f"{a}-{b} m", left=q)); print(f"  {reg:24s} {a:>5}-{b:<6} m: " + "  ".join(f"{t:g}s {100*v:3.0f}%" for t, v in zip(tau, q)))
    out["glow"][reg] = rows
for lam, c in ((20, 1.0), (60, 1.5), (300, 3.0)): v = np.abs(np.sinc(c * tau / lam)); out["glow"][f"billow {lam} m drifting {c} m/s"] = v.tolist(); print(f"  billows {lam} m long drifting at {c} m/s: " + "  ".join(f"{t:g}s {100*x:3.0f}%" for t, x in zip(tau, v)))
out["tau"] = tau.tolist(); json.dump(out, open(R + "/lab/results/near.json", "w"))
