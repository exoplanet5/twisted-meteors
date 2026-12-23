"""Optical gain of real billows. Bending is kappa dT g(elevation, direction, stage): lengths cancel, so g holds for billows of any size.
g is measured by ray tracing through the solver's fields, for a falling and for a sideways-moving light. The layer is put far away (1 km up) so that a streak spans one
elevation only, and the Earth is taken flat: g belongs to the angle at which the ray MEETS the layer. On the round Earth a layer H above the
camera is met at sqrt(e^2 + 2 H / R_earth), e.g. 2.3 deg for a layer 1 km up seen 2 deg above the horizon. The full tool does this by itself."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from multiprocessing import Pool
EL = [2, 3, 5, 7, 9, 12, 16, 22, 30, 45, 60]; PSI = [0, 15, 30, 45, 60, 75, 82, 87, 90]; ST = [38, 44, 52, 62]
def one(a):
    import torch; torch.set_num_threads(1)      # below: flat Earth (R_EARTH huge), because the gain is wanted as a function of the angle at which the ray meets the layer
    from twist import coherent as co, raytrace as rt, wiggle as wg; rt.R_EARTH = 1e13
    st, psi, e = a; d = np.load(R + "/lab/results/billow2d.npz"); h = d["h"]; lam = float(d["lam"]); z0 = 1000.0; g = co.GridField(d[f"th{st}"], h[0], h[1], h[2], z0=z0 - 12.0, psi_deg=psi, step=float(h[2]) * 1.5, scale=0.02); s = np.sin(np.radians(e)); dist = z0 / s; out = []      # weak field (dT 0.12 K): linear gain; strong bending handled separately
    for mo in ("falls", "moves sideways"):
        proj = abs(np.cos(np.radians(psi))) / s if mo == "falls" else abs(np.sin(np.radians(psi)))           # footprint speed across the crests per unit angle
        if proj < 0.02: out.append(None); continue
        w = min(4 * lam / dist / proj, 0.5 * np.radians(e) if mo == "falls" else 0.5); q = np.linspace(-w / 2, w / 2, 260); src = np.stack([0 * q, q], -1) if mo == "falls" else np.stack([q, 0 * q], -1)
        _, p, _ = rt.trace(src, 0 * q, e, None, (g,), cam_height=0.0, iters=1, return_parts=True); a_ = p["solid0"][:, 0] / (g.kap * 0.02 * float(d["dT"])); m = [wg.analyse(q, a_[:, i], w / 40, nper=100) for i in (0, 1)]; i = 0 if mo == "falls" else 1; out.append(dict(amp=float(m[i]["amp"][0]), across=float(np.ptp(m[i]["resid"]) / 2), along=float(np.ptp(m[1 - i]["resid"]) / 2), R2=float(m[i]["R2"][0]), waves=float(m[i]["cycles"][0])))
    return dict(stage=st, psi=psi, e=e, falls=out[0], sideways=out[1])
if __name__ == "__main__":
    with Pool(5) as p: res = p.map(one, [(s, a, e) for s in ST for a in PSI for e in EL], chunksize=8)
    json.dump(res, open(R + "/lab/results/billow_gain.json", "w")); kap = 1.02e-6 * 206265
    for mo, nm in (("falls", "FALLING meteor, sideways bending"), ("sideways", "SIDEWAYS-moving meteor, vertical bending")):
        print(f"\n{nm}: gain g of the regular wave / of the whole motion (regularity), at the best direction")
        for st in ST:
            b = {e: max([(r[mo]["amp"] if r[mo]["R2"] > 0.45 else 0, r[mo]["across"], r["psi"], r[mo]["R2"]) for r in res if r["e"] == e and r["stage"] == st and r[mo]]) for e in EL}; print(f" stage {st} s: " + "  ".join(f"{e}d {v[0]:.1f}/{v[1]:.1f}({v[3]:.2f},psi {v[2]})" for e, v in b.items()))
        g = {e: max([(r[mo]["amp"], r["stage"], r["psi"]) for r in res if r["e"] == e and r[mo] and r[mo]["R2"] > 0.45], default=(0, 0, 0)) for e in EL}; md = {e: np.median([max([r[mo]["amp"] for r in res if r["e"] == e and r["psi"] == a and r[mo]], default=0) for a in PSI[:-1]]) for e in EL}
        print(" inversion strength for a 20\" regular swing [K]: best direction " + ", ".join(f"{e} deg {20/kap/max(v[0],1e-3):.0f}" for e, v in g.items())); print("                                              median direction " + ", ".join(f"{e} deg {20/kap/max(v,1e-3):.0f}" for e, v in md.items()))
