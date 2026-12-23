"""Best case for coherent refraction: waves on a temperature step, with the observed angular period imposed.
A shear layer of thickness lam/7 rolls up into billows of wavelength lam; its temperature amplitude cannot exceed G*lam/14
for a mean gradient G. NOT an upper limit for all waves: only upright wave fronts are covered. Fronts tilted along the line of sight and at the
breaking limit reach 2.4 / 1.9 / 6.4 / 8.4 arcsec (6194, 4861, 1dx, spiral), see analysis/attack_atmosphere.json. G = 0.02 K/m: strong free-air inversion; 0.1: thin sheets; 1: extreme, only in the lowest metres."""
import sys, json, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, waves as W
obs = json.load(open(R + "/sims/observed.json")); out = {}
h = np.geomspace(5, 15000, 120)[:, None, None]; psi = np.concatenate([np.linspace(0, 85, 86), 90 - np.geomspace(5, 0.05, 80)])[None, :, None]; Hr = np.array([0.02, 0.05, 0.1, 0.15, 0.25, 0.4])[None, None]
T, p = A.standard_atmosphere(h.ravel() + 600); dn = A.dn_dT(p, T)[:, None, None] / A.dn_dT(800.0, 265.0)
for k, o in obs.items():
    e = o["elev"]; per = o["period"] / ARCSEC; amp = o["rms"] * np.sqrt(2); out[k] = dict(needed_as=float(amp), cases={})
    lam = per * h / np.sin(np.radians(e)) ** 2 * np.cos(np.radians(psi)); H = Hr * lam; txt = []
    for G, hmax in ((0.02, 15000), (0.1, 15000), (1.0, 30)):
        dT = np.minimum(G * lam / 14, 15.0); ah, av = W.billow_deflection(dT, lam, H, e, psi); ok = (h <= hmax) & (lam > 1.0) & (lam < 5000)
        res = {}
        for nm, a in (("horizontal", ah * dn * ARCSEC), ("vertical", av * dn * ARCSEC)):
            a = np.where(ok, a, 0); i = np.unravel_index(a.argmax(), a.shape); res[nm] = dict(max_as=float(a[i]), h=float(h.ravel()[i[0]]), lam=float(lam[i[0], i[1], 0]), psi=float(psi.ravel()[i[1]]), dT=float(np.broadcast_to(dT, a.shape)[i]), H=float(np.broadcast_to(H, a.shape)[i]))
            # typical alignment: median over wave directions of the best layer
            res[nm]["median_over_direction_as"] = float(np.median(a.max(axis=(0, 2))[np.searchsorted(psi.ravel(), np.linspace(0, 89, 90)).clip(0, psi.size - 1)]))
        out[k]["cases"][str(G)] = res; q = res["horizontal"]; txt.append(f"   G={G} K/m: horizontal max {q['max_as']:.2f}\" (x{amp/max(q['max_as'],1e-9):.0f} short; wavelength {q['lam']:.0f} m at {q['h']:.0f} m, dT {q['dT']:.1f} K, crests {90-q['psi']:.1f} deg off the view line), random direction {q['median_over_direction_as']:.3f}\"; vertical max {res['vertical']['max_as']:.2f}\"")
    print(f"{k} (elev {e}): needs {amp:.0f}\" semi-amplitude, horizontal"); print("\n".join(txt))
json.dump(out, open(R + "/sims/sim_D.json", "w"), indent=1)
