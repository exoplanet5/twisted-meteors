"""Optical gain of 3-D billows against straight 2-D ones, same stage, same sight lines (several places along the crest)."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from multiprocessing import Pool
def one(a):
    import torch; torch.set_num_threads(1)      # below: flat Earth (R_EARTH huge), because the gain is wanted as a function of the angle at which the ray meets the layer
    from twist import coherent as co, raytrace as rt, wiggle as wg; rt.R_EARTH = 1e13; from scipy.ndimage import gaussian_filter
    st, psi, e, mo = a; r = []
    for fn in ("billow2d", "billow3d"):
        d = np.load(R + f"/lab/results/{fn}.npz"); h = d["h"]; F = d[f"th{min(st, 62) if fn == 'billow2d' else st}"]; F = gaussian_filter(F, tuple(0.19 / v if n > 1 else 0 for v, n in zip(h, F.shape)), mode=("wrap", "wrap", "nearest")); lam, z0 = float(d["lam"]), 1000.0; s = np.sin(np.radians(e)); dist = z0 / s; q_ = []
        for k in range(1 if fn == "billow2d" else 4):
            g = co.GridField(F, *h, z0=z0 - float(d["Lz"]) / 2, psi_deg=psi, step=float(h[2]) * (1.5 if fn == "billow2d" else 0.8), scale=0.02, shift=(0.0, 4.4 * k)); proj = abs(np.cos(np.radians(psi))) / s if mo == "falls" else abs(np.sin(np.radians(psi))); w = min(4 * lam / dist / proj, 0.5 * np.radians(e) if mo == "falls" else 0.5); q = np.linspace(-w / 2, w / 2, 240); src = np.stack([0 * q, q], -1) if mo == "falls" else np.stack([q, 0 * q], -1)
            _, p, _ = rt.trace(src, 0 * q, e, None, (g,), cam_height=0.0, iters=1, return_parts=True); m = wg.analyse(q, p["solid0"][:, 0, 0 if mo == "falls" else 1] / (g.kap * 0.02 * float(d["dT"])), w / 40, nper=100); q_.append((float(m["amp"][0]), float(m["R2"][0])))
        r.append(np.mean(q_, axis=0).tolist())
    return dict(stage=st, psi=psi, e=e, mo=mo, g2=r[0], g3=r[1])
if __name__ == "__main__":
    with Pool(5) as p: res = p.map(one, [(s, a, e, m) for s in (52, 62, 75) for a in (60, 75, 82) for e in (3, 5, 9, 16) for m in ("falls", "sideways")], chunksize=4)
    json.dump(res, open(R + "/lab/results/gain3d.json", "w"))
    for m in ("falls", "sideways"):
        for s in (52, 62, 75): q = [r for r in res if r["mo"] == m and r["stage"] == s]; print(f"{m:9s} stage {s}: 3-D / 2-D gain, median {np.median([r['g3'][0]/r['g2'][0] for r in q]):.2f}; regularity 2-D {np.median([r['g2'][1] for r in q]):.2f} -> 3-D {np.median([r['g3'][1] for r in q]):.2f}; best 3-D gain by elevation " + ", ".join(f"{e} deg {max([r['g3'][0] for r in q if r['e']==e]):.1f}" for e in (3, 5, 9, 16)))
