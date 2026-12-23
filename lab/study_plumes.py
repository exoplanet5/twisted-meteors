"""Streaks through the computed warm plumes: are organised plumes better at twisting than random turbulence of the same strength?"""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from multiprocessing import Pool
def one(a):
    import torch; torch.set_num_threads(1)
    from twist import coherent as co, lab, ground as gr
    e, pa, i = a; d = np.load(R + "/lab/results/plumes3d.npz"); h = d["h"]; rng = np.random.default_rng(i); g = co.GridField(d["theta"], *h, z0=h[2] / 2, psi_deg=float(rng.uniform(0, 360)), U=float(d["U"]), T=float(d["T0"]), step=float(h[2]) * 0.8, shift=(float(rng.uniform(0, 64)), float(rng.uniform(0, 32))))
    o = lab.run({"solids": [g], "meteor": {"elev_deg": e, "pa_deg": pa}}, nt=300, iters=1, turbulence=False, lens_rays=1); from twist import wiggle as wg; y = o["obs"]; return dict(e=e, pa=pa, rms=float(y.std()), kurt=float((y ** 4).mean() / y.var() ** 2), pp=o["m"]["pp"], R2=o["m"]["R2"], cycles=o["m"]["cycles"], period=o["m"]["period_deg"], twist=o["m"]["twist"])
if __name__ == "__main__":
    from twist import ground as gr, aoa, lab, ARCSEC
    with Pool(5) as p: res = p.map(one, [(e, pa, i) for e in (5, 9, 20, 40) for pa in (180, 90) for i in range(24)], chunksize=6)
    json.dump(res, open(R + "/lab/results/plumes.json", "w")); d = np.load(R + "/lab/results/plumes3d.npz"); sf = gr.Surface(float(d["H"]), 3.0, 0.005, float(d["T0"]), float(d["P"]), zi=30.0)
    for e in (5, 9, 20, 40):
        sc = {"meteor": {"elev_deg": e}, "ground": {"H": float(d["H"]), "U10": 3.0, "z0": 0.005, "T": float(d["T0"]), "zi": 30.0}, "free_seeing": 0.02}; t = float(np.median(lab.turbulence_stats(sc, 150)["rms"])); q = [r for r in res if r["e"] == e]; f = lambda pa, k: np.median([r[k] for r in q if r["pa"] == pa]); print(f"{e:2d} deg: plumes rms falling {f(180,'rms'):.2f}\" sideways {f(90,'rms'):.2f}\" | same heat flux, similarity theory (all eddy sizes) {t:.2f}\" | peakedness {np.median([r['kurt'] for r in q]):.1f} | regularity {np.median([r['R2'] for r in q]):.2f} | twisted-looking (85 mm) {100*np.mean([r['twist'] for r in q]):.0f}% | typical wave {np.median([r['period'] for r in q]):.2f} deg")
