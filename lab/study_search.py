"""Blind search: random nights with billows on an inversion, random meteors, full ray tracing on a round Earth.
  python lab/study_search.py N          nights as nature offers them (ranges below, from the literature review)        -> search.json
  python lab/study_search.py N strong   the favourable corner: strong inversion, low meteor moving roughly sideways     -> search_strong.json
  python lab/study_search.py N A|B|C|D  the measured geometry of one photograph (lab/photo_geometry.json)              -> search_A.json ...
Ranges ("nature"): temperature step 0.5-15 K across the billow layer; mean gradient 0.03-1 K/m (typical nights 0.1-0.3, basins and capping
inversions up to about 0.4, thin sheets steeper); layer 10-2000 m above the camera (ground inversions to capping inversions). The step and the
gradient fix the thickness; Richardson number 0.10 fixes the shear, and the billows drift at half of it or faster.
Billows: the quiet night computed in three dimensions, caught at a random moment of its life (roll-up, pairing, slow break-up) and at a random
place along the crests. Rays are traced through the billows alone until the image is still to 0.1 arcsec. Turbulence is then added for each
lens with its own aperture (first order, as theory has it): ground wind 1-6 m/s with as much downward heat as that wind can carry, free air
0.7-2.5 arcsec. A case counts only if it is clean: image solve converged and no caustic (several images of one point)."""
import sys, os, json, time, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from multiprocessing import Pool
MODE = sys.argv[2] if len(sys.argv) > 2 else "nature"; PH = json.load(open(R + "/lab/photo_geometry.json")).get(MODE)


def one(i):
    import torch; torch.set_num_threads(1)
    from twist import lab
    rng = np.random.default_rng(1000 + i); lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b)))); st = int(rng.choice(lab.STAGES3D)); m = {}
    if PH: dT, G, zi, e, psi, pa = lu(3, 15), lu(0.03, 3), lu(20, 3000), PH["elev"], float(rng.uniform(0, 180)), PH["pa"]; m = dict(xi_deg=PH["xi"], speed_kms=PH["speed_kms"], height_km=PH["height_km"], path_km=PH["path_km"])
    elif MODE == "strong": dT, G, zi, e, psi, pa = lu(5, 15), lu(0.05, 1), lu(30, 2000), lu(2, 10), float(rng.uniform(40, 85)), 90.0 + float(rng.uniform(-30, 30))
    else: dT, G, zi, e, psi, pa = lu(0.5, 15), lu(0.03, 1), lu(10, 2000), lu(2, 45), float(rng.uniform(0, 180)), float(rng.uniform(0, 360))
    if not PH: m = dict(xi_deg=float(np.degrees(np.arccos(rng.uniform(-0.94, 0.94)))), speed_kms=float(rng.choice([20, 35, 59, 71])))
    th = max(dT / G, 0.5); shear = float(np.sqrt(9.81 / 268 * dT * th / 0.10)); c = shear * float(rng.uniform(0.5, 1.5)); wind, free = lu(1, 6), lu(0.7, 2.5)
    q = dict(i=i, dT=dT, grad=dT / th, thick=th, zi=zi, elev=e, stage=st, psi=psi, pa=pa, wave_m=7 * th, shear=shear, wind=wind, free=free)
    if 3.4 * th > zi: return dict(q, ok=False)                                   # the computed layer is 6.7 thicknesses deep and must fit above the ground
    g = lab.billow3d(dT=dT, thick=th, zi=zi + 1.6, psi_deg=psi, stage=st, drift=c, shift=(float(rng.uniform(0, 1e3)) * th, float(rng.uniform(0, 1e3)) * th))
    try: o = lab.run({"solids": [g], "meteor": dict(m, elev_deg=e, pa_deg=pa), "ground": {"H": -50.0, "U10": wind}, "free_seeing": free, "seed": i}, nt=300, turbulence=False, lens_rays=1, tol=5e-7, iters=120)
    except Exception as x: return dict(q, ok=False, err=str(x)[:80])
    return dict(q, ok=True, clean=bool(o["m"]["clean"]), fold=o["fold"], residual=o["residual_as"], L_deg=float(np.degrees(o["L"])), omega=float(np.degrees(o["omega"])), lens={k: lab.remeasure(o, *v, turbulence=True, seed=i) for k, v in lab.LENSES.items()})


if __name__ == "__main__":
    n, t0 = int(sys.argv[1]), time.time()
    with Pool(5) as p: res = p.map(one, range(n), chunksize=10)
    json.dump(res, open(R + ("/lab/results/search.json" if MODE == "nature" else f"/lab/results/search_{MODE}.json"), "w")); bad = [r for r in res if r["ok"] and not r["clean"]]; g = [r for r in res if r["ok"] and r["clean"]]; A = {k: np.array([r[k] for r in g]) for k in ("elev", "pa", "dT", "zi", "psi", "stage", "wave_m", "thick", "grad")}; L = {k: {q: np.array([r["lens"][k][q] for r in g]) for q in ("pp", "R2", "cycles", "regular", "twist", "obvious", "period_deg", "half_range", "chirp")} for k in g[0]["lens"]}
    side = np.abs(np.sin(np.radians(A["pa"]))) > 0.7; print(f"{MODE}: {len(g)} clean cases of {n} in {time.time()-t0:.0f} s; {len(bad)} set aside ({sum(r['fold'] for r in bad)} with a caustic, {sum(not r['fold'] for r in bad)} not converged to 1 arcsec); in the rest the layer would not fit above the ground")
    if PH:
        k = "24 mm" if PH["key"] in ("6194", "4861") else "85 mm"; q = L[k]; reg = q["regular"]; sw = q["pp"] / 2; hr = q["half_range"]
        print(f"photo {MODE} ({PH['key']}, {k}): measured swing {PH['swing']:.1f}\", {PH['waves']:.1f} waves at {PH['elev']:.1f} deg, falling\n  regular waves found (bunching allowed): {reg.sum()} of {len(reg)}; largest regular swings [arcsec] {np.round(np.sort(sw[reg])[::-1][:5], 1)}; with at least 6 waves {np.round(np.sort(sw[reg & (q['cycles'] >= 6)])[::-1][:3], 1)}\n  largest motion of any shape (half of the full range): {hr.max():.1f}\"; 99th percentile {np.percentile(hr, 99):.1f}\"; cases reaching the measured swing with a regular wave: {int((reg & (sw >= PH['swing'])).sum())}; with any shape: {int((hr >= PH['swing']).sum())}"); sys.exit()
    print(f"largest regular swing: {max(L['85 mm']['pp'][L['85 mm']['regular']].max(), L['200 mm']['pp'][L['200 mm']['regular']].max())/2:.1f}\"")
    for k, q in L.items():
        tw = q["twist"]; print(f"\n{k}: noticed twist {100*tw.mean():.1f}% of all (obvious, 2 px or more: {100*q['obvious'].mean():.1f}%); sideways-moving {100*tw[side].mean():.1f}%, falling {100*tw[~side].mean() if (~side).any() else float('nan'):.1f}%")
        for a, b in ((2, 4), (4, 8), (8, 15), (15, 45)):
            m = (A["elev"] >= a) & (A["elev"] < b)
            if m.any(): print(f"   elevation {a}-{b}: sideways {100*tw[m & side].mean() if (m & side).any() else float('nan'):.1f}%  falling {100*tw[m & ~side].mean() if (m & ~side).any() else float('nan'):.1f}%  (n={m.sum()})")
        for a, b in ((10, 100), (100, 500), (500, 2000)):
            m = (A["zi"] >= a) & (A["zi"] < b); print(f"   layer {a}-{b} m up: {100*tw[m].mean():.1f}% (n={m.sum()})")
        if tw.any(): print("   median of the twisted ones: " + ", ".join(f"{x} {np.median(A[x][tw]):.3g}" for x in ("dT", "grad", "thick", "zi", "elev", "wave_m")) + f", wave {np.median(q['period_deg'][tw]):.2f} deg, {np.median(q['cycles'][tw]):.1f} waves, swing {np.median(q['pp'][tw])/2:.1f}\"; smallest step {A['dT'][tw].min():.1f} K")
