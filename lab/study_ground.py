"""Sweep of ground-layer strength: heat flux x elevation x lens (camera 1.6 m up, wind 3 m/s, free air 1 arcsec). 90 random streaks each."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from multiprocessing import Pool
HS = [-50, 0, 30, 100, 250, 500, 1000, 2000]; EL = [3, 5, 9, 15, 25, 40, 60]; CAM = {"14 mm": (14, 2.8, 6.0), "24 mm": (24, 2.8, 6.55), "50 mm": (50, 1.4, 6.0), "85 mm": (85, 1.2, 6.95), "200 mm": (200, 2.8, 4.3), "400 mm": (400, 2.8, 4.3)}
def one(a):
    from twist import lab
    cam, H, e, zc = a; f, N, p = CAM[cam]; r = lab.turbulence_stats({"ground": {"H": H, "U10": 6.0 if H < 0 else 3.0, "z0": 0.03 if H <= 100 else 0.001, "T": 268.0}, "camera": {"f_mm": f, "N": N, "pitch_um": p, "height_m": zc}, "meteor": {"elev_deg": e}}, 90, 3); q = lambda k: [float(v) for v in np.percentile(r[k], [50, 95])]
    return dict(cam=cam, H=H, e=e, zc=zc, rms=q("rms"), pp=q("pp"), R2=q("R2"), twist=float(np.mean(r["twist"])), twist6=float(np.mean(r["twist"] & (r["cycles"] >= 6))), regular=float(np.mean(r["regular"])), scale=float(r["scale"]), seeing=float(r["seeing_zenith"]), seeing_los=float(r["seeing_los"]))
if __name__ == "__main__":
    jobs = [(c, H, e, 1.6) for c in CAM for H in HS for e in EL] + [("24 mm", H, e, z) for H in (250, 1000) for e in (9, 25) for z in (0.3, 0.8, 5.0, 20.0)]
    with Pool(5) as p: res = p.map(one, jobs, chunksize=6)
    json.dump(res, open(R + "/lab/results/ground.json", "w"))
    for c in ("24 mm", "85 mm", "400 mm"):
        print(f"\n{c}: median rms wiggle [arcsec] (95th percentile); * = more than 5 % of streaks look twisted\n   H   " + "".join(f"{e:>13d}deg" for e in EL))
        for H in HS: print(f"{H:6d} " + "".join((lambda r: f"{r['rms'][0]:7.1f}({r['rms'][1]:4.1f}){'*' if r['twist'] > .05 else ' '}  ")(next(r for r in res if r["cam"] == c and r["H"] == H and r["e"] == e and r["zc"] == 1.6)) for e in EL))
    print("largest share by lens (all heat fluxes; nights up to 100 W/m2; with six waves or more):", {c: (round(max(r["twist"] for r in res if r["cam"] == c), 2), round(max(r["twist"] for r in res if r["cam"] == c and r["H"] <= 100), 2), round(max(r["twist6"] for r in res if r["cam"] == c), 2)) for c in CAM}); print("\nlargest share of twisted-looking streaks:", sorted([(round(r["twist"], 2), r["cam"], r["H"], r["e"]) for r in res], reverse=True)[:8]); print("camera height, 24 mm, 9 deg, 1000 W/m2:", {r["zc"]: round(r["rms"][0], 1) for r in res if r["cam"] == "24 mm" and r["H"] == 1000 and r["e"] == 9})
