"""False alarms of the twist test: the same nights and meteors as the blind searches, with the billows taken out (turbulence only).
What passes here passes by chance; the searches' twist rates must be read against it."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from multiprocessing import Pool
def one(r):
    import torch; torch.set_num_threads(1)
    from twist import lab, ground as gr
    Rm = float(gr.slant(92e3, r["elev"])); om, L = np.radians(r["omega"]), np.radians(r["L_deg"]); o = lab.run({"meteor": dict(elev_deg=r["elev"], pa_deg=r["pa"], xi_deg=90.0, speed_kms=om * Rm / 1e3, path_km=L * Rm / 1e3), "ground": {"H": -50.0, "U10": r["wind"]}, "free_seeing": r["free"], "seed": r["i"]}, nt=300, turbulence=False)
    return dict(i=r["i"], elev=r["elev"], pa=r["pa"], lens={k: (lambda m: dict(twist=m["twist"], regular=m["regular"], pp=m["pp"], cycles=m["cycles"]))(lab.remeasure(o, *v, turbulence=True, seed=r["i"])) for k, v in lab.LENSES.items()})
if __name__ == "__main__":
    out = {}
    for name, fn in (("nature", "search.json"), ("strong", "search_strong.json")):
        S = [r for r in json.load(open(R + "/lab/results/" + fn)) if r["ok"] and r["clean"]]
        with Pool(5) as p: res = p.map(one, S, chunksize=20)
        out[name] = res; e = np.array([r["elev"] for r in res]); print(f"{name}: {len(res)} nights without billows; share passing the twist test by chance")
        for k in res[0]["lens"]:
            tw = np.array([r["lens"][k]["twist"] for r in res]); was = np.array([r["lens"][k]["twist"] for r in S]); print(f"  {k}: {100*tw.mean():.2f} % (with billows {100*was.mean():.2f} %); by height 2-4 / 4-8 / 8-15 / 15-45 deg: " + " / ".join(f"{100*tw[(e>=a)&(e<b)].mean():.1f} ({100*was[(e>=a)&(e<b)].mean():.1f})" if ((e>=a)&(e<b)).any() else "-" for a, b in ((2, 4), (4, 8), (8, 15), (15, 45))))
    json.dump(out, open(R + "/lab/results/baseline.json", "w"))
