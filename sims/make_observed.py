"""Observed inputs for the simulations, taken from the reconciled measurements."""
import sys, json, os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import wiggle as wg
rs = json.load(open(R + "/analysis/meteor/reconciled_summary.json")); rs = rs.get("meteors", rs); cam = {"1dx": "1DX 85mm f/1.2", "spiral": "1DX 85mm f/1.2", "6194": "6D 24mm f/2.8", "4861": "6D 24mm f/2.8"}; px = {"1dx": 17.2, "spiral": 17.2, "6194": 50, "4861": 44}; o = {}
for k in cam:
    r, d = rs[k], pd.read_csv(R + f"/analysis/meteor/ridge_{k}.csv"); d = d[np.isfinite(d.off_arcsec)]; a = wg.analyse(d.s_arcsec.values, d.off_arcsec.values, 4 * px[k])
    o[k] = dict(camera=cam[k], elev=float(r["elev_deg"]), omega_as=float(r["omega_arcsec_s"]), length_as=float(np.ptp(d.s_arcsec)), rms=float(r["rms_arcsec"]), R2=float(a["R2"][0]), period=float(r["period_arcmin"]) * 60); print(k, {q: (v if isinstance(v, str) else round(v, 2)) for q, v in o[k].items()})
json.dump(o, open(R + "/sims/observed.json", "w"), indent=1)
