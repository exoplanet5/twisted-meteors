"""A regular wave in a horizontal air layer must bunch up towards the horizon: the footprint of the view moves h/tan(e), so the angular
period seen by a falling meteor goes as sin^2(e). Compared with the measured change of period along each streak (free-phase fit)."""
import json, os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = {}
for k in ("1dx", "spiral", "6194", "4861"):
    d = pd.read_csv(R + f"/analysis/meteor/ridge_{k}.csv"); d = d[np.isfinite(d.off_arcsec)]; ta = pd.read_csv(R + f"/analysis/meteor/timeaxis_{k}.csv"); t, y = d.t_s.values, d.off_arcsec.values; w = 1 / np.maximum(d.off_err_arcsec.values, np.nanmedian(d.off_err_arcsec)) ** 2
    e = np.interp(t, ta.t_s, ta.alt_deg); s = np.interp(t, ta.t_s, ta.s_arcsec); x = {"constant beat in time": t, "constant length on the sky": s, "wave in a flat air layer": -1 / np.tan(np.radians(e))}; res = {}
    for n, u in x.items():
        u = (u - u.min()) / np.ptp(u); v = (t - t.mean()) / np.ptp(t); best = None
        for c in np.linspace(3, 20, 900):                                   # number of cycles; amplitude may change linearly, smooth trend free
            q = 2 * np.pi * c * u; B = np.c_[np.cos(q), np.sin(q), v * np.cos(q), v * np.sin(q), np.ones_like(v), v, v ** 2] * np.sqrt(w)[:, None]; r = y * np.sqrt(w) - B @ np.linalg.lstsq(B, y * np.sqrt(w), rcond=None)[0]; f = r @ r
            if best is None or f < best[0]: best = (f, c)
        res[n] = (1 - best[0] / np.sum(w * (y - np.average(y, weights=w)) ** 2), best[1])
    sh = (np.sin(np.radians(e[-1])) / np.sin(np.radians(e[0]))) ** 2 - 1; out[k] = dict(shrink_predicted=float(sh), elev=[float(e[0]), float(e[-1])], explained={n: float(v[0]) for n, v in res.items()}, cycles={n: float(v[1]) for n, v in res.items()})
    print(f"{k}: elevation {e[0]:.1f} -> {e[-1]:.1f} deg, a flat-layer wave must change its length by {100*sh:+.0f}%. Variance explained: " + "; ".join(f"{n} {100*v[0]:.0f}%" for n, v in res.items()))
json.dump(out, open(R + "/sims/sim_K.json", "w"), indent=1)
