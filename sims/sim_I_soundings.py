"""Cn2 from the real balloon soundings of both nights, and the wiggle that air gives each streak.
Free atmosphere: HMNSP99 and Dewan outer-scale models on 300 m layers (their calibration resolution; not valid in the boundary layer).
Below 1 km above ground: Hufnagel-Valley ground term, weak (1.7e-14) to strong (1.7e-13), plus a night surface layer in the strong case."""
import sys, json, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, camera as cm, wiggle as wg, weather as W
def cn2(zm, P, T, u, v, model):
    dz = np.diff(zm); m = lambda a: 0.5 * (a[1:] + a[:-1]); dT = np.diff(T) / dz; S = np.hypot(np.diff(u), np.diff(v)) / dz; z = m(zm); M = -79e-6 * m(P) / m(T) ** 2 * (dT + 0.0098); st = z > zm[A.tropopause_index(zm, T)]
    Y = np.where(st, 0.757 + 13.819 * S - 57.784 * dT, 0.362 + 16.728 * S - 192.347 * dT) if model == "HMNSP99" else np.where(st, 0.506 + 50.0 * S, 1.64 + 42.0 * S)
    return z, 2.8 * M ** 2 * 0.1 ** (4 / 3) * 10 ** Y
obs = json.load(open(R + "/sims/observed.json")); rng = np.random.default_rng(3); out = {"profiles": {}, "predictions": {}}
nights = {"2013-12-13 12 UTC": ("54511", "2013121312", 600.0), "2013-12-14 00 UTC": ("54511", "2013121400", 600.0), "2024-03-13 12 UTC": ("54511", "2024031312", 1165.0), "2024-03-14 00 UTC": ("54511", "2024031400", 1165.0)}
for name, (st, stamp, site) in nights.items():
    z, P, T, u, v = W.arrays(W.load_sounding(st, stamp)); zz = np.arange(site, min(z.max(), 21000), 300.0); g = lambda a: np.interp(zz, z, a); P3, T3, u3, v3 = np.exp(g(np.log(P))), g(T), g(u), g(v); prof = {}
    for model in ("HMNSP99", "Dewan"):
        zc, c = cn2(zz, P3, T3, u3, v3, model); free = zc - site > 1000; prof[model] = c; J = float(np.sum(c[free]) * 300.0); prof[model + "_free_seeing"] = float(A.seeing_from_J(J))
    wspd = np.hypot(0.5 * (u3[1:] + u3[:-1]), 0.5 * (v3[1:] + v3[:-1])); wdir = (270 - np.degrees(np.arctan2(v3[1:] + v3[:-1], u3[1:] + u3[:-1]))) % 360
    low = np.geomspace(1, 1000, 18); lm = np.sqrt(low[1:] * low[:-1]); atms = {}
    for gl, Ag, surf in (("weak ground layer", 1.7e-14, 0.0), ("strong ground layer", 1.7e-13, 3e-13)):
        cl = lambda h: 2.7e-16 * np.exp(-(h + site) / 1500) + Ag * np.exp(-h / 100) + (A.surface_layer(h, surf) if surf else 0); Jl = np.array([np.trapezoid(cl(x), x) for x in (np.linspace(a, b, 20) for a, b in zip(low[:-1], low[1:]))])
        c = np.maximum(prof["HMNSP99"], prof["Dewan"]) if surf else np.minimum(prof["HMNSP99"], prof["Dewan"])
        atms[gl] = A.Atmosphere(np.r_[lm, zc[free] - site], np.r_[Jl, c[free] * 300.0], np.r_[np.full(17, max(wspd[0], 2.0)), wspd[free]], np.r_[np.full(17, wdir[0]), wdir[free]], 25.0, name + " " + gl)
    out["profiles"][name] = dict(site=site, z=zc.tolist(), HMNSP99=prof["HMNSP99"].tolist(), Dewan=prof["Dewan"].tolist(), wspd=wspd.tolist(), T=(0.5 * (T3[1:] + T3[:-1])).tolist(), free_seeing=[prof["HMNSP99_free_seeing"], prof["Dewan_free_seeing"]], total_seeing=[float(a.seeing()) for a in atms.values()])
    q = out["profiles"][name]; print(f"{name}: free-atmosphere seeing {q['free_seeing'][0]:.2f}\" (HMNSP99) / {q['free_seeing'][1]:.2f}\" (Dewan); with ground layer {q['total_seeing'][0]:.1f}\" to {q['total_seeing'][1]:.1f}\"")
    if name.startswith("2013"):
        for k, o in obs.items():
            cam = cm.CAMERAS[o["camera"]]; om = o["omega_as"]; T0 = o["length_as"] / om; dt = min(5e-4, 0.2 * cam.psf_px * cam.scale / om); r = []
            for a in atms.values(): _, ac = aoa.realise(a, cam.D, o["elev"], om / ARCSEC, T0, dt, rng, n=600); s, y = wg.observed_series(ac, dt, om, cam.psf_px * cam.scale, cam.scale); r.append([float(v) for v in np.percentile(wg.analyse(s, y, 4 * cam.scale, nper=60)["rms"], [50, 95])])
            out["predictions"].setdefault(k, {})[name] = r; print(f"   {k}: median {r[0][0]:.2f}\" to {r[1][0]:.2f}\" rms, 95th percentile of the worst {r[1][1]:.2f}\", measured {o['rms']:.1f}\" -> {o['rms']/r[1][1]:.1f} times more than that")
json.dump(out, open(R + "/sims/sim_I.json", "w"), indent=1)
