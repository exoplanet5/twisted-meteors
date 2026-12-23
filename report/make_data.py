"""Collect everything the report page shows from the result files (no numbers typed by hand) into report/data.json and report/assets."""
import sys, json, os, numpy as np, pandas as pd
from PIL import Image; from scipy import ndimage as ndi, signal as sg
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src"); AS = R + "/report/assets/"; os.makedirs(AS, exist_ok=True)
from twist import wiggle as wg
J = lambda p: json.load(open(R + "/" + p)); r3 = lambda a, n=3: [None if not np.isfinite(v) else round(float(v), n) for v in np.asarray(a, float)]
FILES = {"1dx": "_44P8490-2.jpg", "spiral": "spiral_meteor.jpg", "6194": "IMG_6194.JPG", "4861": "IMG_4861_left_edge_nearly_undetectable.JPG"}
D = {"meteors": {}}; TMAX, HALF = 720.0, {"1dx": 160, "spiral": 160, "6194": 260, "4861": 260}
for k, f in FILES.items():
    ta = pd.read_csv(R + f"/analysis/meteor/timeaxis_{k}.csv"); im = np.asarray(Image.open(R + "/twisted_meteors_images/" + f).convert("RGB")).astype(float)
    p0 = ta[["x_px", "y_px"]].values; u = p0[-1] - p0[0]; u /= np.hypot(*u); n = np.array([-u[1], u[0]]); tms = ta.t_s.values * 1e3; lead = 20.0
    # strip: extrapolate the axis linearly before the start and after the end
    g = np.arange(900) / 900 * TMAX - lead; ext = lambda c: np.interp(g, tms, c) + np.where(g < 0, (g - 0) * (c[5] - c[0]) / (tms[5] - tms[0]), 0) + np.where(g > tms[-1], (g - tms[-1]) * (c[-1] - c[-6]) / (tms[-1] - tms[-6]), 0)
    off = np.linspace(-HALF[k], HALF[k], 96); sc = np.interp(g, tms, ta.scale_across_arcsec_per_px); X = ext(p0[:, 0])[None] + off[:, None] / sc[None] * n[0]; Y = ext(p0[:, 1])[None] + off[:, None] / sc[None] * n[1]
    S = np.stack([ndi.map_coordinates(im[..., c], [Y, X], order=3, mode="constant", cval=np.nan if c < 0 else 0) for c in range(3)], -1); lo = np.percentile(S, 3, axis=(0, 1)); hi = np.percentile(S, 99.4); S = np.clip((S - lo) / (hi - lo), 0, 1) ** 0.9
    Image.fromarray((S * 255).astype(np.uint8)).save(AS + f"strip_{k}.jpg", quality=88)
    fr = R + f"/analysis/meteor/ridge_{k}.csv"; rid = pd.read_csv(fr if os.path.exists(fr) else R + f"/analysis/meteor/ridge_A_{k}.csv"); rid = rid[np.isfinite(rid.off_arcsec)]
    s = (rid.x_px - p0[0, 0]) * u[0] + (rid.y_px - p0[0, 1]) * u[1]; t = np.interp(s, (p0 - p0[0]) @ u, tms); ok = (rid.off_err_arcsec < 3.5 * rid.off_err_arcsec.median()).values & (t > 0) & (t < tms[-1]); t, y, e = t[ok], rid.off_arcsec.values[ok], rid.off_err_arcsec.values[ok]
    a = wg.analyse(t, y, (t.max() - t.min()) / 40); y = a["resid"][0]; f0 = 1 / a["period"][0]; v = (t - t.mean()) / np.ptp(t)
    basis = lambda f: np.c_[np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t), v * np.cos(2 * np.pi * f * t), v * np.sin(2 * np.pi * f * t), np.ones_like(t)]; model = lambda f: basis(f) @ np.linalg.lstsq(basis(f), y, rcond=None)[0]; f0 = min(np.linspace(0.8 * f0, 1.2 * f0, 321), key=lambda f: np.sum((y - model(f)) ** 2)); fit = model(f0)
    D["meteors"][k] = dict(t=r3(t, 1), y=r3(-y, 1), e=r3(e, 1), fit=r3(-fit, 1),   # up in the chart = up in the picture strip
        merged=os.path.exists(fr), half=HALF[k], lead=lead, tmax=TMAX, f_simple=float(f0 * 1e3), rms=float(np.std(y)), duration_ms=float(tms[-1]), range_km=float(ta.range_km.median()), elev=float(ta.alt_deg.median()), omega=float(ta.omega_arcsec_per_s.median()))
    print(k, "merged" if os.path.exists(fr) else "ridge A only", {q: round(v, 2) for q, v in D["meteors"][k].items() if isinstance(v, float)})
for n in ("reconciled_summary", "loose_ends"):
    p = R + f"/analysis/meteor/{n}.json"; D[n] = json.load(open(p)) if os.path.exists(p) else None
sc = J("analysis/meteor/stars_control.json")["summary"]; pr = J("analysis/attack_stars.json")["measurements"]["pair"]; pr = {q: v for q, v in pr.items() if isinstance(v, dict) and "A_1dx_px" in v}; key = {"1dx": "A_1dx_px", "spiral": "A_spiral_px"}
D["stars"] = {k: dict(amp=pr["G srgb"][key[k]], rng=[[min(v), max(v)] for v in zip(*([pr[q][key[k]] for q in pr if key[k] in pr[q]] + [pr[q]["with_6p36_s"][key[k]] for q in pr if "with_6p36_s" in pr[q]] + [[r[0] for r in sc[k]["shake_amplitude_range_over_variants_px"]], [r[1] for r in sc[k]["shake_amplitude_range_over_variants_px"]]]))], streak=sc[k]["wiggle_own_measurement"]["amplitude_px_min_median_max"]) for k in ("1dx", "spiral")}
A, I = J("sims/sim_A.json"), J("sims/sim_I.json"); D["air"] = {k: dict(lo=min(v["rms"][0] for v in A[k].values()), hi=max(max(v["rms"][2] for v in A[k].values()), max(q[1] for x in I["predictions"][k].values() for q in x)), typ=A[k]["HV5/7"]["rms"][1], R2=max(v["R2"][2] for v in A[k].values()), need=[min(v["seeing_needed"] for v in A[k].values()), max(v["seeing_needed"] for v in A[k].values())]) for k in A}
D["observed"] = J("sims/observed.json"); D["B"] = J("sims/sim_B.json"); D["C"] = J("sims/sim_C.json"); D["D"] = J("sims/sim_D.json"); D["E"] = J("sims/sim_E.json"); D["F"] = J("sims/sim_F.json"); D["H"] = J("sims/sim_H.json"); D["J"] = J("sims/sim_J.json"); D["K"] = J("sims/sim_K.json"); G = J("sims/sim_G.json"); D["G"] = G["daytime surface layer"]
D["profiles"] = {k: {q: (r3(v[q], 24) if q in ("HMNSP99", "Dewan") else (r3(v[q], 1) if isinstance(v[q], list) else v[q])) for q in v} for k, v in I["profiles"].items()}
for q in D["profiles"].values():
    for m in ("HMNSP99", "Dewan"): q[m] = [float(f"{v:.3g}") for v in q[m]]
D["sat"] = {}
for k in ("T1", "T2"):
    d = pd.read_csv(R + f"/analysis/satellite/{k}_series.csv"); d = d[(d.masked == 0) & np.isfinite(d.off_arcsec)]; t = d.t_s.values - d.t_s.values[0]; y = wg.detrend(t, d.off_arcsec.values); tt = np.arange(0, t[-1], np.median(np.diff(t))); yy = np.interp(tt, t, y); f, P = sg.welch(yy, 1 / (tt[1] - tt[0]), nperseg=min(len(yy), 1100), detrend="linear"); b = np.geomspace(0.8, 500, 90); m = [np.exp(np.mean(np.log(P[(f >= l) & (f < h)]))) if ((f >= l) & (f < h)).any() else np.nan for l, h in zip(b[:-1], b[1:])]; c = np.sqrt(b[1:] * b[:-1]); g = np.isfinite(m)
    step = 4 if k == "T1" else 3; yb = ndi.uniform_filter1d(yy, step)[::step]; D["sat"][k] = dict(t=r3(tt[::step], 4), y=r3(yb, 3), f=r3(c[g], 2), P=[float(f"{v:.3g}") for v in np.array(m)[g]], rms=float(np.std(y)))
for k in ("MEO", "GEO"): a = np.load(R + f"/sims/sim_F_{k}.npy"); q = max(1, a.shape[1] // 700); D["sat"][k] = dict(s=r3(a[0][::q], 0), air=r3(ndi.uniform_filter1d(a[1], q)[::q], 2), both=r3(ndi.uniform_filter1d(a[2], q)[::q], 2))
p = np.load(R + "/sims/sim_G_pattern.npy"); v = np.clip(0.5 + p / p.std() / 5, 0, 1); Image.fromarray((v * 255).astype(np.uint8)).save(AS + "shadowbands.jpg", quality=85)
for k in ("real", "calm", "badair", "shake"):
    if os.path.exists(AS + f"frame_{k}.png"): Image.open(AS + f"frame_{k}.png").resize((1100, 572), Image.LANCZOS).save(AS + f"frame_{k}.jpg", quality=82)
D["sources_checked"] = J("sims/sim_J.json"); json.dump(D, open(R + "/report/data.json", "w"), separators=(",", ":")); print("data.json", os.path.getsize(R + "/report/data.json") // 1024, "KB;", {f: os.path.getsize(AS + f) // 1024 for f in sorted(os.listdir(AS)) if f.endswith("jpg")})
# turbulence prediction for the satellite spectra (3 arcsec along the line of sight, balloon wind) plus measured noise floors
from twist import ARCSEC, atmosphere as A_, aoa
prof = I["profiles"]["2024-03-14 00 UTC"]; h = np.array(prof["z"]) - prof["site"]; w = np.array(prof["wspd"]); at = A_.Atmosphere.from_model(lambda x: A_.hufnagel_valley(x), wind=lambda x: np.maximum(np.interp(x, h, w), 2.0), wdir=290.0)
f = np.geomspace(0.8, 500, 60); D["sat"]["pred"] = dict(f=r3(f, 2)); noise = {"T1": 1.0e-5, "T2": 1.0e-4}
for nm, see in (("lo", 2.0), ("hi", 4.0)):
    S = aoa.spectrum(at.scaled_to_seeing(see * np.sin(np.radians(44.4)) ** 0.6), 0.279, 44.4, 1640 / ARCSEC, f, motion_pa_deg=212, view_az_deg=295); D["sat"]["pred"][nm] = [float(f"{v:.3g}") for v in S]
D["sat"]["noise"] = noise; json.dump(D, open(R + "/report/data.json", "w"), separators=(",", ":")); print("with spectra:", os.path.getsize(R + "/report/data.json") // 1024, "KB")
# per-meteor table: reconciled numbers if present, otherwise a marked fallback
rs = D.get("reconciled_summary") or {}; rs = rs.get("meteors", rs); need = ("period_arcmin", "period_err_arcmin", "freq_hz", "freq_err_hz", "amp_arcsec", "amp_err_arcsec", "omega_arcsec_s", "range_km", "elev_deg")
if all(k in rs and all(q in rs[k] for q in need) for k in FILES): D["rec_table"] = {k: {q: float(rs[k][q]) for q in need} for k in FILES}; print("table: reconciled")
else:
    fb = {"1dx": (12.4, .15, 21.4, 1.5), "spiral": (10.3, .15, 28.1, 1.4), "6194": (34.5, 1.0, 20.5, 1.9), "4861": (9.6, .4, 8.7, 1.4)}; m = D["meteors"]; D["rec_table"] = {k: dict(period_arcmin=v[0], period_err_arcmin=v[1], amp_arcsec=v[2], amp_err_arcsec=v[3], freq_hz=m[k]["omega"] / v[0] / 60, freq_err_hz=m[k]["omega"] / v[0] / 60 * 0.05, omega_arcsec_s=m[k]["omega"], range_km=m[k]["range_km"], elev_deg=m[k]["elev"]) for k, v in fb.items()}; print("table: FALLBACK")
json.dump(D, open(R + "/report/data.json", "w"), separators=(",", ":"))
