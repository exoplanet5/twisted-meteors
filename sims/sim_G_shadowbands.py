"""Shadow bands with ordinary turbulence: contrast, spacing, orientation, heights, and the image motion the same air would give a streak.
The pattern has no preferred spacing: the mean distance between bands (zero up-crossings, 2 pi sqrt(m0/m2)) is set by the size of the patch or
detector that averages the light, so it is given for several sizes. Elongation from the autocorrelation half-widths along / across the bands."""
import sys, json, os, time, numpy as np
from scipy.special import j1
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, shadowbands as sb
t0 = time.time(); tx = np.arange(-0.35, 1.02, 0.0004) * sb.R_SUN; ty = np.arange(-1.02, 1.02, 0.0022) * sb.R_SUN; e = 45.0; det = 0.02
u = np.arange(-1.05, 1.05, 0.0025) * sb.R_SUN; kt = np.array([0.02, 0.1, 0.4, 1.3]); f = sb.source_filter(sb.disc(u, u), u, u, kt, np.array([0.0]), 1000.0)[:, 0]; x = kt * 1000 * sb.R_SUN; print("test, full disc filter vs (2J1/x)^2:", np.round(f, 5), np.round((2 * j1(x) / x) ** 2, 5))
atm = A.Atmosphere.from_model(lambda h: A.hufnagel_valley(h, 1.7e-14, 21) + A.surface_layer(h, 5e-14, -4 / 3, 200.0), n=14, hmin=3); d, dJ = atm.slant(e)
kx = np.geomspace(0.3, 700, 100); ky = np.geomspace(0.003, 700, 120); lag = np.concatenate([np.linspace(0, 0.6, 241), np.geomspace(0.61, 60, 160)]); o = dict(seeing=float(atm.seeing()), h=atm.h.tolist(), cases={}); detf = np.exp(-(kx[:, None] ** 2 + ky[None] ** 2) * (det / 4) ** 2)
for ts in (120, 60, 30, 10, 5):
    B = sb.crescent(tx, ty, ts); Wl = [sb.spectrum2d(kx, ky, z, J, B, tx, ty) * detf for z, J in zip(d, dJ)]; v = np.array([4 * np.trapezoid(np.trapezoid(w, ky, axis=1), kx) for w in Wl]); W = sum(Wl); Px, Py = np.trapezoid(W, ky, axis=1), np.trapezoid(W, kx, axis=0)
    kd = np.linspace(0, 700, 14001); dens = lambda k, p: np.where(kd < k[0], p[0], np.exp(np.interp(np.log(np.maximum(kd, 1e-9)), np.log(k), np.log(np.maximum(p, 1e-300))))); ac = lambda p, s: np.array([np.trapezoid(np.cos(v * kd) * p, kd) for v in s]) / np.trapezoid(p, kd); px_ = dens(kx, Px); ax, ay = ac(px_, lag), ac(dens(ky, Py), lag); hw = lambda a: float(np.interp(-0.5, -a[: int(np.argmax(a < 0.3)) + 1], lag[: int(np.argmax(a < 0.3)) + 1])); c = np.cumsum(v) / v.sum()
    q = o["cases"][ts] = dict(contrast_rms=float(np.sqrt(v.sum())), spacing_cm=float(200 * np.pi * np.sqrt(np.trapezoid(Px, kx) / np.trapezoid(kx ** 2 * Px, kx))), acf_at_1_2_spacings=[float(v) for v in ac(px_, np.array([1.0, 2.0]) * 2 * np.pi * np.sqrt(np.trapezoid(Px, kx) / np.trapezoid(kx ** 2 * Px, kx)))], elongation=hw(ay) / hw(ax), h50=float(np.interp(0.5, c, atm.h)), h90=float(np.interp(0.9, c, atm.h)), by_layer=v.tolist(), crescent_width_as=float((B[:, len(ty) // 2] > 0).sum() * (tx[1] - tx[0]) * ARCSEC))
    print(f"{ts:4d} s (crescent {q['crescent_width_as']:.1f}\" thick): contrast {100*q['contrast_rms']:.2f}%  spacing {q['spacing_cm']:.0f} cm  elongation {q['elongation']:.0f}  autocorrelation one / two spacings away {q['acf_at_1_2_spacings'][0]:+.2f} / {q['acf_at_1_2_spacings'][1]:+.2f}  half below {q['h50']:.0f} m, 90% below {q['h90']:.0f} m")
B = sb.crescent(tx, ty, 30); W0 = sum(sb.spectrum2d(kx, ky, z, J, B, tx, ty) for z, J in zip(d, dJ)); o["spacing_by_detector_cm"] = {}
for dd in (0.005, 0.01, 0.02, 0.05, 0.10):
    p_ = np.trapezoid(W0 * np.exp(-(kx[:, None] ** 2 + ky[None] ** 2) * (dd / 4) ** 2), ky, axis=1); o["spacing_by_detector_cm"][str(dd * 100)] = float(200 * np.pi * np.sqrt(np.trapezoid(p_, kx) / np.trapezoid(kx ** 2 * p_, kx)))
print("mean band spacing [cm] by detector size [cm], 30 s:", {k: round(v, 1) for k, v in o["spacing_by_detector_cm"].items()})
for D in (0.0086, 0.071, 0.279): o[f"tilt_rms_D{D}"] = float(np.sqrt(sum(aoa.tilt_variance(D, J, 25.0) for J in dJ)) * ARCSEC)
print(f"same air: seeing {o['seeing']:.1f}\", image motion {o['tilt_rms_D0.0086']:.1f}\" / {o['tilt_rms_D0.071']:.1f}\" rms for 9 / 71 mm")
N, dx = 400, 0.0125; k = 2 * np.pi * np.fft.fftfreq(N, dx); B = sb.crescent(tx, ty, 30); W = sum(sb.spectrum2d(k, k, z, J, B, tx, ty) for z, J in zip(d, dJ)) * np.exp(-(k[:, None] ** 2 + k[None] ** 2) * (det / 4) ** 2); rng = np.random.default_rng(4)
z = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) * np.sqrt(W) * k[1]; np.save(R + "/sims/sim_G_pattern.npy", (np.fft.ifft2(z).real * N * N).astype(np.float32)); o["pattern_m"] = N * dx; json.dump({"daytime surface layer": o}, open(R + "/sims/sim_G.json", "w"), indent=1); print(f"{time.time()-t0:.1f}s")
