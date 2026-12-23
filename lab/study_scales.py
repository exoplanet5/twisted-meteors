"""Who does what, height by height: sizes, angles, speeds, lifetimes and share of the recorded wiggle; and the temperature-path budget."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, ground as gr, aoa, lab, atmosphere as A
bands = [(0, 10), (10, 100), (100, 1000), (1000, 5000), (5000, 20000)]; out = {}
for reg in ("clear night, windy", "warm lake, freezing air"):
    H, U, z0, T, _ = gr.REGIMES[reg]
    for cam, sc in (("85 mm, 9 deg", {}), ("24 mm, 36 deg", {"camera": {"f_mm": 24.0, "N": 2.8, "pitch_um": 6.55}, "meteor": {"elev_deg": 36.0, "xi_deg": 44.0}})):
        s = lab.merged({**sc, "ground": {"H": H, "U10": U, "z0": z0, "T": T}}); k, D, sf, col, _ = lab.build(s); psf = s["camera"]["psf_px"] * s["camera"]["pitch_um"] / s["camera"]["f_mm"] / 1e3 * ARCSEC; om = k.omega * ARCSEC; f = np.geomspace(1.5 / k.T, 3000, 500); S = aoa.spectrum(col, D, k.e, k.omega, f, motion_pa_deg=180.0, per_layer=True) * np.exp(-(2 * np.pi * f / om * psf) ** 2); rows = []; tot = np.trapezoid(S.sum(0), f)
        for a, b in bands:
            m = (col.z >= a) & (col.z < b); P = S[m].sum(0); v = np.trapezoid(P, f); w = col.J[m]; mid = lambda q: float(np.exp(np.average(np.log(np.maximum(q[m], 1e-12)), weights=w + 1e-30))); d = mid(col.d); fp = float(np.exp(np.trapezoid(P * np.log(f), f) / max(v, 1e-30))); V = mid(col.wind); l = max(np.hypot(k.omega * d, V) / fp, D)
            rows.append(dict(band=f"{a}-{b} m", distance_m=d, L0_m=mid(col.L0), l0_mm=1e3 * mid(col.l0), wind=V, sweep=k.omega * d, eddy_m=l, eddy_angle_arcmin=l / d * 3438, beat_hz=fp, wave_deg=om / fp / 3600, crossing_ms=1e3 / fp, lifetime_s=l ** (2 / 3) * mid(col.eps) ** (-1 / 3), rms_as=float(np.sqrt(v)), share=float(v / tot)))
        key = reg + " | " + cam; dstar = float(np.interp(1, (k.omega * col.d) / np.maximum(col.wind, 0.05), col.d)); out[key] = dict(rows=rows, rms=float(np.sqrt(tot)), omega_deg_s=float(np.degrees(k.omega)), D_mm=D * 1e3, d_star=dstar, f=f[::10].tolist(), S=[S[(col.z >= a) & (col.z < b)].sum(0)[::10].tolist() for a, b in bands]); print(f"\n{key}: recorded wiggle {np.sqrt(tot):.2f}\" rms; wind and sweep equal at {dstar:.0f} m distance")
        for r in rows: print(f"  {r['band']:>13s} dist {r['distance_m']:7.0f} m  L0 {r['L0_m']:5.1f} m l0 {r['l0_mm']:4.1f} mm  wind {r['wind']:4.1f} sweep {r['sweep']:6.1f} m/s  eddies {r['eddy_m']:5.2f} m = {r['eddy_angle_arcmin']:6.1f}'  beat {r['beat_hz']:5.1f} Hz  passes in {r['crossing_ms']:4.0f} ms, lives {r['lifetime_s']:5.1f} s  {r['rms_as']:.2f}\" ({100*r['share']:.0f}%)")
# Does turbulence have a beat? Spread of its motion over frequency: the range holding the central 68 % of the variance and the peak of f*S,
# for the air alone and for what a streak can record (between its own duration and the time its line width takes to pass).
for reg in ("clear night, windy", "warm lake, freezing air"):
    for cam, sc in (("85 mm, 9 deg", {}), ("24 mm, 36 deg", {"camera": {"f_mm": 24.0, "N": 2.8, "pitch_um": 6.55}, "meteor": {"elev_deg": 36.0, "xi_deg": 44.0}})):
        H, U, z0, T, _ = gr.REGIMES[reg]; s = lab.merged({**sc, "ground": {"H": H, "U10": U, "z0": z0, "T": T}}); k, D, sf, col, _ = lab.build(s); psf = s["camera"]["psf_px"] * s["camera"]["pitch_um"] / s["camera"]["f_mm"] / 1e3 * ARCSEC; om = k.omega * ARCSEC; f = np.geomspace(0.05, 5000, 900); S0 = aoa.spectrum(col, D, k.e, k.omega, f, motion_pa_deg=180.0, per_layer=True); filt = np.exp(-(2 * np.pi * f / om * psf) ** 2) * (f > 1.5 / k.T); tone = {}
        for a, b in ((0, 10), (10, 100), (0, 20000)):
            m = (col.z >= a) & (col.z < b)
            for nm, P in (("air", S0[m].sum(0)), ("recorded", S0[m].sum(0) * filt)): c = np.cumsum(P * np.gradient(f)); c /= c[-1]; q = np.interp([0.16, 0.5, 0.84], c, f); tone[f"{a}-{b} m, {nm}"] = dict(lo=float(q[0]), mid=float(q[1]), hi=float(q[2]), peak=float(f[np.argmax(f * P)]))
        out[reg + " | " + cam]["tone"] = tone; out[reg + " | " + cam]["band_hz"] = [float(1.5 / k.T), float(om / (2 * np.pi * psf))]; t = tone["0-10 m, air"]; r = tone["0-20000 m, recorded"]; print(f"{reg} | {cam}: lowest 10 m, air alone: two thirds of the motion between {t['lo']:.1f} and {t['hi']:.0f} Hz (x{t['hi']/t['lo']:.0f}), hump at {t['peak']:.0f} Hz; all air as recorded: {r['lo']:.1f} to {r['hi']:.0f} Hz (x{r['hi']/r['lo']:.0f}); a streak records {1.5/k.T:.1f} to {om/(2*np.pi*psf):.0f} Hz")
# temperature-path budget: a wave of size l and path-integrated temperature amplitude Q [K m] bends by 2 pi kappa Q / l
kap = float(A.dn_dT(930.0, 268.0)); l = np.geomspace(0.01, 1000, 60); need = {str(a): (a / ARCSEC * l / 2 / np.pi / kap).tolist() for a in (1, 5, 25, 100)}; turb = {}
for reg in ("clear night, windy", "warm lake, freezing air", "beyond nature: 1000 W/m2"):
    for e in (9.0,): c = gr.AirColumn(gr.surface(reg), e); q = []; [q.append(float(np.sqrt(2 * np.sum(2 * np.pi * 0.033 * c.J * np.array([np.trapezoid((kk ** 2 + (2 * np.pi / L) ** 2) ** (-11 / 6) * 2 * np.pi * kk, kk) for L in c.L0]))) / kap)) for x in l for kk in [np.geomspace(2 * np.pi / x / 2 ** .5, 2 * np.pi / x * 2 ** .5, 12)]]; turb[reg] = q
out["budget"] = dict(kappa=kap, l=l.tolist(), need=need, turbulence=turb); print(f"\nkappa {kap:.2e} per K; Q needed for a 25\" swing: " + ", ".join(f"{x} m: {25/ARCSEC*x/2/np.pi/kap:.3g} K m" for x in (0.01, 0.1, 1, 10, 100)))
json.dump(out, open(R + "/lab/results/scales.json", "w"))
