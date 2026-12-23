"""Which heights make the recorded wiggle, and at what angular period? Also the height a layer would need for the observed period."""
import sys, json, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, camera as cm
obs = json.load(open(R + "/sims/observed.json")); atm = A.standard_cases()["Beijing winter 2.0in"]; out = {}
for k, o in obs.items():
    cam = cm.CAMERAS[o["camera"]]; w = o["omega_as"] / ARCSEC; f = np.geomspace(0.5, 2e4, 1500); S = aoa.spectrum(atm, cam.D, o["elev"], w, f, per_layer=True)
    lam_as = o["omega_as"] / f; blur = np.exp(-(2 * np.pi / lam_as * cam.psf_px * cam.scale) ** 2); lo = lam_as < o["length_as"] / 1.5
    v_all = np.trapezoid(S * lo, f, axis=1); v_rec = np.trapezoid(S * lo * blur, f, axis=1); frac = v_rec / v_rec.sum(); c = np.cumsum(frac)
    k1, PT, PL = aoa.layer_spectra(round(cam.D, 5), 25.0, 0.0); kp = k1[(k1 * PT).argmax()]; d_need = 2 * np.pi / kp / (o["period"] / ARCSEC)
    out[k] = dict(h=atm.h.tolist(), frac_recorded=frac.tolist(), frac_total=(v_all / v_all.sum()).tolist(), h50=float(np.interp(0.5, c, atm.h)), h90=float(np.interp(0.9, c, atm.h)), rms_total=float(np.sqrt(v_all.sum())), rms_recorded=float(np.sqrt(v_rec.sum())), slant_for_period_m=float(d_need), height_for_period_m=float(d_need * np.sin(np.radians(o["elev"]))))
    q = out[k]; print(f"{k}: total tilt {q['rms_total']:.2f}\" -> recorded {q['rms_recorded']:.2f}\" after the lens blur; half of it from below {q['h50']:.0f} m, 90% below {q['h90']:.0f} m; per-octave peak at the observed period needs a layer {q['slant_for_period_m']:.1f} m away ({q['height_for_period_m']:.1f} m up)")
json.dump(out, open(R + "/sims/sim_C.json", "w"))
