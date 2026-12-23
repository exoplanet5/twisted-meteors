"""Tabulate the universal Kolmogorov across-track tilt spectrum G(x): P_T(k1) = J D^(2/3) G(k1 D), and fit the outer-scale shift."""
import sys, os, json, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import aoa, atmosphere as A
k, PT, PL = aoa.layer_spectra(1.0, 1e5, 0.0, n1=400, n2=700); x = np.geomspace(1e-4, 40, 70); G = np.exp(np.interp(np.log(x), np.log(k), np.log(PT)))
best = min(((np.mean((np.log(np.interp(np.hypot(kk, a * 2 * np.pi / 25.0) * 0.07, x, G) * 0.07 ** (2 / 3)) - np.log(p)) ** 2), a) for a in np.linspace(0.4, 2.0, 81) for kk, p in [(lambda q: (q[0][q[0] < 60], q[1][q[0] < 60]))(aoa.layer_spectra(0.07, 25.0, 0.0))]))
atm = A.standard_cases()["Beijing winter 2.0in"]; e = np.geomspace(1, 20e3, 13); h = np.sqrt(e[1:] * e[:-1]); w = np.array([atm.dJ[(atm.h >= a) & (atm.h < b)].sum() for a, b in zip(e[:-1], e[1:])]); hh = [float((atm.dJ * atm.h)[(atm.h >= a) & (atm.h < b)].sum() / max(v, 1e-30)) if v > 0 else float(m) for a, b, v, m in zip(e[:-1], e[1:], w, h)]
json.dump(dict(x=[round(float(v), 7) for v in x], G=[float(f"{v:.5g}") for v in G], a=round(float(best[1]), 3), h=[round(v, 1) for v in hh], w=[float(f"{v:.5g}") for v in w / w.sum()], J1=float(A.J_from_seeing(1.0))), open(R + "/report/tilt_table.json", "w"))
print("outer-scale shift a =", best[1], "rms log error", round(float(np.sqrt(best[0])), 3), "layers", len(h))
