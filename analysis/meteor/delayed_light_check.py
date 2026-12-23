"""Independent check of 'delayed light' (loose_ends.json). A faint tail of each cross-section may sit at y + D with D = a*y + b*(dy/dt)/omega:
  light arriving late while the camera moves (delay tau): a = cos(w tau) - 1, b = +sin(w tau); the same with time reversed: b -> -b;
  drifting train: a > 0; blur along a curved line or lens halo: a < 0, b = 0.
So only b tells the direction of time. Per column the best height, shift, width and background are removed first. A synthetic control draws the real
centre line with the star-like profile (including blur along the track) and no delay."""
import json, os, numpy as np, pandas as pd
from PIL import Image; from scipy import ndimage as ndi
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); F = {"spiral": ("spiral_meteor.jpg", 19.3), "1dx": ("_44P8490-2.jpg", 19.9)}; out = {}; w = np.arange(-7, 7.01, .5)
def test(I, A, ok, y0, yd):
    prof = np.median(I[ok] / A[ok][:, None], axis=0); d1 = np.gradient(prof, w); N, _ = np.linalg.qr(np.c_[prof, d1, np.gradient(d1, w), np.ones(len(w))]); proj = lambda M: M - (M @ N) @ N.T
    r = proj(I[ok] / A[ok][:, None]); W = A[ok][:, None] ** 2; s2 = np.sum(W * r ** 2) / (ok.sum() * (len(w) - 4)); g = np.arange(-2, 2.01, .25); q = np.zeros((len(g), len(g))); gain = q.copy(); blk = np.array_split(np.arange(ok.sum()), 13)
    TT = {}
    for i, a in enumerate(g):
        for j, b in enumerate(g):
            D = (a * y0 + b * yd)[ok]; T = proj(np.interp((w[None] - D[:, None]).ravel(), w, prof, left=0, right=0).reshape(-1, len(w)) - prof[None]); den = np.sum(W * T * T)
            if den > 0: q[i, j] = np.sum(W * T * r) / den; gain[i, j] = q[i, j] * np.sum(W * T * r) / s2 if q[i, j] > 0 else 0; TT[i, j] = (np.array([np.sum((W * T * r)[c]) ** 1 for c in blk]), np.array([np.sum((W * T * T)[c]) for c in blk]))
    def best(drop=None):
        G = np.zeros_like(gain)
        for (i, j), (nu, de) in TT.items():
            n_, d_ = (nu.sum(), de.sum()) if drop is None else (nu.sum() - nu[drop], de.sum() - de[drop]); G[i, j] = max(n_, 0) ** 2 / d_ if d_ > 0 else 0
        i, j = np.unravel_index(G.argmax(), G.shape); return g[i], g[j], G
    a, b, G = best(); jk = np.array([best(c)[:2] for c in range(len(blk))]); se = np.sqrt((len(blk) - 1) * jk.var(0)); sym = G[:, len(g) // 2].max() / G.max(); i, j = np.argmin(abs(g - a)), np.argmin(abs(g - b)); return dict(a=float(a), b=float(b), a_err=float(se[0]), b_err=float(se[1]), fraction=float(q[i, j]), gain=float(G.max() / s2), share_without_time_asymmetry=float(sym))
for k, (f, hz) in F.items():
    im = np.asarray(Image.open(R + "/twisted_meteors_images/" + f).convert("RGB")).astype(float) / 255; lin = np.where(im <= .04045, im / 12.92, ((im + .055) / 1.055) ** 2.4); d = pd.read_csv(R + f"/analysis/meteor/ridge_{k}.csv"); d = d[np.isfinite(d.off_arcsec)]; t = d.t_s.values; g = np.arange(t.min(), t.max(), 0.0011); X, Y = np.interp(g, t, d.x_px), np.interp(g, t, d.y_px); p = np.polyfit(g, X, 1), np.polyfit(g, Y, 1); u = np.array([p[0][0], p[1][0]]); step = np.hypot(*u) * 0.0011; u /= np.hypot(*u); n = np.array([-u[1], u[0]]); ax, ay = np.polyval(p[0], g), np.polyval(p[1], g); y0 = ndi.gaussian_filter1d((X - ax) * n[0] + (Y - ay) * n[1], 2); yd = np.gradient(y0, 0.0011) / (2 * np.pi * hz); out[k] = {}
    cut = lambda L: (lambda I: ndi.gaussian_filter1d(I - np.median(I[:, np.abs(w) > 5.4], axis=1)[:, None], 1.0, axis=0))(ndi.map_coordinates(L, [ay[:, None] + (y0[:, None] + w[None]) * n[1], ax[:, None] + (y0[:, None] + w[None]) * n[0]], order=1))
    for ci, cn in enumerate("RG"):
        I = cut(lin[..., ci]); A = I[:, np.abs(w) < 1.6].sum(1); ok = (A > np.percentile(A, 35)) & (I.max(1) < 0.8); r = out[k][cn] = test(I, A, ok, y0, yd)
        # control: same centre line and light curve, round profile with halo, no delay
        prof = np.median(I[ok] / A[ok][:, None], axis=0); H, Wd = lin.shape[:2]; ss = np.hypot(np.interp(0.5, [0, 1], [0, 1]), 1.0); yy, xx = np.mgrid[-8:9, -8:9]; ker = np.maximum(np.interp(np.hypot(xx, yy), w[w >= 0], np.clip((prof[::-1] + prof)[w >= 0] / 2, 0, None), right=0), 0); ker = ker / np.maximum(np.hypot(xx, yy), 0.7) ** 0.35; ker /= ker.sum(); L = np.zeros((H, Wd)); px, py = ax + y0 * n[0], ay + y0 * n[1]; ix, iy = np.floor(px).astype(int), np.floor(py).astype(int); fx, fy = px - ix, py - iy; Af = np.clip(ndi.gaussian_filter1d(A, 5), 0, None)
        for dx, wx in ((0, 1 - fx), (1, fx)):
            for dy, wy in ((0, 1 - fy), (1, fy)): np.add.at(L, (iy + dy, ix + dx), Af * wx * wy * step)
        y1, y2, x1, x2 = max(iy.min() - 20, 0), iy.max() + 20, max(ix.min() - 20, 0), ix.max() + 20; L[y1:y2, x1:x2] = ndi.convolve(L[y1:y2, x1:x2], ker); Ic = cut(L); Ac = Ic[:, np.abs(w) < 1.6].sum(1); c = out[k][cn + "_control"] = test(Ic, np.maximum(Ac, 1e-9), ok & (Ac > 0), y0, yd)
        print(f"{k} {cn}: tail at a={r['a']:+.2f}+-{r['a_err']:.2f}, b={r['b']:+.2f}+-{r['b_err']:.2f}, {100*r['fraction']:.0f}% of the light; {100*r['share_without_time_asymmetry']:.0f}% of the improvement remains with b=0 | control without delay: a={c['a']:+.2f}, b={c['b']:+.2f}, {100*c['fraction']:.0f}%")
json.dump(out, open(R + "/analysis/meteor/delayed_light_check.json", "w"), indent=1)
