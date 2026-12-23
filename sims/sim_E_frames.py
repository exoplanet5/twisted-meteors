"""Synthetic 1D X frames for each explanation, with the real star field, measured by the same code as the photograph.
real | calm: 2 arcsec zenith seeing | badair: turbulence scaled until the meteor wiggles as observed | shake: 20 Hz sideways camera motion with the
strength history read from the star trails (0.4, 1.1, 1.4 px at 1, 3, 5 s)."""
import sys, json, os, time, numpy as np, sep, pandas as pd
from PIL import Image; from scipy import ndimage as ndi, optimize as op
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist import ARCSEC, atmosphere as A, aoa, camera as cm, wiggle as wg
t0 = time.time(); rng = np.random.default_rng(12); obs = json.load(open(R + "/sims/observed.json"))["1dx"]; SC = 17.2; T = 6.0; dt = 1e-3; elev = obs["elev"]; D = 0.0708
X0, X1, Y0, Y1 = 2700, 3900, 700, 1700; VX, VY = (3170, 3430), (960, 1460)    # simulated field; displayed and measured part of the streak
im = np.asarray(Image.open(R + "/twisted_meteors_images/_44P8490-2.jpg").convert("RGB").crop((X0, Y0, X1, Y1))).astype(float) / 255
lin = np.where(im <= .04045, im / 12.92, ((im + .055) / 1.055) ** 2.4).mean(2); H, W = lin.shape
bk = sep.Background(lin.copy(order="C"), bw=60, bh=60); sky = bk.back(); d = lin - sky; noise = 1.4826 * np.median(abs(d - np.median(d)))
st = sep.extract(d.copy(order="C"), 5 * noise, minarea=5); rid = pd.read_csv(R + "/analysis/meteor/ridge_A_1dx.csv"); rid = rid[(rid.y_px > VY[0] - 90) & (rid.y_px < VY[1])]
near = (np.abs(st["x"] + X0 - np.interp(st["y"] + Y0, rid.y_px, rid.x_px)) < 7) & (st["y"] + Y0 > VY[0] - 100) & (st["y"] + Y0 < VY[1]); st = st[~near]; fl, _, _ = sep.sum_circle(d.copy(order="C"), st["x"], st["y"], 5.0)
pk = np.array([d[int(round(y))][int(round(x))] for x, y in zip(st["x"], st["y"])]); good = (pk > 6 * noise) & (pk < 0.62)      # unsaturated stars for shapes
drift = 5.20 / T * np.array([np.cos(np.radians(-52)), np.sin(np.radians(-52))]); psf = 0.97
ax = np.polyfit(rid.y_px, rid.x_px, 1); yy = np.arange(rid.y_px.min(), rid.y_px.max(), 0.05); rows = np.arange(H); xr = np.interp(rows + Y0, rid.y_px, rid.x_px) - X0; cut = ndi.map_coordinates(d, [np.repeat(rows[:, None], 13, 1), xr[:, None] + np.arange(-6, 7)], order=1)
flux = np.interp(yy, rows + Y0, ndi.gaussian_filter1d(ndi.median_filter(cut.sum(1), 9), 4)).clip(min=0); om = obs["omega_as"] / SC   # px/s
tm = 3.2 + (yy - yy[0]) / om                                                    # the streak falls in the second half of the exposure
def frame(kind):
    n = int(T / dt); t = np.arange(n) * dt; img = np.zeros((H, W)); blur = psf; zen = 2.0; stars = []
    base = A.standard_cases()["Beijing winter 2.0in"]
    if kind == "badair": zen = 2.0 * (obs["rms"] / 1.35) ** 1.2                # same scaling law as sim A
    atm = base.scaled_to_seeing(zen); los = atm.seeing(elev, 550e-9); tilt = np.sqrt(sum(aoa.tilt_variance(D, J, 25.0) for J in atm.slant(elev)[1])) * ARCSEC
    blur = np.sqrt(psf ** 2 + max((los / 2.355) ** 2 - tilt ** 2, 0) / SC ** 2)   # tilt-free part of the seeing disc blurs everything, the meteor too
    amp = lambda tt: np.interp(tt, [1, 3, 5], [0.4, 1.1, 1.4]) if kind == "shake" else 0 * tt; f0 = obs["omega_as"] / obs["period"]; ph = lambda tt: 2 * np.pi * f0 * tt + 0.5 * np.sin(2 * np.pi * 0.9 * tt)
    m = len(st); al, ac = aoa.realise(atm, D, elev, 15.0 / ARCSEC, T, dt, rng, motion_pa_deg=50, n=m)
    for i in range(m): x = st["x"][i] + drift[0] * (t - T / 2) + ac[i] / SC + amp(t) * np.sin(ph(t)); y = st["y"][i] + drift[1] * (t - T / 2) + al[i] / SC; stars.append((x, y, np.full(n, fl[i] / n)))
    dl = (yy[1] - yy[0]) / om; _, mc = aoa.realise(atm, D, elev, obs["omega_as"] / ARCSEC, len(yy) * dl, dl, rng, n=1); xm = np.polyval(ax, yy) - X0 + mc[0] / SC + amp(tm) * np.sin(ph(tm))
    x = np.concatenate([s[0] for s in stars] + [xm]); y = np.concatenate([s[1] for s in stars] + [yy - Y0]); w = np.concatenate([s[2] for s in stars] + [flux * 0.05])
    img = np.minimum(cm.render(x, y, w, (H, W), blur, 3), 1.0 - sky); g = ndi.gaussian_filter(rng.normal(0, 1, (H, W)), 0.55); return img + sky + g / g.std() * noise, dict(zenith_seeing=float(zen), los_seeing=float(los))
def measure(img):
    q = img - sep.Background(img.copy(order="C"), bw=60, bh=60).back(); g = lambda x, a, c, s, b: a * np.exp(-.5 * ((x - c) / s) ** 2) + b; xs = np.arange(-9, 9.01, .5); C, S, F = [], [], []; ys = np.arange(VY[0] - Y0, VY[1] - Y0 - 20)
    for yv in ys:
        c0 = np.polyval(ax, yv + Y0) - X0; r = ndi.map_coordinates(q, [np.full(len(xs), yv, float), c0 + xs], order=1); r = r - np.median(r[abs(xs) > 6])
        try: o, _ = op.curve_fit(g, xs, r, [max(r.max(), 1e-4), xs[np.argmax(np.where(abs(xs) < 5, r, -9))], 1.4, 0], bounds=([0, -7, .5, -1], [9, 7, 9, 1]), maxfev=300)
        except Exception: o = [0, np.nan, np.nan, 0]
        C.append(o[1]); S.append(o[2]); F.append(o[0])
    C, S, F = map(np.array, (C, S, F)); ok = np.isfinite(C) & (F > 4 * noise) & (abs(C) < 6); a = wg.analyse(ys[ok] * SC, C[ok] * SC, 6 * SC); wx, wy = [], []
    for x, y, f in zip(st["x"], st["y"], fl):
        if not (good[(st['x'] == x) & (st['y'] == y)].any() and 12 < x < W - 12 and 12 < y < H - 12): continue
        i, j = int(round(y)), int(round(x)); c = q[i - 9:i + 10, j - 9:j + 10]; u = np.arange(-9, 10)
        for P, L in ((c.sum(0), wx), (c.sum(1), wy)):
            try: o, _ = op.curve_fit(g, u, P, [P.max(), 0, 1.8, 0], maxfev=300); L.append(abs(o[2]))
            except Exception: pass
    return dict(wiggle_rms_as=float(a["rms"][0]), regularity=float(a["R2"][0]), period_arcmin=float(a["period"][0] / 60), streak_fwhm_as=float(np.median(S[ok]) * 2.355 * SC), star_h_px=float(np.median(wx)), star_v_px=float(np.median(wy)), rows_used=float(ok.mean()))
res = {}; lo, hi = np.median(lin) - 3 * noise, np.median(lin) + 45 * noise
for k in ("real", "calm", "badair", "shake"):
    img, meta = (lin, {}) if k == "real" else frame(k); res[k] = dict(meta, **measure(img)); v = np.clip((np.rot90(img[VY[0] - Y0:VY[1] - Y0, VX[0] - X0:VX[1] - X0]) - lo) / (hi - lo), 0, 1) ** 0.6; v = ndi.zoom(v, 3, order=3).clip(0, 1); Image.fromarray((v * 255).astype(np.uint8)).save(R + f"/report/assets/frame_{k}.png", optimize=True)
    q = res[k]; print(f"{k:7s} " + (f"zenith seeing {q['zenith_seeing']:.0f}\" " if meta else "photograph       ") + f"wiggle {q['wiggle_rms_as']:.1f}\" rms, regularity {q['regularity']:.2f}, period {q['period_arcmin']:.1f}', streak FWHM {q['streak_fwhm_as']:.0f}\", stars horizontal/vertical {q['star_h_px']:.2f}/{q['star_v_px']:.2f} px, rows {q['rows_used']:.2f}")
json.dump(res, open(R + "/sims/sim_E.json", "w"), indent=1); print(len(st), "stars,", int(good.sum()), "used for shapes, peak percentiles", np.round(np.percentile(pk, [10, 50, 90]), 3), "noise", round(float(noise), 4), f"{time.time()-t0:.1f}s")
