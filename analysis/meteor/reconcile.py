#!/usr/bin/env python
"""reconcile.py - one ridge per streak from methods A and B, moved to the time domain, and tests of its regularity.

    reconcile.py merge              ridge_{6194,4861,1dx,spiral}.csv and the comparison of A and B             (seconds)
    reconcile.py check pixels|blur  independent estimator C on the pixels | blur test on synthetic streaks     (30 s | 60 s)
    reconcile.py fit KEY            likelihood of sinusoid, resonator, random tilt; period, amplitude, Q       (7 - 65 s per streak)
    reconcile.py robust KEY         the same with other samples, half the noise, and B or C alone              (2 - 25 s)
    reconcile.py along KEY          does the period follow the angular rate along the streak?                  (5 - 30 s)
    reconcile.py mc KEY             Monte Carlo of random tilt: periodogram peak, likelihood-ratio bootstrap   (25 s)
    reconcile.py tests              equal temporal frequency against equal angular period                      (10 s)
    reconcile.py summary            reconciled_summary.json                                                    (seconds)
    reconcile.py plot               figures/diag_ridges.png                                                    (seconds)
    reconcile.py all                everything in this order, one process                                      (about 9 min)

KEY = 6194 4861 1dx spiral; without it all four are done.  Partial results go to $RECON_WORK and can always be rebuilt from the files of
this project.  Interpreter: ~/.venvs/astro313/bin/python, OMP_NUM_THREADS=2.  The images are only read.

Conventions
  axis      straight line between the first and last visible point of timeaxis_<key>.csv; l = px along it, w = px across it,
            w > 0 towards n = (-u_y, u_x), u = direction of flight, x right, y down (as in methods A and B)
  s, t      arcsec along the streak in star coordinates and nominal seconds, both 0 at the first visible point of timeaxis_<key>.csv
  offsets   arcsec across the streak, local plate scale of timeaxis_<key>.csv; a quadratic (fitted together with the wave) is removed
  models    Gaussian processes on samples 3-4 px apart, with the measured noise and a quadratic trend:
            random tilt   power f^(-2/3) below and f^(-11/3) above a free knee
            resonator     damped oscillator driven by white noise (frequency f, quality factor Q)
            sinusoid      constant period; constant, growing or decaying amplitude
Nothing here is tuned to a cause of the wave.
"""
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.dont_write_bytecode = True
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from scipy.optimize import least_squares, minimize    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_SCRATCH = "/private/tmp/claude-502/s/779143648897/scratchpad/R1"
WORK = os.environ.get("RECON_WORK", os.path.join(_SCRATCH, "out") if os.path.isdir(_SCRATCH) else os.path.join(tempfile.gettempdir(), "twist_reconcile"))
OUT = os.environ.get("RECON_OUT", HERE)
FIG = os.environ.get("RECON_FIG", os.path.join(ROOT, "figures", "diag_ridges.png"))
KEYS = ("6194", "4861", "1dx", "spiral")
PAIRS = (("6194", "4861"), ("1dx", "spiral"))         # same camera and lens, similar elevation
ARC = 206264.806

SYS_A = {"6194": .04, "4861": .12, "1dx": .03, "spiral": .03}      # px, floor inside the errors of method A (ridge_A.py)
P_GUESS = {"6194": 2085., "4861": 575., "1dx": 752., "spiral": 630.}   # arcsec, only a start value
STEP = {"6194": 4, "4861": 3, "1dx": 4, "spiral": 4}              # px between the samples used in the likelihoods
NOISE_CORR_PX = 4.2      # noise of method B is band limited (4 px knots): autocorrelation ~ sinc(lag / 4.2 px) in its 48-300 straight test streaks


def save(name, obj):
    os.makedirs(WORK, exist_ok=True)
    f = lambda x: x.tolist() if isinstance(x, np.ndarray) else (float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else bool(x) if isinstance(x, np.bool_) else str(x))
    with open(os.path.join(WORK, name + ".json"), "w") as fh:
        json.dump(obj, fh, default=f)


def cached(name):
    with open(os.path.join(WORK, name + ".json")) as fh:
        return json.load(fh)


# =============================================================================================== 1  the two ridges
def tables(k):
    """ridge A (measured steps only), ridge B, time axis, all on the straight axis of the time-axis file"""
    A, B, T = (pd.read_csv(os.path.join(HERE, f"{n}_{k}.csv")) for n in ("ridge_A", "ridge_B", "timeaxis"))
    p0, p1 = T[["x_px", "y_px"]].values[[0, -1]]
    u = (p1 - p0) / np.hypot(*(p1 - p0))
    n = np.array([-u[1], u[0]])
    for R in (A, B):
        d = R[["x_px", "y_px"]].values - p0
        R["l"], R["w"] = d @ u, d @ n
    return A[np.isfinite(A.l)].reset_index(drop=True), B, T, p0, u, n


def on_axis(T, l):
    """s [arcsec], t [s], arcsec per px across, at the axis positions l [px]"""
    return tuple(np.interp(l, T.l_px, T[c]) for c in ("s_arcsec", "t_s", "scale_across_arcsec_per_px"))


def sinfit(s, y, e, P0, floor=5., span=.25):
    """Best sinusoid of constant period + quadratic; weights 1/(e^2 + floor^2) keep the bright part from ruling the fit."""
    q = 1 / np.sqrt(e ** 2 + floor ** 2)
    x = (s - s.mean()) / np.ptp(s)
    base = np.c_[np.ones_like(x), x, x * x]

    def solve(f):
        M = np.c_[base, np.cos(2 * np.pi * f * s), np.sin(2 * np.pi * f * s)]
        c = np.linalg.lstsq(M * q[:, None], y * q, rcond=None)[0]
        return c, (((y - M @ c) * q) ** 2).sum()
    f0 = 1 / P0
    for sp in (span, span / 25, span / 600):
        fr = np.linspace(f0 * (1 - sp), f0 * (1 + sp), 101)
        f0 = fr[int(np.argmin([solve(f)[1] for f in fr]))]
    c, chi = solve(f0)
    trend = base @ c[:3]
    c0 = np.linalg.lstsq(base * q[:, None], y * q, rcond=None)[0]
    chi0 = (((y - base @ c0) * q) ** 2).sum()
    return dict(P=1 / f0, A=float(np.hypot(c[3], c[4])), R2=1 - chi / chi0, trend=trend,
                rms=float(np.sqrt(np.average((y - trend) ** 2, weights=q ** 2))), phase=float(np.arctan2(-c[4], c[3])))


def local_fit(x, y, e, rho, grid, h=1.5):
    """Local quadratic (Gaussian kernel, sigma h px) of the independent steps of method A; error includes their autocorrelation rho."""
    v = np.full(len(grid), np.nan)
    s = v.copy()
    r = np.r_[1., rho, 0.]
    for i, g in enumerate(grid):
        d = x - g
        q = np.abs(d) < 3.2 * h
        if q.sum() < 5 or np.abs(d[q]).min() > .6 or (d[q] <= 0).sum() < 2 or (d[q] >= 0).sum() < 2:
            continue
        w = np.exp(-.5 * (d[q] / h) ** 2) / (e[q] ** 2 + .5)
        M = np.vander(d[q], 3)
        H = (np.linalg.pinv(M.T @ (M * w[:, None])) @ (M * w[:, None]).T)[-1]
        lag = np.minimum(np.abs(np.round(x[q][:, None] - x[q][None])).astype(int), len(r) - 1)
        v[i], s[i] = H @ y[q], np.sqrt(max((H * e[q]) @ r[lag] @ (H * e[q]), 0))
    return v, s


def kernel_mean(x, v, sg):
    ok = np.isfinite(v)
    K = np.exp(-.5 * ((x[:, None] - x[ok][None]) / sg) ** 2)
    return K @ v[ok] / K.sum(1)


def merge(k):
    """One ridge from A and B on a 1 px grid.  A is first freed of outliers, of its blur along the track and of its constant offset."""
    A, B, T, p0, u, n = tables(k)
    J = json.load(open(os.path.join(HERE, "ridge_A_summary.json")))[k]
    sA, _, xA = on_axis(T, A.l.values)
    sB, _, xB = on_axis(T, B.l.values)
    yA, yB, eA, eB = A.w.values * xA, B.w.values * xB, A.off_err_arcsec.values, B.off_err_arcsec.values
    # outliers of A: more than 4 sigma from the median of the nine nearest steps
    med = np.array([np.median(yA[max(0, i - 4):i + 5]) for i in range(len(yA))])
    good = np.abs(yA - med) < 4 * np.hypot(eA, 2.5)
    fA, fB = sinfit(sA[good], yA[good], eA[good], P_GUESS[k]), sinfit(sB, yB, eB, P_GUESS[k])
    # blur along the track: cross-profile fits see the wave smeared by the PSF (sigma = measured line width); checked in check_blur()
    P_px = fB["P"] / np.average(T.scale_along_arcsec_per_px)
    width = float(np.nanmedian(A.sigma_px))
    gain = float(np.exp(-.5 * (2 * np.pi / P_px * width) ** 2))
    yc = fA["trend"] + (yA[good] - fA["trend"]) / gain
    g = np.arange(np.ceil(min(A.l.min(), B.l.min())), np.floor(max(A.l.max(), B.l.max())) + 1)
    s, t, sc = on_axis(T, g)
    floor = SYS_A[k] * np.median(sc)
    a, ea = local_fit(A.l.values[good], yc, np.sqrt(np.maximum(eA[good] ** 2 - floor ** 2, .01)), np.array(J["errors"]["error_autocorrelation_lag1_4"]), g)
    ea = np.hypot(ea, floor)
    b, eb = (np.interp(g, B.l, v, left=np.nan, right=np.nan) for v in (B.w.values, eB))
    b = b * sc
    both = np.isfinite(a) & np.isfinite(b)
    wt = 1 / (ea ** 2 + eb ** 2)
    shift = np.average((a - b)[both], weights=wt[both])
    d = a - shift - b
    rms = np.sqrt(np.average(d[both] ** 2, weights=wt[both]))
    wa = np.where(np.isfinite(a), 1 / (ea ** 2 + rms ** 2 / 2), 0.)
    wb = np.where(np.isfinite(b), 1 / (eb ** 2 + rms ** 2 / 2), 0.)
    keep = wa + wb > 0
    W = np.maximum(wa + wb, 1e-30)
    y = (np.nan_to_num(a - shift) * wa + np.nan_to_num(b) * wb) / W
    # A and B use the same pixels, so averaging does not reduce the noise; half their local difference is added
    es = (np.nan_to_num(ea) * wa + np.nan_to_num(eb) * wb) / W
    e = np.hypot(es, np.where(both, np.sqrt(kernel_mean(g, np.where(both, (d / 2) ** 2, np.nan), 4.)), rms))
    # flux and line width in the units of method A (linear-light luminance x px per px of length; Gaussian sigma of the observed profile)
    lA = A.l.values
    fl, _ = local_fit(lA, A.flux.values, np.full(len(A), 1.), np.zeros(1), g)
    wd, _ = local_fit(lA, A.sigma_px.values, np.full(len(A), 1.), np.zeros(1), g)
    fb, sb = np.interp(g, B.l, B.flux, left=np.nan, right=np.nan), np.interp(g, B.l, B.sigma_px, left=np.nan, right=np.nan)
    fl = np.where(np.isfinite(fl) & (fl > 0), fl, fb * np.nanmedian(fl / fb))
    wd = np.where(np.isfinite(wd), wd, sb * np.nanmedian(wd / sb))
    q = keep
    f = sinfit(s[q], y[q], e[q], P_GUESS[k])
    R = pd.DataFrame(dict(s_arcsec=s[q], t_s=t[q], off_arcsec=y[q] - f["trend"], off_err_arcsec=e[q], flux=fl[q], sigma_px=wd[q],
                          x_px=(p0[0] + g * u[0] + y / sc * n[0])[q], y_px=(p0[1] + g * u[1] + y / sc * n[1])[q]))
    return dict(R=R, A=A, B=B, T=T, l=g[q], y=y[q], e=e[q], a=(a - shift)[q], b=b[q], ea=ea[q], eb=eb[q], both=both[q], trend=f["trend"], good=good,
                gain=gain, shift=shift, rms=rms, yA=yA, yB=yB, eA=eA, eB=eB, sA=sA, sB=sB, fit=f, fitA=fA, fitB=fB)


def cmd_merge():
    res = {}
    for k in KEYS:
        M = merge(k)
        R, A, B, T, both = M["R"], M["A"], M["B"], M["T"], M["both"]
        write_csv(R, os.path.join(OUT, f"ridge_{k}.csv"))
        g = M["good"]
        lA = A.l.values
        m = g & (lA >= B.l.min()) & (lA <= B.l.max())
        bi = np.interp(lA[m], B.l, B.w) * on_axis(T, lA[m])[2]
        raw = M["yA"][m] - bi
        eq = np.hypot(M["eA"][m], np.interp(lA[m], B.l, B.off_err_arcsec))
        fa, fb = sinfit(M["sA"][m], M["yA"][m], M["eA"][m], P_GUESS[k]), sinfit(M["sA"][m], bi, M["eA"][m], P_GUESS[k])
        own = np.polyfit(lA, A.s_arcsec, 1)[0] / np.polyfit(lA, M["sA"], 1)[0]
        ownB = np.polyfit(B.l, B.s_arcsec, 1)[0] / np.polyfit(B.l, M["sB"], 1)[0]
        d = (M["a"] - M["b"])[both]
        z = (raw - np.median(raw)) / eq
        res[k] = dict(
            rows_merged=len(R), rows_both=int(both.sum()), rows_only_A=int((~np.isfinite(M["b"])).sum()), rows_only_B=int((~np.isfinite(M["a"])).sum()),
            outliers_removed_from_A=[round(float(v), 0) for v in lA[~g]],
            single_steps=dict(n=int(m.sum()), corr=np.corrcoef(M["yA"][m], bi)[0, 1], mean_diff_arcsec=raw.mean(), rms_diff_arcsec=raw.std(),
                              rms_diff_over_quoted_errors=np.sqrt(np.mean(z ** 2)), n_beyond_2p5_sigma=int((abs(z) > 2.5).sum()),
                              l_px_beyond_2p5_sigma=[round(float(v)) for v in lA[m][abs(z) > 2.5]]),
            after_smoothing_A_to_the_resolution_of_B=dict(corr=np.corrcoef(M["a"][both], M["b"][both])[0, 1], rms_diff_arcsec=d.std(), rms_diff_px=d.std() / np.median(T.scale_across_arcsec_per_px)),
            A_amplitude_factor_lost_to_blur=M["gain"],
            arcsec_scale_of_A_over_time_axis=own, arcsec_scale_of_B_over_time_axis=ownB,
            own_rows=dict(A=dict(amp=M["fitA"]["A"], P=M["fitA"]["P"], rms=M["fitA"]["rms"]), B=dict(amp=M["fitB"]["A"], P=M["fitB"]["P"], rms=M["fitB"]["rms"])),
            common_rows=dict(A=dict(amp=fa["A"], amp_corrected=fa["A"] / M["gain"], P=fa["P"]), B=dict(amp=fb["A"], P=fb["P"]), phase_diff_deg=np.degrees(np.angle(np.exp(1j * (fa["phase"] - fb["phase"]))))),
            merged=dict(amp=M["fit"]["A"], P=M["fit"]["P"], rms=M["fit"]["rms"], R2=M["fit"]["R2"], median_err=np.median(M["e"])))
        r = res[k]
        print(k, "rows %d (both %d, only A %d, only B %d), outliers of A at l =" % (len(R), both.sum(), r["rows_only_A"], r["rows_only_B"]), r["outliers_removed_from_A"])
        print("   single steps: corr %.3f, rms %.2f arcsec (%.2f of the quoted errors) | smoothed: corr %.4f, rms %.2f | blur factor of A %.3f" % (
            r["single_steps"]["corr"], raw.std(), r["single_steps"]["rms_diff_over_quoted_errors"], r["after_smoothing_A_to_the_resolution_of_B"]["corr"], d.std(), M["gain"]))
        print("   own rows A %.2f / %.1f, B %.2f / %.1f | common rows A %.2f (corrected %.2f) / %.1f, B %.2f / %.1f | merged %.2f / %.1f, rms %.2f, R2 %.3f, median err %.2f" % (
            M["fitA"]["A"], M["fitA"]["P"], M["fitB"]["A"], M["fitB"]["P"], fa["A"], fa["A"] / M["gain"], fa["P"], fb["A"], fb["P"], M["fit"]["A"], M["fit"]["P"], M["fit"]["rms"], M["fit"]["R2"], np.median(M["e"])))
    save("merge", res)


def write_csv(R, path):
    fm = ("%.2f", "%.6f", "%.3f", "%.3f", "%.5g", "%.3f", "%.3f", "%.3f")
    with open(path, "w") as fh:
        fh.write(",".join(R.columns) + "\n")
        for row in R.values:
            fh.write(",".join(f % v for f, v in zip(fm, row)) + "\n")


# =============================================================================================== 2  checks on the pixels
FILES = {"6194": "IMG_6194.JPG", "4861": "IMG_4861_left_edge_nearly_undetectable.JPG", "1dx": "_44P8490-2.jpg", "spiral": "spiral_meteor.jpg"}
LUM = np.array([.2126, .7152, .0722])
WIDTH = {"6194": .8, "4861": 1.0, "1dx": 1.4, "spiral": 1.4}


def luminance(k, tone="lin"):
    from PIL import Image
    r = np.asarray(Image.open(os.path.join(ROOT, "twisted_meteors_images", FILES[k])).convert("RGB")).astype(float) / 255
    return (np.where(r <= .04045, r / 12.92, ((r + .055) / 1.055) ** 2.4) if tone == "lin" else r) @ LUM


def method_c(I, tab, width, prior=None, hl=2.5, hw=5.0):
    """Third estimator, sharing no code with A or B: robust 2-D fit of a short straight line piece (Gaussian profile, slope free) in windows
    of 5 px along x 10 px across, started at three places across the streak."""
    _, B, T, p0, u, n = tab
    H, W = I.shape
    end = p0 + u * T.l_px.iloc[-1]
    lo, hi = np.maximum(np.minimum(p0, end) - 25, 0).astype(int), np.minimum(np.maximum(p0, end) + 25, [W - 1, H - 1]).astype(int)
    Y, X = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    V = I[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    S, N = (X - p0[0]) * u[0] + (Y - p0[1]) * u[1], (X - p0[0]) * n[0] + (Y - p0[1]) * n[1]
    g = np.arange(np.nanmin(B.l) - 3, np.nanmax(B.l) + 8)
    w0 = np.interp(g, B.l, B.w) if prior is None else prior(g)
    out = []
    for lc, wc in zip(g, w0):
        m = (abs(S - lc) < hl) & (abs(N - wc) < hw + 6)
        s, t, v = S[m] - lc, N[m] - wc, V[m]
        far = abs(t) > hw
        b = np.median(v[far])
        sd = max(1.4826 * np.median(abs(v[far] - b)), 1.2 * np.mean(abs(v[far] - b)), 3e-4)
        s, t, v = s[~far], t[~far], v[~far]
        res = lambda p: np.r_[(p[0] * np.exp(-.5 * ((t - p[1] - p[2] * s) / p[3]) ** 2) + p[4] + p[5] * t - v) / np.hypot(sd, .04 * np.maximum(v - b, 0)), p[2] / .25, (p[3] - width) / .25]
        best = min((least_squares(res, [max(v.max() - b, 1e-4), c, 0, width, b, 0], bounds=([0, -3, -1, .4, -1, -1], [9, 3, 1, 3, 2, 1]), x_scale=[.05, .5, .2, .3, .01, .01], loss="soft_l1", f_scale=2.) for c in (-1., 0., 1.)), key=lambda q: q.cost)
        C = np.linalg.pinv(best.jac.T @ best.jac)
        out.append((lc, wc + best.x[1], np.sqrt(C[1, 1] * max(2 * best.cost / max(len(v) - 6, 1), 1)), best.x[0], best.x[3]))
    return pd.DataFrame(out, columns=["l", "w", "ew", "amp", "sig"])


def cmd_check_pixels():
    res = {}
    for k in KEYS:
        tab = tables(k)
        A, B, T = tab[:3]
        C = {tone: method_c(luminance(k, tone), tab, WIDTH[k]) for tone in ("lin", "raw")}
        C["lin"].to_csv(os.path.join(WORK, f"C_{k}.csv"), index=False)
        c = C["lin"]
        s, _, sc = on_axis(T, c.l.values)
        good = merge(k)["good"]
        lA, wA = A.l.values[good], A.w.values[good]
        b, a = np.interp(c.l, B.l, B.w, left=np.nan, right=np.nan), np.interp(c.l, lA, wA)
        near = np.array([np.min(abs(lA - q)) for q in c.l]) < .6
        g = np.isfinite(b) & (c.ew * sc < 15)
        i = np.array([np.argmin(abs(c.l.values - q)) for q in lA])
        i = i[(lA >= B.l.min()) & (lA <= B.l.max())]              # rows of A, for a like-for-like amplitude
        fc = {t_: sinfit(s[i], C[t_].w.values[i] * sc[i], np.full(len(i), 2.), P_GUESS[k]) for t_ in C}
        res[k] = dict(C_minus_B=dict(corr=np.corrcoef(c.w[g], b[g])[0, 1], rms_arcsec=np.std(((c.w - b) * sc)[g])), C_minus_A=dict(corr=np.corrcoef(c.w[near & g], a[near & g])[0, 1], rms_arcsec=np.std(((c.w - a) * sc)[near & g])),
                      amp_linear_light=fc["lin"]["A"], amp_srgb_values=fc["raw"]["A"], P_linear_light=fc["lin"]["P"], P_srgb_values=fc["raw"]["P"], ridge_change_rms_arcsec=np.std((C["raw"].w - c.w).values[g] * sc[g]))
        res[k]["pixel_grid"] = beats(k, T)
        print(k, json.dumps(tidy(res[k])))
    save("check_pixels", res)


def beats(k, T):
    """Beats of the streak with the pixel grid (1 px) and the colour mosaic (2 px): lowest order within half a resolution element of the wave, and
    the amplitudes the ridge has at the fundamental and the lower harmonics of that beat (they should dominate if the beat made the wave)."""
    from math import gcd
    R = ridge(k)
    l = np.interp(R.s_arcsec, T.s_arcsec, T.l_px)
    u = np.array([np.polyfit(l, R.x_px, 1)[0], np.polyfit(l, R.y_px, 1)[0]])
    u = u / np.hypot(*u) / 2
    P = cached("merge")[k]["merged"]["P"] / (np.ptp(R.s_arcsec) / np.ptp(l))
    near = [(abs(a) + b, a, b) for a in range(-12, 13) for b in range(0, 13) if (b > 0 or a > 0) and abs(abs(a * u[0] + b * u[1]) - 1 / P) * np.ptp(l) < .5]
    if not near:
        return dict(wave_px=P, nearest_beat="none up to order 12 per axis within half a resolution element")
    o, a, b = min(near)
    g = gcd(abs(a), b)
    P1 = 1 / abs(a / g * u[0] + b / g * u[1])
    x, q = (l - l.mean()) / np.ptp(l), 1 / np.hypot(R.off_err_arcsec, 5).values
    Ps = [P1 / i for i in range(1, g)] + [P]
    X = np.stack([np.ones_like(x), x, x * x] + [f(2 * np.pi * l / p_) for p_ in Ps for f in (np.cos, np.sin)], 1)
    c = np.linalg.lstsq(X * q[:, None], R.off_arcsec.values * q, rcond=None)[0][3:]
    return dict(wave_px=P, nearest_beat=f"order {o}: ({a},{b}) of the colour mosaic", beat_px=P1 / g, beat_is_harmonic=g, fundamental_px=P1, amp_arcsec_at_fundamental_and_lower_harmonics=[round(float(np.hypot(*c[2 * i:2 * i + 2])), 2) for i in range(g - 1)], amp_arcsec_of_the_wave=np.hypot(*c[-2:]))


def render(shape, p0, u, n, L, wave, flux, sig, ds=.2):
    """noise-free streak: round Gaussian PSF, integrated over the pixels, carried along the line p0 + s u + wave(s) n"""
    from scipy.special import erf
    img, q, r = np.zeros(shape), 1 / (np.sqrt(2) * sig), int(np.ceil(5 * sig)) + 1
    s = np.arange(0, L, ds) + ds / 2
    d = wave(s)
    for x, y in zip(p0[0] + s * u[0] + d * n[0], p0[1] + s * u[1] + d * n[1]):
        i, j = int(round(x)), int(round(y))
        a, b = np.arange(i - r, i + r + 1), np.arange(j - r, j + r + 1)
        gx, gy = (.5 * (erf((v + .5 - c) * q) - erf((v - .5 - c) * q)) for v, c in ((a, x), (b, y)))
        img[j - r:j + r + 1, i - r:i + r + 1] += flux * ds * np.outer(gy, gx)
    return img


def cmd_check_blur():
    """How much of a known wave do the profile fits of A (its own code) and of C return?  Same place, angle, width, flux as the real streak."""
    sys.path.insert(0, HERE)
    import ridge_A as RA
    rng, res = np.random.default_rng(0), {}
    for k in KEYS:
        tab = tables(k)
        A, _, T, p0, u, n = tab
        M = cached("merge")[k]
        amp, P = M["merged"]["amp"] / T.scale_across_arcsec_per_px.mean(), M["merged"]["P"] / T.scale_along_arcsec_per_px.mean()
        width, flux = float(np.nanmedian(A.sigma_px)), float(np.nanmedian(A.flux))
        shape = RA.rawimg(k).shape[:2]
        gA, gC = [], []
        for ph in (0., 2.1):
            wave = lambda s: amp * np.cos(2 * np.pi * s / P + ph)
            a, b = (np.array(q, float) for q in RA.ENDS[k])
            LA = np.hypot(*(b - a))
            ua = (b - a) / LA
            na = np.array([-ua[1], ua[0]])

            def recovered(l, w):
                D = np.c_[np.ones_like(l), l, l * l, np.cos(2 * np.pi * l / P), np.sin(2 * np.pi * l / P)]
                return float(np.hypot(*np.linalg.lstsq(D / D.max(0), w, rcond=None)[0][3:] / D.max(0)[3:]) / amp)
            m = render(shape, a, ua, na, LA, wave, flux, np.sqrt(width ** 2 - 1 / 12))
            lin = m[..., None] + .03 + rng.normal(0, 2e-4, shape + (3,))
            raw = (np.where(lin <= .0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - .055) * 255).round().clip(0, 255).astype(np.uint8)
            f, pl, mk, Sg, c0 = RA.fit_streak(k, raw=raw, mask_stars=False)
            r = RA.extract(f, pl, mk, Sg, c0, "L")["L"]
            ok = RA.good(r) & (Sg > 8) & (Sg < f.L - 8)
            gA.append(recovered(Sg[ok].astype(float), r["c"][ok]))
            L = T.l_px.iloc[-1]
            m = render(shape, p0, u, n, L, wave, flux, np.sqrt(width ** 2 - 1 / 12)) + .03 + rng.normal(0, 3e-4, shape)
            C = method_c(m, tab, WIDTH[k], prior=lambda g: 0 * g + rng.normal(0, .1, len(g)))
            j = (C.l > 12) & (C.l < L - 12)
            gC.append(recovered(C.l[j].values, C.w[j].values))
        res[k] = dict(line_width_px=width, period_px=P, A=np.mean(gA), C=np.mean(gC), formula_A=np.exp(-.5 * (2 * np.pi / P * width) ** 2), formula_C=np.exp(-.5 * (2 * np.pi / P * width) ** 2) * np.sinc(5 / P))
        print(k, {q: round(float(v), 3) for q, v in res[k].items()})
    save("check_blur", res)


# =============================================================================================== 3  likelihoods
def _broken_power_table(a=-2 / 3, b=-11 / 3, n=6000):
    """autocovariance of S(q) = q^a (q < 1), q^b (q > 1), normalised to 1 at lag 0, against x = knee x lag"""
    p, m = 1 / (a + 1), 1 / (-b - 1)
    z = (np.arange(n) + .5) / n
    x = np.r_[np.linspace(0, 8, 3201), np.geomspace(8.01, 400, 3000)]
    c = np.empty(len(x))
    for i in range(0, len(x), 400):
        w = 2 * np.pi * x[i:i + 400, None]
        c[i:i + 400] = p * np.cos(w * z ** p).mean(1) + m * np.cos(w * z ** -m).mean(1)
    return x, c / (p + m)


_TAB = _broken_power_table()


def c_tilt(x):
    """random image motion behind an aperture: one-axis tilt spectrum, power f^(-2/3) below and f^(-11/3) above the knee; x = knee x lag"""
    return np.interp(np.abs(x), *_TAB)


def c_res(x, Q):
    """damped oscillator driven by white noise: x = f0 x lag, Q = quality factor (f0 / full width of the power peak)"""
    w = 2 * np.pi * np.abs(x)
    if Q > .5:
        h = np.sqrt(1 - 1 / (4 * Q * Q))
        return np.exp(-w / (2 * Q)) * (np.cos(h * w) + np.sin(h * w) / (2 * h * Q))
    h = np.sqrt(max(1 / (4 * Q * Q) - 1, 1e-12))
    return np.exp(-w / (2 * Q)) * (np.cosh(h * w) + np.sinh(h * w) / (2 * h * Q))


class Data:
    """thinned samples of one ridge: x = coordinate of the process [s], y [arcsec], N = noise covariance"""
    def __init__(d, x, s, y, e, l=None):
        d.x, d.s, d.y, d.e = (np.asarray(v, float) for v in (x, s, y, e))
        d.n, d.l = len(d.y), l
        d.D, d.L, d.xm = np.abs(d.x[:, None] - d.x[None]), np.ptp(d.x), d.x.mean()
        v = (d.s - d.s.mean()) / np.ptp(d.s) * 2
        d.T = np.c_[np.ones(d.n), v, v * v]
        c = np.eye(d.n)
        if l is not None and np.median(np.diff(l)) < 4:
            c = np.sinc((l[:, None] - l[None]) / NOISE_CORR_PX)
        d.N = c * np.outer(d.e, d.e)
        d.sd = np.std(d.y - d.T @ np.linalg.lstsq(d.T, d.y, rcond=None)[0])

    def at(d, x):
        q = object.__new__(Data)
        q.__dict__.update(d.__dict__)
        q.x = np.asarray(x, float)
        q.D, q.L, q.xm = np.abs(q.x[:, None] - q.x[None]), np.ptp(q.x), q.x.mean()
        return q


def ridge(k):
    return pd.read_csv(os.path.join(OUT, f"ridge_{k}.csv"))


def data(k, phase=0, noise=1.):
    """samples every STEP px of the merged ridge; process coordinate = nominal time"""
    R, T = ridge(k), pd.read_csv(os.path.join(HERE, f"timeaxis_{k}.csv"))
    i = np.arange(phase, len(R), STEP[k])
    R = R.iloc[i]
    l = np.interp(R.s_arcsec, T.s_arcsec, T.l_px)
    return Data(R.t_s, R.s_arcsec, R.off_arcsec, noise * R.off_err_arcsec, l), T


def coordinate(T, l, law):
    """process coordinate in 'seconds at the mean rate of the ridge' for a period that follows
    'time': the angular rate (equal temporal frequency), 'angle': nothing (equal angular period), 'layer': sin(elevation) (fixed size at a fixed height)"""
    lg, s, w = T.l_px.values, T.s_arcsec.values, T.omega_arcsec_per_s.values
    q = {"time": w, "angle": np.ones_like(w), "layer": np.sin(np.radians(T.alt_apparent_deg.values))}[law]
    x = np.r_[0, np.cumsum(.5 * (1 / q[1:] + 1 / q[:-1]) * np.diff(s))]
    x, t = np.interp(l, lg, x), np.interp(l, lg, T.t_s.values)
    return (x - x[0]) * (t[-1] - t[0]) / (x[-1] - x[0])


# model: free scale parameters (all natural logs, except g = ln(amplitude at the end / at the start)); + 3 trend terms, + 2 for a sinusoid
PARS = {"tilt": ("jit", "sd", "knee"), "res": ("jit", "sd", "f", "Q"), "res+tilt": ("jit", "sd", "f", "Q", "sdt", "knee"),
        "sin": ("jit", "f"), "sinenv": ("jit", "f", "g"), "sin+tilt": ("jit", "f", "sdt", "knee"), "sinenv+tilt": ("jit", "f", "g", "sdt", "knee")}


def n_par(model):
    return len(PARS[model]) + 3 + 2 * ("sin" in model)


def lnlike(d, model, p, full=False):
    q = dict(zip(PARS[model], p))
    V = d.N + np.eye(d.n) * np.exp(2 * q["jit"])
    X = d.T
    if model == "tilt":
        V = V + np.exp(2 * q["sd"]) * c_tilt(np.exp(q["knee"]) * d.D)
    if "res" in model:
        V = V + np.exp(2 * q["sd"]) * c_res(np.exp(q["f"]) * d.D, np.exp(q["Q"]))
    if "+tilt" in model:
        V = V + np.exp(2 * q["sdt"]) * c_tilt(np.exp(q["knee"]) * d.D)
    if "sin" in model:
        env = np.exp(np.clip(q.get("g", 0.) * (d.x - d.xm) / d.L, -5, 5))
        a = 2 * np.pi * np.exp(q["f"]) * (d.x - d.xm)
        X = np.c_[X, env * np.cos(a), env * np.sin(a)]
    try:
        L = np.linalg.cholesky(V)
    except np.linalg.LinAlgError:
        return (-1e9, None, X, V) if full else -1e9
    a = np.linalg.solve(L, np.c_[X, d.y])
    Q, R = np.linalg.qr(a[:, :-1])
    r = a[:, -1] - Q @ (Q.T @ a[:, -1])
    v = -np.log(np.diag(L)).sum() - .5 * r @ r - .5 * d.n * np.log(2 * np.pi)
    if full:
        return v, np.linalg.solve(R, Q.T @ a[:, -1]), X, V
    return v


def penalty(d, model, p, f0):
    """keeps the search inside sensible limits; zero around every solution reported here"""
    q = dict(zip(PARS[model], p))
    s, em, lf = np.log(d.sd), np.log(max(np.median(d.e) * .5, 1e-3)), np.log(f0)
    out = .5 * max(0, em - 3 - q["jit"]) ** 2
    if "f" in q:
        lim, k = (.15, 1e5) if "sin" in model else ((.25, 1e3) if model == "res+tilt" else (1.2, 1e2))
        out += .5 * max(0, abs(q["f"] - lf) - lim) ** 2 * k
    if "Q" in q:
        out += .5 * max(0, q["Q"] - np.log(1e4)) ** 2 + .5 * max(0, np.log(.3) - q["Q"]) ** 2 * 50
    if "sd" in q:
        out += .5 * max(0, q["sd"] - s - 3) ** 2 * 20
    if "sdt" in q:
        out += .5 * max(0, q["sdt"] - s - 2) ** 2 * 20 + .5 * max(0, em - 3 - q["sdt"]) ** 2
    if "knee" in q:
        out += .5 * max(0, abs(q["knee"] - lf) - (4 if model == "tilt" else 3)) ** 2 * 100
    return out


def starts(d, model, f0):
    s, em, lf = np.log(d.sd), np.log(max(np.median(d.e) * .5, 1e-3)), np.log(f0)
    return {"tilt": [[em, s, lf + q] for q in (-1., -.3, .4, 1.)],
            "res": [[em, s, lf, np.log(q)] for q in (1., 4., 15., 60.)],
            "res+tilt": [[em, s, lf, np.log(q), s - 1, lf + g] for q, g in ((10., -.5), (100., .3))],
            "sin": [[em + 1, lf]], "sinenv": [[em + 1, lf, g] for g in (0., .7)],
            "sin+tilt": [[em, lf, s - 1, lf + g] for g in (-1., 0., 1.)],
            "sinenv+tilt": [[em, lf, g, s - 1, lf + q] for g in (-.4, .7) for q in (-.5, .5)]}[model]


def climb(fun, p0, size, tol=2e-3, maxiter=1500):
    p0 = np.asarray(p0, float)
    simplex = np.vstack([p0, p0 + np.diag(size)])
    return minimize(fun, p0, method="Nelder-Mead", options=dict(xatol=tol, fatol=tol, maxiter=maxiter, initial_simplex=simplex))


def step_sizes(model, scale=1.):
    return np.array([.02 if (n == "f" and "sin" in model) else (.1 if n == "f" else .35) for n in PARS[model]]) * scale


def fit(d, model, f0, start=None, scale=1., tol=2e-3):
    fun = lambda p: -lnlike(d, model, p) + penalty(d, model, p, f0)
    r = min((climb(fun, p0, step_sizes(model, scale), tol) for p0 in ([start] if start is not None else starts(d, model, f0))), key=lambda q: q.fun)
    v = lnlike(d, model, r.x)
    k = n_par(model)
    return dict(model=model, lnL=v, k=k, BIC=-2 * v + k * np.log(d.n), p=r.x)


def profile(d, model, best, name, grid, f0):
    """max ln L with parameter `name` held on the grid (natural log values), the others re-optimised outwards from the best fit"""
    i = PARS[model].index(name)
    free = [j for j in range(len(best)) if j != i]
    size = step_sizes(model, .4)[free]
    out, done = np.empty(len(grid)), {}
    for j in np.argsort(abs(grid - best[i])):
        p = (done[min(done, key=lambda q: abs(grid[q] - grid[j]))] if done else np.asarray(best)).copy()

        def fun(q):
            p[free] = q
            p[i] = grid[j]
            return -lnlike(d, model, p) + penalty(d, model, p, f0)
        r = climb(fun, p[free].copy(), size, 4e-3, 500)
        p[free], p[i] = r.x, grid[j]
        out[j], done[j] = lnlike(d, model, p), p.copy()
    return out


def interval(g, v, drop=.5):
    v = v - v.max()
    i = int(v.argmax())
    lo = np.interp(-drop, v[:i + 1], g[:i + 1]) if (v[:i + 1] < -drop).any() else -np.inf
    hi = np.interp(-drop, v[i:][::-1], g[i:][::-1]) if (v[i:] < -drop).any() else np.inf
    return lo, hi


def cmd_fit(k):
    t0 = time.time()
    d, T = data(k)
    R = ridge(k)
    f0 = np.ptp(R.s_arcsec) / cached("merge")[k]["merged"]["P"] / np.ptp(R.t_s)
    res = dict(n=d.n, f_start=f0, time={}, angle={}, layer={})
    for law in ("time", "angle", "layer"):
        q = d.at(coordinate(T, d.l, law))
        for m in (PARS if law != "layer" else ("res+tilt", "sinenv+tilt")):
            r = fit(q, m, f0)
            res[law][m] = dict(lnL=r["lnL"], k=r["k"], BIC=r["BIC"], p=dict(zip(PARS[m], r["p"])))
    for law in ("time", "angle"):              # nested models: the larger one can only be better
        for a, b in (("res", "res+tilt"), ("sin+tilt", "sinenv+tilt")):
            if res[law][b]["lnL"] < res[law][a]["lnL"]:
                q = d.at(coordinate(T, d.l, law))
                pa = res[law][a]["p"]
                st = [pa.get(n, {"g": 0., "sdt": np.log(d.sd) - 3, "knee": np.log(f0)}.get(n)) for n in PARS[b]]
                r = fit(q, b, f0, start=st)
                res[law][b] = dict(lnL=r["lnL"], k=r["k"], BIC=r["BIC"], p=dict(zip(PARS[b], r["p"])))
    # centre frequency (time) and centre period (angle): strictly coherent wave, waves of finite coherence
    for law in ("time", "angle"):
        q = d.at(coordinate(T, d.l, law))
        for m, w in (("sinenv+tilt", .08), ("res+tilt", .16), ("res", .16)):
            p = np.array(list(res[law][m]["p"].values()))
            i = PARS[m].index("f")
            span68 = (-np.inf, np.inf)
            for wid in (w, w / 3, w / 9):                       # finer grids as long as they still enclose the interval
                g = p[i] + np.linspace(-wid, wid, 17)
                q68 = interval(g, profile(q, m, p, "f", g, f0))
                if not np.isfinite(sum(q68)):
                    break
                span68 = q68
                if q68[1] - q68[0] > 5 * (g[1] - g[0]):
                    break
            lo, hi = span68
            res[law][m].update(f=np.exp(p[i]), dlnf=(hi - lo) / 2, f68=[np.exp(lo), np.exp(hi)])
        p = np.array(list(res[law]["res+tilt"]["p"].values()))
        g = np.log(np.geomspace(1.5, 3000, 17))
        g = np.sort(np.r_[g, np.clip(p[3], g[0], g[-1])])
        v = profile(q, "res+tilt", p, "Q", g, f0)
        res["Q_" + law] = dict(best=np.exp(g[int(v.argmax())]), range68=np.exp(interval(g, v)), range95=np.exp(interval(g, v, 1.92)), grid=np.exp(g), dlnL=v - v.max())
    q = d.at(coordinate(T, d.l, "time"))
    # amplitude: generalised least squares on top of the broad-band residual
    v, b, X, V = lnlike(q, "sin+tilt", list(res["time"]["sin+tilt"]["p"].values()), full=True)
    C = np.linalg.inv(X.T @ np.linalg.solve(V, X))
    A = np.hypot(b[3], b[4])
    res["amp_gls"], res["amp_gls_err"] = A, float(np.sqrt(np.array([b[3], b[4]]) @ C[3:, 3:] @ np.array([b[3], b[4]])) / A)
    p = res["time"]["sinenv+tilt"]["p"]
    v, b, X, V = lnlike(q, "sinenv+tilt", list(p.values()), full=True)
    res["envelope"] = dict(amp_mid=np.hypot(b[3], b[4]), ln_ratio_end_start=p["g"], dlnL_against_constant=res["time"]["sinenv+tilt"]["lnL"] - res["time"]["sin+tilt"]["lnL"])
    print(k, "n", d.n, "f start %.2f" % f0, "%.0f s" % (time.time() - t0))
    for law in ("time", "angle"):
        print("  ", law, " ".join("%s %.1f/%.1f" % (m, r["lnL"], r["BIC"]) for m, r in res[law].items()))
    print("   layer", " ".join("%s %.1f" % (m, r["lnL"]) for m, r in res["layer"].items()))
    for law in ("time", "angle"):
        print("  ", law, "f:", ", ".join("%s %.2f +- %.2f%%" % (m, res[law][m]["f"], 100 * res[law][m]["dlnf"]) for m in ("sinenv+tilt", "res+tilt", "res")), "| Q %.1f, 68%% %s, 95%% %s" % (
            res["Q_" + law]["best"], np.round(res["Q_" + law]["range68"], 1), np.round(res["Q_" + law]["range95"], 1)))
    print("   amplitude %.2f +- %.2f | envelope" % (A, res["amp_gls_err"]), {a: round(float(b), 2) for a, b in res["envelope"].items()}, "| broad-band rest: rms %.1f arcsec, knee %.1f Hz" % (np.exp(p["sdt"]), np.exp(p["knee"])))
    res["rest"] = dict(rms=np.exp(p["sdt"]), knee=np.exp(p["knee"]))
    save("fit_" + k, res)
    print("   %.0f s" % (time.time() - t0))


def cmd_robust(k):
    """the same fits with other samples of the ridge, with half the noise, and with the ridge of B or C alone"""
    t0, F = time.time(), cached("fit_" + k)
    f0 = F["f_start"]
    _, B, T, *_ = tables(k)
    sets = {f"samples shifted by {i} px": data(k, i)[0] for i in range(1, STEP[k])}
    sets["noise halved"] = data(k, 0, .5)[0]
    C = pd.read_csv(os.path.join(WORK, f"C_{k}.csv"))
    C = C[(C.l >= B.l.min()) & (C.l <= B.l.max()) & (C.ew * on_axis(T, C.l.values)[2] < 15)]
    for nm, l, w, e, st in (("B alone", B.l.values, B.w.values, B.off_err_arcsec.values, STEP[k]), ("C alone", C.l.values, C.w.values, None, STEP[k] + 1)):
        s, t, sc = on_axis(T, l)
        e = np.hypot(C.ew.values * sc, 1.5) if e is None else e
        y, i = w * sc, np.arange(0, len(l), st)
        sets[nm] = Data(t[i], s[i], (y - sinfit(s, y, e, P_GUESS[k])["trend"])[i], e[i], l[i])
    res = {}
    for nm, d in sets.items():
        r = {law: {m: fit(d.at(coordinate(T, d.l, law)), m, f0, start=list(F[law][m]["p"].values())) for m in ("tilt", "res", "res+tilt", "sinenv+tilt")} for law in ("time", "angle")}
        for law in r:                                            # the mixture contains the plain resonator
            r[law]["res+tilt"]["lnL"] = max(r[law]["res+tilt"]["lnL"], r[law]["res"]["lnL"])
        best = min((r["time"][m] for m in ("res", "sinenv+tilt")), key=lambda q: q["BIC"])
        res[nm] = dict(n=d.n, dBIC_random_tilt_minus_best=r["time"]["tilt"]["BIC"] - best["BIC"], best=best["model"], f_hz=np.exp(r["time"]["sinenv+tilt"]["p"][1]), Q_plain_resonator=np.exp(r["time"]["res"]["p"][3]),
                       ln_ratio_time_to_angle_finite=r["time"]["res+tilt"]["lnL"] - r["angle"]["res+tilt"]["lnL"], ln_ratio_time_to_angle_strict=r["time"]["sinenv+tilt"]["lnL"] - r["angle"]["sinenv+tilt"]["lnL"])
        print(k, "%-24s" % nm, {a: (b if isinstance(b, (str, int)) else round(float(b), 2)) for a, b in res[nm].items()})
    save("robust_" + k, res)
    print("   %.0f s" % (time.time() - t0))


# =============================================================================================== 4  random time axes
def axis_draws(n=1000, rho=.5, keys=KEYS, seed=11, vary=None):
    """Random time axes with the same inputs and priors as timeaxis.py, but drawn jointly for all streaks.
    Shared: site and clock of the two 6D frames, clock of the two 1D X frames, and the fraction rho of the variance of the begin height
    (97 +- 3 km; e.g. a threshold effect or a wrong mean for the shower).  Speed, radiant, deceleration and streak ends: independent.
    Returns for every streak the times [s] at 41 fixed picture positions, equally spaced in s, and range, true elevation at each of them."""
    sys.path.insert(0, HERE)
    import timeaxis as TA
    from astropy.time import Time, TimeDelta
    G, on = TA.G, (lambda q: vary is None or q in vary)
    JT = json.load(open(os.path.join(HERE, "timeaxis_summary.json")))["streaks"]
    rng = np.random.default_rng(seed)
    common = rng.normal(size=n)
    site6, clock6, clock1 = rng.uniform(-1, 1, (n, 2)), rng.normal(size=n), rng.normal(size=n)
    frac = np.linspace(0, 1, 41)
    out = {}
    for k in keys:
        T, S, J = pd.read_csv(os.path.join(HERE, f"timeaxis_{k}.csv")), TA.STREAKS[k], JT[k]
        r = np.random.default_rng([seed, KEYS.index(k)])
        t0 = Time(TA.CAMERAS[S["cam"]]["epoch"], scale="utc") + TimeDelta(S["clock"][0], format="sec")
        _, ar, dr, vg = TA.geminid_radiant(t0)
        ar, dr = np.radians(ar), np.radians(dr)
        g_cel = np.array([np.cos(dr) * np.cos(ar), np.cos(dr) * np.sin(ar), np.sin(dr)])
        M0 = G.celestial_to_terrestrial(t0)
        e1c, e2c, nc = G.fit_plane(G.sky_to_ecef(T.ra_deg.values, T.dec_deg.values, t0, S["site"]) @ M0)
        total, px = T.s_arcsec.iloc[-1] / G.ARCSEC, T.s_arcsec.iloc[-1] / T.l_px.iloc[-1] / G.ARCSEC          # rad, rad per px
        sg = np.array([np.hypot(q, TA.RADIANT_SYS) for _, q in TA.RADIANT_MIX])
        like = np.array([q for q, _ in TA.RADIANT_MIX]) * np.exp(-.5 * (J["geminid_test"]["miss_deg"] / sg) ** 2) / sg
        slope = np.radians(J["streak_px"]["line_direction_sigma_deg"])
        ts, rng_km, alt = np.full((n, 41), np.nan), np.full((n, 41), np.nan), np.full((n, 41), np.nan)
        for i in range(n):
            lat, lon = S["site"][:2]
            if on("site"):
                dla, dlo = site6[i] if S["site_sigma"][0] == "uniform" else r.normal(0, S["site_sigma"][1], 2)
                lat, lon = lat + dla * (S["site_sigma"][1] if S["site_sigma"][0] == "uniform" else 1), lon + dlo * (S["site_sigma"][1] if S["site_sigma"][0] == "uniform" else 1)
            a = G.OMEGA_EARTH * S["clock"][1] * (clock6 if k in PAIRS[0] else clock1)[i] * on("clock")
            M = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.]]) @ M0
            sl, of = (r.normal(0, slope), r.normal(0, .05) * px) if on("ends") else (0., 0.)
            q0 = e1c + (of - sl * total / 2) * nc
            q1 = np.cos(total) * e1c + np.sin(total) * e2c + (of + sl * total / 2) * nc
            e1, e2, nn = G.fit_plane(np.array([q0, q1]) @ M.T)
            j0 = r.normal(0, S["end_sigma"][0]) * px if on("ends") else 0.               # the begin height holds at the first visible point
            j1 = r.normal(0, S["end_sigma"][1]) * px if on("ends") else 0.
            e1, e2 = np.cos(j0) * e1 + np.sin(j0) * e2, -np.sin(j0) * e1 + np.cos(j0) * e2
            hb = TA.BEGIN_HEIGHT[0] + on("begin_height") * TA.BEGIN_HEIGHT[1] * (np.sqrt(rho) * common[i] + np.sqrt(1 - rho) * r.normal())
            v = vg + on("speed") * r.normal(0, TA.VG_SIGMA)
            loss = r.uniform(*TA.END_SPEED_LOSS) if on("deceleration") else 0.
            o = G.geodetic_to_ecef(lat, lon, S["site"][2] / 1e3)
            rad, v0, _ = G._attract(M @ g_cel, v, o + G.range_to_height(o, e1, hb) * e1)
            rs = rad - (rad @ nn) * nn
            rs /= np.linalg.norm(rs)
            if on("radiant"):
                q = np.radians(r.normal(0, sg[r.choice(len(sg), p=like / like.sum())]))
                rs = np.cos(q) * rs + np.sin(q) * np.cross(nn, rs)
            try:
                # the end point fixes where the loss of speed is reached
                w = G.solve_track(o, e1, e2, -rs, hb, np.r_[frac * total - j0, total - j0 + j1], v0, loss)
            except ValueError:
                continue
            ts[i], rng_km[i] = w["t_s"][:41] - w["t_s"][0], w["range_km"][:41]
            p = w["xyz_km"][:41] - o
            alt[i] = np.degrees(np.arcsin(p @ G.enu_matrix(lat, lon)[2] / np.linalg.norm(p, axis=1)))
        out[k] = dict(s=frac * T.s_arcsec.iloc[-1], t=ts, range_km=rng_km, alt=alt)
    return out


def at_s(ax, s, what="t"):
    """value of every random axis at the position(s) s [arcsec]"""
    return np.array([np.interp(s, ax["s"], q) for q in ax[what]])


# =============================================================================================== 5  along the streak
class Chirp:
    """Least-squares grid fit of trend + (1 + g u) [a cos ph + b sin ph], ph = 2 pi N (u + c u^2 / 2), u = -1/2 .. 1/2 along the ridge in arcsec.
    The angular period changes from start to end by the factor (1 - c/2) / (1 + c/2)."""
    def __init__(z, d, N0):
        u = (d.s - d.s.min()) / np.ptp(d.s) - .5
        w = 1 / (d.e ** 2 + (.3 * d.sd) ** 2)
        z.q = np.sqrt(w)
        z.Q = np.linalg.qr(d.T * z.q[:, None])[0]
        z.Ns, z.cs, gs = np.linspace(.84 * N0, 1.16 * N0, 61), np.linspace(-.8, .8, 81), np.linspace(-1.6, 1.6, 7)
        N, c, g = (a.ravel()[:, None] for a in np.meshgrid(z.Ns, z.cs, gs, indexing="ij"))
        z.shape = (len(z.Ns), len(z.cs), len(gs))
        ph, env = 2 * np.pi * N * (u + .5 * c * u * u), (1 + g * u) * z.q
        C, S = np.cos(ph) * env, np.sin(ph) * env
        C, S = (v - v @ z.Q @ z.Q.T for v in (C, S))
        U = C / np.linalg.norm(C, axis=1)[:, None]
        S = S - (S * U).sum(1)[:, None] * U
        z.U, z.W = U.astype(np.float32), (S / np.linalg.norm(S, axis=1)[:, None]).astype(np.float32)

    def fit(z, Y):
        """relative change of the angular period from start to end, for every row of Y"""
        Z = np.atleast_2d(Y) * z.q
        Z = (Z - Z @ z.Q @ z.Q.T).astype(np.float32)
        out = []
        for i in range(0, len(Z), 200):
            P = ((Z[i:i + 200] @ z.U.T) ** 2 + (Z[i:i + 200] @ z.W.T) ** 2).reshape((-1,) + z.shape).max(axis=(1, 3))
            j = np.clip(P.argmax(1), 1, len(z.cs) - 2)
            r = np.arange(len(j))
            a, b, c = P[r, j - 1], P[r, j], P[r, j + 1]
            cc = z.cs[j] + .5 * (a - c) / np.where(a - 2 * b + c == 0, 1, a - 2 * b + c) * (z.cs[1] - z.cs[0])
            out.append((1 - cc / 2) / (1 + cc / 2) - 1)
        return np.concatenate(out)


def simulate(q, model, p, n, rng):
    """random series of a fitted model at the coordinate of q, with the measured noise (random phase of the wave)"""
    _, b, X, V = lnlike(q, model, p, full=True)
    L = np.linalg.cholesky(V + 1e-6 * np.eye(q.n))
    y = rng.standard_normal((n, q.n)) @ L.T
    if "sin" in model:
        c, s = X[:, 3], X[:, 4]
        A, ph = np.hypot(b[3], b[4]), rng.uniform(0, 2 * np.pi, n)[:, None]
        y = y + A * (np.cos(ph) * c + np.sin(ph) * s)
    return y


def cmd_along(k, n_axes=80, n_sim=1600):
    t0 = time.time()
    rng = np.random.default_rng(3)
    d, T = data(k)
    F = cached("fit_" + k)
    ax = axis_draws(n_axes, keys=(k,), seed=5)[k]
    X = at_s(ax, d.s)
    X = X - X[:, :1]
    rate = np.array([np.interp(d.s[[0, -1]], ax["s"], np.gradient(ax["s"], q)) for q in ax["t"]])         # angular rate at both ends of the ridge
    pred = rate[:, 1] / rate[:, 0] - 1
    alt = np.interp(d.l[[0, -1]], T.l_px, T.alt_apparent_deg)
    z = Chirp(d, np.ptp(d.s) / cached("merge")[k]["merged"]["P"])
    obs = float(z.fit(d.y)[0])
    res = dict(observed_change=obs, predicted_equal_frequency=pred.mean(), predicted_equal_frequency_err=pred.std(), predicted_fixed_layer=np.sin(np.radians(alt[1])) / np.sin(np.radians(alt[0])) - 1, models={})
    span = np.ptp(d.x)
    for m in ("res+tilt", "sinenv+tilt"):
        p = {law: np.array(list(F[law][m]["p"].values())) for law in ("time", "angle")}
        f0 = F["f_start"]
        L = np.array([fit(d.at(x * span / x[-1]), m, f0, start=p["time"], scale=.25, tol=1e-2)["lnL"] for x in X])
        qa = d.at(coordinate(T, d.l, "angle"))
        Ca = z.fit(simulate(qa, m, p["angle"], n_sim, rng))
        Ct = np.concatenate([z.fit(simulate(d.at(x * span / x[-1]), m, p["time"], n_sim // n_axes, rng)) for x in X])
        half = lambda v: float(np.diff(np.percentile(v, [16, 84]))[0] / 2)
        res["models"][m] = dict(lnL_nominal_axis=F["time"][m]["lnL"], lnL_angle=F["angle"][m]["lnL"], lnL_layer=F["layer"][m]["lnL"],
                                lnL_time_mean_over_axes=np.log(np.mean(np.exp(L - L.max()))) + L.max(), lnL_time_best_axis=L.max(),
                                ln_ratio_time_to_angle=np.log(np.mean(np.exp(L - L.max()))) + L.max() - F["angle"][m]["lnL"],
                                expected_if_equal_angle=dict(median=np.median(Ca), err=half(Ca), p_two_sided=2 * min((Ca <= obs).mean(), (Ca >= obs).mean())),
                                expected_if_equal_frequency=dict(median=np.median(Ct), err=half(Ct), p_two_sided=2 * min((Ct <= obs).mean(), (Ct >= obs).mean())))
    print(k, "observed change of the angular period %.1f%%, equal frequency predicts %.1f +- %.1f%%, fixed layer %.1f%%" % (100 * obs, 100 * pred.mean(), 100 * pred.std(), 100 * res["predicted_fixed_layer"]))
    for m, r in res["models"].items():
        a, b = r["expected_if_equal_angle"], r["expected_if_equal_frequency"]
        print("   %-12s ln L: time nominal %.1f, mean over axes %.1f, best axis %.1f; angle %.1f; layer %.1f -> ln(time/angle) %.2f | simulated change: angle %.1f +- %.1f%% (p %.3f), time %.1f +- %.1f%% (p %.3f)" % (
            m, r["lnL_nominal_axis"], r["lnL_time_mean_over_axes"], r["lnL_time_best_axis"], r["lnL_angle"], r["lnL_layer"], r["ln_ratio_time_to_angle"], 100 * a["median"], 100 * a["err"], a["p_two_sided"], 100 * b["median"], 100 * b["err"], b["p_two_sided"]))
    print("   %.0f s" % (time.time() - t0))
    save("along_" + k, res)


# =============================================================================================== 6  random tilt: how often does it look like this?
class Periodogram:
    """Strongest least-squares sinusoid (with a quadratic trend, common weights) between 3 cycles per ridge and 0.9 of the Nyquist limit:
    R2 = share of the weighted variance it explains, its frequency, its amplitude."""
    def __init__(z, d, nf=700):
        z.f = np.linspace(3., .45 * d.n, nf) / d.L
        z.q = 1 / np.sqrt(d.e ** 2 + (.3 * d.sd) ** 2)
        z.Q = np.linalg.qr(d.T * z.q[:, None])[0]
        a = 2 * np.pi * np.outer(z.f, d.x - d.xm)
        C, S = np.cos(a) * z.q, np.sin(a) * z.q
        C, S = (v - v @ z.Q @ z.Q.T for v in (C, S))
        z.U = C / np.linalg.norm(C, axis=1)[:, None]
        S = S - (S * z.U).sum(1)[:, None] * z.U
        nm = np.linalg.norm(S, axis=1)
        z.W = np.where(nm[:, None] > 1e-6, S / np.maximum(nm, 1e-9)[:, None], 0)

    def __call__(z, Y):
        Z = np.atleast_2d(Y) * z.q
        Z = Z - Z @ z.Q @ z.Q.T
        P = (Z @ z.U.T) ** 2 + (Z @ z.W.T) ** 2
        i = P.argmax(1)
        best = P[np.arange(len(P)), i]
        return best / (Z ** 2).sum(1), z.f[i], np.sqrt(2 * best / (z.q ** 2).sum())


F_MAX, DF = 1600., .05
_FQ = np.arange(0, F_MAX + DF / 2, DF)


def spectrum(name, p):
    """other spectra for random tilt: smooth knee; finite outer scale for motion across ('outer') or along ('band') the sweep; free slopes"""
    lo, hi = np.maximum(_FQ - DF / 2, 0), _FQ + DF / 2
    s23 = (hi ** (1 / 3) - lo ** (1 / 3)) * 3 / (hi - lo)              # f^(-2/3) averaged over the cell
    k, f = np.exp(p[0]), np.maximum(_FQ, 1e-9)
    knee = np.where(f <= k, 1., (f / k) ** -3.)
    if name == "smooth knee":
        return s23 / (1 + (f / k) ** 2) ** 1.5
    if name == "outer scale":
        return (f * f + np.exp(2 * p[1])) ** (-1 / 3) * knee
    if name == "outer scale, along":
        return f * f * (f * f + np.exp(2 * p[1])) ** (-4 / 3) * knee
    if name == "free slopes":
        return np.where(f <= k, (f / k) ** p[1], (f / k) ** -p[2]) * (_FQ > DF / 2)


def c_spec(D, S):
    c = np.fft.irfft(S)
    m = int(D.max() * len(c) * DF) + 3
    return np.interp(D, np.arange(m) / (len(c) * DF), c[:m] / c[0])


def fit_spectrum(d, name, f0):
    s, em, lf = np.log(d.sd), np.log(max(np.median(d.e) * .5, 1e-3)), np.log(f0)
    st = {"smooth knee": [[lf], [lf + .6]], "outer scale": [[lf, lf - 1], [lf, lf + .5]], "outer scale, along": [[lf, lf - 1], [lf, lf + .5]],
          "free slopes": [[lf, 2., 4.], [lf, 6., 8.], [lf, 0., 4.]]}[name]
    V = lambda p: d.N + np.eye(d.n) * np.exp(2 * p[0]) + np.exp(2 * p[1]) * c_spec(d.D, spectrum(name, p[2:]))

    def nl(p, pen=True):
        try:
            L = np.linalg.cholesky(V(p))
        except np.linalg.LinAlgError:
            return 1e9
        a = np.linalg.solve(L, np.c_[d.T, d.y])
        Q = np.linalg.qr(a[:, :-1])[0]
        r = a[:, -1] - Q @ (Q.T @ a[:, -1])
        v = np.log(np.diag(L)).sum() + .5 * r @ r + .5 * d.n * np.log(2 * np.pi)
        if pen:
            v += .5 * max(0, em - 3 - p[0]) ** 2 + 50 * max(0, abs(p[2] - lf) - 3) ** 2 + 10 * max(0, p[1] - s - 3) ** 2
            if name.startswith("outer"):
                v += 50 * max(0, abs(p[3] - lf) - 4) ** 2
            if name == "free slopes":
                v += 500 * max(0, -.95 - p[3]) ** 2 + .5 * max(0, p[3] - 30) ** 2 + 500 * max(0, 1.05 - p[4]) ** 2 + .5 * max(0, p[4] - 40) ** 2
        return v
    r = min((climb(nl, np.r_[em, s, x], np.r_[np.full(min(4, 2 + len(x)), .35), np.ones(max(0, len(x) - 2))], 3e-3, 700) for x in st), key=lambda q: q.fun)
    v, k = -nl(r.x, False), 5 + len(st[0])
    return dict(lnL=v, k=k, BIC=-2 * v + k * np.log(d.n), p=r.x, V=V(np.r_[-20., r.x[1:]]))


def grid_max(d, Y, kernels, sds):
    """largest ln L over a grid of unit-variance covariance matrices and standard deviations, for every row of Y at once (no jitter)"""
    w, U = np.linalg.eigh(d.N)
    H = (U / np.sqrt(w)) @ U.T                                          # N^(-1/2)
    Z0, T0 = H @ Y.T, H @ d.T
    best, arg = np.full(len(Y), -np.inf), np.zeros(len(Y), int)
    c0 = -.5 * d.n * np.log(2 * np.pi) - .5 * np.log(w).sum()
    for j, R in enumerate(kernels):
        lam, E = np.linalg.eigh(H @ R @ H)
        Z, X = E.T @ Z0, E.T @ T0
        Z2 = Z * Z
        for sd in sds:
            g = 1 / (1 + sd * sd * np.maximum(lam, 0))
            b = (X * g[:, None]).T @ Z
            v = c0 + .5 * np.log(g).sum() - .5 * (g @ Z2 - (b * np.linalg.solve((X * g[:, None]).T @ X, b)).sum(0))
            m = v > best
            best[m], arg[m] = v[m], j
    return best, arg


def cmd_mc(k, n_main=400000, n_side=40000):
    """random tilt that is stationary in time (pattern blown past a fixed line of sight) and in angle (pattern at rest, swept by the line of sight)"""
    t0 = time.time()
    rng = np.random.default_rng(17)
    d0, T = data(k)
    F = cached("fit_" + k)
    f0 = F["f_start"]
    n_boot = {"6194": 5000, "4861": 20000, "1dx": 2000, "spiral": 2000}[k]
    res = {}

    def count(d, B, V, n, R2, fo, Ao):
        L = np.linalg.cholesky(V + 1e-6 * np.eye(d.n))
        c, med, top = np.zeros(3, int), [], 0.
        for i in range(0, n, 20000):
            m = min(20000, n - i)
            r, f, A = B(rng.standard_normal((m, d.n)) @ L.T)
            c += [(r >= R2).sum(), ((r >= R2) & (f > .8 * fo)).sum(), (A >= Ao).sum()]
            med.append((np.median(r), np.median(f) * d.L))
            top = max(top, r.max())
        return dict(n=n, n_R2=int(c[0]), n_R2_and_as_many_cycles=int(c[1]), n_amplitude=int(c[2]), p_R2=(c[0] + 1) / (n + 1), p_R2_and_as_many_cycles=(c[1] + 1) / (n + 1), p_amplitude=(c[2] + 1) / (n + 1),
                    median_R2=float(np.mean([m[0] for m in med])), largest_R2=float(top), median_cycles=float(np.mean([m[1] for m in med])))

    for law in ("time", "angle"):
        d = d0.at(coordinate(T, d0.l, law))
        p = F[law]["tilt"]["p"]
        sd, knee = np.exp(p["sd"]), np.exp(p["knee"])
        B = Periodogram(d)
        obs = tuple(float(v[0]) for v in B(d.y))
        V = lambda f: sd ** 2 * c_tilt(f * knee * d.D) + d.N
        r = count(d, B, V(1.), n_main, *obs)
        out = res[law] = dict(observed=dict(R2=obs[0], f=obs[1], cycles=obs[1] * d.L, amplitude=obs[2]), knee_hz=knee, sd=sd, best_knee=r)
        print(k, "(%s) strongest sinusoid explains %.3f at %.2f Hz (%.1f cycles), %.1f arcsec | best random tilt: knee %.1f Hz, rms %.1f arcsec" % (law, *obs[:2], obs[1] * d.L, obs[2], knee, sd))
        print("   best knee: %d of %d as strong (p %.2g), also with as many cycles %d, amplitude as large %d; median R2 %.2f, largest %.2f, typical peak at %.1f cycles" % (r["n_R2"], r["n"], r["p_R2"], r["n_R2_and_as_many_cycles"], r["n_amplitude"], r["median_R2"], r["largest_R2"], r["median_cycles"]))
        if law == "time":
            out["knee_scan"], out["other_spectra"] = {}, {}
            for fac in (.25, .5, .7, 1.4, 2., 4.):
                q = out["knee_scan"]["x %g" % fac] = count(d, B, V(fac), n_side, *obs)
                # how well can this knee describe the data at all?  best rms at that knee
                q["dlnL"] = max(lnlike(d, "tilt", [p["jit"], np.log(sd * z), np.log(knee * fac)]) for z in np.geomspace(.3, 8, 40)) - F["time"]["tilt"]["lnL"]
                print("   knee x %-4g p %.2g (with as many cycles %.2g), ln L %.1f below the best" % (fac, q["p_R2"], q["p_R2_and_as_many_cycles"], -q["dlnL"]))
            for name in ("smooth knee", "outer scale", "outer scale, along", "free slopes"):
                q = fit_spectrum(d, name, f0)
                c = count(d, B, q["V"], n_side, *obs)
                out["other_spectra"][name] = dict(lnL=q["lnL"], BIC=q["BIC"], p=q["p"], **c)
                print("   %-20s ln L %.1f, BIC %.1f, parameters %s: p %.2g (with as many cycles %.2g)" % (name, q["lnL"], q["BIC"], np.round(np.r_[np.exp(q["p"][:3]), np.exp(q["p"][3:]) if name.startswith("outer") else q["p"][3:]], 1), c["p_R2"], c["p_R2_and_as_many_cycles"]))
        # likelihood ratio resonator / random tilt under random tilt; both maximised on a grid for every series
        L = np.linalg.cholesky(V(1.) + 1e-6 * np.eye(d.n))
        Y = np.vstack([d.y, rng.standard_normal((n_boot, d.n)) @ L.T])
        lt, _ = grid_max(d, Y, [c_tilt(f * d.D) for f in f0 * np.exp(np.arange(-2.4, 2.41, .08))], sd * np.geomspace(.2, 6, 30))
        lab, ker = [], []
        for Q in (.7, 1., 1.5, 2.5, 4., 7., 12., 25., 60., 1000.):
            f = f0 * np.exp(-1.2)
            while f < min(f0 * np.exp(1.2), .45 * d.n / d.L):
                lab.append((f, Q))
                ker.append(c_res(f * d.D, Q))
                f += max(.25 / d.L, .2 * f / Q)
        lr_, arg = grid_max(d, Y, ker, d.sd * np.geomspace(.3, 3, 14))
        lr = lr_ - lt
        r = out["likelihood_ratio"] = dict(observed_dlnL=lr[0], n=n_boot, n_as_large=int((lr[1:] >= lr[0]).sum()), p=((lr[1:] >= lr[0]).sum() + 1) / (n_boot + 1), null_median=np.median(lr[1:]), null_99=np.percentile(lr[1:], 99), null_max=lr[1:].max(),
                                           observed_best=lab[arg[0]], null_Q_16_50_84=np.percentile(np.array([lab[i][1] for i in arg])[1:], [16, 50, 84]))
        print("   resonator against random tilt: observed ln ratio %.1f (f, Q on the grid %s); %d of %d random series reach it (p %.2g); null median %.2f, 99%% %.2f, max %.2f; Q of the null fits 16/50/84%% %s" % (
            r["observed_dlnL"], np.round(r["observed_best"], 1), r["n_as_large"], n_boot, r["p"], r["null_median"], r["null_99"], r["null_max"], r["null_Q_16_50_84"]))
    print("   %.0f s" % (time.time() - t0))
    save("mc_" + k, res)


# =============================================================================================== 7  equal frequency or equal angular period?
def ridge_span(k):
    R = ridge(k)
    return R.s_arcsec.values[[0, -1]], R.t_s.values[[0, -1]]


def gauss(x, var):
    return np.exp(-.5 * x * x / var) / np.sqrt(2 * np.pi * var)


def cmd_tests(n=1000):
    M, F, A = cached("merge"), {k: cached("fit_" + k) for k in KEYS}, {k: cached("along_" + k) for k in KEYS}
    T = {k: pd.read_csv(os.path.join(HERE, f"timeaxis_{k}.csv")) for k in KEYS}
    lnP = {k: np.log(M[k]["merged"]["P"]) for k in KEYS}
    # relative error of the mean period: wave of finite coherence on top of random tilt (default), without the tilt (largest errors), strictly
    # periodic wave with varying amplitude (smallest errors); in both coordinates
    err = {c: {law: {k: F[k][law][m]["dlnf"] for k in KEYS} for law in ("time", "angle")} for c, m in (("finite", "res+tilt"), ("plain", "res"), ("strict", "sinenv+tilt"))}
    res = dict(per_streak={}, pairs={}, cameras={}, all_four={}, along={})
    mid = {k: ridge_span(k)[0].mean() for k in KEYS}
    lne = {k: np.log(np.sin(np.radians(np.interp(mid[k], T[k].s_arcsec, T[k].alt_apparent_deg)))) for k in KEYS}
    draws = {}
    for rho in (.5, 0., 1.):
        D = axis_draws(n, rho)
        lnw = {}
        for k in KEYS:
            t = at_s(D[k], ridge_span(k)[0])
            lnw[k] = np.log(np.ptp(ridge_span(k)[0]) / (t[:, 1] - t[:, 0]))
        draws[rho] = lnw
        if rho == .5:
            for k in KEYS:
                w = np.exp(lnw[k])
                s0, t0 = ridge_span(k)
                cyc = np.ptp(s0) / np.exp(lnP[k])
                med = np.median(w)
                rng = at_s(D[k], mid[k], "range_km")
                res["per_streak"][k] = dict(cycles=cyc, omega=med, omega_err=np.std(w), omega_nominal=np.ptp(s0) / np.ptp(t0), duration=np.ptp(s0) / med, duration_err=np.ptp(s0) / med * np.std(lnw[k]), duration_nominal=np.ptp(t0),
                                            freq=med / np.exp(lnP[k]), freq_err_omega=med / np.exp(lnP[k]) * np.std(lnw[k]), freq_err_period=med / np.exp(lnP[k]) * err["finite"]["time"][k], freq_err_period_strict=med / np.exp(lnP[k]) * err["strict"]["time"][k],
                                            range_km=np.median(rng), range_err=np.std(rng), elev=np.median(at_s(D[k], mid[k], "alt")), elev_apparent=np.interp(mid[k], T[k].s_arcsec, T[k].alt_apparent_deg),
                                            path_per_cycle_km=np.ptp(np.interp(s0, T[k].s_arcsec, T[k].path_km)) / cyc, height_per_cycle_km=np.ptp(np.interp(s0, T[k].s_arcsec, T[k].height_km)) / cyc,
                                            corr_ln_omega_ln_range=np.corrcoef(lnw[k], np.log(rng))[0, 1], ln_omega_draws=lnw[k][:400], ln_range_draws=np.log(rng)[:400])
    tau = np.geomspace(.01, 1, 81)
    prior = {"log-uniform 0.01-1": np.ones(81) / 81, "half-normal 0.3": (lambda w: w / w.sum())(tau * np.exp(-.5 * (tau / .3) ** 2)), "half-normal 0.1": (lambda w: w / w.sum())(tau * np.exp(-.5 * (tau / .1) ** 2))}
    for coh in ("finite", "plain", "strict"):
        for rho in (.5, 0., 1.):
            lnw, tag, both = draws[rho], f"{coh} coherence, shared part of the begin height {rho:g}", {}
            block = res["pairs"][tag] = {}
            for a, b in PAIRS:
                obs, w = lnP[a] - lnP[b], lnw[a] - lnw[b]
                vt, va = (err[coh][law][a] ** 2 + err[coh][law][b] ** 2 for law in ("time", "angle"))
                lay = lne[a] - lne[b]
                Lt = np.array([gauss(obs - w, vt + 2 * q * q).mean() for q in tau])
                La, Ll = (gauss(obs - m, va + 2 * tau * tau) for m in (0., lay))
                both[a] = (Lt, La)
                # unrelated periods: each one log-uniform between 8 px and a third of its ridge
                lim = [np.log([8 * np.ptp(ridge_span(k)[0]) / len(ridge(k)), np.ptp(ridge_span(k)[0]) / 3]) for k in (a, b)]
                g = np.linspace(*lim[1], 4001)
                hs = np.log(res["per_streak"][a]["height_per_cycle_km"] / res["per_streak"][b]["height_per_cycle_km"])
                near = abs(lnP[a] - w.mean() - g) < max(abs(obs - w.mean()), np.sqrt(vt + w.var()))
                block[f"{a} / {b}"] = dict(period_ratio=np.exp(obs), rate_ratio=np.exp(w.mean()), rate_ratio_rel_err=w.std(), sin_elevation_ratio=np.exp(lay),
                    ln_frequency_ratio=w.mean() - obs, ln_frequency_ratio_err=np.sqrt(vt + w.var()), ln_period_ratio=obs, ln_period_ratio_err=np.sqrt(va),
                    chi2_equal_frequency=(obs - w.mean()) ** 2 / (vt + w.var()), chi2_equal_angular_period=obs ** 2 / va, chi2_fixed_layer=(obs - lay) ** 2 / va,
                    ln_height_step_ratio=hs, chi2_equal_height_step_per_cycle=hs ** 2 / (vt + w.var()),
                    scatter_needed_equal_angular_period=np.sqrt(max(obs ** 2 - va, 0) / 2),
                    ln_likelihood_ratio_frequency_to_angle={n_: np.log((q * Lt).sum() / (q * La).sum()) for n_, q in prior.items()},
                    ln_likelihood_ratio_frequency_to_layer={n_: np.log((q * Lt).sum() / (q * Ll).sum()) for n_, q in prior.items()},
                    slope_dlnP_dlnomega=obs / w.mean(), slope_err=np.sqrt(vt + (obs / w.mean()) ** 2 * w.var()) / abs(w.mean()),
                    chance_of_such_agreement_for_unrelated_periods=near.mean())
            (a, b), (c, d) = PAIRS
            block["both pairs"] = dict(chi2_equal_frequency=sum(v["chi2_equal_frequency"] for v in block.values()), chi2_equal_angular_period=sum(v["chi2_equal_angular_period"] for v in list(block.values())[:2]), dof=2,
                                       ln_likelihood_ratio_frequency_to_angle_common_scatter={n_: np.log((q * both[a][0] * both[c][0]).sum() / (q * both[a][1] * both[c][1]).sum()) for n_, q in prior.items()})
            # all four together, and one camera against the other
            y = np.array([lnw[k].mean() - lnP[k] for k in KEYS])
            C = np.cov([lnw[k] for k in KEYS]) + np.diag([err[coh]["time"][k] ** 2 for k in KEYS])
            one = np.ones(4)

            def common(y, C, X):
                Ci = np.linalg.inv(C)
                G = np.linalg.inv(X.T @ Ci @ X)
                b = G @ X.T @ Ci @ y
                r = y - X @ b
                return b, G, float(r @ Ci @ r)
            b1, G1, c1 = common(y, C, one[:, None])
            X = np.array([[1, 0], [1, 0], [0, 1], [0, 1.]])
            b2, G2, c2 = common(y, C, X)
            yP = np.array([lnP[k] for k in KEYS])
            CP = np.diag([err[coh]["angle"][k] ** 2 for k in KEYS])
            res["all_four"][tag] = dict(chi2_one_frequency=c1, dof=3, frequency_hz=np.exp(b1[0]), frequency_rel_err=np.sqrt(G1[0, 0]), chi2_one_angular_period=common(yP, CP, one[:, None])[2])
            dif = b2[1] - b2[0]
            sd = np.sqrt(G2[0, 0] + G2[1, 1] - 2 * G2[0, 1])
            res["cameras"][tag] = dict(f_6D=np.exp(b2[0]), f_6D_rel_err=np.sqrt(G2[0, 0]), f_1DX=np.exp(b2[1]), f_1DX_rel_err=np.sqrt(G2[1, 1]), ratio_1DX_to_6D=np.exp(dif), ln_ratio_err=sd, sigma=dif / sd, chi2_two_frequencies=c2, dof=2)
    for m in ("res+tilt", "sinenv+tilt"):
        v = {k: A[k]["models"][m]["ln_ratio_time_to_angle"] for k in KEYS}
        z = lambda law: {k: (A[k]["observed_change"] - A[k]["models"][m][law]["median"]) / A[k]["models"][m][law]["err"] for k in KEYS}
        zt, za = z("expected_if_equal_frequency"), z("expected_if_equal_angle")
        res["along"][{"res+tilt": "finite coherence", "sinenv+tilt": "strict coherence"}[m]] = dict(
            ln_likelihood_ratio_frequency_to_angle=v, sum=sum(v.values()), chi2_change_of_period_equal_frequency=sum(q * q for q in zt.values()), chi2_change_of_period_equal_angle=sum(q * q for q in za.values()), dof=4, z_equal_frequency=zt, z_equal_angle=za)
    for k, v in res["per_streak"].items():
        print(k, {a: round(float(b), 4) for a, b in v.items() if not isinstance(b, np.ndarray)})
    for tag in res["pairs"]:
        print("==", tag)
        for nm, v in res["pairs"][tag].items():
            print("  ", nm, {a: ({c: round(float(d), 2) for c, d in b.items()} if isinstance(b, dict) else round(float(b), 4)) for a, b in v.items()})
        print("   cameras", {a: round(float(b), 4) for a, b in res["cameras"][tag].items()})
        print("   all four", {a: round(float(b), 3) for a, b in res["all_four"][tag].items()})
    for nm, v in res["along"].items():
        print("along,", nm, {a: ({c: round(float(d), 2) for c, d in b.items()} if isinstance(b, dict) else round(float(b), 2)) for a, b in v.items()})
    save("tests", res)


# =============================================================================================== 8  summary and figure
def finite(x, nd=4):
    """plain JSON number, rounded to nd significant digits; None where there is no limit"""
    x = float(x)
    return float(f"{x:.{nd}g}") if np.isfinite(x) else None


def tidy(o, nd=4):
    if isinstance(o, dict):
        return {str(a): tidy(b, nd) for a, b in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [tidy(v, nd) for v in o]
    if isinstance(o, (bool, np.bool_, str)) or o is None:
        return o
    if isinstance(o, (int, np.integer)):
        return int(o)
    return finite(o, nd)


CAMERA = {"6194": "EOS 6D, 24 mm", "4861": "EOS 6D, 24 mm", "1dx": "EOS-1D X, 85 mm", "spiral": "EOS-1D X, 85 mm"}
NARROW = ("res", "res+tilt", "sin", "sinenv", "sin+tilt", "sinenv+tilt")
NAMES = {"tilt": "random tilt", "res": "resonator", "res+tilt": "resonator + random tilt", "sin": "sinusoid", "sinenv": "sinusoid, growing or decaying",
         "sin+tilt": "sinusoid + random tilt", "sinenv+tilt": "sinusoid, growing or decaying, + random tilt"}


def cmd_summary():
    M, X, C, B = (cached(n) for n in ("merge", "tests", "check_pixels", "check_blur"))
    JT = json.load(open(os.path.join(HERE, "timeaxis_summary.json")))["streaks"]
    rng = np.random.default_rng(23)
    out = {"_about": {
        "what": "One ridge per streak merged from methods A and B, its period, frequency and amplitude, and tests of its regularity. Made by reconcile.py; the ridges are in ridge_<key>.csv.",
        "units": "arcsec, arcmin, Hz, s, km, m, m/s, m/s^2, px as named; all errors are 1 sigma; null = no limit",
        "coordinates": "s_arcsec and t_s in the CSV files are counted from the first visible point of timeaxis_<key>.csv, along the streak in star coordinates and in nominal time (constant speed, begin height 97 km); frequencies counted in nominal time are about 1 % higher than freq_hz, which includes the expected loss of speed. Offsets are horizontal on the sky to within 5 deg, positive towards decreasing azimuth, with a quadratic removed. Rows are 1 px apart; the errors of neighbouring rows are correlated over about 4 px.",
        "freq_hz": "mean over the measured ridge = omega_arcsec_s / (60 period_arcmin). omega_arcsec_s is the mean angular rate over the measured ridge (not the mid-streak value of timeaxis_summary.json), median of the joint Monte Carlo",
        "freq_err_hz": "freq_err_from_period_hz and freq_err_from_omega_hz in quadrature. The period part allows for a wave of finite coherence; freq_err_from_omega_hz is mostly a common factor for all four streaks (begin height)",
        "duration_s": "time covered by the measured ridge, so that cycles = freq_hz x duration_s; visible_duration_s is the whole visible streak",
        "amp_arcsec": "semi-amplitude of the best sinusoid of constant period and amplitude; amp_start_arcsec and amp_end_arcsec come from a fit with exponentially changing amplitude and mean something only where amp_change_dlnL exceeds about 2; amp_err_arcsec includes half the spread of three estimators",
        "q": "quality factor of a randomly driven resonator on top of random tilt, in the time coordinate",
        "motion": "what the wave would mean if the light source itself moved sideways at its range: semi-amplitude, peak speed, peak acceleration",
        "p_random_tilt_peak": "share of random series (one-axis tilt spectrum with the best-fitting knee, measured noise) whose strongest sinusoid explains at least the observed share of the variance; p_random_tilt_likelihood_ratio: same for the likelihood ratio resonator / random tilt. Random tilt is stationary in time, or in angle where the name ends in _angle (pattern at rest, swept by the line of sight). A p equal to 1 / (number of trials + 1) is an upper limit"}}
    for k in KEYS:
        F, P, S, J, R, T = cached("fit_" + k), cached("mc_" + k), X["per_streak"][k], JT[k], ridge(k), pd.read_csv(os.path.join(HERE, f"timeaxis_{k}.csv"))
        m = M[k]["merged"]
        sc, al = np.interp(R.s_arcsec, T.s_arcsec, T.scale_across_arcsec_per_px).mean(), np.interp(R.s_arcsec, T.s_arcsec, T.scale_along_arcsec_per_px).mean()
        # three estimators on the same rows, each corrected for its blur
        three = [M[k]["common_rows"]["A"]["amp_corrected"], M[k]["common_rows"]["B"]["amp"], C[k]["amp_linear_light"] / B[k]["C"]]
        e_amp = np.hypot(F["amp_gls_err"], np.ptp(three) / 2)
        e_per = F["angle"]["res+tilt"]["dlnf"]
        g = F["envelope"]["ln_ratio_end_start"]
        n = len(S["ln_omega_draws"])
        amp = m["amp"] * (1 + e_amp / m["amp"] * rng.normal(size=(200, n)))
        f = np.exp(np.array(S["ln_omega_draws"])) / m["P"] * (1 + S["freq_err_period"] / S["freq"] * rng.normal(size=(200, n)))
        q = amp / ARC * np.exp(np.array(S["ln_range_draws"])) * 1e3
        mot = {"amp_m": q, "speed_m_s": 2 * np.pi * f * q, "accel_m_s2": (2 * np.pi * f) ** 2 * q}
        narrow = min(NARROW, key=lambda q_: F["time"][q_]["BIC"])
        Q = F["Q_time"]
        w = np.interp(R.s_arcsec.values[[0, -1]], T.s_arcsec, T.omega_arcsec_per_s)
        out[k] = tidy(dict(
            freq_hz=S["freq"], freq_err_hz=np.hypot(S["freq_err_period"], S["freq_err_omega"]), freq_err_from_period_hz=S["freq_err_period"], freq_err_from_omega_hz=S["freq_err_omega"], freq_err_from_period_if_strictly_periodic_hz=S["freq_err_period_strict"],
            period_arcmin=m["P"] / 60, period_err_arcmin=m["P"] / 60 * e_per, period_err_if_strictly_periodic_arcmin=m["P"] / 60 * F["angle"]["sinenv+tilt"]["dlnf"], period_px=m["P"] / al,
            amp_arcsec=m["amp"], amp_err_arcsec=e_amp, amp_px=m["amp"] / sc, amp_start_arcsec=F["envelope"]["amp_mid"] * np.exp(-g / 2), amp_end_arcsec=F["envelope"]["amp_mid"] * np.exp(g / 2), amp_change_dlnL=F["envelope"]["dlnL_against_constant"],
            rms_arcsec=m["rms"], rms_noise_removed_arcsec=np.sqrt(max(m["rms"] ** 2 - np.average(R.off_err_arcsec ** 2, weights=1 / (R.off_err_arcsec ** 2 + 25)), 0)), variance_explained_by_sinusoid=m["R2"],
            cycles=S["cycles"], duration_s=S["duration"], duration_err_s=S["duration_err"], visible_duration_s=J["duration_mc"]["median"], visible_duration_err_s=J["duration_mc"]["sigma"], ridge_length_deg=np.ptp(R.s_arcsec) / 3600,
            omega_arcsec_s=S["omega"], omega_err=S["omega_err"], omega_start_arcsec_s=w[0], omega_end_arcsec_s=w[1], omega_mid_streak_arcsec_s=J["mid_streak"]["omega_mc"]["median"],
            range_km=S["range_km"], range_err_km=S["range_err"], elev_deg=S["elev"], elev_apparent_deg=S["elev_apparent"],
            q_best=Q["best"], q_lo68=Q["range68"][0], q_hi68=Q["range68"][1], q_lo95=Q["range95"][0], q_hi95=Q["range95"][1],
            bic_random_tilt=F["time"]["tilt"]["BIC"], bic_best_narrow_band=F["time"][narrow]["BIC"], delta_bic=F["time"]["tilt"]["BIC"] - F["time"][narrow]["BIC"],
            delta_bic_angle=F["angle"]["tilt"]["BIC"] - min(F["angle"][q_]["BIC"] for q_ in NARROW),
            random_tilt_best_knee_hz=P["time"]["knee_hz"], random_tilt_best_knee_cycles_per_arcmin=P["angle"]["knee_hz"] / (np.ptp(R.s_arcsec) / np.ptp(R.t_s) / 60),
            p_random_tilt_peak=P["time"]["best_knee"]["p_R2"], p_random_tilt_peak_with_as_many_cycles=P["time"]["best_knee"]["p_R2_and_as_many_cycles"], p_random_tilt_likelihood_ratio=P["time"]["likelihood_ratio"]["p"],
            p_random_tilt_peak_angle=P["angle"]["best_knee"]["p_R2"], p_random_tilt_likelihood_ratio_angle=P["angle"]["likelihood_ratio"]["p"], broadband_rest_rms_arcsec=F["rest"]["rms"],
            **{("motion_" + a): np.median(v) for a, v in mot.items()}, **{("motion_" + a + "_err"): (np.percentile(v, 84) - np.percentile(v, 16)) / 2 for a, v in mot.items()},
            path_per_cycle_km=S["path_per_cycle_km"], height_per_cycle_km=S["height_per_cycle_km"], median_offset_error_arcsec=m["median_err"]))
    main, tags = "finite coherence, shared part of the begin height 0.5", list(X["pairs"])
    out["tests"] = tidy({
        "A_against_B": {k: {**M[k], "third_estimator_C": C[k], "blur_test_recovered_share_of_a_known_wave": B[k],
                            "amplitude_on_common_rows_corrected_for_blur": dict(A=M[k]["common_rows"]["A"]["amp_corrected"], B=M[k]["common_rows"]["B"]["amp"], C=C[k]["amp_linear_light"] / B[k]["C"])} for k in KEYS},
        "narrow_band_against_random_tilt": {k: {"models_in_time": {NAMES[a]: {b: v for b, v in r.items() if b in ("lnL", "k", "BIC")} for a, r in cached("fit_" + k)["time"].items()},
                                                "models_in_angle": {NAMES[a]: {b: v for b, v in r.items() if b in ("lnL", "k", "BIC")} for a, r in cached("fit_" + k)["angle"].items()},
                                                "samples": cached("fit_" + k)["n"], "quality_factor_time": cached("fit_" + k)["Q_time"], "quality_factor_angle": {a: v for a, v in cached("fit_" + k)["Q_angle"].items() if a in ("best", "range68", "range95")},
                                                "monte_carlo": cached("mc_" + k), "robustness": cached("robust_" + k)} for k in KEYS},
        "equal_frequency_against_equal_angular_period": {
            "note": "Two pairs, each with one camera and similar elevation. fixed_layer = pattern of fixed size at a fixed height in the air (angular period proportional to sin of the elevation); equal_height_step = same change of the meteor's height per cycle (layers of fixed thickness at the meteor). ln_likelihood_ratio: positive favours equal frequency; both laws get the same free natural scatter with the prior named. The variants differ in the coherence allowed for the wave and in the share of the begin-height variance common to all meteors.",
            "default": X["pairs"][main], "variants": {t: {n_: {a: v[a] for a in v if a.startswith(("chi2", "ln_likelihood_ratio_frequency_to_angle"))} for n_, v in X["pairs"][t].items()} for t in tags if t != main}},
        "along_the_streaks": {"note": "ln_likelihood_ratio: positive favours a constant frequency, negative a constant angular period along each streak; averaged over 80 random time axes including deceleration",
                              "sums": X["along"], "single_streaks": {k: cached("along_" + k) for k in KEYS}},
        "both_together_ln_likelihood_ratio_frequency_to_angle": {n_: v + X["along"]["finite coherence"]["sum"] for n_, v in X["pairs"][main]["both pairs"]["ln_likelihood_ratio_frequency_to_angle_common_scatter"].items()},
        "one_camera_against_the_other": X["cameras"], "one_frequency_for_all_four": X["all_four"]})
    with open(os.path.join(OUT, "reconciled_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=False)
    for k in KEYS:
        print(k, {a: out[k][a] for a in ("freq_hz", "freq_err_hz", "freq_err_from_period_hz", "freq_err_from_omega_hz", "period_arcmin", "period_err_arcmin", "amp_arcsec", "amp_err_arcsec", "rms_arcsec", "cycles", "duration_s", "omega_arcsec_s", "omega_err", "range_km", "elev_deg",
                                              "q_best", "q_lo95", "q_hi95", "delta_bic", "p_random_tilt_peak", "p_random_tilt_likelihood_ratio", "delta_bic_angle", "p_random_tilt_peak_angle", "p_random_tilt_likelihood_ratio_angle", "motion_amp_m", "motion_amp_m_err", "motion_speed_m_s", "motion_speed_m_s_err", "motion_accel_m_s2", "motion_accel_m_s2_err")})
    print("both together", out["tests"]["both_together_ln_likelihood_ratio_frequency_to_angle"])


INK, INK2, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894"


def cmd_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": "#bdbdbd", "axes.linewidth": .8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})
    J, X = json.load(open(os.path.join(OUT, "reconciled_summary.json"))), cached("tests")
    fig = plt.figure(figsize=(16.5, 21.5))
    G = fig.add_gridspec(4, 1, hspace=.36, left=.062, right=.985, top=.932, bottom=.265)
    fig.text(.062, .980, "The four wavy meteor streaks in the time domain", fontsize=19, fontweight="bold")
    fig.text(.062, .965, "Horizontal offset from a smooth path. Method A: independent profile fits per pixel step (corrected for blur along the track). Method B: one model fitted to all pixels. Merged: their weighted mean.", fontsize=11, color=INK2)
    rng = np.random.default_rng(4)
    for i, k in enumerate(KEYS):
        S, M = J[k], merge(k)
        T, F = M["T"], cached("fit_" + k)
        H = G[i].subgridspec(2, 2, height_ratios=[3.1, 1], width_ratios=[2.9, 1], hspace=.1, wspace=.13)
        a = fig.add_subplot(H[0, 0])
        t, y, e = M["R"].t_s.values, M["R"].off_arcsec.values, M["R"].off_err_arcsec.values
        ok = M["good"]
        f = M["fitA"]
        yA = (f["trend"] + (M["yA"][ok] - f["trend"]) / M["gain"] - M["shift"]) - np.interp(M["sA"][ok], M["R"].s_arcsec, M["trend"])
        tA, tB = np.interp(M["sA"][ok], T.s_arcsec, T.t_s), np.interp(M["sB"], T.s_arcsec, T.t_s)
        a.fill_between(t, y - e, y + e, color=BLUE, alpha=.16, lw=0)
        a.plot(t, y, color=BLUE, lw=3.4, alpha=.55, solid_capstyle="round", label="merged, with 1-sigma band")
        a.plot(tB, M["yB"] - np.interp(M["sB"], M["R"].s_arcsec, M["trend"]), color=AQUA, lw=1.4, label="method B")
        a.plot(tA, yA, "o", ms=3, color=ORANGE, mew=0, label="method A, single steps")
        a.set_ylim(-52, 52)
        a.set_yticks([-40, -20, 0, 20, 40])
        a.set_ylabel("offset (arcsec)")
        a.set_title(f"{k}   ({CAMERA[k]})", loc="left", fontsize=13, fontweight="bold", pad=20)
        a.text(0, 1.025, "%.1f cycles in %.2f s:  %.1f $\\pm$ %.1f Hz,  %.1f arcmin per cycle,  semi-amplitude %.1f $\\pm$ %.1f arcsec;  range %.0f km, elevation %.1f deg" % (
            S["cycles"], S["duration_s"], S["freq_hz"], S["freq_err_hz"], S["period_arcmin"], S["amp_arcsec"], S["amp_err_arcsec"], S["range_km"], S["elev_deg"]), transform=a.transAxes, fontsize=11, color=INK2)
        b = fig.add_subplot(H[1, 0], sharex=a)
        both = M["both"]
        d = M["a"] - M["b"]
        b.axhline(0, color="#9a9a9a", lw=1)
        b.fill_between(t, -np.hypot(M["ea"], M["eb"]), np.hypot(M["ea"], M["eb"]), where=both, color="#8a8a8a", alpha=.2, lw=0, step="mid")
        b.plot(t[both], d[both], ".", ms=4, color=INK2, mew=0)
        b.set_ylim(-24, 24)
        b.set_yticks([-20, 0, 20])
        b.set_ylabel("A $-$ B")
        b.set_xlim(0, .73)
        plt.setp(a.get_xticklabels(), visible=False)
        if i == 0:
            a.legend(loc="lower left", ncol=3, frameon=False, fontsize=10.5, handlelength=1.6, borderaxespad=.1)
        if i == 3:
            b.set_xlabel("time since the first visible point (s); lower strips: A smoothed to the resolution of B, minus B, against the quoted errors (grey)")
        # amplitude spectrum against random tilt
        c = fig.add_subplot(H[:, 1])
        dd, _ = data(k)
        z = Periodogram(dd)
        q = F["time"]["tilt"]["p"]
        L = np.linalg.cholesky(np.exp(2 * q["sd"]) * c_tilt(np.exp(q["knee"]) * dd.D) + dd.N + 1e-6 * np.eye(dd.n))

        def amp(Y):
            Z = np.atleast_2d(Y) * z.q
            Z = Z - Z @ z.Q @ z.Q.T
            return np.sqrt(2 * ((Z @ z.U.T) ** 2 + (Z @ z.W.T) ** 2) / (z.q ** 2).sum())
        sim = np.percentile(amp(rng.standard_normal((20000, dd.n)) @ L.T), 99, axis=0)
        c.fill_between(z.f, 0, sim, color="#8a8a8a", alpha=.2, lw=0)
        c.plot(z.f, amp(dd.y)[0], color=BLUE, lw=2)
        c.set_xlim(0, 60)
        c.set_ylim(0, 33)
        c.set_title("Amplitude spectrum (arcsec)", loc="left", fontsize=11.5, pad=6)
        c.text(.98, .95, "random tilt instead of a wave:\n$\\Delta$BIC = %.1f\npeak as strong: p %s %s\nquality factor %s" % (
            S["delta_bic"], "<" if S["p_random_tilt_peak"] < 3e-6 else "=", ("%.0e" % (2.5e-6)).replace("e-06", "$\\times10^{-6}$") if S["p_random_tilt_peak"] < 3e-6 else "%.2g" % S["p_random_tilt_peak"],
            ("%.0f (95%%: %.0f to %.0f)" % (S["q_best"], S["q_lo95"], S["q_hi95"])) if S["q_hi95"] and S["q_hi95"] < 900 else "above %.0f (95%%)" % S["q_lo95"]), transform=c.transAxes, ha="right", va="top", fontsize=10.5, color=INK2, linespacing=1.45)
        if i == 0:
            c.annotate("99 % of random-tilt\nseries lie below", (42, np.interp(42, z.f, sim)), xytext=(37, 9.5), fontsize=10, color=INK2, arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=.8))
        if i == 3:
            c.set_xlabel("temporal frequency (Hz)")
    # the two regularities
    H = fig.add_gridspec(1, 3, wspace=.34, left=.062, right=.985, top=.193, bottom=.036)
    yy = {"6194": 3.35, "4861": 2.65, "1dx": 1.35, "spiral": .65}

    def frame(ax, title, sub):
        ax.set_ylim(.1, 3.9)
        ax.set_yticks(list(yy.values()), list(yy), fontsize=11.5, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.axhline(2, color=GRID, lw=.8)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=24)
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=10.5, color=INK2)
    a = fig.add_subplot(H[0, 0])
    main = "finite coherence, shared part of the begin height 0.5"
    v = X["pairs"][main]
    frame(a, "Temporal frequency", "thick: error of the period; thin: with the angular rate, mostly shared by all")
    b = fig.add_subplot(H[0, 1])
    frame(b, "Angular period", "log scale; errors are about the size of the dots or smaller")
    for k in KEYS:
        S = J[k]
        a.plot([S["freq_hz"] - S["freq_err_hz"], S["freq_hz"] + S["freq_err_hz"]], [yy[k]] * 2, color=BLUE, lw=1.4)
        a.plot([S["freq_hz"] - S["freq_err_from_period_hz"], S["freq_hz"] + S["freq_err_from_period_hz"]], [yy[k]] * 2, color=BLUE, lw=5, alpha=.45, solid_capstyle="butt")
        a.plot(S["freq_hz"], yy[k], "o", ms=9, color=BLUE, mec="white", mew=1.5)
        a.text(S["freq_hz"], yy[k] + .2, "%.1f Hz" % S["freq_hz"], ha="center", fontsize=10.5)
        b.plot([S["period_arcmin"] - S["period_err_arcmin"], S["period_arcmin"] + S["period_err_arcmin"]], [yy[k]] * 2, color=BLUE, lw=1.4)
        b.plot(S["period_arcmin"], yy[k], "o", ms=9, color=BLUE, mec="white", mew=1.5)
        b.text(S["period_arcmin"], yy[k] + .2, "%.1f arcmin" % S["period_arcmin"], ha="center", fontsize=10.5)
    a.set_xlim(14.2, 22)
    a.set_xlabel("temporal frequency (Hz)")
    b.set_xscale("log")
    b.set_xlim(7.5, 48)
    b.set_xticks([8, 10, 15, 20, 30, 40], ["8", "10", "15", "20", "30", "40"])
    b.minorticks_off()
    b.set_xlabel("arcmin per cycle")
    for ax, key in ((a, "chi2_equal_frequency"), (b, "chi2_equal_angular_period")):
        for pr, y0 in (("6194 / 4861", 2.08), ("1dx / spiral", .13)):
            ax.text(.985, (y0 - .1) / 3.8, "equal in this pair: $\\chi^2_1$ = %s" % (("%.1f" if v[pr][key] < 10 else "%.0f") % v[pr][key]), transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, color=INK2)
    c = fig.add_subplot(H[0, 2])
    frame(c, "Change of the period along each streak", "bars: 68 % range for a wave of finite coherence")
    for k in KEYS:
        A = cached("along_" + k)
        r = A["models"]["res+tilt"]
        for key, dy, col, mk, lab in (("expected_if_equal_frequency", .24, ORANGE, "D", "expected for constant frequency"), ("expected_if_equal_angle", 0., AQUA, "s", "expected for constant angular period")):
            m, e = 100 * r[key]["median"], 100 * r[key]["err"]
            c.plot([m - e, m + e], [yy[k] + dy] * 2, color=col, lw=2, solid_capstyle="butt")
            c.plot(m, yy[k] + dy, mk, ms=8, color=col, mec="white", mew=1.2, label=lab if k == "6194" else None)
        c.plot(100 * A["observed_change"], yy[k] - .24, "o", ms=9, color=BLUE, mec="white", mew=1.5, label="observed" if k == "6194" else None)
    c.set_xlim(-42, 82)
    c.set_xlabel("change of the angular period from start to end (%)")
    c.legend(*(v[::-1] for v in c.get_legend_handles_labels()), loc="center right", bbox_to_anchor=(1.01, .36), frameon=False, fontsize=10, handletextpad=.3, borderaxespad=.1)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=110)
    print(FIG)


# =============================================================================================== 9  commands
def main(a):
    cmd, arg = (a[0] if a else "all"), a[1:]
    per_key = {"fit": cmd_fit, "robust": cmd_robust, "along": cmd_along, "mc": cmd_mc}
    single = {"merge": cmd_merge, "tests": cmd_tests, "summary": cmd_summary, "plot": cmd_plot}
    if cmd in per_key:
        for k in arg or KEYS:
            per_key[cmd](k)
    elif cmd in single:
        single[cmd]()
    elif cmd == "check":
        for nm, f in (("pixels", cmd_check_pixels), ("blur", cmd_check_blur)):
            if not arg or nm in arg:
                f()
    elif cmd == "all":
        for c in ("merge", "check", "fit", "robust", "along", "mc", "tests", "summary", "plot"):
            main([c])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    main(sys.argv[1:])
