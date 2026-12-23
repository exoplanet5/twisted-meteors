"""Adversarial check of the frequencies, the wave sizes and the atmospheric prediction (task X3).

Everything decisive is recomputed here from the original JPEGs, the Hipparcos catalogue and the balloon files.
No analysis code of the project is imported.  Project results are read only for comparison at the end of a step.

  1 measure()     star solution, streak ridge, period and amplitude of the four waves
  2 frequencies() own meteor geometry with Monte Carlo errors, pairwise test, chance of agreement
  3 coordinates() is the wave periodic in time, in angle, or along a horizontal air layer?
  4 turbulence()  independent Monte Carlo of the image motion (sum of random plane waves), stress tests, bounds
  5 waves()       largest deflection by coherent waves in the measured air; warm air close to the lens; hot plume
  6 helix()       real sideways flight of the meteoroid

Run:  ~/.venvs/astro313/bin/python analysis/attack_atmosphere.py [--plot FILE.png]     (about 1.5 minutes, 2 threads)
Needs ~/JPLDE/hip_main.dat (Hipparcos main catalogue).  Writes attack_atmosphere.json next to this file.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import datetime
import itertools
import json
import sys
import time
import warnings

import astropy.units as u
import numpy as np
import pandas as pd
import sep
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs import WCS
from numba import njit, prange, set_num_threads
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import j0, j1
from scipy.stats import chi2, t as student

warnings.filterwarnings("ignore")
iers.conf.auto_download = False
set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
AS = 206264.806
KEYS = ("6194", "4861", "1dx", "spiral")
FILE = {"6194": "IMG_6194.JPG", "4861": "IMG_4861_left_edge_nearly_undetectable.JPG", "1dx": "_44P8490-2.jpg", "spiral": "spiral_meteor.jpg"}
# mid-exposure UTC (1D X clock corrected with the satellites in the frame), site lat, lon, height
UTC = {"6194": "2013-12-13T18:47:18.1", "4861": "2013-12-13T14:59:53.6", "1dx": "2013-12-13T20:40:02.1", "spiral": "2013-12-13T20:39:28.8"}
SITE = {"6194": (40.3, 117.0, 600.0), "4861": (40.3, 117.0, 600.0), "1dx": (40.6942, 117.1790, 378.0), "spiral": (40.6942, 117.1790, 378.0)}
OFFSET = {"6194": (1236, 924), "4861": (1236, 924), "1dx": (0, 0)}
# straight reference line [px], first visible point along it, stretches left out (stars, faint ends)
LINE = {"6194": ((3700, 1020.5), (4050, 1007.0)), "4861": ((108, 1605), (48, 1699)), "1dx": ((3303.7, 850), (3297.2, 1424)), "spiral": ((453, 165), (490.5, 640))}
FIRST = {"6194": -26.0, "4861": -4.0, "1dx": -16.0, "spiral": -14.0}
LAST = {"6194": 361.0, "4861": 117.0, "1dx": 578.0, "spiral": 488.0}
SKIP = {"6194": [(-99, 95), (118, 130), (225, 236), (345, 999)], "4861": [(-9, 2), (36, 46), (103, 999)], "1dx": [(-99, 45), (565, 999)], "spiral": [(-99, 6), (26, 40), (470, 999)]}
WIN = {"6194": 1.1, "4861": 1.1, "1dx": 1.6, "spiral": 1.6}
OUT = {"task": "X3: frequencies, amplitudes and the atmospheric prediction (adversarial check)", "made_by": "analysis/attack_atmosphere.py"}


# =============================================================================== 1. stars and streaks
def load(key, linear=True):
    a = np.asarray(Image.open(f"{ROOT}/twisted_meteors_images/{FILE[key]}")).astype(np.float32) / 255
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32) if linear else a


def hipparcos():
    rows = []
    with open(os.path.expanduser("~/JPLDE/hip_main.dat"), errors="ignore") as fh:
        for line in fh:
            q = line.split("|")
            try:
                rows.append((float(q[5]), float(q[8]), float(q[9]), float(q[12]), float(q[13])))
            except ValueError:
                pass
    a = np.array(rows); dt = 2013.95 - 1991.25
    a[:, 1] += a[:, 3] / 3.6e6 * dt / np.cos(np.radians(a[:, 2])); a[:, 2] += a[:, 4] / 3.6e6 * dt
    return a[:, :3]


def altaz(key, shift_s=0.0):
    s = SITE[key]
    return AltAz(obstime=Time(UTC[key]) + shift_s * u.s, location=EarthLocation(lat=s[0] * u.deg, lon=s[1] * u.deg, height=s[2] * u.m),
                 pressure=965 * u.hPa, temperature=-5 * u.deg_C, relative_humidity=0.4, obswl=0.55 * u.um)


def unit(alt, az):
    a, z = np.radians(alt), np.radians(az)
    return np.stack([np.cos(a) * np.sin(z), np.cos(a) * np.cos(z), np.sin(a)], -1)


def axes(p):
    """Camera axes (right, up, forward) in the local east-north-up frame from azimuth, altitude, roll [rad]."""
    f = unit(np.degrees(p[1]), np.degrees(p[0])); e = np.array([np.cos(p[0]), -np.sin(p[0]), 0]); v = np.cross(e, f); c, s = np.cos(p[2]), np.sin(p[2])
    return np.stack([c * e + s * v, -s * e + c * v, f])


def project(p, d, c0):
    """Pinhole camera with radial distortion: p = az, alt, roll, f[px], k1, k2, k3, centre shift x, y."""
    q = d @ axes(p).T; x, y = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]; r2 = x * x + y * y; g = 1 + p[4] * r2 + p[5] * r2 ** 2 + p[6] * r2 ** 3
    return np.stack([c0[0] + p[7] + p[3] * x * g, c0[1] + p[8] - p[3] * y * g], -1)


def unproject(p, xy, c0):
    xy = np.asarray(xy, float); X, Y = (xy[..., 0] - c0[0] - p[7]) / p[3], -(xy[..., 1] - c0[1] - p[8]) / p[3]; r = np.hypot(X, Y); t = r.copy()
    for _ in range(50):
        t = t - (t * (1 + p[4] * t ** 2 + p[5] * t ** 4 + p[6] * t ** 6) - r) / (1 + 3 * p[4] * t ** 2 + 5 * p[5] * t ** 4 + 7 * p[6] * t ** 6)
    s = np.where(r > 0, t / np.maximum(r, 1e-12), 1); v = np.stack([X * s, Y * s, np.ones_like(X)], -1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True) @ axes(p)


def star_solution(key, lum, hip):
    """Full-frame camera model from Hipparcos stars; the supplied WCS serves only as first guess at the image centre."""
    H, W = lum.shape; c0 = ((W - 1) / 2, (H - 1) / 2); wide = key in ("6194", "4861"); b = sep.Background(lum.copy(), bw=64, bh=64)
    o = sep.extract(lum - b.back(), 6, err=b.globalrms, minarea=4); o = o[o["a"] / o["b"] < 3]; o = o[np.argsort(-o["flux"])[:4000]]; xy = np.stack([o["x"], o["y"]], -1)
    w = WCS(fits.getheader(f"{HERE}/wcs/c{key}.wcs")); ox, oy = OFFSET[key]; q = w.all_pix2world([[W / 2 - ox, H / 2 - oy], [W / 2 - ox + 200, H / 2 - oy]], 0); q = SkyCoord(q[:, 0] * u.deg, q[:, 1] * u.deg)
    st = hip[hip[:, 0] < (8.6 if wide else 10.5)]; sc = SkyCoord(st[:, 1] * u.deg, st[:, 2] * u.deg); near = q[0].separation(sc).deg < (52 if wide else 17); st, sc = st[near], sc[near]
    aa = sc.transform_to(altaz(key)); up = aa.alt.deg > 1; st = st[up]; D = unit(aa.alt.deg[up], aa.az.deg[up]); qa = q.transform_to(altaz(key))
    p = np.zeros(9); p[:2] = qa[0].az.rad, qa[0].alt.rad; p[3] = 24 / 6.55e-3 if wide else 85 / 6.95e-3; t = unit(qa[1].alt.deg, qa[1].az.deg) @ axes(p).T; p[2] = np.arctan2(t[1], t[0]); T = cKDTree(xy)
    for rad, tol, mag, nf in ((700, 25, 6, 4), (1200, 15, 6.5, 5), (2000, 10, 7, 5), (3400, 6, 7.5, 6), (3400, 3, 9, 7), (3400, 2, 10.5, 9), (3400, 1.5, 10.5, 9), (3400, 1.2, 10.5, 9)):
        pr = project(p, D, c0); s = (D @ axes(p)[2] > 0.5) & (np.hypot(*(pr - c0).T) < rad) & (st[:, 0] < mag) & (pr > 2).all(1) & (pr[:, 0] < W - 3) & (pr[:, 1] < H - 3)
        dd, j = T.query(pr[s]); g = dd < tol; ii, jj = np.where(s)[0][g], j[g]; _, one = np.unique(jj, return_index=True); ii, jj = ii[one], jj[one]
        def res(x): P = p.copy(); P[:nf] = x; return (project(P, D[ii], c0) - xy[jj]).ravel()
        r = least_squares(res, p[:nf], loss="soft_l1", f_scale=0.5, x_scale=np.maximum(np.abs(p[:nf]), 1e-2)); p[:nf] = r.x
    e = np.hypot(*res(r.x).reshape(-1, 2).T); return p, np.array(c0), dict(stars=len(e), median_residual_px=round(float(np.median(e)), 3))


def tie_spiral(cam, lum, hip):
    """The spiral picture is a crop of a 1D X frame from pixel (41, 1357): same lens, same pointing; solve for the time difference."""
    p, c0 = cam[0], cam[1]; H, W = lum.shape; b = sep.Background(lum.copy(), bw=64, bh=64); o = sep.extract(lum - b.back(), 4, err=b.globalrms, minarea=4); xy = np.stack([o["x"], o["y"]], -1); T = cKDTree(xy)
    c1 = c0 - np.array([41, 1357]); f = unproject(p, [[W / 2, H / 2]], c1)[0]; cen = SkyCoord(alt=np.degrees(np.arcsin(f[2])) * u.deg, az=np.degrees(np.arctan2(f[0], f[1])) * u.deg, frame=altaz("1dx")).icrs
    st = hip[hip[:, 0] < 11.5]; st = st[cen.separation(SkyCoord(st[:, 1] * u.deg, st[:, 2] * u.deg)).deg < 4]; sc = SkyCoord(st[:, 1] * u.deg, st[:, 2] * u.deg)
    def pix(dt): a = sc.transform_to(altaz("1dx", dt)); return project(p, unit(a.alt.deg, a.az.deg), c1)
    dt = max(np.arange(-240, 241, 3.0), key=lambda d: (T.query(pix(d))[0] < 2).sum())
    for tol in (3, 2, 1.5):
        dd, j = T.query(pix(dt)); g = dd < tol; dt = least_squares(lambda x: (pix(x[0])[g] - xy[j[g]]).ravel(), [dt], loss="soft_l1", f_scale=0.4, diff_step=1e-2, x_scale=[10]).x[0]
    return p, c1, dict(stars=int(g.sum()), seconds_before_1dx=round(-float(dt), 2))


def on_line(key, s):
    (x0, y0), (x1, y1) = LINE[key]; L = np.hypot(x1 - x0, y1 - y0); s = np.asarray(s, float)
    return np.stack([x0 + (x1 - x0) * s / L, y0 + (y1 - y0) * s / L], -1)


def ridge(img, key):
    """Offset of the streak from the reference line: iterated Gaussian-window first moment, 1 px steps, linear sky removed."""
    a, b = map(np.array, LINE[key]); L = np.hypot(*(b - a)); t = (b - a) / L; n = np.array([-t[1], t[0]]); s = np.arange(0, L + 1e-6, 1.0); w = np.arange(-9, 9.01, 0.25)
    X = a[0] + s[:, None] * t[0] + w[None] * n[0]; Y = a[1] + s[:, None] * t[1] + w[None] * n[1]; xa, ya = max(int(X.min()) - 5, 0), max(int(Y.min()) - 5, 0)
    I = ndi.map_coordinates(img[ya:int(Y.max()) + 6, xa:int(X.max()) + 6].sum(-1).astype(float), [Y - ya, X - xa], order=3, mode="nearest"); edge = np.abs(w) > 5
    c = np.linalg.lstsq(np.stack([np.ones(edge.sum()), w[edge]], 1), ndi.median_filter(I, (15, 1))[:, edge].T, rcond=None)[0]; J = I - (c[0][:, None] + c[1][:, None] * w[None]); noise = J[:, edge].std(); m = np.zeros(len(s))
    for _ in range(60):
        g = np.exp(-0.5 * ((w[None] - m[:, None]) / WIN[key]) ** 2) * J; den = g.sum(1); m = np.clip(m + 1.5 * np.clip((g * (w[None] - m[:, None])).sum(1) / np.where(np.abs(den) > 1e-9, den, np.inf), -1, 1), -5, 5)
    flux = (np.exp(-0.5 * ((w[None] - m[:, None]) / WIN[key]) ** 2) * J).sum(1) * 0.25; err = np.hypot(0.10, 2.0 * noise * WIN[key] / np.maximum(flux, 1e-3)); ok = (err < 1) & (np.abs(m - ndi.median_filter(m, 7)) < 1.2)
    for lo, hi in SKIP[key]:
        ok &= ~((s >= lo) & (s <= hi))
    return s[ok], m[ok], 1 / err[ok]


def sinus(c, y, w, f, x):
    """Quadratic (in pixel position x) plus one sinusoid of frequency f in the coordinate c; weighted least squares."""
    v = (x - x.mean()) / np.ptp(x); B = np.stack([np.ones_like(v), v, v * v, np.cos(2 * np.pi * f * c), np.sin(2 * np.pi * f * c)], 1) * w[:, None]
    q = np.linalg.lstsq(B, y * w, rcond=None)[0]; r = y * w - B @ q; return (r ** 2).sum(), q, r


def best_sinus(c, y, w, x, lo, hi, n=1600):
    f = min(np.linspace(lo, hi, n), key=lambda f: sinus(c, y, w, f, x)[0]); f = min(np.linspace(f * 0.985, f * 1.015, 121), key=lambda f: sinus(c, y, w, f, x)[0]); return (f,) + sinus(c, y, w, f, x)


def half_cycles(x, y, P, smooth=6):
    """Zero crossings of the band-passed ridge (in px along the line); half cycles that touch a gap in the data are dropped."""
    g = np.arange(x[0], x[-1] + 1); v = np.interp(g, x, y); gap = np.array([np.abs(x - q).min() > 1.5 for q in g]); b = ndi.gaussian_filter1d(v, P / smooth) - ndi.uniform_filter1d(ndi.uniform_filter1d(v, int(round(P))), int(round(P / 2)))
    z = np.where(np.diff(np.sign(b)) != 0)[0]; z = z + b[z] / (b[z] - b[z + 1]); use = np.array([not gap[int(q):int(r) + 1].any() for q, r in zip(z[:-1], z[1:])]); return g[0] + z, use


def half_cycle_trend(z, use, x, c):
    """Change of the half-cycle length from start to end in the coordinate c: ln ratio, its error, probability if there is no change."""
    cz = np.interp(z, x, c); h = np.log(np.diff(cz)[use]); m = (0.5 * (cz[1:] + cz[:-1]))[use]; m = (m - m.mean()) / np.ptp(m); b = m @ h / (m @ m); r = h - h.mean() - b * m; c1 = np.corrcoef(r[1:], r[:-1])[0, 1]
    se = np.sqrt(r @ r / (len(h) - 2) / (m @ m) * np.clip((1 + c1) / (1 - c1), 1, 9)); return b, se, float(2 * student.sf(abs(b) / se, len(h) - 2))


def mean_error(h):
    """Relative error of the mean of a series, widened for a positive correlation of neighbours."""
    c = np.clip(np.corrcoef(h[1:], h[:-1])[0, 1], 0, 0.9); return h.std(ddof=1) / h.mean() / np.sqrt(len(h)) * np.sqrt((1 + c) / (1 - c))


# =============================================================================== 2. own geometry of a shower meteor
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def ecef(lat, lon, h):
    a, e2, p, l = 6378.137, 0.00669437999014, np.radians(lat), np.radians(lon); N = a / np.sqrt(1 - e2 * np.sin(p) ** 2)
    return np.array([(N + h) * np.cos(p) * np.cos(l), (N + h) * np.cos(p) * np.sin(l), (N * (1 - e2) + h) * np.sin(p)])


def height(P):
    a, e2 = 6378.137, 0.00669437999014; P = np.atleast_2d(P); r = np.hypot(P[:, 0], P[:, 1]); la = np.arctan2(P[:, 2], r * (1 - e2))
    for _ in range(6):
        N = a / np.sqrt(1 - e2 * np.sin(la) ** 2); h = r * np.cos(la) + P[:, 2] * np.sin(la) - a * a / N; la = np.arctan2(P[:, 2], r * (1 - e2 * N / (N + h)))
    return r * np.cos(la) + P[:, 2] * np.sin(la) - a * a / (a / np.sqrt(1 - e2 * np.sin(la) ** 2))


def enu(lat, lon):
    p, l = np.radians(lat), np.radians(lon)
    return np.array([[-np.sin(l), np.cos(l), 0], [-np.sin(p) * np.cos(l), -np.sin(p) * np.sin(l), np.cos(p)], [np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)]]).T


def flight(ra, de, vg, day, P0):
    """Ground-relative velocity [km/s] of a meteoroid with geocentric radiant (J2000): precession, sidereal time, zenith attraction, Earth rotation."""
    T = day / 36525; k = np.radians(1 / 3600); pm = rz(-(2306.2181 * T + 1.09468 * T * T) * k) @ ry((2004.3109 * T - 0.42665 * T * T) * k) @ rz(-(2306.2181 * T + 0.30188 * T * T) * k)
    a, d = np.radians(ra), np.radians(de); g = rz(np.radians((280.46061837 + 360.98564736629 * day) % 360)) @ pm @ np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    r = np.linalg.norm(P0); z = P0 / r; vi = np.sqrt(vg ** 2 + 2 * 398600.44 / r); zg = np.arccos(g @ z); za = zg
    for _ in range(60):
        za = zg - 2 * np.arctan((vi - vg) / (vi + vg) * np.tan(za / 2))
    s = g - (g @ z) * z; s /= np.linalg.norm(s); return -vi * (np.cos(za) * z + np.sin(za) * s) - np.cross([0, 0, 7.292115e-5], P0)


def track(site, iso, dirs, ra=113.25, de=32.36, vg=33.85, H0=97.0, loss=0.0):
    """Clock, range and height along the streak. dirs: apparent unit vectors (east, north, up), first = first visible point at height H0 [km]."""
    alt = np.degrees(np.arcsin(dirs[:, 2])); az = np.arctan2(dirs[:, 0], dirs[:, 1]); alt = alt - 1 / np.tan(np.radians(alt + 7.31 / (alt + 4.4))) / 60 * 965 / 1010 * 283 / 268     # Bennett refraction
    a = np.radians(alt); E = np.stack([np.cos(a) * np.sin(az), np.cos(a) * np.cos(az), np.sin(a)], 1) @ enu(*site[:2]).T; o = ecef(site[0], site[1], site[2] / 1e3)
    day = (datetime.datetime.fromisoformat(iso) - datetime.datetime(2000, 1, 1, 12)).total_seconds() / 86400; n = np.linalg.svd(E)[2][2]; n *= np.sign(n @ np.cross(E[0], E[-1]))
    e1 = E[0] - (E[0] @ n) * n; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); s = np.arctan2(E @ e2, E @ e1); s = s - s[0]; lo, hi = 0.0, 3000.0
    for _ in range(50):
        m = 0.5 * (lo + hi); lo, hi = (m, hi) if height(o + m * e1)[0] < H0 else (lo, m)
    P0 = o + lo * e1; V = flight(ra, de, vg, day, P0); v0 = np.linalg.norm(V); miss = np.degrees(np.arcsin(V / v0 @ n)); w = V - (V @ n) * n; w /= np.linalg.norm(w)
    L = lo * np.sin(s) / ((w @ e2) * np.cos(s) - (w @ e1) * np.sin(s)); P = P0 + L[:, None] * w; H = height(P); Lf = np.linspace(0, L[-1], 1500); vf = np.interp(Lf, L, v0 - loss * np.exp(-(H - H[-1]) / 6))
    t = np.interp(L, Lf, np.r_[0, np.cumsum(np.diff(Lf) * (1 / vf[1:] + 1 / vf[:-1]) / 2)]); return dict(s=s * AS, t=t, R=np.linalg.norm(P - o, axis=1), H=H, alt=alt, miss=miss, v0=v0)


def measure(plot):
    hip = hipparcos(); D = {}; cam = {}; res = {}
    for k in KEYS:
        img = load(k); lum = img.sum(-1)
        cam[k] = star_solution(k, lum, hip) if k != "spiral" else tie_spiral(cam["1dx"], lum, hip); p, c0, info = cam[k]
        x, y, w = ridge(img, k); xr, yr, wr = ridge(load(k, linear=False), k); del img, lum
        a, b = map(np.array, LINE[k]); tt = (b - a) / np.hypot(*(b - a)); n = np.array([-tt[1], tt[0]]); m = on_line(k, x.mean()); v = unproject(p, np.array([m - 5 * n, m + 5 * n]), c0); across = np.arccos(v[0] @ v[1]) * AS / 10
        g = track(SITE[k], UTC[k], unproject(p, on_line(k, np.r_[FIRST[k], x]), c0)); t, s, e = g["t"][1:], g["s"][1:], np.degrees(np.arcsin(unproject(p, on_line(k, x), c0)[:, 2])); sky = unproject(p, on_line(k, [x[0], x[-1]]), c0); az = np.unwrap(np.arctan2(sky[:, 0], sky[:, 1]))
        full = track(SITE[k], UTC[k], unproject(p, on_line(k, np.linspace(FIRST[k], LAST[k], 201)), c0)); ref = json.load(open(f"{HERE}/meteor/timeaxis_summary.json"))["streaks"][k]
        L = np.ptp(s); fa, chi, q, r = best_sinus(s, y, w, x, 2 / L, np.ptp(x) / L / 4); base = sinus(s, y, w * 1.0, 1e-9, x)[0]; frw, _, qr, _ = best_sinus(s if len(xr) == len(x) else np.interp(xr, x, s), yr, wr, xr, 0.9 * fa, 1.1 * fa, 200)
        P = 1 / fa / (L / np.ptp(x)); h = (x - x.mean()) / np.ptp(x); V = np.stack([np.ones_like(h), h, h * h], 1); d = y - V @ (np.linalg.lstsq(V * w[:, None], y * w, rcond=None)[0]); z, use = half_cycles(x, y, P); half = np.diff(z)[use]
        rms = np.sqrt(np.average(d ** 2, weights=w ** 2)) * across; mid = len(t) // 2
        res[k] = dict(camera=info, elevation_start_end_deg=[round(float(g["alt"][1]), 2), round(float(g["alt"][-1]), 2)], streak_from_vertical_deg=round(float(np.degrees(np.arctan(abs(az[1] - az[0]) * np.cos(np.radians(e.mean())) / np.radians(abs(e[-1] - e[0]))))), 1), arcsec_per_px_along=round(float(L / np.ptp(x)), 2), arcsec_per_px_across=round(float(across), 2),
                      angular_rate_arcsec_s=round(float(np.gradient(s, t)[mid]), 0), range_km=round(float(g["R"][mid]), 1), height_km=round(float(g["H"][mid]), 1), radiant_miss_deg=round(float(g["miss"]), 2),
                      whole_visible_streak=dict(mid_rate_arcsec_s=round(float(np.gradient(full["s"], full["t"])[100])), project_mid_rate=round(ref["mid_streak"]["omega_arcsec_per_s"]), duration_s=round(float(full["t"][-1]), 3), project_duration_s=ref["duration_s"], end_height_km=round(float(full["H"][-1]), 1)),
                      period_px=round(float(P), 2), period_arcmin=round(float(1 / fa / 60), 2), cycles=round(float(fa * L), 2), semi_amplitude_px=round(float(np.hypot(q[3], q[4])), 3), semi_amplitude_arcsec=round(float(np.hypot(q[3], q[4]) * across), 1), rms_arcsec=round(float(rms), 1),
                      without_tone_curve_correction=dict(period_arcmin=round(float(1 / frw / 60), 2), semi_amplitude_arcsec=round(float(np.hypot(qr[3], qr[4]) * across), 1)), half_cycles=len(half), half_cycle_scatter=round(float(half.std(ddof=1) / half.mean()), 3), period_error_from_half_cycles=round(float(mean_error(half)), 3))
        D[k] = dict(x=x, y=y, w=w, t=t, s=s, e=e, d=d, z=z, use=use, across=across, P=1 / fa, tilt=np.radians(res[k]["streak_from_vertical_deg"]), r=r, H=g["H"][1:], R=g["R"][1:]); print(k, json.dumps(res[k]))
    rec = json.load(open(f"{HERE}/meteor/reconciled_summary.json"))
    OUT["1_measurement"] = dict(method="own star solutions (Hipparcos), own ridge estimator, one sinusoid + quadratic", streaks=res)
    if plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(4, 2, figsize=(17, 13))
        for i, k in enumerate(KEYS):
            q = D[k]
            for j, (c, nm) in enumerate(((q["t"], "time [s]"), (1 / np.tan(np.radians(q["e"])), "cot(elevation) = distance along a flat air layer"))):
                L = np.ptp(c); f, chi, co, r = best_sinus(c, q["y"], q["w"], q["x"], 4 / L, 18 / L); tot = sinus(c, q["y"], q["w"], 1e-9, q["x"])[0]; h = (q["x"] - q["x"].mean()) / np.ptp(q["x"]); par = co[0] + co[1] * h + co[2] * h * h
                ax[i, j].plot(c, (q["y"] - par) * q["across"], ".", ms=3); ax[i, j].plot(c, (co[3] * np.cos(2 * np.pi * f * c) + co[4] * np.sin(2 * np.pi * f * c)) * q["across"], "r", lw=1); ax[i, j].set_title(f"{k}: one sinusoid in {nm}, R2 = {1 - chi / tot:.2f}"); ax[i, j].set_ylabel("arcsec")
        plt.tight_layout(); plt.savefig(plot, dpi=60)
    return D, cam, res


def frequencies(D, cam, res, turb_f):
    """Geometry Monte Carlo: begin height 97 +- 3 km for every meteor on its own, radiant scatter 0.26/0.53 deg, speed, site of the 6D +- 1 deg, loss of speed 0-2.5 km/s."""
    rng = np.random.default_rng(5); N = 400; F = {k: np.zeros(N) for k in KEYS}; dirs = {k: unproject(cam[k][0], on_line(k, np.r_[FIRST[k], np.linspace(D[k]["x"][0], D[k]["x"][-1], 12)]), cam[k][1]) for k in KEYS}
    for i in range(N):
        vg = rng.normal(33.85, 0.35); ds = rng.uniform(-1, 1, 2); rs = rng.normal(0, 0.1, 2)
        for k in KEYS:
            s, d = SITE[k], dirs[k]; r = rng.normal(0, 0.26 if rng.random() < 0.65 else 0.53, 2) + rs
            if k in ("6194", "4861"):
                s2 = (s[0] + ds[0], s[1] + ds[1], s[2]); d = d @ enu(*s[:2]).T @ enu(*s2[:2]); s = s2
            g = track(s, UTC[k], d, 113.25 + r[0] / 0.844, 32.36 + r[1], vg + rng.normal(0, 0.35), rng.normal(97, 3), rng.uniform(0, 2.5)); F[k][i] = (g["s"][-1] - g["s"][1]) / (g["t"][-1] - g["t"][1]) / D[k]["P"]
    pe = {k: max(res[k]["period_error_from_half_cycles"], {"6194": 0.030, "4861": 0.055, "1dx": 0.011, "spiral": 0.006}[k]) for k in KEYS}     # not smaller than in R1
    S = {k: np.log(F[k]) + rng.normal(0, pe[k], N) for k in KEYS}; o = {k: dict(hz=round(float(np.exp(np.median(S[k]))), 1), err=round(float(np.exp(np.median(S[k])) * S[k].std()), 1), err_period=round(float(np.exp(np.median(S[k])) * pe[k]), 1)) for k in KEYS}
    pair = {}
    for a, b in itertools.combinations(KEYS, 2):
        q = S[a] - S[b]; pair[f"{a}/{b}"] = [round(float(np.median(q)), 3), round(float(q.std()), 3)]
    (o1, s1), (o2, s2) = np.abs(pair["6194/4861"]), np.abs(pair["1dx/spiral"]); cm = (S["1dx"] + S["spiral"] - S["6194"] - S["4861"]) / 2
    M = 1000000; lu = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), M)); ch = {}
    for nm, f in (("log-uniform over all that each streak can hold", (lu(3.7, 180), lu(3, 55), lu(2.5, 190), lu(2.3, 160))), ("log-uniform 5-60 Hz", [lu(5, 60) for _ in range(4)]), ("log-uniform 10-30 Hz", [lu(10, 30) for _ in range(4)]), ("strongest wave of simulated turbulence", [rng.choice(turb_f[k], M) for k in KEYS])):
        a, b = np.abs(np.log(f[0] / f[1])), np.abs(np.log(f[2] / f[3])); ch[nm] = dict(pair_6D=round(float((a <= o1).mean()), 3), pair_1DX=round(float((b <= o2).mean()), 3), both=round(float(((a <= o1) & (b <= o2)).mean()), 4), both_within_1_sigma=round(float(((a <= s1) & (b <= s2)).mean()), 4), all_four_as_close_as_measured=round(float((np.ptp(np.log(np.array(f)), axis=0) <= np.ptp([np.median(S[k]) for k in KEYS])).mean()), 5))
    # odds between laws, one common natural scatter tau with log-uniform prior 1 % to a factor e
    tau = np.geomspace(0.01, np.e, 3000); wt = np.gradient(np.log(tau)); wt /= wt.sum()
    def Z(d, s): return float((np.prod([np.exp(-a * a / 2 / (b * b + 2 * tau ** 2)) / np.sqrt(2 * np.pi * (b * b + 2 * tau ** 2)) for a, b in zip(d, s)], 0) * wt).sum())
    dP = [np.log(D["6194"]["P"] / D["4861"]["P"]), np.log(D["1dx"]["P"] / D["spiral"]["P"])]; sP = [np.hypot(pe["6194"], pe["4861"]), np.hypot(pe["1dx"], pe["spiral"])]; unrel = lambda W: np.prod([(W - d) / W ** 2 for d in (o1, o2)])
    OUT["2_frequencies"] = dict(own_values_hz=o, ln_ratio_of_pairs=pair, chi2_equal_within_cameras_2dof=round(float((o1 / s1) ** 2 + (o2 / s2) ** 2), 2), camera_difference_ln_ratio=[round(float(np.median(cm)), 3), round(float(cm.std()), 3)], chance_that_unrelated_waves_agree_as_well=ch,
        odds=dict(equal_frequency_to_equal_angular_period=round(Z([o1, o2], [s1, s2]) / Z(dP, sP)), equal_frequency_to_unrelated_frequencies={f"factor {np.exp(W):.0f} wide": round(float(Z([o1, o2], [s1, s2]) / unrel(W)), 1) for W in (3.9, 2.5, 1.1)}, note="air does not predict one angular period for two pictures taken 3.8 h apart in opposite directions; the second line is the comparison that matters"))
    print(json.dumps(OUT["2_frequencies"]))


# =============================================================================== 3. in which coordinate is the wave periodic?
def coordinates(D):
    """time: camera, or air blown past it. angle: pattern at a fixed distance. ln tan(e/2): round eddies in a horizontal layer.
    cot e: wave of fixed horizontal wavelength in a horizontal layer (billows, gravity waves, corrugated inversion); its angular period goes as sin^2(e)."""
    o = {}
    for k in KEYS:
        q = D[k]; e = np.radians(q["e"]); c = {"time": q["t"], "angle": q["s"], "round eddies in a flat layer": -np.log(np.tan(e / 2)), "wave in a flat layer": 1 / np.tan(e)}; tot = sinus(q["t"], q["y"], q["w"], 1e-9, q["x"])[0]; f = {}
        for n, v in c.items():
            L = np.ptp(v); f[n] = best_sinus(v, q["y"], q["w"], q["x"], 4 / L, 18 / L)
        r = min(f.values(), key=lambda a: a[1])[3]; r = r - r.mean(); ac = np.correlate(r, r, "full")[len(r) - 1:] / (r @ r); j = max(int(np.argmax(ac < 0.05)), 1); ne = len(r) / (1 + 2 * ac[1:j].sum())
        o[k] = dict(elevation_deg=[round(float(q["e"][0]), 2), round(float(q["e"][-1]), 2)], predicted_period_change_flat_wave_percent=round(float(100 * ((np.sin(e[-1]) / np.sin(e[0])) ** 2 - 1))), effective_points=round(float(ne)), R2={n: round(float(1 - a[1] / tot), 2) for n, a in f.items()}, ln_likelihood_against_time={n: round(float(-ne / 2 * np.log(a[1] / f["time"][1])), 1) for n, a in f.items()})
        q3 = {n: half_cycle_trend(q["z"], q["use"], q["x"], v) for n, v in c.items()}
        o[k]["change_of_half_cycle_length_start_to_end_percent"] = {n: [round(float(100 * (np.exp(v[0]) - 1))), round(float(100 * v[1]))] for n, v in q3.items()}; o[k]["probability_of_that_change_if_regular"] = {n: round(v[2], 4) for n, v in q3.items()}
        if k in ("1dx", "spiral"):
            fit = lambda v: best_sinus(v, q["y"], q["w"], q["x"], 4 / np.ptp(v), 18 / np.ptp(v), 900)[1]; o[k]["layer_leaning_towards_the_camera_ln_likelihood_against_time"] = {f"{d} deg": round(float(-ne / 2 * np.log(fit(1 / np.tan(e + np.radians(d))) / f["time"][1])), 1) for d in (5, 10, 12, 15, 20, 25, 30, 40)}
            em = e.mean(); lim = 0.5 * q["P"] / (2 * np.pi * AMP[k] * np.sin(em)); az = np.tan(q["tilt"]) / np.cos(em); o[k]["best_R2_flat_layer_any_wave_direction_without_strong_focusing"] = round(float(max(1 - fit(1 / np.tan(e) * (1 + g * az * (e - em))) / tot for g in np.linspace(-lim, lim, 7))), 2)
        print(k, json.dumps(o[k]))
    fisher = lambda p: round(float(chi2.sf(-2 * np.sum(np.log(np.maximum(p, 1e-6))), 2 * len(p))), 3); both = {}
    for src in ("own", "ridge", "ridge_A", "ridge_B"):                    # same test on the project's ridges, three smoothing widths
        for sm in (5, 6, 8):
            p = {"time": [], "angle": []}
            for k in ("6194", "4861"):
                P = D[k]["P"] / (np.ptp(D[k]["s"]) / np.ptp(D[k]["x"]))
                if src == "own":
                    x, y, t, a = (D[k][c] for c in ("x", "y", "t", "s"))
                else:
                    r, ta = (pd.read_csv(f"{HERE}/meteor/{f}_{k}.csv", comment="#") for f in (src, "timeaxis")); r = r.dropna(subset=["off_arcsec"]); q = ta[["x_px", "y_px"]].values; v = q[-1] - q[0]; v = v / np.hypot(*v); x = (r[["x_px", "y_px"]].values - q[0]) @ v; i = np.argsort(x); x, y = x[i], r["off_arcsec"].values[i]; t, a = (np.interp(x, (q - q[0]) @ v, ta[c]) for c in ("t_s", "s_arcsec"))
                z, use = half_cycles(x, y, P, sm); p["time"].append(half_cycle_trend(z, use, x, t)[2]); p["angle"].append(half_cycle_trend(z, use, x, a)[2])
            both[f"{src}, smoothing P/{sm}"] = {n: fisher(v) for n, v in p.items()}
    print(json.dumps(both)); OUT["3_which_coordinate"] = dict(both_24mm_frames_probability_if_regular=both, note="R2 = share of the variance explained by one strictly periodic wave in that coordinate; likelihood uses the correlation of the residuals; change of half-cycle length: 0 is expected if the wave is regular in that coordinate", streaks=o)


# =============================================================================== 4. turbulence, independent engine
def hv(h, A, v): return 0.00594 * (v / 27) ** 2 * (1e-5 * h) ** 10 * np.exp(-h / 1000) + 2.7e-16 * np.exp(-h / 1500) + A * np.exp(-h / 100)
def jet(h, vt, vg=5.0): return vg + vt * np.exp(-((h - 9400) / 4800) ** 2)
def r0(J, lam=5e-7): return (0.423 * (2 * np.pi / lam) ** 2 * J) ** -0.6
def fwhm(J, lam=5e-7): return 0.98 * lam / r0(J, lam) * AS
def J_of(f, lam=5e-7): return (0.98 * lam / (f / AS)) ** (-5 / 3) / (0.423 * (2 * np.pi / lam) ** 2)


def layers(cn2, n=40):
    e = np.geomspace(1, 2e4, n + 1); return np.sqrt(e[1:] * e[:-1]), np.array([np.trapezoid(cn2(x), x) for x in np.linspace(e[:-1], e[1:], 40).T])


@njit(parallel=True, fastmath=True)
def synth(a, w, ph, t):
    out = np.zeros((a.shape[0], len(t)))
    for r in prange(a.shape[0]):
        for m in range(a.shape[1]):
            for i in range(len(t)):
                out[r, i] += a[r, m] * np.cos(w[r, m] * t[i] + ph[r, m])
    return out


def opd_psd(k, J, L0, l0, slope):
    """2-D power spectrum of the optical path. slope != 11/3 keeps the structure function at 10 cm; l0 > 0 adds the Hill bump."""
    C = 2 * np.pi * 0.033 * J
    if slope != 11 / 3:
        q = np.geomspace(1e-3, 1e4, 20000); s = lambda a: np.trapezoid(q * (1 - j0(q * 0.1)) * q ** -a, q); C = C * s(11 / 3) / s(slope)
    P = C * (k * k + (2 * np.pi / L0) ** 2) ** (-slope / 2); x = k * l0 / 3.3; return P * (1 + 1.802 * x - 0.254 * x ** (7 / 6)) * np.exp(-x * x) if l0 else P


# aperture [m], elevation [deg], angular rate [arcsec/s], ridge length [arcsec], sigma of the image blur [arcsec], arcsec per px
GEO = {"6194": (0.00857, 35.6, 36200, 14740, 40, 50.0), "4861": (0.00857, 40.9, 9600, 4660, 31, 43.6), "1dx": (0.0708, 9.05, 15200, 9000, 19, 17.4), "spiral": (0.0708, 6.65, 12290, 8000, 19, 17.35)}
RMS = {"6194": 15.6, "4861": 8.3, "1dx": 15.5, "spiral": 21.4}          # measured offsets, noise removed (reconciled values; own ones agree)
AMP = {"6194": 20.8, "4861": 10.6, "1dx": 20.1, "spiral": 27.9}         # semi-amplitudes


def motion(key, h, J, wind, L0=25.0, l0=0.0, slope=11 / 3, R=150, M=2500, seed=0, geo=None, fresnel=True):
    """Sideways image motion along the streak: M random plane waves per realisation, drawn over layers, scales and directions."""
    D, el, om, L, psf, px = geo or GEO[key]; rng = np.random.default_rng(seed); s = 1 / np.sin(np.radians(el)); d, Js, om = h * s, J * s, om / AS; T = L / AS / om; t = np.arange(0, T, px / AS / om)
    p = np.sqrt(Js); p = p / p.sum(); i = rng.choice(len(h), (R, M), p=p); lo, hi = 2 * np.pi / min(L0, 3000.0) / 30, 40 / D; k = np.exp(rng.uniform(np.log(lo), np.log(hi), (R, M))); th = rng.uniform(0, 2 * np.pi, (R, M))
    var = opd_psd(k, Js[i], L0, l0, slope) * k * k / (M * p[i] / np.log(hi / lo) / (2 * np.pi)); x = k * D / 2; w = k * (-np.cos(th) * wind[i] - np.sin(th) * d[i] * om)
    a = k * np.cos(th) * 2 * j1(x) / x * (np.cos(k * k * d[i] * 5.5e-7 / (4 * np.pi)) if fresnel else 1) * np.sqrt(2 * var) * np.exp(-0.5 * (w * psf / AS / om) ** 2); y = synth(a, w, rng.uniform(0, 2 * np.pi, (R, M)), t) * AS
    v = np.linspace(-0.5, 0.5, len(t)); Q, _ = np.linalg.qr(np.stack([np.ones_like(v), v, v * v], 1)); r = y - (y @ Q) @ Q.T; f = np.linspace(1.5 / T, 1 / (4 * px / AS / om), 200); b = []
    for ff in f:
        B = np.stack([np.cos(2 * np.pi * ff * t), np.sin(2 * np.pi * ff * t)], 1); B, _ = np.linalg.qr(B - Q @ (Q.T @ B)); b.append(((r @ B) ** 2).sum(1))
    b = np.array(b); return r.std(1), b.max(0) / (r ** 2).sum(1), f[b.argmax(0)]


def turbulence(res):
    o = {"independent_prediction": {}, "stress_tests_ratio_to_4_arcsec_case": {}}; med = lambda *a, **k: float(np.median(motion(*a, **k)[0])); sa = json.load(open(f"{ROOT}/sims/sim_A.json"))
    prof = {}; h, J = layers(lambda x: hv(x, 4e-14, 40)); prof["Beijing winter 2.0in"] = (h, J * J_of(2.0) / J.sum(), jet(h, 60)); h, J = layers(lambda x: hv(x, 1.7e-14, 21)); prof["HV5/7"] = (h, J, jet(h, 30))
    h, J = layers(lambda x: hv(x, 1.7e-13, 21) + 3e-13 * np.maximum(x, 0.5) ** (-2 / 3) * np.exp(-x / 30)); prof["ground layer 4in"] = (h, J * J_of(4.0) / J.sum(), jet(h, 30)); tf = {}
    for n, (h, J, w) in prof.items():
        for k in KEYS:
            many = n.startswith("Beijing"); r, R2, f = motion(k, h, J, w, R=1200 if many else 150, M=1500 if many else 2500); D, el = GEO[k][:2]; Jl = J.sum() / np.sin(np.radians(el)); obs = max(res[k]["rms_arcsec"], 0); q = dict(textbook_G_tilt_all_scales=round(float(np.sqrt(0.170) * 5e-7 / D * (D / r0(Jl)) ** (5 / 6) * AS), 2), recorded_rms=round(float(np.median(r)), 2), project_sim_A=round(sa[k][n]["rms"][1], 2), measured_over_predicted=round(RMS[k] / float(np.median(r)), 1))
            if many:
                tf[k] = f; q["chance_of_the_measured_regularity"] = round(float((R2 >= json.load(open(f"{ROOT}/sims/observed.json"))[k]["R2"]).mean()), 4); q["strongest_wave_hz_16_50_84"] = [round(float(v), 1) for v in np.percentile(f, [16, 50, 84])]
            o["independent_prediction"].setdefault(k, {})[n] = q
        print(n, {k: o["independent_prediction"][k][n] for k in KEYS})
    h, J, w = prof["ground layer 4in"]; ref = {k: med(k, h, J, w) for k in KEYS}; low = h < 10
    for n, kw in (("outer scale 300 m", dict(L0=300.0)), ("outer scale 3 km", dict(L0=3000.0)), ("inner scale 10 mm with Hill bump", dict(l0=0.01)), ("spectral slope 3.33 (rough)", dict(slope=3.33)), ("spectral slope 3.9 (smooth), outer scale 300 m", dict(slope=3.9, L0=300.0)), ("no Fresnel term", dict(fresnel=False)), ("no wind", dict(wind=0 * w)), ("wind x 3", dict(wind=3 * w)), ("all turbulence in the lowest 10 m", dict(J=low * J.sum() / low.sum())), ("8 arcsec seeing", dict(J=J * J_of(8.0) / J_of(4.0))), ("8 arcsec seeing, rough spectrum, Hill bump, all in the lowest 10 m", dict(J=low * J.sum() / low.sum() * J_of(8.0) / J_of(4.0), slope=3.33, l0=0.01))):
        o["stress_tests_ratio_to_4_arcsec_case"][n] = {k: round(med(k, h, kw.get("J", J), kw.get("wind", w), **{a: b for a, b in kw.items() if a not in ("J", "wind")}) / ref[k], 2) for k in KEYS}; print(n, o["stress_tests_ratio_to_4_arcsec_case"][n])
    o["measured_over_4_arcsec_case"] = {k: round(RMS[k] / ref[k], 1) for k in KEYS}
    # motion cannot exceed the blur of a long exposure through the same air: FWHM = 2.355 sigma, for any aperture, spectrum or strength
    o["hard_bound_on_seeing"] = {k: dict(line_of_sight_fwhm_arcsec=round(2.355 * RMS[k]), zenith_fwhm_arcsec=round(2.355 * RMS[k] * np.sin(np.radians(GEO[k][1])) ** 0.6)) for k in KEYS}
    near = {}
    for k in KEYS:                                                   # irregular warm air within 1 m of the lens, eddies up to 0.3 m, best wind
        b = []
        for v in (0.3, 1.0, 3.0):
            g = (GEO[k][0], 90.0) + GEO[k][2:]; need = 1e-10 * (RMS[k] / med(k, np.array([1.0]), np.array([1e-10]), np.array([v]), L0=0.3, geo=g)) ** 2; k0 = 2 * np.pi / 0.3; q = np.geomspace(1e-3 * k0, 1e5 * k0, 20000); b.append((float(np.sqrt(0.033 * np.trapezoid(4 * np.pi * q * q * (q * q + k0 * k0) ** (-11 / 6), q) * need / 1.09e-6 ** 2)), v))
        near[k] = dict(temperature_rms_K_over_1_m=round(min(b)[0], 1), at_air_speed_m_s=min(b)[1])
    o["irregular_warm_air_within_1_m_of_the_lens"] = near; OUT["4_turbulence"] = o; print(o["hard_bound_on_seeing"], near); return tf


# =============================================================================== 5. coherent waves
def billow_slope():
    """Shear layer rolled up in a Stuart cat's-eye flow: first harmonic of d/dx of the column-integrated temperature, per unit temperature step."""
    x = np.linspace(0, 2 * np.pi, 384, endpoint=False); z = np.linspace(-6, 6, 601); X, Z = np.meshgrid(x, z, indexing="ij"); best = 0.0
    for rho in (0.3, 0.5, 0.7):
        for T in (1, 2, 3, 4, 6, 8, 12, 20):
            a, b = X.copy(), Z.copy(); n = 12 * T; h = T / n; v = lambda a, b: (np.sinh(b) / (np.cosh(b) - rho * np.cos(a)), -rho * np.sin(a) / (np.cosh(b) - rho * np.cos(a)))
            for _ in range(n):
                p = v(a, b); p = v(a - h / 2 * p[0], b - h / 2 * p[1]); a, b = a - h * p[0], b - h * p[1]
            best = max(best, abs(np.fft.rfft(np.trapezoid(np.tanh(b) - np.tanh(Z), z, axis=1))[1]) / len(x) * 2 / 2)
    return best


def waves(D):
    snd = {}
    for st, t in itertools.product(("54511", "54218"), ("2013121312", "2013121400")):
        d = pd.read_csv(f"{HERE}/weather/sounding_{st}_{t}.csv"); snd[f"balloon {st} {t}"] = [d[c].values.astype(float) for c in ("z_m", "p_hPa", "T_K", "theta_K")]
    for t, d in pd.read_csv(f"{HERE}/weather/era5ml_jinshanling_20131213.csv").groupby("time"):
        d = d.sort_values("z_m"); snd["ERA5 " + t[5:16]] = [d[c].values.astype(float) for c in ("z_m", "p_hPa", "T_K", "theta_K")]
    sd = json.load(open(f"{ROOT}/sims/sim_D.json")); s0 = billow_slope(); o = dict(largest_sinusoidal_slope_of_billows=round(float(s0), 2), streaks={})
    for k in KEYS:
        site = SITE[k][2]; e = np.radians(np.linspace(D[k]["e"][0], D[k]["e"][-1], 240)); em = e.mean(); P = D[k]["P"] / AS; best = (0,); N = np.ptp(D[k]["s"]) / D[k]["P"]
        def series(q, hc, frac, tilt):
            """Horizontal deflection [arcsec] by an internal wave of displacement slope 1 (breaking limit) across the view, depth hc*frac, phase planes along the line of sight (tilt) or upright."""
            z, p, T, th = q; kx = 2 * np.pi * np.sin(em) ** 2 / (P * hc); kz = -kx / np.tan(em) if tilt else 0.0; zz = np.linspace(hc * (1 - frac / 2), hc * (1 + frac / 2), 401); za = zz + max(site, z[0] + 1); Th, TT, pp = (np.interp(za, z, v) for v in (th, T, p))
            g = 79e-6 * pp / TT / Th * np.gradient(Th, zz) * np.cos(np.pi * (zz - hc) / (hc * frac)) ** 2; return -np.trapezoid(g[:, None] * np.sin(kx * zz[:, None] / np.tan(e)[None] + kz * zz[:, None]), zz, axis=0) / np.sin(e) * AS
        for tilt in (True, False):
            b = (0,); low4 = low4 if not tilt else 0.0
            for (n, q), hc, frac in itertools.product(snd.items(), np.geomspace(20, 13000, 45), (0.005, 0.02, 0.1, 0.2, 0.45) if not tilt else (0.05, 0.1, 0.2, 0.45)):
                if hc * 1.25 + max(site, q[0][0]) < q[0][-1]:
                    v = float(np.sqrt(2 * np.mean(series(q, hc, frac, tilt) ** 2))); b = max(b, (v, n, round(float(hc)), frac)); low4 = max(low4, v if hc < 4000 else 0)
            if tilt: best = b
            else: up = b
        # theta step needed if it sits in one coherent layer at the best place: alpha = slope * C p/(T theta) * dtheta / sin e
        z, p, T, th = snd["balloon 54511 2013121312"]; dn = 79e-6 * 705 / 258.0 / 285.0
        need = AMP[k] / AS * np.sin(em) / dn
        lam = np.geomspace(0.004, 1, 1500); kk = 2 * np.pi / lam; x = kk * GEO[k][0] / 2; TL = AMP[k] / AS / (1.09e-6 * kk * np.maximum(np.abs(2 * j1(x) / x), 1e-9)); i = TL.argmin(); f = {"6194": 17.2, "4861": 16.7, "1dx": 19.9, "spiral": 19.3}[k]; frac_n = AMP[k] / AS / 1.52 / (79e-6 * 950 / 263)
        o["streaks"][k] = dict(needed_arcsec=AMP[k], best_wave_at_breaking_limit_arcsec=round(best[0], 1), where=f"{best[1]}, centre {best[2]} m above the camera, depth {best[2] * best[3]:.0f} m, phase planes tilted exactly along the line of sight", short_by=round(AMP[k] / best[0], 1), best_below_4_km_arcsec=round(low4, 1), an_unseen_sheet_of_2p5_K_adds_at_most_arcsec=round(float(2.5 * 79e-6 * 950 / 263 / 267 / np.sin(em) * AS), 1), upright_wave_at_breaking_limit_arcsec=round(up[0], 1),
            project_sim_D_horizontal_max_arcsec={g: round(sd[k]["cases"][g]["horizontal"]["max_as"], 2) for g in ("0.02", "0.1")}, potential_temperature_step_needed_K=dict(slope_1=round(float(need)), billows=round(float(need / s0))), regular_warm_eddies_close_to_the_lens=dict(temperature_times_length_K_m=round(float(TL[i]), 2), eddy_spacing_cm=round(float(100 * lam[i]), 1), air_speed_m_s=round(float(f * lam[i]), 1), heat_W=round(float(1.3 * 1005 * f * lam[i] * TL[i] * max(GEO[k][0], 0.03)))), hot_plume_excess_temperature_K=round(float(263 * frac_n / (1 - frac_n))))
        lean = OUT["3_which_coordinate"]["streaks"][k].get("layer_leaning_towards_the_camera_ln_likelihood_against_time")
        if lean:                                                    # a leaning layer is crossed more steeply: shorter path, smaller deflection
            deg = min(int(a.split()[0]) for a, v in lean.items() if v > -2.5); b = best[0] * np.sin(em) / np.sin(em + np.radians(deg)); o["streaks"][k]["if_the_layer_leans_enough_to_keep_the_beat"] = dict(least_lean_deg=deg, best_arcsec=round(float(b), 1), short_by=round(float(AMP[k] / b), 1))
        print(k, json.dumps(o["streaks"][k]))
    q = snd["balloon 54511 2013121312"]; o["measured_steps_K"] = dict(beijing_12UTC_2676_3028_m=round(float(np.interp(3028, q[0], q[3]) - np.interp(2676, q[0], q[3])), 1), beijing_00UTC_2851_3024_m=round(float(np.diff(np.interp([2851, 3024], snd["balloon 54511 2013121400"][0], snd["balloon 54511 2013121400"][3]))[0]), 1), era5_site_lowest_100_m={n: round(float(np.interp(v[0][0] + 100, v[0], v[3]) - v[3][0]), 1) for n, v in snd.items() if n.startswith("ERA5")})
    OUT["5_coherent_waves"] = o


# =============================================================================== 6. real sideways flight
def helix(D):
    zt = np.array([70, 75, 80, 85, 90, 95, 100, 105.0]); rt = np.array([8.283e-5, 3.992e-5, 1.846e-5, 8.220e-6, 3.416e-6, 1.393e-6, 5.604e-7, 2.325e-7]); rho = lambda h: np.exp(np.interp(h, zt, np.log(rt))); o = {}     # US Standard Atmosphere 1976
    for k, mg in (("6194", 1.0), ("4861", 0.2), ("1dx", 0.5), ("spiral", 1.5)):                                                      # mass [g] from the rough peak magnitudes -1.8, -0.2, -1.1, -2.2
        q = D[k]; f0 = 1 / q["P"] * np.ptp(q["s"]) / np.ptp(q["t"]); half = []
        for m in (q["t"] < np.median(q["t"]), q["t"] >= np.median(q["t"])):
            c = best_sinus(q["t"][m], q["y"][m], q["w"][m], q["x"][m], 0.85 * f0, 1.15 * f0, 150)[2]; half.append((float(np.hypot(c[3], c[4]) * q["across"]), float(rho(q["H"][m].mean()))))
        a = AMP[k] / AS * q["R"].mean() * 1e3; acc = a * (2 * np.pi * f0) ** 2; am = np.pi * (3 * mg / 1e3 / (4 * np.pi * 2600)) ** (2 / 3) / (mg / 1e3); usual, most = 0.5 * rho(q["H"].mean()) * 35e3 ** 2 * am, rho(q["H"].min()) * 35e3 ** 2 * am
        o[k] = dict(semi_amplitude_m=round(a, 1), sideways_speed_km_s=round(a * 2 * np.pi * f0 / 1e3, 1), acceleration_needed_m_s2=float(f"{acc:.2g}"), assumed_mass_g=mg, air_can_give_m_s2=round(float(usual)), too_large_by=round(float(acc / usual)), too_large_by_if_all_drag_acted_sideways_at_the_lowest_point=round(float(acc / most)), largest_grain_that_could_follow_um=round(float(3 / (4 * 2600 * acc / (rho(q["H"].min()) * 35e3 ** 2)) * 1e6)), amplitude_ratio_second_to_first_half=round(half[1][0] / half[0][0], 2), air_density_ratio_same_halves=round(half[1][1] / half[0][1], 1))
        print(k, json.dumps(o[k]))
    OUT["6_real_sideways_flight"] = o


if __name__ == "__main__":
    t0 = time.time(); tick = lambda n: print(f"--- {n} done, {time.time() - t0:.0f} s", flush=True); plot = sys.argv[sys.argv.index("--plot") + 1] if "--plot" in sys.argv else None
    data, cams, meas = measure(plot); tick("measure")
    tfreq = turbulence(meas); tick("turbulence")
    frequencies(data, cams, meas, tfreq); tick("frequencies")
    coordinates(data); tick("coordinates")
    waves(data); tick("waves")
    helix(data); tick("helix")
    verdicts = os.path.join(HERE, "attack_atmosphere.json"); old = json.load(open(verdicts)) if os.path.exists(verdicts) else {}
    OUT["verdicts"] = old.get("verdicts", [])                          # written by hand after looking at the numbers and plots
    OUT["not_considered_before"] = old.get("not_considered_before", []); OUT["caveats"] = old.get("caveats", [])
    json.dump(OUT, open(verdicts, "w"), indent=1); tick("all")
