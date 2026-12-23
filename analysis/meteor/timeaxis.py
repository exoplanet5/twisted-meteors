#!/usr/bin/env python
"""timeaxis.py - the clock of the four wavy meteor streaks of 2013 December 13/14 (UT Dec 13).

    OMP_NUM_THREADS=2 ~/.venvs/astro313/bin/python analysis/meteor/timeaxis.py            (~1 min)
    ... timeaxis.py --refit      re-derives the camera solutions from the star images and prints
                                 them next to the embedded ones (needs ~/JPLDE/hip_main.dat)

Writes  timeaxis_{6194,4861,1dx,spiral}.csv  and  timeaxis_summary.json  next to this file.
The images are only read.  Nothing here says anything about the cause of the wiggle.

Method
1  Camera: pinhole + radial distortion fitted to Hipparcos stars over the whole frame, in the
   refracted horizontal frame.  6D + 24 mm: ~1500 stars, 0.25 px rms; the two frames give the
   same lens constants independently.  1D X + 85 mm: 411 stars, median residual 0.33 px.
2  Streak: ridge by matched filter, straight mean line in pixel space (= great circle), ends
   where the streak falls below 3 sigma of the sky.
3  Geminid radiant for the exact time (GMN drift relation, Moorhead et al. 2021), with zenith
   attraction taken at the meteor and diurnal aberration; miss distance; chance probability.
4  twist.geometry.meteor_time_axis: WGS84 geometry from ONE assumed begin height.
5  Monte Carlo over site, clock, begin height, speed, deceleration, radiant and streak ends.

Site and clock of the 1D X frames were NOT assumed: the skyline of _44P8490-2.jpg was matched
to the Copernicus 30 m terrain model (see SITE_NOTE), which also showed the camera clock to be
1.0 +- 0.2 min fast.  The crop spiral_meteor.jpg was located in the full 1D X frame, and in time,
from its star field.
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import astropy.units as u                                              # noqa: E402
from astropy.coordinates import GeocentricMeanEcliptic, get_sun       # noqa: E402
from astropy.time import Time                                          # noqa: E402
from twist import geometry as G                                        # noqa: E402

IMG = os.path.join(ROOT, "twisted_meteors_images")
HIPPARCOS = os.path.expanduser("~/JPLDE/hip_main.dat")      # only for --refit and the brightness estimate
SEED = 20131213
N_MC = 4000

SITE_NOTE = (
    "1D X site from the photograph itself: the ridge line of _44P8490-2.jpg (star-calibrated altitude/azimuth, "
    "77-102 deg azimuth) was compared with the horizon computed from the Copernicus GLO-30 terrain model for 5260 "
    "ridge positions between 40.640-40.720 N, 117.14-117.33 E. One position fits: 40.6942 N 117.1790 E, eye ~377 m "
    "(on the Great Wall between Gubeikou and Jinshanling, 5 km west of the position assumed in the brief), rms 0.07 deg with "
    "NO free angular offset. Clock offset (true minus camera): -1.0 min from the refraction pattern of the stars alone (-0.6 to "
    "-2.1 min for other plausible air pressures and temperatures), -1.2 min from the whole skyline, -1.07 (altitude) and -0.74 min (azimuth) from the 22.6 km distant range alone; adopted -1.0 +- 0.2 min "
    "(true time = camera time - 1.0 min).")

# ------------------------------------------------------------------ priors used in the Monte Carlo
BEGIN_HEIGHT = (97.0, 3.0)       # km, first visible point (mean, 1 sigma); sources in LITERATURE
VG_SIGMA = 0.5                   # km/s, spread of Geminid geocentric speeds + scale error
END_SPEED_LOSS = (0.0, 2.5)      # km/s, uniform; speed lost by the end point
RADIANT_MIX = ((0.65, 0.26), (0.35, 0.53))   # weights, Rayleigh scale [deg]: Geminid radiant dispersion
RADIANT_SYS = 0.15               # deg per axis, difference between published mean radiants
LITERATURE = {
    "radiant_drift_speed": "Moorhead et al. 2021 MNRAS (arXiv:2205.15423) Table 1, Global Meteor Network, 1279 Geminids: "
                           "lam-lam_sun = 207.995 - 0.092 d, beta = 10.466 - 0.103 d deg, vg = 33.881 + 0.088 d km/s, d = lam_sun - 262.2",
    "radiant_dispersion": "same paper, Table 2: mixture of two Rayleigh laws, 0.26 and 0.53 deg (weight of the second 0.35), median 0.38 deg",
    "other_radiants": "CAMS (Jenniskens et al. 2016) 113.5 +32.3 vg 33.8 at 261.7; EN131212 fireball 113.19 +32.43 at 261.378, "
                      "entry speed 35.75 +- 0.06 km/s (Spurny & Borovicka 2026, arXiv:2602.16396)",
    "begin_height": "video, limiting mag +5.5: 100.8 +- 2.2 km, almost independent of mass (Koten et al. 2004 A&A 428, 683, 68 Geminids); "
                    "fireballs and video: 101 +- 2 km (<0.1 g), 99 +- 4 km (>0.1 g) (Henych et al., arXiv:2512.14516); "
                    "less sensitive image orthicon, mag 0 to +2: 91-94 km (Millman, Cook & Hemenway, Image-orthicon spectra of Geminids in 1969, "
                    "doi:10.1017/S0252921100049010, Table 3)",
    "end_height": "84.9 +- 4.3 km for peak mag -0.3 to +4.6 (Koten et al. 2004); 82-85 km for mag 0 to +2 (Millman et al.); "
                  "about 80 to 66 km for 0.1-0.4 g, falling to ~40-50 km above 10 g (Spurny & Borovicka 2026, Fig. 10, read off the plot)",
}

# ------------------------------------------------------------------ cameras
# rot: rows are the camera axes (x right, y down, z forward) in the East-North-Up frame of `site`
# at `epoch`, for REFRACTED directions.  dist: k1, k2, p1, p2 (pixel -> ideal tangent plane).
CAMERAS = {
    "6194": dict(epoch="2013-12-13T18:47:18.12", site=(40.3, 117.0, 600.0), air=(945.0, -3.0), size=(5472, 3648)),
    "4861": dict(epoch="2013-12-13T14:59:53.63", site=(40.3, 117.0, 600.0), air=(945.0, -3.0), size=(5472, 3648)),
    "1dx": dict(epoch="2013-12-13T20:39:51.64", site=(40.6942, 117.1790, 378.0), air=(980.0, -8.0), size=(5184, 3456)),
}
CAMERA_NUMBERS = {      # output of --refit
    "6194": dict(rot=[[-0.708144532, -0.371577402, -0.600384506],
     [ 0.582521311, -0.787978527, -0.199395998],
     [-0.398999051, -0.490937956,  0.774454441]],
         f=3740.507, cx=2705.246, cy=1808.138, dist=(0.056802, -0.057085, 0.000197, 0.000218),
         stars={'n': 1517, 'rms_px': 0.258, 'median_px': 0.179}),
    "4861": dict(rot=[[-0.676625355, -0.733713155, -0.061993019],
     [ 0.566852958, -0.46530784 , -0.679828167],
     [ 0.469953032, -0.495129901,  0.730746555]],
         f=3741.448, cx=2707.129, cy=1809.024, dist=(0.056377, -0.056107, 0.000197, 0.000188),
         stars={'n': 1572, 'rms_px': 0.281, 'median_px': 0.203}),
    "1dx": dict(rot=[[ 0.013472325, -0.998783097, -0.047442825],
     [ 0.113709088,  0.048669677, -0.992321271],
     [ 0.993422739,  0.007974195,  0.114226408]],
         f=11943.041, cx=2613.824, cy=1703.590, dist=(0.101385, 0.000000, 0.000000, 0.000000),
         stars={'n': 411, 'rms_px': 0.739, 'median_px': 0.333}),
}
CROP_OFFSET = (42.45, 1355.0)      # px, position of spiral_meteor.jpg (1:1 crop) in the 1D X frame, +- (2.2, 2.6)
SPIRAL_DT_S = (-30.4, 4.0)         # s, spiral mid-exposure minus 1D X mid-exposure

STREAKS = {
    "6194": dict(file="IMG_6194.JPG", cam="6194", axis=((3705, 1020), (4050, 1007)), exposure=8.0,
                 site=(40.3, 117.0, 600.0), site_sigma=("uniform", 1.0), clock=(0.0, 60.0),
                 hw=4, psf=0.95, stars=[(-40, -22), (155, 168)], window=(40, 10), end_sigma=(25.0, 8.0), pre=330, post=140),
    "4861": dict(file="IMG_4861_left_edge_nearly_undetectable.JPG", cam="4861", axis=((110, 1603), (46, 1702)), exposure=8.0,
                 site=(40.3, 117.0, 600.0), site_sigma=("uniform", 1.0), clock=(0.0, 60.0),
                 hw=4, psf=1.0, stars=[(39, 48)], window=(14, 8), end_sigma=(4.0, 4.0), pre=130, post=50),
    "1dx": dict(file="_44P8490-2.jpg", cam="1dx", axis=((3304, 815), (3297, 1432)), exposure=6.0,
                site=(40.6942, 117.1790, 378.0), site_sigma=("normal", 0.0005), clock=(0.0, 12.0),
                hw=7, psf=1.4, stars=[(12, 28)], window=(46, 10), end_sigma=(20.0, 5.0), pre=330, post=170),
    "spiral": dict(file="spiral_meteor.jpg", cam="1dx", axis=((452, 140), (491, 660)), exposure=6.0,
                   site=(40.6942, 117.1790, 378.0), site_sigma=("normal", 0.0005), clock=(SPIRAL_DT_S[0], 12.6),
                   hw=8, psf=1.4, stars=[(48, 62)], window=(36, 10), end_sigma=(12.0, 5.0), pre=135, post=170),
}
OTHER_SHOWERS = {"Monocerotids": (100, 8, 42), "sigma-Hydrids": (127, 2, 58), "Dec. Leonis Minorids": (161, 30, 64),
                 "Comae Berenicids": (175, 18, 65), "Puppid-Velids": (123, -45, 40)}     # IMO calendar 2013, Table 5


# axis: rough line on the picture [px]; hw, psf: half width of the ridge search and line width [px];
# stars: ranges along the axis with a star on the streak; window: running-median length used to find
# the begin and the end [px]; end_sigma: 1 sigma of these limits [px]; clock: (offset, sigma) [s]


# ================================================================== camera model
def _undistort(x, y, c):
    f, cx, cy = c["f"], c["cx"], c["cy"]
    k1, k2, p1, p2 = c["dist"]
    X, Y = (np.asarray(x, float) - cx) / f, (np.asarray(y, float) - cy) / f
    r2 = X * X + Y * Y
    g = 1 + k1 * r2 + k2 * r2 ** 2
    return X * g + 2 * p1 * X * Y + p2 * (r2 + 2 * X * X), Y * g + p1 * (r2 + 2 * Y * Y) + 2 * p2 * X * Y


def pixel_to_apparent(x, y, c):
    """Pixel -> refracted unit vector (East, North, Up)."""
    X, Y = _undistort(x, y, c)
    d = np.stack([X, Y, np.ones_like(X)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True) @ np.asarray(c["rot"])


def apparent_to_pixel(v, c):
    q = v @ np.asarray(c["rot"]).T
    w = np.where(q[..., 2] > 0.3, q[..., 2], 1.0)
    ok = (q[..., 2] > 0.3) & (np.hypot(q[..., 0], q[..., 1]) < 1.1 * w)     # inside the lens field
    X0, Y0 = np.where(ok, q[..., 0] / w, np.nan), np.where(ok, q[..., 1] / w, np.nan)
    x, y = c["cx"] + c["f"] * X0, c["cy"] + c["f"] * Y0
    for _ in range(25):
        X, Y = _undistort(x, y, c)
        x, y = x + c["f"] * (X0 - X), y + c["f"] * (Y0 - Y)
    return x, y


def refract(v, air):
    alt, az = G.enu_to_altaz(v)
    return G.altaz_to_enu(alt + G.refraction_deg(alt, *air), az)


def unrefract(v, air):
    alt, az = G.enu_to_altaz(v)
    g = np.linspace(-1.5, 90, 18301)
    return G.altaz_to_enu(np.interp(alt, g + G.refraction_deg(g, *air), g), az)


def pixel_to_radec(x, y, cam, dt_s=0.0):
    """Full-frame pixel -> J2000; dt_s = epoch of this exposure minus epoch of the camera fit
    (camera fixed to the ground between the two)."""
    c = CAMERAS[cam]
    v = unrefract(pixel_to_apparent(x, y, c), c["air"]) @ G.enu_matrix(*c["site"][:2])
    return G.ecef_to_sky(v, Time(c["epoch"], scale="utc") + dt_s * u.s, c["site"])


# ================================================================== streak on the picture
def linear_luminance(path):
    """Approximate inverse of the sRGB curve; 0..1000."""
    v = cv2.imread(path).astype(np.float32) / 255.0
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return (0.2126 * v[..., 2] + 0.7152 * v[..., 1] + 0.0722 * v[..., 0]) * 1000


def trace(key, tone="srgb"):
    """Ridge -> mean line and visibility limits.  Returns a dict; l is px along the axis."""
    s = STREAKS[key]
    path = os.path.join(IMG, s["file"])
    img = linear_luminance(path) if tone == "srgb" else cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY).astype(np.float32)
    a, b = np.array(s["axis"], float)
    L = np.hypot(*(b - a))
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    l, w = np.arange(-s["pre"], L + s["post"], 1.0), np.arange(-20, 20.01, 0.5)
    X, Y = (a[i] + l[:, None] * t[i] + w[None] * n[i] for i in (0, 1))
    S = map_coordinates(img, [Y, X], order=1, mode="constant", cval=np.nan)
    bg = np.nanmedian(np.where((np.abs(w) > 9)[None], S, np.nan), 1)
    ok = np.isfinite(bg)
    D = S - gaussian_filter1d(np.interp(l, l[ok], bg[ok]), 10)[:, None]

    step = 3 if key == "4861" else 4

    def scan(centre, hw, i0):
        ww = w[np.abs(w - centre) <= hw]
        q = np.nanmean(D[i0:i0 + step][:, np.abs(w - centre) <= hw], 0)
        g = np.exp(-(ww[None] - ww[:, None]) ** 2 / 2 / s["psf"] ** 2)
        amp = (g * q[None]).sum(1) / (g * g).sum(1)
        j = int(np.argmax(amp)) if np.isfinite(amp).all() else 0
        off = 0.0
        if 0 < j < len(ww) - 1:
            y0, y1, y2 = amp[j - 1:j + 2]
            off = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if y0 - 2 * y1 + y2 else 0.0
        return ww[j] + 0.5 * off, amp[j]

    starts = np.arange(0, len(l) - step, step)
    c = l[starts] + (step - 1) / 2
    W, A = np.array([scan(0.0, s["hw"], i) for i in starts]).T
    off = np.array([scan(o, min(s["hw"], 7), i)[1] for o in (-12, 12) for i in starts])
    off = off[np.isfinite(off)]
    good = (A > np.median(off) + 4 * 1.4826 * np.median(np.abs(off - np.median(off)))) & (c > -20) & (c < L + 20)
    for m in s["stars"]:
        good &= ~((c > m[0]) & (c < m[1]))
    p = np.polyfit(c[good], W[good], 1)
    for _ in range(5):
        r = W - np.polyval(p, c)
        g = good & (np.abs(r) < 3.5 * 1.4826 * np.median(np.abs(r[good] - np.median(r[good]))))
        p = np.polyfit(c[g], W[g], 1)
    rms = float(np.std((W - np.polyval(p, c))[g]))
    # block bootstrap: neighbouring ridge points are correlated by the wiggle itself
    rng, idx, blk = np.random.default_rng(SEED), np.where(g)[0], 12
    boot = []
    for _ in range(400):
        st = rng.integers(0, len(idx), int(np.ceil(len(idx) / blk)))
        ii = np.concatenate([idx[(q + np.arange(blk)) % len(idx)] for q in st])[:len(idx)]
        boot.append(np.polyfit(c[ii], W[ii], 1))
    boot = np.array(boot)

    # visibility limits: walk outwards from the brightest part until the running median of the
    # light falls below 3 sigma of the sky (a median keeps a sharp edge where it is)
    P, hwa = np.polyval(p, l), (2.5 if s["cam"] != "1dx" else 4.0)
    strip = lambda o: np.array([np.nansum(D[i][np.abs(w - P[i] - o) <= hwa]) * 0.5 for i in range(len(l))])
    f, noise = strip(0.0), [strip(o) for o in (-13, -10, 10, 13)]
    for m in s["stars"]:
        f[(l > m[0]) & (l < m[1])] = np.nan

    def running(z, n_):
        q = [z[max(0, i - n_ // 2):i + n_ // 2 + 1] for i in range(len(z))]
        return np.array([np.nanmedian(k) if np.isfinite(k).sum() > n_ / 3 else np.nan for k in q])
    lim = []
    for n_, side in zip(s["window"], (-1, 1)):
        N = np.array([running(z, n_) for z in noise])
        sn = (running(f, n_) - np.nanmedian(N)) / (1.4826 * np.nanmedian(np.abs(N - np.nanmedian(N))))
        j = int(np.nanargmax(sn))
        while 0 < j < len(l) - 1 and not sn[j] <= 3:       # NaN (masked star) does not stop the walk
            j += side
        lim.append(float(l[j]))
    xy = lambda q, k=p: a + np.atleast_1d(q)[:, None] * t + np.polyval(k, np.atleast_1d(q))[:, None] * n
    mid = 0.5 * (lim[0] + lim[1])
    return dict(l0=lim[0], l1=lim[1], xy=xy, line=p, boot=boot, rms_px=rms,
                slope_sigma_deg=float(np.degrees(boot[:, 0].std())),
                offset_sigma_px=float(np.std(boot[:, 0] * mid + boot[:, 1])), n_ridge=int(g.sum()))


# ================================================================== radiant
def solar_longitude(t):
    return float(get_sun(t).transform_to(GeocentricMeanEcliptic(equinox="J2000")).lon.deg % 360)


def geminid_radiant(t):
    """Geocentric J2000 radiant and speed for the time t (GMN drift relation)."""
    L = solar_longitude(t)
    d = L - 262.2
    lam, be, eps = np.radians(L + 207.995 - 0.092 * d), np.radians(10.466 - 0.103 * d), np.radians(23.4392911)
    x, y, z = np.cos(be) * np.cos(lam), np.cos(be) * np.sin(lam), np.sin(be)
    y, z = y * np.cos(eps) - z * np.sin(eps), y * np.sin(eps) + z * np.cos(eps)
    return L, float(np.degrees(np.arctan2(y, x)) % 360), float(np.degrees(np.arcsin(z))), 33.881 + 0.088 * d


def membership(miss, theta_mid, sigma_miss):
    """Chance alignment (random position angle at this distance from the radiant) and how
    ordinary the miss is for a Geminid (cross-track component of the published dispersion)."""
    from scipy.special import erfc
    m = abs(miss)
    chance = 2 / np.pi * np.arcsin(min(1.0, np.sin(np.radians(m)) / np.sin(np.radians(theta_mid))))
    s2 = [(w, np.hypot(np.hypot(sg, RADIANT_SYS), sigma_miss)) for w, sg in RADIANT_MIX]
    p_mem = sum(w * erfc(m / sg / np.sqrt(2)) for w, sg in s2)
    pdf_mem = sum(w * np.exp(-0.5 * (m / sg) ** 2) / sg / np.sqrt(2 * np.pi) for w, sg in s2)     # per deg
    pdf_rnd = 1 / np.pi / np.sqrt(max(np.sin(np.radians(theta_mid)) ** 2 - np.sin(np.radians(m)) ** 2, 1e-9)) * np.pi / 180
    return float(chance), float(p_mem), float(pdf_mem / pdf_rnd)


# ================================================================== Monte Carlo
def monte_carlo(key, tr, base, frac, n=N_MC, vary=None, seed=SEED):
    """Re-solve the clock for random inputs.  `vary` restricts the set of varied inputs.

    Moving the first visible point moves the place where the begin height applies.  Rates and
    times are reported at FIXED picture positions (what a user of the CSV needs); the total
    duration and the end height belong to the streak with its own random end points."""
    s, cam = STREAKS[key], CAMERAS[STREAKS[key]["cam"]]
    on = lambda name: vary is None or name in vary
    rng = np.random.default_rng(seed)
    t0, site0 = base["time"], s["site"]
    M0 = G.celestial_to_terrestrial(t0)
    out = {k: np.empty(n) for k in ("omega_mid", "duration", "range_mid", "h_end", "h_mid", "alt_begin", "alt_mid", "alt_end", "theta_mid", "v_entry")}
    ts, om = np.empty((n, len(frac))), np.empty((n, len(frac)))
    dl = tr["l1"] - tr["l0"]
    asec_px = base["len_arcsec"] / dl
    # star-fixed directions of the two ends for bootstrap lines (small, so linearised in px)
    ends = np.array([base["l"][0], base["l"][-1]])
    d_end = base["dirs"] @ M0                               # -> celestial frame
    e1c, e2c, nc = G.fit_plane(d_end)
    total = base["len_arcsec"] / G.ARCSEC
    w = np.array([q for q, _ in RADIANT_MIX])
    sg = np.array([np.hypot(q, RADIANT_SYS) for _, q in RADIANT_MIX])
    like = w * np.exp(-0.5 * (base["miss"] / sg) ** 2) / sg
    like /= like.sum()
    i = 0
    while i < n:
        lat, lon = site0[0], site0[1]
        if on("site"):
            kind, sz = s["site_sigma"]
            d = rng.uniform(-sz, sz, 2) if kind == "uniform" else rng.normal(0, sz, 2)
            lat, lon = lat + d[0], lon + d[1] / (1.0 if kind == "uniform" else np.cos(np.radians(lat)))
        a = G.OMEGA_EARTH * (rng.normal(0, s["clock"][1]) if on("clock") else 0.0)
        Rz = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        M = Rz @ M0
        # line of the streak: slope and offset of a bootstrap sample
        db = (tr["boot"][rng.integers(len(tr["boot"]))] - tr["boot"].mean(0)) if on("ends") else np.zeros(2)
        x0, x1 = (np.polyval(db, q) * asec_px / G.ARCSEC for q in ends)
        q0 = e1c + x0 * nc
        q1 = np.cos(total) * e1c + np.sin(total) * e2c + x1 * nc
        e1, e2, nn = G.fit_plane(np.array([q0, q1]) @ M.T)
        j0, j1 = (rng.normal(0, 1, 2) * np.array(s["end_sigma"]) * asec_px / G.ARCSEC) if on("ends") else (0.0, 0.0)
        e1, e2 = np.cos(j0) * e1 + np.sin(j0) * e2, -np.sin(j0) * e1 + np.cos(j0) * e2
        tot = total - j0 + j1
        hb = rng.normal(*BEGIN_HEIGHT) if on("begin_height") else BEGIN_HEIGHT[0]
        vg = base["vg"] + (rng.normal(0, VG_SIGMA) if on("speed") else 0.0)
        loss = rng.uniform(*END_SPEED_LOSS) if on("deceleration") else 0.0
        o = G.geodetic_to_ecef(lat, lon, site0[2] / 1e3)
        rho = G.range_to_height(o, e1, hb)
        rad, v0, _ = G._attract(M @ base["g_cel"], vg, o + rho * e1)
        r_s = rad - (rad @ nn) * nn
        r_s /= np.linalg.norm(r_s)
        if on("radiant"):                                     # slide along the streak's own circle
            q = np.radians(rng.normal(0, sg[rng.choice(len(sg), p=like)]))
            r_s = np.cos(q) * r_s + np.sin(q) * np.cross(nn, r_s)
        try:
            k = G.solve_track(o, e1, e2, -r_s, hb, np.array([0.0, tot]), v0, loss)
            q = G.solve_track(o, e1, e2, -r_s, hb, frac * total - j0, v0, loss)
        except ValueError:
            continue
        m = len(frac) // 2
        up = G.enu_matrix(lat, lon)[2]
        at = lambda f_: np.cos(f_ * total - j0) * e1 + np.sin(f_ * total - j0) * e2
        alt = lambda f_: np.degrees(np.arcsin(at(f_) @ up))
        ts[i], om[i] = q["t_s"] - q["t_s"][0], q["omega_rad_s"] * G.ARCSEC
        for name, val in (("omega_mid", om[i, m]), ("duration", k["t_s"][1]), ("range_mid", q["range_km"][m]), ("h_end", k["height_km"][1]),
                          ("h_mid", q["height_km"][m]), ("alt_begin", alt(0.0)), ("alt_mid", alt(0.5)), ("alt_end", alt(1.0)),
                          ("theta_mid", np.degrees(np.arccos(at(0.5) @ r_s))), ("v_entry", v0)):
            out[name][i] = val
        i += 1
    return out, ts, om


def pct(a, nd):
    q = np.percentile(a, [2.5, 16, 50, 84, 97.5])
    return dict(median=round(float(q[2]), nd), sigma=round(float((q[3] - q[1]) / 2), nd + 1),
                p16=round(float(q[1]), nd), p84=round(float(q[3]), nd), p2_5=round(float(q[0]), nd), p97_5=round(float(q[4]), nd))


# ================================================================== one streak
def solve(key, write=True):
    s = STREAKS[key]
    cam = CAMERAS[s["cam"]]
    tr = trace(key)
    raw = trace(key, "raw")                          # same without undoing the tone curve
    t = Time(cam["epoch"], scale="utc") + s["clock"][0] * u.s
    off = np.array(CROP_OFFSET if key == "spiral" else (0.0, 0.0))
    l = np.append(np.arange(tr["l0"], tr["l1"], 2.0), tr["l1"])
    xy = tr["xy"](l)
    full = xy + off
    ra, dec = pixel_to_radec(full[:, 0], full[:, 1], s["cam"], s["clock"][0])
    path = np.c_[ra, dec]
    L_sun, ar, dr, vg = geminid_radiant(t)
    g = G.meteor_time_axis(s["site"], t, path, (ar, dr), vg, BEGIN_HEIGHT[0], speed_kind="geocentric")
    m = int(np.argmin(np.abs(g["s_arcsec"] - g["s_arcsec"][-1] / 2)))
    dirs = G.sky_to_ecef(ra, dec, t, s["site"])
    nn = G.fit_plane(dirs)[2]
    # local plate scale, sky (star) frame along the streak, apparent frame across it
    tv = (xy[-1] - xy[0]) / np.hypot(*(xy[-1] - xy[0]))
    nv = np.array([-tv[1], tv[0]])
    sc = {}
    for nm, q in (("along", tv), ("across", nv)):
        v = pixel_to_apparent(full[:, 0:1] + np.array([-2, 2]) * q[0], full[:, 1:2] + np.array([-2, 2]) * q[1], cam)
        sc[nm] = np.linalg.norm(v[:, 1] - v[:, 0], axis=1) / 4 * G.ARCSEC
    sc["along_sky"] = np.gradient(g["s_arcsec"], l)
    alt_app = g["alt_deg"] + G.refraction_deg(g["alt_deg"], *cam["air"])

    miss_sigma = np.hypot(np.degrees(np.std(tr["boot"][:, 0])) * np.sin(np.radians(g["theta_deg"][m])), tr["offset_sigma_px"] * sc["across"][m] / 3600)
    chance, p_mem, lr = membership(g["miss_deg"], g["theta_deg"][m], miss_sigma)
    # single-radiant miss distances of the other showers active that night, and is the flight outward?
    others = {}
    for nm, (a_, d_, v_) in OTHER_SHOWERS.items():
        o_ = G.geodetic_to_ecef(s["site"][0], s["site"][1], s["site"][2] / 1e3)
        ap = G.apparent_radiant(a_, d_, v_, t, o_ + G.range_to_height(o_, dirs[0], 100.0) * dirs[0])[0]
        others[nm] = round(float(np.degrees(np.arcsin(abs(ap @ nn)))), 1)

    frac = np.linspace(0, 1, 41)
    M0 = G.celestial_to_terrestrial(t)
    base = dict(time=t, len_arcsec=float(g["s_arcsec"][-1]), l=l, dirs=dirs, miss=g["miss_deg"], vg=vg,
                g_cel=np.array([np.cos(np.radians(dr)) * np.cos(np.radians(ar)), np.cos(np.radians(dr)) * np.sin(np.radians(ar)), np.sin(np.radians(dr))]))
    mc, ts, om = monte_carlo(key, tr, base, frac)
    f = g["s_arcsec"] / g["s_arcsec"][-1]
    sig = lambda z: np.interp(f, frac, (np.percentile(z, 84, 0) - np.percentile(z, 16, 0)) / 2)
    st, so = sig(ts), sig(om)
    budget = {}
    for src in ("site", "clock", "begin_height", "speed", "radiant", "ends", "deceleration"):
        q, tq, _ = monte_carlo(key, tr, base, frac[::8], 500, {src})
        budget[src] = dict(omega_mid_percent=round(100 * float(np.std(q["omega_mid"])) / float(np.mean(q["omega_mid"])), 2),
                           duration_percent=round(100 * float(np.std(q["duration"])) / float(np.mean(q["duration"])), 2))

    if write:
        cols = ["i", "x_px", "y_px", "x_full_px", "y_full_px", "l_px", "s_arcsec", "t_s", "t_sigma_s", "omega_arcsec_per_s", "omega_sigma",
                "px_per_s", "scale_along_arcsec_per_px", "scale_across_arcsec_per_px", "range_km", "height_km", "path_km", "alt_deg",
                "alt_apparent_deg", "az_deg", "airmass", "theta_deg", "ra_deg", "dec_deg"]
        a = np.c_[np.arange(len(l)), xy, full, l - l[0], g["s_arcsec"], g["t_s"], st, g["omega_arcsec_per_s"], so,
                  g["omega_arcsec_per_s"] / sc["along_sky"], sc["along_sky"], sc["across"], g["range_km"], g["height_km"], g["path_km"],
                  g["alt_deg"], alt_app, g["az_deg"], G.airmass(alt_app), g["theta_deg"], ra, dec]
        with open(os.path.join(HERE, f"timeaxis_{key}.csv"), "w") as fh:
            fh.write(",".join(cols) + "\n")
            for r in a:
                fh.write("%d," % r[0] + ",".join(["%.2f"] * 5) % tuple(r[1:6]) + "," + ",".join(
                    ["%.2f", "%.5f", "%.5f", "%.1f", "%.1f", "%.2f", "%.3f", "%.3f", "%.3f", "%.3f", "%.3f", "%.4f", "%.4f", "%.4f", "%.3f", "%.3f", "%.5f", "%.5f"]) % tuple(r[6:]) + "\n")

    # Earth figure and begin-height sensitivity
    alt_ = {}
    for nm in ("wgs84", "sphere"):
        alt_[nm] = G.meteor_time_axis(s["site"], t, path[[0, m, -1]], (ar, dr), vg, BEGIN_HEIGHT[0], speed_kind="geocentric", earth=nm)
    flat = BEGIN_HEIGHT[0] / np.sin(np.radians(g["alt_deg"][0]))
    hi = [G.meteor_time_axis(s["site"], t, path[[0, m, -1]], (ar, dr), vg, h, speed_kind="geocentric") for h in (90.0, 97.0, 104.0)]
    d = lambda a_, b_: round(100 * float(a_ / b_ - 1), 3)
    res = dict(
        utc_mid_exposure=t.isot, site_lat_lon_h=list(s["site"]), exposure_s=s["exposure"],
        streak_px=dict(begin=[round(float(q), 1) for q in xy[0]], end=[round(float(q), 1) for q in xy[-1]],
                       begin_full_frame=[round(float(q), 1) for q in full[0]], end_full_frame=[round(float(q), 1) for q in full[-1]],
                       end_sigma_px=list(s["end_sigma"]), ridge_rms_about_line_px=round(tr["rms_px"], 2),
                       line_direction_sigma_deg=round(tr["slope_sigma_deg"], 3),
                       tone_curve_effect=dict(direction_deg=round(float(np.degrees(raw["line"][0] - tr["line"][0])), 4),
                                              begin_px=round(raw["l0"] - tr["l0"], 1), end_px=round(raw["l1"] - tr["l1"], 1))),
        sky=dict(begin_radec_deg=[round(float(ra[0]), 3), round(float(dec[0]), 3)], end_radec_deg=[round(float(ra[-1]), 3), round(float(dec[-1]), 3)],
                 length_deg=round(g["s_arcsec"][-1] / 3600, 3),
                 scale_along_arcsec_per_px=round(float(sc["along_sky"][m]), 2), scale_across_arcsec_per_px=round(float(sc["across"][m]), 2)),
        geminid_test=dict(solar_longitude_deg=round(L_sun, 3), geocentric_radiant_deg=[round(ar, 2), round(dr, 2)], vg_km_s=round(vg, 2),
                          apparent_radiant_deg=[round(q, 2) for q in g["radiant_apparent_deg"]],
                          zenith_attraction_deg=round(g["zenith_attraction_deg"], 2), diurnal_aberration_deg=round(g["diurnal_aberration_deg"], 2),
                          radiant_zenith_distance_at_meteor_deg=round(g["radiant_zenith_distance_deg"], 1),
                          miss_deg=round(g["miss_deg"], 3), miss_sigma_measurement_deg=round(float(miss_sigma), 3),
                          miss_uncorrected_deg=round(float(np.degrees(np.arcsin(G.sky_direction_plain((ar, dr), t) @ nn))), 3),
                          chance_probability=float("%.2g" % chance), fraction_of_geminids_with_larger_miss=round(p_mem, 2),
                          likelihood_ratio_geminid_vs_random=float("%.3g" % lr),
                          probability_geminid_for_prior_odds_5_to_1=round(5 * lr / (5 * lr + 1), 4), other_shower_miss_deg=others),
        mid_streak=dict(omega_arcsec_per_s=round(float(g["omega_arcsec_per_s"][m]), 0), omega_mc=pct(mc["omega_mid"], 0),
                        omega_px_per_s=round(float(g["omega_arcsec_per_s"][m] / sc["along_sky"][m]), 0),
                        ms_per_px=round(1000 * float(sc["along_sky"][m] / g["omega_arcsec_per_s"][m]), 3),
                        range_km=round(float(g["range_km"][m]), 1), range_mc=pct(mc["range_mid"], 1),
                        height_km=round(float(g["height_km"][m]), 1),
                        alt_true_deg=round(float(g["alt_deg"][m]), 2), alt_mc=pct(mc["alt_mid"], 2), alt_apparent_deg=round(float(alt_app[m]), 2),
                        az_deg=round(float(g["az_deg"][m]), 2), airmass=round(float(G.airmass(alt_app[m])), 2),
                        theta_from_radiant_deg=round(float(g["theta_deg"][m]), 2), theta_mc=pct(mc["theta_mid"], 2)),
        omega_begin_end_arcsec_per_s=[round(float(g["omega_arcsec_per_s"][0])), round(float(g["omega_arcsec_per_s"][-1]))],
        duration_s=round(float(g["t_s"][-1]), 3), duration_mc=pct(mc["duration"], 3),
        range_begin_end_km=[round(float(g["range_km"][0]), 1), round(float(g["range_km"][-1]), 1)],
        height_begin_end_km=[round(float(g["height_km"][0]), 1), round(float(g["height_km"][-1]), 1)],
        end_height_mc=pct(mc["h_end"], 1), path_length_km=round(float(g["path_km"][-1]), 1),
        entry_speed_km_s=round(g["entry_speed_km_s"], 2), entry_speed_mc=pct(mc["v_entry"], 2),
        alt_true_begin_end_deg=[round(float(g["alt_deg"][0]), 2), round(float(g["alt_deg"][-1]), 2)],
        alt_apparent_begin_end_deg=[round(float(alt_app[0]), 2), round(float(alt_app[-1]), 2)],
        az_begin_end_deg=[round(float(g["az_deg"][0]), 2), round(float(g["az_deg"][-1]), 2)],
        sub_meteor_point_mid=[round(float(g["lat_deg"][m]), 3), round(float(g["lon_deg"][m]), 3)],
        error_budget=budget,
        begin_height_scaling=dict(H_begin_km=[90, 97, 104], omega_mid=[round(float(q["omega_arcsec_per_s"][1])) for q in hi],
                                  duration_s=[round(float(q["t_s"][-1]), 3) for q in hi], H_end_km=[round(float(q["height_km"][-1]), 1) for q in hi]),
        earth_model=dict(sphere_vs_wgs84_percent=dict(omega_mid=d(alt_["sphere"]["omega_arcsec_per_s"][1], alt_["wgs84"]["omega_arcsec_per_s"][1]),
                                                      range=d(alt_["sphere"]["range_km"][1], alt_["wgs84"]["range_km"][1])),
                         sphere_minus_wgs84_end_height_km=round(float(alt_["sphere"]["height_km"][-1] - alt_["wgs84"]["height_km"][-1]), 3),
                         flat_earth_begin_range_error_percent=d(flat, g["range_km"][0])))
    return res, g, mc


# ================================================================== brightness (rough) and end height
def brightness(key, res):
    """Approximate absolute magnitude.  The JPEG tone curve saturates stars brighter than V ~ 8, so
    a streak pixel is compared with star pixels of EQUAL VALUE near the streak: equal value = equal
    light, whatever the tone curve.  Needs the Hipparcos file.  Good to about 0.7 mag."""
    s, c = STREAKS[key], CAMERAS[STREAKS[key]["cam"]]
    path = os.path.join(IMG, s["file"])
    raw, lin = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY).astype(np.float32), linear_luminance(path)
    H, W = raw.shape
    v, V = _stars(s["cam"], Time(c["epoch"], scale="utc") + s["clock"][0] * u.s, 11.5)
    x, y = apparent_to_pixel(refract(v, c["air"]), c)
    if key == "spiral":
        x, y = x - CROP_OFFSET[0], y - CROP_OFFSET[1]
    tr, r = trace(key), 9
    mid = tr["xy"](0.5 * (tr["l0"] + tr["l1"]))[0]
    g = np.isfinite(x) & (x > r + 2) & (x < W - r - 3) & (y > r + 2) & (y < H - r - 3) & (np.hypot(x - mid[0], y - mid[1]) < (1400 if key == "1dx" else 900))
    x, y, V = x[g], y[g], V[g]
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    rad = np.hypot(xx, yy)

    def cut(I):
        S = map_coordinates(I, [np.round(y)[:, None, None] + yy, np.round(x)[:, None, None] + xx], order=0)
        return S - np.median(S[:, rad > 7], 1)[:, None, None]
    top = lambda S: np.sort(S[:, rad <= 3.5], 1)[:, -2:].mean(1)
    Sr, Sl = cut(raw), cut(lin)
    pk = top(Sr)
    vb = np.arange(5, 11.3, 0.2)
    mb = np.array([np.median(pk[np.abs(V - q) < 0.3]) if (np.abs(V - q) < 0.3).sum() >= 4 else np.nan for q in vb])
    ok = np.isfinite(mb)
    vb, mb = vb[ok], np.minimum.accumulate(mb[ok])
    sat = mb.max()
    q = (pk > 0.25 * sat) & (pk < 0.65 * sat)
    st = np.median(Sl[q] / top(Sl[q])[:, None, None], 0)
    s_max = 1 / (st - np.median(st[rad > 7]))[rad <= 6.5].sum()              # star: peak / total light
    P = tr["xy"](np.arange(tr["l0"], tr["l1"] + 1))
    t_ = (P[-1] - P[0]) / np.hypot(*(P[-1] - P[0]))
    w = np.arange(-14, 14.01, 0.5)

    def strip(I):
        S = map_coordinates(I, [P[:, 1:2] + w[None] * t_[0], P[:, 0:1] - w[None] * t_[1]], order=1)
        return S - gaussian_filter1d(np.median(S[:, np.abs(w) > 8], 1), 10)[:, None]
    Dr, Dl = strip(raw), strip(lin)
    j = np.argmax(np.where(np.abs(w) <= 6, Dr, -9), 1)
    run = lambda z, h: np.array([np.nanmedian(z[max(0, i - h):i + h + 1]) if np.isfinite(z[max(0, i - h):i + h + 1]).sum() > h // 2 else np.nan for i in range(len(z))])
    ps = run(Dr[np.arange(len(P)), j], 4)
    al = np.stack([np.interp(w, w - w[k], Dl[i], left=np.nan, right=np.nan) for i, k in enumerate(j)])[(ps > 0.2 * sat) & (ps < 0.65 * sat)]
    prof = np.nanmedian(al / np.nanmax(np.where(np.abs(w) < 1, al, np.nan), 1)[:, None], 0)
    l_max = 1 / (np.nansum(prof[np.abs(w) <= 5]) * 0.5)                       # streak: peak / light per px length
    veq = np.interp(-ps, -mb, vb, left=np.nan, right=np.nan)
    gain = res["mid_streak"]["omega_px_per_s"] * s["exposure"] * s_max / l_max
    M = run(veq, 8) - 2.5 * np.log10(gain) - 5 * np.log10(res["mid_streak"]["range_km"] / 100)
    f = np.linspace(0, 1, len(M))
    hb, he = res["height_begin_end_km"]
    i = int(np.nanargmin(M))
    lost = float(np.mean(ps > sat))                                           # brighter than every star nearby
    return dict(peak_abs_magnitude=round(float(M[i]), 1), sigma=1.0 if lost > 0.05 else 0.7, is_only_a_faint_limit=bool(lost > 0.05),
                height_of_peak_km=round(float(hb + (he - hb) * f[i]), 0), n_stars=int(len(V)))


# ================================================================== extra checks
TERRAIN_ALT = 2.37      # deg; terrain horizon at azimuth 92.6 for the solved site (2.51 if the eye were 5 m lower)


def ridge_check():
    """Elevation of the 1D X streak against the ridge below it, independent of the star clock."""
    c = CAMERAS["1dx"]
    tr = trace("1dx")
    e = tr["xy"](np.array([tr["l1"]]))[0]
    img = cv2.imread(os.path.join(IMG, STREAKS["1dx"]["file"]))[..., 2].astype(float)
    x = int(round(e[0]))
    col = np.median(img[2200:2800, x - 6:x + 7], 1)
    y_r = 2200 + int(np.argmax(gaussian_filter1d(col, 3) < 0.62 * np.median(col[:120])))
    v = pixel_to_apparent(np.array([e[0], x]), np.array([e[1], y_r]), c)
    alt, az = G.enu_to_altaz(v)
    sep = float(np.degrees(np.arccos(v[0] @ v[1])))
    return dict(streak_low_end_px=[round(float(q), 1) for q in e], ridge_px=[x, y_r], angular_distance_deg=round(sep, 2),
                ridge_apparent_alt_from_stars_deg=round(float(alt[1]), 2), ridge_az_deg=round(float(az[1]), 2),
                ridge_alt_from_terrain_model_deg=TERRAIN_ALT, ridge_distance_km=2.0,
                streak_low_end_apparent_alt_from_ridge_deg=round(TERRAIN_ALT + sep, 2),
                streak_low_end_apparent_alt_from_stars_deg=round(float(alt[0]), 2))


def site_sensitivity():
    """Altitude and rate of the 1D X streak for the nominal site of the brief, and derivatives."""
    s = STREAKS["1dx"]
    tr = trace("1dx")
    xy = tr["xy"](np.array([tr["l0"], 0.5 * (tr["l0"] + tr["l1"]), tr["l1"]]))
    path = np.c_[pixel_to_radec(xy[:, 0], xy[:, 1], "1dx")]
    t0 = Time(CAMERAS["1dx"]["epoch"], scale="utc")

    def run(lat, lon, h, dt):
        t = t0 + dt * u.s
        _, a, d, v = geminid_radiant(t)
        return G.meteor_time_axis((lat, lon, h), t, path, (a, d), v, BEGIN_HEIGHT[0], speed_kind="geocentric")
    b = run(*s["site"], 0.0)
    nom = run(40.68, 117.24, 600.0, 60.0)
    der = dict(lat=(run(s["site"][0] + .1, s["site"][1], 378., 0.), .1), lon=(run(s["site"][0], s["site"][1] + .1, 378., 0.), .1),
               clock_min=(run(*s["site"], 60.0), 1.0))
    f = lambda g: [round(float(q), 2) for q in g["alt_deg"]]
    corner = [run(s["site"][0] + a, s["site"][1] + o, 378.0, c) for a in (-.3, .3) for o in (-.3, .3) for c in (-60.0, 60.0)]
    return dict(alt_true_begin_mid_end_solved_site=f(b), alt_true_begin_mid_end_nominal_site_and_camera_clock=f(nom),
                omega_mid_nominal_site=round(float(nom["omega_arcsec_per_s"][1])),
                d_alt_mid_per_deg_latitude=round(float((der["lat"][0]["alt_deg"][1] - b["alt_deg"][1]) / .1), 2),
                d_alt_mid_per_deg_longitude=round(float((der["lon"][0]["alt_deg"][1] - b["alt_deg"][1]) / .1), 2),
                d_alt_mid_per_clock_minute=round(float(der["clock_min"][0]["alt_deg"][1] - b["alt_deg"][1]), 3),
                if_site_were_only_known_to_0p3_deg_and_clock_to_1_min=dict(
                    alt_mid_range_deg=[round(float(min(q["alt_deg"][1] for q in corner)), 2), round(float(max(q["alt_deg"][1] for q in corner)), 2)],
                    omega_mid_range=[round(float(min(q["omega_arcsec_per_s"][1] for q in corner))), round(float(max(q["omega_arcsec_per_s"][1] for q in corner)))]))


def spiral_if_time_were_unknown():
    """Rate of the spiral streak for a range of elevations (star field kept, sidereal time free)."""
    s = STREAKS["spiral"]
    tr = trace("spiral")
    xy = tr["xy"](np.array([tr["l0"], 0.5 * (tr["l0"] + tr["l1"]), tr["l1"]])) + np.array(CROP_OFFSET)
    path = np.c_[pixel_to_radec(xy[:, 0], xy[:, 1], "1dx", s["clock"][0])]
    out = []
    t0 = Time(CAMERAS["1dx"]["epoch"], scale="utc")
    for h in np.arange(-0.3, 1.41, 0.1):
        t = t0 + h * u.hour
        _, a, d, v = geminid_radiant(t)
        g = G.meteor_time_axis(s["site"], t, path, (a, d), v, BEGIN_HEIGHT[0], speed_kind="geocentric")
        out.append([round(float(g["alt_deg"][1]), 2), round(float(g["omega_arcsec_per_s"][1])), round(float(g["t_s"][-1]), 3), round(float(g["range_km"][1]))])
    return dict(columns=["alt_mid_deg", "omega_mid_arcsec_per_s", "duration_s", "range_km"], rows=out)


# ================================================================== star fit (only with --refit)
def _stars(cam, t=None, vmax=8.8):
    """Hipparcos stars (proper motion to 2013.95) as true ENU directions for a camera epoch."""
    from skyfield.data import hipparcos
    with open(HIPPARCOS, "rb") as fh:
        d = hipparcos.load_dataframe(fh)
    d = d[d.ra_degrees.notnull() & (d.magnitude < vmax)].fillna(0)
    dec = d.dec_degrees.values + d.dec_mas_per_year.values * 22.7 / 3.6e6
    ra = d.ra_degrees.values + d.ra_mas_per_year.values * 22.7 / 3.6e6 / np.cos(np.radians(dec))
    c = CAMERAS[cam]
    v = G.sky_to_ecef(ra, dec, t or c["epoch"], c["site"]) @ G.enu_matrix(*c["site"][:2]).T
    up = v[:, 2] > np.sin(np.radians(0.5))
    return v[up], d.magnitude.values[up]


def _detect(file):
    import sep
    im = np.ascontiguousarray(linear_luminance(os.path.join(IMG, file)).astype(np.float32))
    b = sep.Background(im, bw=48, bh=48)
    d = im - b.back()
    o = sep.extract(d, 3.0, err=b.rms(), minarea=4, deblend_cont=0.02)
    o = o[(o["a"] < 12) & (o["npix"] < 900)]
    x, y, _ = sep.winpos(d, o["x"], o["y"], np.clip(1.2 * np.sqrt(o["a"] * o["b"]), 0.8, 3))
    f = sep.sum_circle(d, o["x"], o["y"], 4.0)[0]
    q = np.argsort(-f)
    return x[q], y[q]


def refit(key):
    """Match and least-squares fit; starts from the embedded solution."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree
    c = dict(CAMERAS[key])
    full = key != "1dx"
    v, V = _stars(key, vmax=7.0 if full else 8.8)
    v = refract(v, c["air"])
    x, y = _detect(STREAKS[key]["file"])
    W, H = c["size"]
    H = H if full else 2900

    def unpack(z):
        th = np.linalg.norm(z[:3]) + 1e-15
        k = z[:3] / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        q = dict(c, rot=(np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ np.asarray(c["rot"]), f=c["f"] + z[3] * 100,
                 cx=c["cx"] + z[4] * 100, cy=c["cy"] + z[5] * 100)
        dd = np.zeros(4)
        dd[:len(z) - 6] = z[6:] * np.array([.1, .1, .01, .01])[:len(z) - 6]
        q["dist"] = tuple(np.array(c["dist"]) + dd)
        return q
    for tol in (3.0, 2.0, 1.8) if full else (3.0, 2.5, 2.5):
        X, Y = apparent_to_pixel(v, c)
        i = np.where((X > 3) & (X < W - 3) & (Y > 3) & (Y < H - 3))[0]
        nd = int(len(i) * (3 if full else 2))
        d, j = cKDTree(np.c_[x[:nd], y[:nd]]).query(np.c_[X[i], Y[i]], distance_upper_bound=tol)
        ok = np.isfinite(d)
        i, j = i[ok], j[ok]
        uq, cn = np.unique(j, return_counts=True)
        ok = np.isin(j, uq[cn == 1])
        i, j = i[ok], j[ok]
        fun = lambda z: (lambda q: np.r_[q[0] - x[j], q[1] - y[j]])(apparent_to_pixel(v[i], unpack(z)))
        s = least_squares(fun, np.zeros(10 if full else 7), loss="soft_l1", f_scale=0.7, x_scale="jac")
        c = unpack(s.x)
    X, Y = apparent_to_pixel(v[i], c)
    r = np.hypot(X - x[j], Y - y[j])
    return c, dict(n=len(i), rms_px=round(float(np.sqrt(np.mean(r ** 2))), 3), median_px=round(float(np.median(r)), 3))


def main():
    if "--refit" in sys.argv:
        for k in CAMERAS:
            c, q = refit(k)
            print(f'"{k}": dict(rot={np.array2string(np.asarray(c["rot"]), separator=", ", precision=9, max_line_width=200)},\n'
                  f'     f={c["f"]:.3f}, cx={c["cx"]:.3f}, cy={c["cy"]:.3f}, dist=({", ".join("%.6f" % a for a in c["dist"])}),\n     stars={q}),')
        return
    out = dict(description="Clock of four wavy meteor streaks, 2013-12-13 UT. Times count from the first visible point. Nominal values use a begin "
                           "height of 97 km; *_mc blocks hold the Monte Carlo distribution (sigma = half the 16-84 % interval).",
               assumptions=dict(shower="Geminids", begin_height_km=dict(mean=BEGIN_HEIGHT[0], sigma=BEGIN_HEIGHT[1]), vg_sigma_km_s=VG_SIGMA,
                                end_speed_loss_km_s_uniform=list(END_SPEED_LOSS), radiant_systematic_deg=RADIANT_SYS, n_mc=N_MC),
               literature=LITERATURE, site_and_clock_of_1dx=SITE_NOTE, streaks={})
    for k in STREAKS:
        res, _, _ = solve(k)
        out["streaks"][k] = res
        if os.path.exists(HIPPARCOS):
            res["brightness_approx"] = brightness(k, res)
        m = res["mid_streak"]
        print(f"{k:7s} omega_mid {m['omega_mc']['median']:.0f} +- {m['omega_mc']['sigma']:.0f} arcsec/s  T {res['duration_mc']['median']:.3f} +- {res['duration_mc']['sigma']:.3f} s"
              f"  range {m['range_mc']['median']:.0f} km  H {res['height_begin_end_km']}  Hend_mc {res['end_height_mc']['median']:.1f}+-{res['end_height_mc']['sigma']:.1f}"
              f"  alt {res['alt_true_begin_end_deg']}  miss {res['geminid_test']['miss_deg']:+.3f}  px {res['streak_px']['begin_full_frame']}->{res['streak_px']['end_full_frame']}")
    out["elevation_check_1dx"] = dict(ridge=ridge_check(), site_error=site_sensitivity())
    out["spiral_solution"] = dict(
        crop_offset_px=list(CROP_OFFSET), crop_offset_sigma_px=[2.2, 2.6], scale="1.0001 +- 0.0001 (unscaled crop)",
        exposure_mid_minus_1dx_mid_s=dict(value=SPIRAL_DT_S[0], sigma=SPIRAL_DT_S[1]),
        evidence="228 stars common to both frames fit a pure sidereal shift to 0.28 px per axis; with the pointing left free the projection "
                 "geometry alone puts the crop at (45+-3, 1338+-14) px and gives a camera rotation of (0.08+-0.07, 0.01+-0.02, 0.004+-0.005) deg "
                 "relative to the 1D X frame, i.e. the camera did not move between the two exposures; the crop's own plate solution agrees with the "
                 "shifted 1D X camera to 0.004-0.014 deg; star trails give an exposure of 5.7 s (6 s).",
        rate_if_time_were_unknown=spiral_if_time_were_unknown())
    out["camera_facts"] = dict(
        eos6d="stars are not trailed (0.0 px against 2.2 px expected in 8 s on a fixed tripod): the camera followed the sky in both frames; "
              "pointing changed by 10 deg between them",
        eos1dx="stars are trailed by 5.0 px (5.15 px expected for 6 s): fixed tripod",
        supplied_wcs="error of the supplied plate solutions along the streaks (separation from the full-frame camera models used here): c6194 0.18 deg "
                     "(begin) to 0.50 deg (end) and streak length 6 % too short; c4861 0.26-0.29 deg; c1dx 0.009 deg; cspiral 0.004-0.014 deg", star_fit={k: v["stars"] for k, v in CAMERA_NUMBERS.items()})
    with open(os.path.join(HERE, "timeaxis_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)


for _k, _v in CAMERA_NUMBERS.items():
    CAMERAS[_k].update(_v)

if __name__ == "__main__":
    main()
