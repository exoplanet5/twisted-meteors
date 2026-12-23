#!/usr/bin/env python
"""loose_ends.py - task R1b: four questions left open by the first measurement round.

    PY="env OMP_NUM_THREADS=2 ~/.venvs/astro313/bin/python"
    $PY loose_ends.py a        site and clock of the 1D X frame: satellites against terrain, effect on the time axis    (2 s)
    $PY loose_ends.py b        time between the spiral crop and the 1dx frame; where the 2.3 min came from              (5 s)
    $PY loose_ends.py width    H4: width and skewness of the streaks against the wave offset                           (10 s)
    $PY loose_ends.py drift    H4: the same numbers for simulated drifting trains (2 processes)                        (65 s)
    $PY loose_ends.py light    one-sided wings, delayed light, star images as control                                  (25 s)
    $PY loose_ends.py d        wiggle amplitude against the shake in the star images                                   (10 s)
    $PY loose_ends.py          everything (2 min)        ... --plots DIR   only writes a diagnostic picture to DIR (30 s)
Each stage updates its block in loose_ends.json.  Uses the pictures, ridge_A.py, timeaxis.py, stars_control.json and
satellites_in_1dx.json of this project and, in stage b only, the Hipparcos file ~/JPLDE/hip_main.dat.

Sign conventions.  Streak frame: S along the flight, T (and u = T - ridge) along n = (-u_y, u_x); in both 85 mm pictures
+n points to smaller x.  Offsets y are measured from the smooth mean line.  Light is linear after an sRGB inverse.
"""
import json
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "2")
warnings.filterwarnings("ignore")
import cv2
import numpy as np
import pandas as pd
import sep
from scipy.interpolate import make_lsq_spline
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import j0

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
import astropy.units as u                                                     # noqa: E402
from astropy.time import Time                                                 # noqa: E402
import ridge_A as RA                                                          # noqa: E402
import timeaxis as TA                                                         # noqa: E402
from twist import geometry as G                                               # noqa: E402

IMG = os.path.join(ROOT, "twisted_meteors_images")
OUT = os.path.join(HERE, "loose_ends.json")
SAT = os.path.join(HERE, "satellites_in_1dx.json")
CROP = (41, 1357)                      # px, place of spiral_meteor.jpg in the 1D X frame; result of stage b
SPIRAL_DT = -33.3                      # s, spiral minus 1dx; result of stage b
PLOTS = sys.argv[sys.argv.index("--plots") + 1] if "--plots" in sys.argv else None
R = lambda v, n=3: None if v is None or not np.isfinite(v) else round(float(v), n)
mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))


def save(key, block):
    J = json.load(open(OUT)) if os.path.exists(OUT) else {}
    J[key] = block
    order = ["_about", "answers", "a_site_and_clock", "b_time_between_frames", "c_width_measured", "c_drift_predicted", "c_light", "d_amplitude"]
    with open(OUT, "w") as fh:
        json.dump({k: J[k] for k in order + sorted(set(J) - set(order)) if k in J}, fh, indent=1)


# ====================================================================================== (a) site and clock
TERRAIN = dict(clock_s=-60.0, sigma_s=12.0)          # timeaxis.py: adopted -1.0 +- 0.2 min
# Repeated terrain match (development run; needs the Copernicus 30 m model, which is not kept in the project): the skyline of the
# picture is compared with the terrain horizon for a fixed clock; position and eye height free, no free angular offset.
TERRAIN_REFIT = dict(columns=["clock_s", "rms_deg", "lat_deg", "lon_deg"], rows=[[-90, 0.071, 40.69420, 117.17917], [-75, 0.068, 40.69420, 117.17904],
                     [-60, 0.075, 40.69420, 117.17930], [-49.5, 0.085, 40.69420, 117.17878], [-39, 0.092, 40.69430, 117.17917], [-30, 0.096, 40.69430, 117.17917]])


def streak_geometry(key, t_mid, dt, crop):
    """Altitude, rate, range and duration of an 85 mm streak for a true mid-exposure of 1dx, a time shift and a crop position."""
    s, tr = TA.STREAKS[key], TA.trace(key)
    xy = tr["xy"](np.array([tr["l0"], 0.5 * (tr["l0"] + tr["l1"]), tr["l1"]])) + (np.array(crop) if key == "spiral" else 0)
    ra, dec = TA.pixel_to_radec(xy[:, 0], xy[:, 1], "1dx", dt)
    t = t_mid + dt * u.s
    _, a, d, v = TA.geminid_radiant(t)
    g = G.meteor_time_axis(s["site"], t, np.c_[ra, dec], (a, d), v, TA.BEGIN_HEIGHT[0], speed_kind="geocentric")
    return dict(utc_mid=t.isot[:22], alt_true_mid_deg=R(g["alt_deg"][1], 3), omega_mid_arcsec_s=R(g["omega_arcsec_per_s"][1], 0), range_mid_km=R(g["range_km"][1], 1),
                duration_s=R(g["t_s"][-1], 4), radiant_miss_deg=R(g["miss_deg"], 3))


def stage_a():
    J = json.load(open(SAT))
    js, fast, efast = J["joint_solution"], J["camera_clock_fast_s"], J["camera_clock_fast_err_s"]
    diff = -TERRAIN["clock_s"] - fast
    old, new = Time(TA.CAMERAS["1dx"]["epoch"], scale="utc"), Time(J["true_mid_exposure_utc"], scale="utc")
    geo = {k: dict(timeaxis_values=streak_geometry(k, old, dt0, TA.CROP_OFFSET), corrected=streak_geometry(k, new, dt1, CROP))
           for k, dt0, dt1 in (("1dx", 0.0, 0.0), ("spiral", TA.SPIRAL_DT_S[0], SPIRAL_DT))}
    for g in geo.values():
        a, b = g["timeaxis_values"], g["corrected"]
        g["change"] = dict(alt_deg=R(b["alt_true_mid_deg"] - a["alt_true_mid_deg"], 3), omega_percent=R(100 * (b["omega_mid_arcsec_s"] / a["omega_mid_arcsec_s"] - 1), 2),
                           range_percent=R(100 * (b["range_mid_km"] / a["range_mid_km"] - 1), 2))
    f = js["site_free"]
    save("a_site_and_clock", dict(
        source="satellites_in_1dx.json (satellites_in_1dx_match.py)", true_mid_exposure_utc=J["true_mid_exposure_utc"], true_mid_exposure_err_s=J["true_mid_exposure_err_s"],
        camera_clock_fast_s=fast, camera_clock_fast_err_s=efast, camera_clock_fast_err_s_if_site_is_free=f["sigma_s"], exposure_s=J["exposure_from_trails_s"],
        tracks_at_terrain_site=js["site_fixed"]["terrain match"], tracks_at_first_assumption=js["site_fixed"]["first assumption"],
        site_from_satellites_alone=f, identification=J.get("catalogue_search"),
        terrain_clock=dict(fast_s=-TERRAIN["clock_s"], sigma_s=TERRAIN["sigma_s"], minus_satellite_clock_s=R(diff, 1), in_sigma=R(diff / np.hypot(TERRAIN["sigma_s"], efast), 1)),
        terrain_match_repeated_for_fixed_clocks=dict(**TERRAIN_REFIT, note="with the satellite clock the best position moves by less than 30 m; the terrain alone prefers a clock near -75 s, but the "
                                                     "remaining misfit (0.085 against 0.068 deg rms, about 0.04 deg offset) corresponds to 1 to 2 m of ridge height at 2 km"),
        effect_on_time_axis=geo))
    print(json.dumps(dict(clock=fast, err=efast, terrain_minus=diff, geo={k: v["change"] for k, v in geo.items()}), indent=1))


# ====================================================================================== (b) time between the frames
def picture(name, box=None):
    v = cv2.imread(os.path.join(IMG, name)).astype(np.float32)
    return v if box is None else v[box[0]:box[1], box[2]:box[3]]


def noise_pattern(I, extra=None, origin=(0, 0)):
    """High-pass residual with stars masked, clipped, and freed from everything that repeats with the 8 px JPEG grid or along rows and columns."""
    g = np.ascontiguousarray(gaussian_filter(I.mean(2), 0.8))
    bk = sep.Background(g, bw=32, bh=32)
    _, seg = sep.extract(g - bk.back(), 2.5, err=bk.globalrms, minarea=7, segmentation_map=True)
    ok = ~binary_dilation(seg > 0, iterations=4)
    if extra is not None:
        ok &= ~extra
    yy, xx = np.mgrid[:I.shape[0], :I.shape[1]]
    k = ((yy + origin[0]) % 16) * 16 + (xx + origin[1]) % 16
    out = []
    for c in range(3):
        z = I[..., c]
        r = np.where(ok, z - gaussian_filter(z * ok, 1.5) / np.maximum(gaussian_filter(ok.astype(np.float32), 1.5), 1e-3), 0)
        r = np.clip(r, -3 * mad(r[ok]), 3 * mad(r[ok]))
        r = np.where(ok, r - (np.bincount(k[ok], r[ok], 256) / np.maximum(np.bincount(k[ok], minlength=256), 1))[k], 0)
        for ax in (0, 1):
            r = np.where(ok, r - r.sum(ax, keepdims=True) / np.maximum(ok.sum(ax, keepdims=True), 1), 0)
        out.append(r / r[ok].std())
    return np.stack(out, -1), ok


def sensor_offset(margin=60):
    """Place of the crop on the sensor from the fixed noise pattern of the pixels.  It does not know the sky: the stars are masked."""
    B = picture("spiral_meteor.jpg")
    H, W = B.shape[:2]
    y0 = CROP[1] - margin
    A = picture("_44P8490-2.jpg", (y0, y0 + H + 2 * margin, 0, CROP[0] + W + margin))
    mark = np.zeros((H, W), bool)
    mark[755:, 1000:] = True                                                       # watermark
    (ra, ka), (rb, kb) = noise_pattern(A, origin=(y0, 0)), noise_pattern(B, mark)
    s = (1024, 1440)
    F = lambda z: np.fft.rfft2(z, s)

    def corr(sel):
        n = np.fft.irfft2(F(ka * 1.0) * np.conj(F((kb & sel) * 1.0)), s)
        c = sum(np.fft.irfft2(F(ra[..., i]) * np.conj(F(rb[..., i] * sel)), s) for i in range(3)) / 3 / np.maximum(n, 1)
        c = c[:A.shape[0] - H + 1, :A.shape[1] - W + 1]
        i, j = np.unravel_index(np.argmax(c), c.shape)
        return int(j), int(i + y0), c / mad(c), float(c[i, j])
    yy, xx = np.mgrid[:H, :W]
    x, y, c, rho = corr(np.ones((H, W), bool))
    quad = [corr(q)[:3] for q in ((yy < 424) & (xx < 629), (yy < 424) & (xx >= 629), (yy >= 424) & (xx < 629), (yy >= 424) & (xx >= 629))]
    rest = c.copy()
    rest[y - y0, x] = 0
    return dict(x0=x, y0=y, correlation=R(rho, 4), peak_sigma=R(c.max(), 1), next_peak_sigma=R(rest.max(), 1), offsets_searched=int(c.size),
                quadrants_of_the_crop=[dict(x0=q[0], y0=q[1], peak_sigma=R(q[2].max(), 1)) for q in quad])


def linear(v):
    v = v / 255.0
    return (np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ np.array([0.0722, 0.7152, 0.2126])).astype(np.float32) * 1000


def detect(I):
    I = np.ascontiguousarray(I)
    b = sep.Background(I, bw=48, bh=48)
    d = I - b.back()
    o = sep.extract(d, 3.0, err=b.rms(), minarea=5, deblend_cont=0.01)
    o = o[(o["a"] < 8) & (o["npix"] < 500)]
    x, y, _ = sep.winpos(d, o["x"], o["y"], np.full(len(o), 2.0))
    return np.c_[x, y, sep.sum_circle(d, o["x"], o["y"], 5.0)[0]]


def turn(v, deg, k):
    a = np.radians(deg)
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + np.outer(v @ k, k) * (1 - np.cos(a))


def move(x, y, dt, rv=(0, 0, 0)):
    """Pixel of a star dt seconds later in the fixed 1D X camera; rv = rotation of the camera (deg, axes x right, y down, z forward)."""
    c = TA.CAMERAS["1dx"]
    ph = np.radians(c["site"][0])
    v = turn(TA.unrefract(TA.pixel_to_apparent(x, y, c), c["air"]), -15.041067 / 3600 * dt, np.array([0, np.cos(ph), np.sin(ph)]))
    q = TA.refract(v, c["air"]) @ np.asarray(c["rot"]).T
    th = np.linalg.norm(rv)
    return TA.apparent_to_pixel((turn(q, -th, np.asarray(rv) / th) if th else q) @ np.asarray(c["rot"]), c)


def common_stars():
    A = detect(linear(picture("_44P8490-2.jpg", (1267, 2295, 0, 1390)))) + (0, 1267, 0)
    B = detect(linear(picture("spiral_meteor.jpg")))
    B = B[~((B[:, 0] > 440) & (B[:, 0] < 505) & (B[:, 1] > 110) & (B[:, 1] < 690)) & ~((B[:, 0] > 1000) & (B[:, 1] > 755))]
    A, B = A[np.argsort(-A[:, 2])][:900], B[np.argsort(-B[:, 2])][:320]
    T = cKDTree(A[:, :2])
    hits = lambda d: np.isfinite(T.query(np.c_[move(B[:80, 0] + CROP[0], B[:80, 1] + CROP[1], d)], distance_upper_bound=1.5)[0]).sum()
    grid = np.arange(-200, 201, 1.0)
    n = np.array([hits(d) for d in grid])
    d0 = float(grid[n.argmax()])
    far = int(n[np.abs(grid - d0) > 4].max())
    for tol in (2.0, 1.2, 1.0):
        D, i = T.query(np.c_[move(B[:, 0] + CROP[0], B[:, 1] + CROP[1], d0)], distance_upper_bound=tol)
        g = np.isfinite(D)
        d0 = float(least_squares(lambda z: (np.c_[move(B[g, 0] + CROP[0], B[g, 1] + CROP[1], z[0])] - A[i[g], :2]).ravel(), [d0], loss="soft_l1", f_scale=0.3).x[0])
    return B[g, :2], A[i[g], :2], d0, int(n.max()), far


def time_shift():
    b, a, d0, n0, n1 = common_stars()
    pole = np.asarray(TA.CAMERAS["1dx"]["rot"]) @ np.array([0, np.cos(np.radians(40.6942)), np.sin(np.radians(40.6942))])
    e1 = np.cross(pole, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(pole, e1)

    def fit(mode, k):
        def f(z):
            off = (CROP[0] + z[1], CROP[1] + z[2]) if mode == "offset" else CROP
            rv = z[1] * e1 + z[2] * e2 if mode == "turn" else (0, 0, 0)
            return (np.c_[move(b[k, 0] + off[0], b[k, 1] + off[1], z[0], rv)] - a[k]).ravel()
        s = least_squares(f, [d0] + [0.0] * (0 if mode == "dt" else 2), loss="soft_l1", f_scale=0.3, x_scale=1.0 if mode == "dt" else [1.0] + ([0.01] * 2 if mode == "turn" else [1.0] * 2))
        return s.x, f(s.x).reshape(-1, 2)
    rng, out = np.random.default_rng(1), {}
    for m in ("dt", "turn", "offset"):
        x, r = fit(m, slice(None))
        bs = np.array([fit(m, rng.integers(0, len(b), len(b)))[0] for _ in range(40)]).std(0)
        out[m] = (x, bs, r)
    x, e, r = out["dt"]
    t, et, _ = out["turn"]
    o, eo, _ = out["offset"]
    return dict(stars=len(b), spiral_minus_1dx_s=R(-x[0], 2), statistical_s=R(e[0], 2), scatter_per_axis_px=[R(mad(r[:, i]), 2) for i in (0, 1)], mean_residual_px=[R(np.median(r[:, i]), 2) for i in (0, 1)],
                stars_matched_at_the_best_shift=n0, of=80, best_elsewhere_within_200_s=n1,
                camera_turn_perpendicular_to_the_diurnal_rotation=dict(arcsec=[R(3600 * t[i], 1) for i in (1, 2)], sigma_arcsec=[R(3600 * et[i], 1) for i in (1, 2)], spiral_minus_1dx_s=R(-t[0], 2), sigma_s=R(et[0], 2)),
                with_free_crop_offset=dict(spiral_minus_1dx_s=R(-o[0], 1), sigma_s=R(eo[0], 1), x0=R(CROP[0] + o[1], 1), y0=R(CROP[1] + o[2], 1), sigma_px=[R(eo[1], 1), R(eo[2], 1)]))


def m1_clock():
    """M1 took the time from differential refraction alone (pointing and crop offset free).  The same yardstick is put here on the SAME
    stars in the 1dx frame itself, where the answer must be 0."""
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from scipy.spatial.transform import Rotation as Ro
    from skyfield.data import hipparcos
    with open(os.path.expanduser("~/JPLDE/hip_main.dat"), "rb") as fh:
        h = hipparcos.load_dataframe(fh)
    h = h[h.ra_degrees.notnull() & (h.magnitude < 10.5)].fillna(0)
    de = h.dec_degrees.values + h.dec_mas_per_year.values * 22.7 / 3.6e6
    ra = h.ra_degrees.values + h.ra_mas_per_year.values * 22.7 / 3.6e6 / np.cos(np.radians(de))
    near = (np.abs(ra - 241.45) < 7) & (np.abs(de - 12.25) < 7)
    ra, de = ra[near], de[near]
    P1, PS = np.array(RA.CAM["1dx"]), np.array(RA.CAM["spiral"])
    refr = lambda a: 1.02 / np.tan(np.radians(a + 10.3 / (a + 5.11))) / 60 * (945 / 1010) * (283 / 265)

    def sky(r, d, t, site):
        q = SkyCoord(r * u.deg, d * u.deg).transform_to(AltAz(obstime=t, location=EarthLocation(lat=site[0] * u.deg, lon=site[1] * u.deg, height=site[2] * u.m)))
        a, z = np.radians(q.alt.deg + refr(q.alt.deg)), q.az.rad
        return np.c_[np.cos(a) * np.cos(z), np.cos(a) * np.sin(z), np.sin(a)]

    def proj(p, v):
        RA.CAM["tmp"] = list(p)
        return RA.project("tmp", v)
    old, t_cam = (40.68, 117.24, 600.0), Time("2013-12-13T20:40:51", scale="utc")
    B = detect(linear(picture("spiral_meteor.jpg")))
    A = detect(linear(picture("_44P8490-2.jpg", (1200, 2300, 0, 1450)))) + (0, 1200, 0)
    x, y = move(*proj(P1, sky(ra, de, t_cam, old)).T, SPIRAL_DT)                    # only to find the stars
    inside = (x > CROP[0] + 6) & (x < CROP[0] + 1252) & (y > CROP[1] + 6) & (y < CROP[1] + 842)
    ra, de, q = ra[inside], de[inside], np.c_[x, y][inside] - CROP
    d, i = cKDTree(B[:, :2]).query(q, distance_upper_bound=3.0)
    d1, i1 = cKDTree(A[:, :2]).query(proj(P1, sky(ra, de, t_cam, old)), distance_upper_bound=4.0)
    g = np.isfinite(d) & np.isfinite(d1)
    ra, de, xs, x1 = ra[g], de[g], B[i[g], :2], A[i1[g], :2]

    def best(xy, start, free_offset, base, site):
        def fit(tmin):
            v = sky(ra, de, base + tmin * u.min, site)
            q0 = np.c_[(xy - start) / P1[3], np.ones(len(xy))]
            rv = Ro.align_vectors(q0 / np.linalg.norm(q0, axis=1)[:, None], v * [1, -1, 1])[0].as_rotvec()
            f = lambda z: (proj(np.r_[z[:3], P1[3], z[3:5] if free_offset else start, P1[6:8]], v) - xy).ravel()
            s = least_squares(f, np.r_[rv, start] if free_offset else rv, x_scale=[1e-3] * 3 + ([50, 50] if free_offset else []), loss="soft_l1", f_scale=0.4)
            return s.cost, s.x, f(s.x)
        ts = np.arange(-6, 4.1, 1.0)
        c = np.array([fit(t)[0] for t in ts])
        j = int(np.clip(c.argmin(), 2, len(ts) - 3))
        a = np.polyfit(ts[j - 2:j + 3], c[j - 2:j + 3], 2)
        t0 = -a[1] / 2 / a[0]
        _, z, r = fit(t0)
        return float(t0), float(mad(r) / np.sqrt(2 * a[0])), (P1[4:6] - z[3:5] if free_offset else None)
    new, t_new = TA.CAMERAS["1dx"]["site"], Time(json.load(open(SAT))["true_mid_exposure_utc"], scale="utc")
    r = {}
    for nm, xy, st in (("spiral", xs, PS[4:6]), ("1dx", x1, P1[4:6])):
        r[nm] = best(xy, st, True, t_cam, old)
        r[nm + "_known_offset"] = best(xy, P1[4:6] - (CROP if nm == "spiral" else (0, 0)), False, t_cam, old)
        r[nm + "_known_offset_true_clock_and_site"] = best(xy, P1[4:6] - (CROP if nm == "spiral" else (0, 0)), False, t_new, new)
    q = lambda k: dict(minutes=R(r[k][0], 2), sigma=R(r[k][1], 2))
    diff = lambda s: dict(minutes=R(r["spiral" + s][0] - r["1dx" + s][0], 2), sigma=R(np.hypot(r["spiral" + s][1], r["1dx" + s][1]), 2))
    return dict(stars=int(g.sum()), M1_quoted_minutes=-2.3,
                spiral_as_M1=dict(**q("spiral"), crop_offset_px=[R(v, 0) for v in r["spiral"][2]]), same_stars_in_1dx_should_be_zero=dict(**q("1dx"), offset_px_should_be_zero=[R(v, 0) for v in r["1dx"][2]]),
                difference_spiral_minus_1dx=diff(""), with_known_crop_offset=dict(spiral=q("spiral_known_offset"), same_stars_in_1dx=q("1dx_known_offset"), difference=diff("_known_offset")),
                known_offset_and_corrected_clock_and_site=dict(spiral=q("spiral_known_offset_true_clock_and_site"), same_stars_in_1dx=q("1dx_known_offset_true_clock_and_site")))


def stage_b():
    so, ts, m1 = sensor_offset(), time_shift(), m1_clock()
    ok = (so["x0"], so["y0"]) == CROP
    m4 = np.array(TA.CROP_OFFSET) - CROP                                           # error of the offset used by timeaxis.py
    v = np.subtract(move(np.array([670.0]), np.array([1780.0]), 1.0), ([670.0], [1780.0])).ravel()          # px per s
    slip = float(m4 @ v / (v @ v))
    t0 = Time(json.load(open(SAT))["true_mid_exposure_utc"], scale="utc")
    save("b_time_between_frames", dict(
        value_s=R(ts["spiral_minus_1dx_s"], 1), sigma_s=0.2, sigma_basis="0.03 s statistical; mean star residual of 0.17 px and a camera turn of about 3 arcsec between the exposures allow 0.2 s",
        spiral_mid_exposure_utc=(t0 + ts["spiral_minus_1dx_s"] * u.s).isot[:21], crop_position_from_sensor_noise=so, crop_position_confirms_the_value_used=ok, common_stars=ts, M1_check=m1,
        why_the_reports_differ=dict(
            M1="-2.3 min is not a difference between two pictures: it is an absolute time from differential refraction, compared with the camera clock of 1dx. The same yardstick gives "
               f"{m1['same_stars_in_1dx_should_be_zero']['minutes']} min for the same stars in the 1dx frame itself. The camera clock (0.83 min fast) and the site (0.24 min) explain about 1.1 min of it, "
               "the assumed air and lens constants the rest. The difference of the two readings agrees with the direct value.",
            M3="-32.8 +- 3.2 s, correct; the error came from the free crop offset (41.1, 1356.6)",
            M4=f"-30.4 +- 4 s; its crop offset (42.45, 1355.0) is off by {np.hypot(*m4):.1f} px, of which the part along the star motion shifts the time by {slip:+.1f} s: this gives {ts['spiral_minus_1dx_s'] + slip:.1f} s")))
    print(json.dumps(dict(sensor=so, stars=ts, m1=m1, slip=slip), indent=1))


# ====================================================================================== (c) cross-section of the streaks
WD = {"1dx": 7.5, "spiral": 7.5, "6194": 6.0}                # half window, px
KNOT = {"1dx": 0.8, "spiral": 0.8, "6194": 0.6}              # knots of the mean cross-section, px
SG0 = {"1dx": 1.25, "spiral": 1.25, "6194": 0.68}
PER = {"1dx": 43.1, "spiral": 36.3, "6194": 41.7}            # wave period, px (ridge_A)
RATE = {"1dx": 873.0, "spiral": 707.0, "6194": 715.0}        # px/s along the streak (timeaxis)
MAIN = {"1dx": "R", "spiral": "R", "6194": "L"}              # R is not clipped in the 85 mm pictures (G and B partly are)
S02 = {"1dx": 1.6, "spiral": 1.6, "6194": 0.45}              # px^2, variance of the round core: a slanted line looks wider by S02 * slope^2


def loess(x, y, w, xg, h=3.0):
    out = np.full(len(xg), np.nan)
    for i, g in enumerate(xg):
        d = x - g
        q = np.abs(d) < 3 * h
        if q.sum() > 4 and np.abs(d[q]).min() < 2.5:
            k = np.sqrt(np.exp(-0.5 * (d[q] / h) ** 2) * w[q])
            out[i] = np.linalg.lstsq(np.vander(d[q], 3) * k[:, None], y[q] * k, rcond=None)[0][-1]
    return out


def setup(k, mode="lin"):
    """Picture around the streak, star mask and smooth ridge (local quadratic through the method A centres)."""
    f, pl, mask, Sg, c0 = RA.fit_streak(k, mode)
    r = RA.extract(f, pl, mask, Sg, c0, "L")["L"]
    T = pd.read_csv(os.path.join(HERE, f"ridge_A_{k}.csv")).dropna(subset=["x_px"])
    s = (T.x_px - f.p0[0]) * f.u[0] + (T.y_px - f.p0[1]) * f.u[1]
    ok = RA.good(r) & (Sg >= s.min() - 1) & (Sg <= s.max() + 1) & (np.abs(r["c"] - c0) < 1.2)
    rs = loess(Sg[ok], r["c"][ok], 1 / np.hypot(r["ec"][ok], 0.1) ** 2, Sg)
    return dict(k=k, f=f, pl=pl, mask=mask, Sg=Sg, c0=c0, ridge=np.where((Sg >= s.min()) & (Sg <= s.max()), rs, np.nan))


def offsets(q):
    """Offset of the ridge from the mean path (quadratic fitted together with a sinusoid of drifting amplitude), and that path."""
    S, r = q["Sg"], q["ridge"]
    g = np.isfinite(r)
    x = (S - S[g].mean()) / np.ptp(S[g])
    best = None
    for P in PER[q["k"]] * np.linspace(0.94, 1.06, 61):
        a = 2 * np.pi * S / P
        M = np.c_[np.ones_like(x), x, x * x, np.cos(a), np.sin(a), x * np.cos(a), x * np.sin(a)]
        c = np.linalg.lstsq(M[g], r[g], rcond=None)[0]
        e = np.sum((r[g] - M[g] @ c) ** 2)
        if best is None or e < best[0]:
            best = (e, M[:, :3] @ c[:3])
    return r - best[1], best[1]


class Profile:
    """Mean cross-section of unit area (quintic B-spline through all aligned pixels) with its derivatives."""
    def __init__(s, U, V, W, wd, dk, F, B0, B1):
        m = W > 0
        x, y, w = U[m], ((V - B0[:, None] - B1[:, None] * U) / F[:, None])[m], np.sqrt((W * F[:, None] ** 2)[m])
        o = np.argsort(x)
        s.sp = make_lsq_spline(x[o], y[o], np.r_[[-wd] * 6, np.arange(-wd + dk, wd - dk + 0.01, dk), [wd] * 6], k=5, w=w[o])
        s.wd, g = wd, np.linspace(-wd, wd, 601)
        p, out = s.sp(g), np.abs(g) > wd - 1.5
        s.c = np.polyfit(g[out], p[out], 1)
        s.a = np.trapezoid(p - np.polyval(s.c, g), g)

    def __call__(s, v, n=0):
        z = s.sp(np.clip(v, -s.wd, s.wd), n)
        return (z - np.polyval(s.c, v) if n == 0 else z - s.c[0] if n == 1 else z) / s.a

    def inside(s, v):
        return s(v) * (np.abs(v) < s.wd)


def estimate(q, ch, img=None, mask=None):
    """Per 1 px step along the streak, relative to the mean cross-section: flux F, extra variance dv [px^2], third cumulant k3 [px^3]."""
    k, f, Sg, rid = q["k"], q["f"], q["Sg"], q["ridge"]
    img, mask = q["pl"][ch] if img is None else img, q["mask"] if mask is None else mask
    IY, IX, OK = RA.stepsets(f, Sg, tmax=16.0)
    fin = np.isfinite(rid)
    U, V = f.T[IY, IX] - np.interp(f.S[IY, IX], Sg[fin], rid[fin]), img[IY, IX]
    ok = OK & ~mask[IY, IX] & (np.abs(U) < WD[k]) & fin[:, None]
    ok &= ((ok & (np.abs(U) < 2)).sum(1) >= 3)[:, None] & (ok.sum(1) >= 9)[:, None]
    idx, n = np.where(ok.any(1))[0], len(U)
    sb = RA.local_noise(f, img, mask, Sg, q["c0"], RA.W[k])

    def lsq(A, W):
        AT = A * W[..., None]
        N, C = np.einsum("nki,nkj->nij", AT, A) + np.eye(A.shape[-1]) * 1e-12, np.zeros((n, A.shape[-1], A.shape[-1]))
        C[idx] = np.linalg.pinv(N[idx])
        return np.einsum("nij,nj->ni", C, np.einsum("nki,nk->ni", AT, np.where(W > 0, V, 0))), C
    M = np.exp(-0.5 * (U / SG0[k]) ** 2) / SG0[k] / np.sqrt(2 * np.pi)
    p, C = lsq(np.stack([M, np.ones_like(U), U], -1), ok / sb[:, None] ** 2)
    for _ in range(4):
        good = np.zeros(n, bool)
        good[idx] = p[idx, 0] > 4 * np.sqrt(C[idx, 0, 0])
        W = np.where(good[:, None], ok / (sb[:, None] ** 2 + RA.exvar(np.maximum(p[:, 0], 0)[:, None] * M, k)), 0)
        tp = Profile(U, V, W, WD[k], KNOT[k], np.where(good, p[:, 0], 1.0), p[:, 1], p[:, 2])
        M = np.maximum(tp(U), 0)
        p, C = lsq(np.stack([tp(U), np.ones_like(U), U], -1), W)
    A = np.stack([tp(U), -tp(U, 1), 0.5 * tp(U, 2), -tp(U, 3) / 6, np.ones_like(U), U], -1)
    p, C = lsq(A, W)
    chi = np.array([np.sum(W[i] * (V[i] - A[i] @ p[i]) ** 2) / max((W[i] > 0).sum() - 6, 1) if good[i] else np.nan for i in range(n)])
    F = np.where(good, p[:, 0], np.nan)
    Fs = RA.ksmooth(Sg, F, np.where(good, 1 / (C[:, 0, 0] + (0.05 * p[:, 0]) ** 2), 0), 5.0)
    return dict(good=good, F=F, Fs=Fs, dv=p[:, 2] / p[:, 0], edv=np.sqrt(C[:, 2, 2]) / np.abs(p[:, 0]), k3=p[:, 3] / p[:, 0], ek3=np.sqrt(C[:, 3, 3]) / np.abs(p[:, 0]),
                chi=chi, tp=tp, U=U, V=V, W=W, B0=p[:, 4], B1=p[:, 5], sb=sb)


NAMES = ("slope", "linear", "corr", "k3_slope", "k3_outward")


def regress(q, e, y, nb=300, seed=0):
    """width^2 = slow run (cubic in s, ln flux and its square) + linear * y + slope * y^2 ; k3 = slow run + k3_slope * y.
    corr = partial correlation of width^2 with y^2; k3_outward = mean third cumulant counted towards the offset where |y| is large.
    Errors: bootstrap over blocks of half a wave."""
    S = q["Sg"]
    m = np.gradient(q["ridge"])
    g = e["good"] & np.isfinite(y) & np.isfinite(m) & np.isfinite(e["dv"])
    v = np.where(g, e["dv"], np.nan)
    med = np.array([np.nanmedian(v[max(0, i - 7):i + 8]) for i in range(len(S))])
    g &= np.abs(e["dv"] - med) < 4 * np.hypot(e["edv"], 0.25)
    x = (S - S[g].mean()) / np.ptp(S[g]) * 2
    lF = np.log(np.maximum(e["Fs"], 1e-9))
    lF = lF - np.nanmean(lF[g])
    pol = np.stack([x ** j for j in range(4)], -1)
    base = np.c_[pol, lF, lF ** 2]
    A, K, dv = np.c_[base, y, y * y], np.c_[pol, y], e["dv"] - S02[q["k"]] * m * m
    w = 1 / (e["edv"] ** 2 + max(mad(e["dv"][g] - med[g]) ** 2 - np.median(e["edv"][g]) ** 2, 0) / 2 + 4e-4)
    wk = 1 / (e["ek3"] ** 2 + 9e-4)
    idx = np.where(g)[0]
    blk = ((S[idx] - S[idx][0]) // (PER[q["k"]] / 2)).astype(int)
    parts = [idx[blk == b] for b in np.unique(blk)]
    far = np.abs(y) > 0.7 * np.sqrt(np.mean(y[g] ** 2))

    def fit(i):
        r, rk = np.sqrt(w[i])[:, None], np.sqrt(wk[i])[:, None]
        c = np.linalg.lstsq(A[i] * r, dv[i] * r[:, 0], rcond=None)[0]
        ck = np.linalg.lstsq(K[i] * rk, e["k3"][i] * rk[:, 0], rcond=None)[0]
        res = lambda z: (lambda t: t - base[i] * r @ np.linalg.lstsq(base[i] * r, t, rcond=None)[0])(z * r[:, 0])
        a, b = res(dv[i]), res((y * y)[i])
        kk, ws, sg = e["k3"][i] - pol[i] @ ck[:4], wk[i] * far[i], np.sign(y[i])
        side = [np.sum(ws * kk * (sg == s_)) / max(np.sum(ws * (sg == s_)), 1e-9) for s_ in (1, -1)]
        return np.r_[c[-1], c[-2], a @ b / np.sqrt((a @ a) * (b @ b)), ck[-1], (side[0] - side[1]) / 2]
    v, r = fit(idx), np.random.default_rng(seed)
    bs = np.array([fit(np.concatenate([parts[j] for j in r.integers(0, len(parts), len(parts))])) for _ in range(nb)]) if nb else np.zeros((1, 5))
    return v, bs.std(0), len(idx), len(parts)


def ridge_table_check(k, method):
    """The same regression with the sigma column of the published ridge tables (A: ridge_A.py, B: ridge_B.py)."""
    p = os.path.join(HERE, f"ridge_{method}_{k}.csv")
    if not os.path.exists(p):
        return None
    T = pd.read_csv(p).dropna(subset=["off_arcsec", "sigma_px"])
    T = T[T.off_err_arcsec < 4 * T.off_err_arcsec.median()]
    sc = {"1dx": 17.2, "spiral": 16.9, "6194": 51.2}[k]
    s, w = T.s_arcsec.values / sc, T.sigma_px.values ** 2
    sm = lambda v, h: np.array([np.sum(v * np.exp(-0.5 * ((s - g) / h) ** 2)) / np.sum(np.exp(-0.5 * ((s - g) / h) ** 2)) for g in s])
    y, x, lF = sm(T.off_arcsec.values / sc, 0.05 * PER[k]), (s - s.mean()) / np.ptp(s), np.log(np.maximum(sm(T.flux.values, 0.15 * PER[k]), 1e-6))
    B = np.c_[np.ones_like(x), x, x ** 2, x ** 3, lF, lF ** 2]
    ok = np.abs(w - sm(w, 0.4 * PER[k])) < 4 * mad(w - sm(w, 0.4 * PER[k]))
    blk = (s // (PER[k] / 2)).astype(int)
    parts = [np.where(ok & (blk == b))[0] for b in np.unique(blk[ok])]

    def fit(i):
        r = lambda v: v[i] - B[i] @ np.linalg.lstsq(B[i], v[i], rcond=None)[0]
        a, b = r(w), r(y * y)
        return np.linalg.lstsq(np.c_[B, y, y * y][i], w[i], rcond=None)[0][-1], a @ b / np.sqrt((a @ a) * (b @ b))
    v, rng = fit(np.where(ok)[0]), np.random.default_rng(0)
    e = np.array([fit(np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))])) for _ in range(200)]).std(0)
    return dict(slope=[R(v[0]), R(e[0])], corr=[R(v[1]), R(e[1])])


def stage_width():
    out = dict(what="extra variance of the cross-section per 1 px step, relative to the mean profile, against the squared offset of the smooth ridge; slope in px^2 per px^2, k3 in px^3; "
                    "[value, 1 sigma from a bootstrap over half waves]. Removed first: slow run along the streak, brightness, widening of a slanted line.", streaks={})
    for k in ("1dx", "spiral", "6194"):
        res = dict(channel=MAIN[k], variants={})
        for mode in ("lin", "gamma", "shoulder"):
            q = setup(k, mode)
            y, _ = offsets(q)
            for ch in ("RG" if k == "1dx" else "RGB" if k == "spiral" else "L"):
                e = estimate(q, ch)
                v, er, n, nb = regress(q, e, y, 300 if ch == MAIN[k] else 100)
                rec = {a: [R(b), R(c)] for a, b, c in zip(NAMES, v, er)}
                res["variants"][f"{mode} {ch}"] = {a: rec[a] for a in ("slope", "corr", "k3_outward")}
                if mode == "lin" and ch == MAIN[k]:
                    res.update(steps=n, half_waves=nb, rms_offset_px=R(np.sqrt(np.nanmean(y ** 2))), typical_error_of_one_step_px2=R(np.median(e["edv"][e["good"]])), **rec)
        for a in ("slope", "corr", "k3_outward"):
            z = [v[a][0] for v in res["variants"].values()]
            res[a + "_range_over_tone_curves_and_channels"] = [min(z), max(z)]
        res["ridge_tables"] = {m: ridge_table_check(k, m) for m in "AB"}
        out["streaks"][k] = res
        print(k, {a: res[a] for a in NAMES}, "| range", res["slope_range_over_tone_curves_and_channels"], res["corr_range_over_tone_curves_and_channels"], "| tables", res["ridge_tables"])
    out["tone_curves"] = "lin = sRGB inverse; gamma = picture values as they are; shoulder = sRGB inverse with an undone highlight roll-off"
    save("c_width_measured", out)


# ------------------------------------------------------------------ simulated streaks
OS, TM = 4, 16.0                       # cells per px; half width of the simulated strip


def transfer(tp, wd, ns, nt):
    """Transfer function of a round point image whose line profile is the (symmetrised) mean cross-section."""
    v = np.arange(-nt // 2, nt // 2) / OS
    p = np.where(np.abs(v) <= wd, 0.5 * (tp(v) + tp(-v)), 0.0)
    f1 = np.fft.rfft(np.fft.ifftshift(p / p.sum())).real
    ks, kt = np.meshgrid(np.fft.fftfreq(ns) * OS, np.fft.rfftfreq(nt) * OS, indexing="ij")
    return np.interp(np.hypot(ks, kt), np.fft.rfftfreq(nt) * OS, f1, right=0.0)


class Strip:
    """Source on a fine (S, T) grid -> blurred picture values at the real pixels -> plus blank sky of the same picture."""
    def __init__(s, q, ch, e, y, path):
        s.q, s.ch, s.e, S = q, ch, e, q["Sg"]
        fill = lambda v: np.interp(S, S[np.isfinite(v)], v[np.isfinite(v)])
        s.y, s.path = fill(y), fill(path)
        s.F = np.where(np.isfinite(q["ridge"]), np.maximum(np.nan_to_num(e["Fs"]), 0), 0)
        s.s, s.t = np.arange(S[0] - 10, S[-1] + 10, 1 / OS), np.arange(-TM, TM, 1 / OS)
        s.mtf = transfer(e["tp"], WD[q["k"]], len(s.s), len(s.t))
        s.fF, s.fpath = np.interp(s.s, S, s.F, left=0, right=0), np.interp(s.s, S, s.path)
        I = np.ascontiguousarray(q["pl"][ch].astype(np.float32))
        near = np.abs(q["f"].T - np.interp(q["f"].S, S, q["c0"])) < RA.W[q["k"]] + 3
        b = sep.Background(I, mask=near, bw=32, bh=32)
        _, seg = sep.extract(I - b.back(), 3.5, err=b.rms(), mask=near, minarea=4, segmentation_map=True)
        s.sky_mask = q["mask"] | binary_dilation(seg > 0, iterations=2)

    def blur(s, src):
        im = np.fft.irfft2(np.fft.rfft2(src) * s.mtf, src.shape) * OS
        f = s.q["f"]
        return map_coordinates(im, [(f.S - s.s[0]) * OS, (f.T - s.t[0]) * OS], order=1, cval=0.0)

    def put(s, src, off, w):
        z = (s.fpath + off - s.t[0]) * OS
        j = np.clip(np.floor(z).astype(int), 0, len(s.t) - 2)
        i = np.arange(len(s.s))
        np.add.at(src, (i, j), w * (1 - z + j))
        np.add.at(src, (i, j + 1), w * (z - j))

    def later(s, delay):
        """Offset of the wave `delay` seconds later than the head's passage; beyond the ends the last period is repeated."""
        S, P = s.q["Sg"], PER[s.q["k"]]
        lo, hi = S[np.isfinite(s.q["ridge"])][[0, -1]]
        z = s.s + RATE[s.q["k"]] * delay
        z = np.where(z > hi, hi - P + (z - hi) % P, z)
        return np.interp(np.where(z < lo, lo + P - (lo - z) % P, z), S, s.y)

    def moving_point(s, eps=0.0, tau=0.015):
        """The picture moves; a fraction eps of the light is emitted with an exponential delay tau at the same sky position."""
        src = np.zeros((len(s.s), len(s.t)))
        s.put(src, s.later(0.0), s.fF * (1 - eps))
        if eps:
            for d in -tau * np.log(1 - (np.arange(40) + 0.5) / 40):
                s.put(src, s.later(d), s.fF * eps / 40)
        return s.blur(src)

    def train(s, a, f, r, F=None):
        """Light on the straight path: 1-f at once, f as an afterglow exp(-t/tau) carried sideways, x = a t/tau, until the shutter closes at r tau."""
        F, A, src, dx = s.fF if F is None else F, np.interp(s.s, s.q["Sg"], a), np.zeros((len(s.s), len(s.t))), 1 / OS
        for i in np.where(F > 0)[0]:
            aa, z = max(abs(A[i]), 1e-3), s.t - s.fpath[i]
            zz = z if A[i] >= 0 else -z
            c = lambda x: (1 - np.exp(-np.clip(x, 0, aa * r) / aa)) / (1 - np.exp(-r))
            src[i] = F[i] * (f * (c(zz + dx / 2) - c(zz - dx / 2)) + (1 - f) * np.clip(1 - np.abs(z) / dx, 0, None))
        return s.blur(src)

    def drift_scale(s, f, r):
        """a(s) for which the fitted ridge of the smeared streak has the observed offset.  Calibrated with the real extraction code on a ramp of a."""
        q, S = s.q, s.q["Sg"]
        g = np.isfinite(q["ridge"])
        amax = {"1dx": 8.0, "spiral": 9.0, "6194": 3.5}[q["k"]]
        lo, hi = S[g][0] + 4, S[g][-1] - 4
        a = amax * np.clip((S - lo) / (hi - lo), 0, 1)
        mod = s.train(a, f, r, np.where((s.s > S[g][0]) & (s.s < S[g][-1]), np.median(s.F[s.F > 0]), 0.0))
        c = s.path + np.minimum(0.6 * a, 1.0)
        for _ in range(4):
            x = RA.extract(q["f"], {s.ch: mod}, np.zeros(mod.shape, bool), S, c, s.ch, sbg={s.ch: np.full(len(S), np.median(s.e["sb"]))})[s.ch]
            ok = RA.good(x) & g
            c = np.interp(S, S[ok], [np.median(x["c"][ok][max(0, i - 6):i + 7]) for i in range(ok.sum())])
        k = ok & (S >= lo) & (S <= hi)
        b = np.linspace(0, amax, 41)
        m = np.array([np.median((c - s.path)[k][np.abs(a[k] - v) < amax / 60]) if (np.abs(a[k] - v) < amax / 60).any() else np.nan for v in b])
        b, m = b[np.isfinite(m)], m[np.isfinite(m)]
        m = m - m[0]
        j = int(np.argmax(m))
        up = np.maximum.accumulate(m[:j + 1]) + np.arange(j + 1) * 1e-9
        return np.interp(np.abs(s.y), up, b[:j + 1]) * np.sign(s.y), float(up[-1])

    def observe(s, mod, rng):
        """Add blank sky shifted across the streak, extra noise as in ridge_A, then run the same chain as for the data."""
        q, f, k = s.q, s.q["f"], s.q["k"]
        off = np.r_[-46:-17, 18:47]
        dx, dy = (int(round(v)) for v in rng.choice(off) * f.n + int(rng.integers(-6, 7)) * f.u)
        ex, ey = (int(round(v)) for v in rng.choice(off) * f.n)
        roll = lambda a: np.roll(a, (-dy, -dx), axis=(0, 1))
        m = roll(s.sky_mask) | (roll(np.abs(f.T - np.interp(f.S, q["Sg"], q["c0"]))) < RA.W[k] + 1.5)
        nz = np.roll(q["pl"][s.ch], (-ey, -ex), axis=(0, 1))
        img = roll(q["pl"][s.ch]) + mod + np.sqrt(RA.exvar(np.maximum(mod, 0), k)) * np.clip((nz - np.median(nz)) / mad(nz), -4, 4)
        r = RA.extract(f, {s.ch: img}, m, q["Sg"], s.y + s.path, s.ch)[s.ch]
        ok = RA.good(r) & np.isfinite(q["ridge"])
        rs = loess(q["Sg"][ok], r["c"][ok], 1 / np.hypot(r["ec"][ok], 0.1) ** 2, q["Sg"])
        q2 = dict(q, ridge=np.where(np.isfinite(q["ridge"]), rs, np.nan))
        y2, _ = offsets(q2)
        return q2, estimate(q2, s.ch, img, m), y2


CASES = [(1.0, 0.3, 3.0), (1.0, 1.0, 3.0), (1.0, 3.0, 3.0), (1.0, 3.0, 1.0), (1.0, 1.0, 1.0), (1.0, 3.0, 5.0), (0.9, 0.3, 3.0), (0.9, 1.0, 3.0), (0.9, 3.0, 3.0), (0.7, 0.3, 3.0), (0.7, 1.0, 3.0), (0.7, 3.0, 3.0)]


def simulate(k, seed=7):
    n = 24 if k == "6194" else 8
    q = setup(k)
    y, path = offsets(q)
    e = estimate(q, MAIN[k])
    data = regress(q, e, y)
    st, rng = Strip(q, MAIN[k], e, y, path), np.random.default_rng(seed)
    T = pd.read_csv(os.path.join(HERE, f"timeaxis_{k}.csv"))
    km_px = float(T.scale_across_arcsec_per_px.median() * T.range_km.median() / 206264.806)
    lam = abs(np.polyfit(T.l_px, T.height_km, 1)[0]) * PER[k]                                # height difference per wave, km

    def run(mod):
        r = []
        for _ in range(n):
            q2, e2, y2 = st.observe(mod, rng)
            r.append(np.r_[regress(q2, e2, y2, 0)[0], np.sqrt(np.nanmean(y2 ** 2))])
        r = np.array(r)
        return np.median(r, 0), 0.5 * (np.percentile(r, 84, 0) - np.percentile(r, 16, 0)), r
    rec = lambda m, s: {**{a: [R(b), R(c)] for a, b, c in zip(NAMES, m, s)}, "rms_offset_px": R(m[5], 2)}
    # the bootstrap error of the data and the scatter of the simulations estimate the same noise: the larger one is used
    z = lambda m, s, i: R((m[i] - data[0][i]) / np.hypot(max(data[1][i], s[i]), 1.25 * s[i] / np.sqrt(n)), 1)
    point, wake, rows, low = run(st.moving_point()), run(st.moving_point(1.0, 0.003)), [], []
    for f, tau, left in CASES:
        a, reach = st.drift_scale(f, left / tau)
        m, s, r = run(st.train(a, f, left / tau))
        low.append(r.min(0))
        wind = float(np.sqrt(np.mean(a[st.F > 0] ** 2)) * km_px * 1e3 / tau)
        rows.append(dict(train_fraction=f, fade_time_s=tau, exposure_left_s=left, **rec(m, s), largest_offset_that_can_be_reached_px=R(reach, 2), sigma_above_data=dict(slope=z(m, s, 0), corr=z(m, s, 2), k3_outward=z(m, s, 4)),
                         wind_needed_rms_m_s=R(wind, 0), shear_needed_rms_m_s_per_km=R(2 * np.pi * wind / lam, 0)))
    good = [r for r in rows if r["rms_offset_px"] > 0.9 * np.sqrt(np.nanmean(y ** 2))]
    lo, up, low = min(r["slope"][0] for r in good), max(data[0][0], 0) + 2 * data[1][0], np.min(low, 0)
    return k, dict(channel=MAIN[k], data={a: [R(b), R(c)] for a, b, c in zip(NAMES, data[0], data[1])}, data_rms_offset_px=R(np.sqrt(np.nanmean(y ** 2)), 2), realisations_per_case=n, moving_point=rec(*point[:2]), moving_point_all_light_3_ms_late_on_average=rec(*wake[:2]), drifting_train=rows,
                   smallest_sigma_above_data=dict(slope=min(r["sigma_above_data"]["slope"] for r in rows), corr=min(r["sigma_above_data"]["corr"] for r in rows)),
                   lowest_single_realisation_of_any_train=dict(slope=R(low[0], 2), corr=R(low[2], 2), out_of=n * len(CASES)),
                   at_most_this_fraction_of_the_offset_can_be_drift_2sigma=R(min(np.sqrt(up / lo), 1), 2), km_per_px=R(km_px, 4), height_difference_per_wave_km=R(lam, 2))


def stage_drift():
    from multiprocessing import get_context
    with get_context("spawn").Pool(2) as p:
        r = dict(p.imap_unordered(simulate, ("6194", "spiral", "1dx")))
    save("c_drift_predicted", dict(
        model="H4: the meteor flies straight; a fraction 1-f of the light is emitted at once on the straight path, the fraction f as an afterglow exp(-t/fade) that a wind carries sideways at constant speed until the "
              "shutter closes. The wind along the path is chosen so that the fitted ridge has the observed offsets. The simulated streaks are blurred with the mean cross-section, put on blank sky of the same picture "
              "and measured with the same code. [median, scatter of single realisations]. moving_point: all light follows the wave (H1, H2, H3); with a wake of 3 ms in a moving picture the streak gets slightly NARROWER at the extremes, "
              "the sign seen in spiral.",
        limits="without noise and for small offsets the slope is 1 for a pure train that fades before the shutter closes, 1/3 for steady light, (2-f)/f with prompt light; the profile fit lowers these values", streaks=r))
    for k in ("1dx", "spiral", "6194"):
        v = r[k]
        print(k, "data", v["data"], "\n   moving point", v["moving_point"], "\n   3 ms late  ", v["moving_point_all_light_3_ms_late_on_average"])
        for c in v["drifting_train"]:
            print("   f %.1f fade %.1f left %.0f:" % (c["train_fraction"], c["fade_time_s"], c["exposure_left_s"]), {a: c[a] for a in ("slope", "corr", "k3_outward", "rms_offset_px", "sigma_above_data", "wind_needed_rms_m_s", "shear_needed_rms_m_s_per_km")})
        print("   ", v["smallest_sigma_above_data"], v["lowest_single_realisation_of_any_train"], v["at_most_this_fraction_of_the_offset_can_be_drift_2sigma"], v["height_difference_per_wave_km"])


# ------------------------------------------------------------------ wings and delayed light
def wing(q, ch, y, lim=(2.3, 5.5), nb=300):
    """Light beside the core, -n side minus +n side: constant part, part that follows the offset (positive = on the inner side of the wave), part with offset^2."""
    e = estimate(q, ch)
    A = np.sqrt(2 * np.nanmean(y ** 2))
    a = np.full((len(y), 2), np.nan)
    for i in np.where(e["good"])[0]:
        v, o = e["U"][i], e["W"][i] > 0
        far, L, Rr = o & (np.abs(v) > lim[1]), o & (v < -lim[0]) & (v > -lim[1]), o & (v > lim[0]) & (v < lim[1])
        if far.sum() > 2 and L.sum() > 1 and Rr.sum() > 1:
            a[i] = [(e["V"][i][m].mean() - e["V"][i][far].mean()) * (lim[1] - lim[0]) / e["Fs"][i] for m in (L, Rr)]
    D = a[:, 0] - a[:, 1]
    g = np.isfinite(D) & np.isfinite(y)
    g &= np.abs(D - np.median(D[g])) < 4 * mad(D[g])
    w = 1 / (np.nanmedian(e["Fs"][g] ** 2) / e["Fs"] ** 2 + 0.3)
    M, idx = np.c_[np.ones_like(y), y / A, (y / A) ** 2 - 0.5], np.where(g)[0]
    blk = ((idx - idx[0]) // (PER[q["k"]] / 2)).astype(int)
    parts, rng = [idx[blk == b] for b in np.unique(blk)], np.random.default_rng(3)
    fit = lambda i: np.linalg.lstsq(M[i] * np.sqrt(w[i])[:, None], D[i] * np.sqrt(w[i]), rcond=None)[0]
    er = np.array([fit(np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))])) for _ in range(nb)]).std(0)
    return dict(steps=len(idx), light_on_minus_n_side=R(np.average(a[idx, 0], weights=w[idx])), light_on_plus_n_side=R(np.average(a[idx, 1], weights=w[idx])),
                **{n_: [R(v), R(s)] for n_, v, s in zip(("constant_difference", "part_following_the_offset_inner_side_positive", "part_with_offset_squared"), fit(idx), er)})


def star_stamps(k, ch, box, h=20, pk=(40, 235)):
    """Isolated, unclipped stars inside box (x0, x1, y0, y1); the streak itself is avoided."""
    x0, x1, y0, y1 = box
    raw = RA.rawimg(k)[y0:y1, x0:x1]
    pl = RA.planes(raw, "lin")
    L, I = (np.ascontiguousarray(pl[c].astype(np.float32)) for c in ("L", ch))
    b, bi = sep.Background(L, bw=48, bh=48), sep.Background(I, bw=48, bh=48)
    d, I = L - b.back(), I - bi.back()
    o = sep.extract(d, 3.0, err=b.rms(), minarea=5, deblend_cont=0.005)
    x, y, _ = sep.winpos(d, o["x"], o["y"], np.full(len(o), 2.2))
    fl = sep.sum_circle(d, o["x"], o["y"], 6.0)[0]
    rw = raw[..., "RGB".index(ch)]
    a, c = (np.array(p) - (x0, y0) for p in RA.ENDS[k])
    v = (c - a) / np.hypot(*(c - a))
    out = []
    for i in range(len(o)):
        X, Y = x[i], y[i]
        t, s = -(X - a[0]) * v[1] + (Y - a[1]) * v[0], (X - a[0]) * v[0] + (Y - a[1]) * v[1]
        if not (h + 1 < X < I.shape[1] - h - 2 and h + 1 < Y < I.shape[0] - h - 2) or (abs(t) < h + 6 and -40 < s < np.hypot(*(c - a)) + 40) or (k == "spiral" and X > 960 and Y > 720):
            continue
        r = np.hypot(x - X, y - Y)
        r[i] = 99
        if not pk[0] < rw[int(Y) - 2:int(Y) + 4, int(X) - 2:int(X) + 4].max() < pk[1] or ((r < 22) & (fl > 0.12 * fl[i])).any() or ((r < 14) & (fl > 0.04 * fl[i])).any():
            continue
        yy, xx = np.mgrid[int(round(Y)) - h:int(round(Y)) + h + 1, int(round(X)) - h:int(round(X)) + h + 1]
        c_ = I[yy, xx]
        f = c_[np.hypot(xx - X, yy - Y) < 6].sum()
        if f > 0:
            out.append((f, (xx - X).ravel(), (yy - Y).ravel(), c_.ravel() / f))
    return out


def mean_star(D, step=0.5, h=18):
    ed = np.arange(-h - step / 2, h + step, step)
    n = len(ed) - 1
    X, Y, V = (np.concatenate([d[i] for d in D]) for i in (1, 2, 3))
    w = np.repeat([d[0] ** 2 for d in D], [len(d[1]) for d in D])
    w = np.minimum(w, np.percentile(w, 90))
    i, j = np.digitize(X, ed) - 1, np.digitize(Y, ed) - 1
    ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    k, w, V = (j * n + i)[ok], w[ok], V[ok]
    g = np.ones(len(k), bool)
    for _ in range(4):
        s = np.maximum(np.bincount(k[g], w[g], n * n), 1e-30)
        m = np.bincount(k[g], (w * V)[g], n * n) / s
        g = np.abs(V - m[k]) < 4 * np.maximum(np.sqrt(np.bincount(k, w * (V - m[k]) ** 2, n * n) / np.maximum(np.bincount(k, w, n * n), 1e-30))[k], 1e-9)
    c = 0.5 * (ed[1:] + ed[:-1])
    M = m.reshape(n, n)
    return c, M - np.median(M[np.hypot(*np.meshgrid(c, c)) > 14])


def star_wings(D, nb=12):
    """Fractions of the star light 4-7 px to the left and right, and 7-16 px above and below."""
    def f(D):
        g, M = mean_star(D)
        tot = M[np.hypot(*np.meshgrid(g, g)) < 8].sum() * 0.25
        lx, ly = M[np.abs(g) < 7].sum(0) * 0.25 / tot, M[:, np.abs(g) < 4].sum(1) * 0.25 / tot
        a = lambda l, p, q: l[(g > p) & (g < q)].sum()
        return np.array([a(lx, -7, -4), a(lx, 4, 7), a(ly, -16, -7), a(ly, 7, 16)])
    rng = np.random.default_rng(0)
    v, b = f(D), np.array([f([D[i] for i in rng.integers(0, len(D), len(D))]) for _ in range(nb)])
    return dict(stars=len(D), right_minus_left=[R(v[1] - v[0]), R((b[:, 1] - b[:, 0]).std())], left=[R(v[0]), R(b[:, 0].std())], right=[R(v[1]), R(b[:, 1].std())],
                above_7_to_16_px=[R(v[2]), R(b[:, 2].std())], below_7_to_16_px=[R(v[3]), R(b[:, 3].std())])


def delayed(q, e, y, parts, nb=200):
    """Fractions of the light in extra components, fitted together to all steps after removing flux, centre, width and background of each step.
    parts: ('later', tau) = light emitted with an exponential delay tau at the same sky position, displaced by the wave as it is THEN;
           ('earlier', tau) = the same with time reversed; ('path', 0) = light that stays on the straight mean path."""
    st = Strip.__new__(Strip)
    st.q, st.s = q, q["Sg"]
    S, U, tp = q["Sg"], e["U"], e["tp"]
    st.y = np.interp(S, S[np.isfinite(y)], y[np.isfinite(y)])
    G_ = []
    for kind, tau in parts:
        if kind == "path":
            G_.append(tp.inside(U + st.y[:, None]) - tp(U))
        else:
            d = -tau * np.log(1 - np.linspace(0.02, 0.98, 25)) * (1 if kind == "later" else -1)
            G_.append(np.mean([tp.inside(U - (st.later(t) - st.y)[:, None]) for t in d], 0) - tp(U))
    M = np.stack([tp(U), tp(U, 1), tp(U, 2), np.ones_like(U), U], -1)
    idx = np.where(e["good"] & np.isfinite(e["Fs"]))[0]
    N, H = np.zeros((len(idx), len(parts))), np.zeros((len(idx), len(parts), len(parts)))
    for j, i in enumerate(idx):
        w = np.sqrt(e["W"][i])
        A = M[i] * w[:, None]
        Q = np.c_[e["V"][i] * w, np.stack([g[i] * e["Fs"][i] * w for g in G_], -1)]
        Q = Q - A @ np.linalg.lstsq(A, Q, rcond=None)[0]
        N[j], H[j] = Q[:, 1:].T @ Q[:, 0], Q[:, 1:].T @ Q[:, 1:]
    blk = ((S[idx] - S[idx][0]) // (PER[q["k"]] / 2)).astype(int)
    B = np.unique(blk)
    Nb, Hb = np.array([N[blk == b].sum(0) for b in B]), np.array([H[blk == b].sum(0) for b in B])
    x, rng = np.linalg.solve(Hb.sum(0), Nb.sum(0)), np.random.default_rng(1)
    bs = np.array([np.linalg.solve(Hb[j].sum(0), Nb[j].sum(0)) for j in (rng.integers(0, len(B), len(B)) for _ in range(nb))])
    return x, bs.std(0), float(x @ Nb.sum(0) / np.nanmedian(e["chi"][e["good"]]))


def stage_light():
    out = dict(wing_beside_the_core=dict(what="light 2.3-5.5 px from the ridge as a fraction of the streak light; -n is towards larger x in both pictures", streaks={}), stars={}, delayed_light=dict(streaks={}))
    two = lambda x, e: [[R(a), R(b)] for a, b in zip(x, e)]
    for k in ("1dx", "spiral"):
        q = setup(k)
        y, path = offsets(q)
        out["wing_beside_the_core"]["streaks"][k] = {ch: wing(q, ch, y) for ch in "RGB"}
        rec = {}
        for ch in ("RG" if k == "1dx" else "RGB"):
            e = estimate(q, ch)
            x, er, g = delayed(q, e, y, [("later", 0.015), ("earlier", 0.015)])
            x2, er2, _ = delayed(q, e, y, [("later", 0.015), ("later", 0.3)])
            x3, er3, _ = delayed(q, e, y, [("later", 0.015), ("path", 0)])
            rec[ch] = dict(later_and_earlier_15ms=two(x, er), short_15ms_and_long_300ms=two(x2, er2), later_15ms_and_light_on_the_straight_path=two(x3, er3),
                           gain_in_chi2_by_delay_ms={str(int(1e3 * t)): [R(delayed(q, e, y, [(kind, t)], 2)[2], 0) for kind in ("later", "earlier")] for t in (0.003, 0.006, 0.015, 0.06, 0.3)})
        for mode in ("gamma", "shoulder"):
            q_ = setup(k, mode)
            y_, _ = offsets(q_)
            rec["R, " + mode] = dict(later_and_earlier_15ms=two(*delayed(q_, estimate(q_, "R"), y_, [("later", 0.015), ("earlier", 0.015)])[:2]))
        # control: artificial streaks with and without delayed light
        e, rng = estimate(q, "R"), np.random.default_rng(4)
        st = Strip(q, "R", e, y, path)
        for eps, tau in ((0.0, 0.015), (0.2, 0.015), (0.2, 0.05)):
            r = [delayed(*st.observe(mod, rng), [("later", 0.015), ("earlier", 0.015)], 2)[0] for mod in [st.moving_point(eps, tau)] for _ in range(6)]
            rec[f"artificial streak with {eps:.0%} delayed by {1e3 * tau:.0f} ms" if eps else "artificial streak without delayed light"] = dict(later_and_earlier_15ms=two(np.mean(r, 0), np.std(r, 0, ddof=1)))
        out["delayed_light"]["streaks"][k] = rec
        print(k, json.dumps(out["wing_beside_the_core"]["streaks"][k]), "\n", json.dumps(rec, indent=1))
    for nm, k, box in (("1dx, around the streak", "1dx", (2700, 3900, 500, 1750)), ("1dx, mirrored about the lens axis", "1dx", (1328, 2528, 500, 1750)), ("spiral crop", "spiral", (0, 1000, 0, 848))):
        out["stars"][nm] = {ch: star_wings(star_stamps(k, ch, box)) for ch in "RG"}
        print(nm, json.dumps(out["stars"][nm]))
    t = 0.015 * RATE["spiral"]
    out["delayed_light"]["same_effect_from_a_tail_of_the_point_image"] = dict(
        needed_fraction_7_to_16_px_above_a_star=R(0.22 * (np.exp(-7 / t) - np.exp(-16 / t))), seen={ch: out["stars"]["spiral crop"][ch]["above_7_to_16_px"] for ch in "RG"})
    out["delayed_light"]["meaning"] = ("later: a part of the light reaches the camera 10 to 60 ms after the head has passed a point of the sky and is displaced like the wave at that LATER moment. This is what a moving picture "
                                      "does to a short wake. If the displacement belonged to the place on the path (H3, H5) or to an air layer more than about 2 km away, which is frozen for 15 ms, the delayed light would have the offset of its place and "
                                      "the fraction would be 0; with drift (H4) it would lie further out. Air moving close to the camera is not excluded by this test. The 6194 streak is too thin for it (errors 0.1 to 0.2).")
    save("c_light", out)


# ====================================================================================== (d) amplitude
class SlowClock:
    """Mean star image near the streak = sum over the exposure of (streak cross-section, smeared by a fast horizontal sine of amplitude A(t)) along the diurnal trail.
    The meteor crosses a pixel in 1 ms, so its cross-section is the horizontal point image without shake.  Free: A at 4 nodes, vertical width, position, flux, sky."""
    def __init__(s, D, tp, wd, vel, T, h=9.0):
        g, M = mean_star(D, 0.5, 14)
        q = np.abs(g) <= h
        s.err = mad(M[np.hypot(*np.meshgrid(g, g)) > 11])
        s.g, s.M, s.v, s.T = g[q], M[np.ix_(q, q)], vel, T
        s.fx = np.arange(-h - 6, h + 6.01, 0.25)
        P = np.where(np.abs(s.fx) <= wd, tp(-s.fx), 0.0)
        s.ft, s.kx = np.fft.rfft(np.fft.ifftshift(P / P.sum())), np.fft.rfftfreq(len(s.fx), 0.25)
        s.w = 1 / np.sqrt(s.err ** 2 + (0.03 * s.M.max()) ** 2 * np.maximum(s.M, 0) / s.M.max())

    def model(s, z):
        t = np.linspace(-0.5, 0.5, 61) * s.T
        A = np.interp(t / s.T + 0.5, [0, 1 / 3, 2 / 3, 1], np.abs(z[:4]))
        fr = np.exp(-2j * np.pi * s.kx[:, None] * (s.v[0] * t + z[5])) * j0(2 * np.pi * s.kx[:, None] * A) * s.ft[:, None]
        X = np.fft.fftshift(np.fft.irfft(fr, len(s.fx), axis=0), axes=0)
        X = np.array([np.interp(s.g, s.fx, X[:, j]) for j in range(len(t))]) / 0.25
        Y = np.exp(-0.5 * ((s.g[:, None] - z[6] - s.v[1] * t) / z[4]) ** 2) / z[4] / np.sqrt(2 * np.pi)
        return z[7] * (Y @ X) / len(t) + z[8]

    def fit(s, shake=True):
        f = lambda z: ((s.model(np.r_[z[:4] if shake else np.zeros(4), z[4:]]) - s.M) * s.w).ravel()
        r = least_squares(f, [1, 1, 1, 1, 1, 0, 0, 1, 0], x_scale=[.5, .5, .5, .5, .2, .2, .2, .1, .002])
        return np.abs(r.x[:4]), r.cost


def star_speed(k):
    p = np.mean(np.array(RA.ENDS[k]), 0) + (CROP if k == "spiral" else (0, 0))
    a, b = (np.ravel(move(p[:1], p[1:], d)) for d in (-3.0, 3.0))
    return (b - a) / 6


def stage_d():
    T = json.load(open(SAT))["exposure_from_trails_s"]["value"]
    A_, M3 = json.load(open(os.path.join(HERE, "ridge_A_summary.json"))), json.load(open(os.path.join(HERE, "stars_control.json")))["summary"]
    out = dict(what="horizontal shake amplitude (sine) in the star images at 0, 1/3, 2/3 and the end of the exposure [px], with the cross-section of the streak itself as the shake-free point image; "
                    "errors from a bootstrap over the stars", exposure_s=T, streaks={})
    rng = np.random.default_rng(2)
    for k, box, chs in (("1dx", (2700, 3900, 500, 1750), "R"), ("spiral", (0, 1000, 0, 848), "RG")):
        q, v = setup(k), star_speed(k)
        wave, rec, H = A_[k]["wave"], {}, None
        for ch in chs:
            D, tp = star_stamps(k, ch, box), estimate(q, ch)["tp"]
            A, c = SlowClock(D, tp, WD[k], v, T).fit()
            bs = np.array([SlowClock([D[i] for i in rng.integers(0, len(D), len(D))], tp, WD[k], v, T).fit()[0] for _ in range(14)])
            rec[ch] = dict(stars=len(D), amplitude_px=[R(a, 2) for a in A], sigma_px=[R(max(s, 0.08), 2) for s in bs.std(0)], chi2_with_and_without_shake=[R(2 * c, 0), R(2 * SlowClock(D, tp, WD[k], v, T).fit(False)[1], 0)])
            H = (A, np.maximum(bs.std(0), 0.08)) if H is None else H
        g = np.linspace(0, 1, 201)
        mine = np.interp(g, [0, 1 / 3, 2 / 3, 1], H[0]), np.hypot(np.interp(g, [0, 1 / 3, 2 / 3, 1], H[1]), 0.2)      # 0.2 px: the model leaves residuals of up to 8 % of the peak
        m3, half = M3[k], np.diff(np.array(M3[k]["shake_amplitude_range_over_variants_px"]), axis=1)[:, 0] / 2
        other = np.interp(g * 6, [1, 3, 5], m3["shake_amplitude_px_in_0_2_4_6_s"]), np.interp(g * 6, [1, 3, 5], np.hypot(m3["shake_amplitude_err_px"], half))
        amp, eamp = wave["sinusoid_semi_amplitude_px"], wave["sinusoid_semi_amplitude_px_err"]
        full, efull = np.sqrt(2) * wave["rms_offset_px"], np.sqrt(2) * wave["rms_offset_px"] * eamp / amp
        agree = lambda a, e, h: np.abs(h[0] - a) < 2 * np.hypot(h[1], e)
        span = lambda m: dict(from_to_s=[R(T * g[m].min(), 1), R(T * g[m].max(), 1)], share_of_the_exposure=R(m.mean(), 2)) if m.any() else None
        third = {p: [R(d["amplitude_px"], 2), R(d["amplitude_err"] / d["amplitude_arcsec"] * d["amplitude_px"], 2)] for p, d in A_[k]["along_streak"]["thirds"].items()}
        out["streaks"][k] = dict(
            streak_sine_amplitude_px=[R(amp, 2), R(eamp, 2)], streak_rms_times_sqrt2_px=[R(full, 2), R(efull, 2)], streak_amplitude_by_thirds_px=third, stars=rec,
            stars_control_M3=dict(bins_s=[[0, 2], [2, 4], [4, 6]], amplitude_px=m3["shake_amplitude_px_in_0_2_4_6_s"], err_px=m3["shake_amplitude_err_px"], range_over_variants_px=m3["shake_amplitude_range_over_variants_px"]),
            part_of_the_exposure_where_stars_and_streak_agree_within_2sigma=dict(this_script_sine=span(agree(amp, eamp, mine)), this_script_rms=span(agree(full, efull, mine)), M3_sine=span(agree(amp, eamp, other)), M3_rms=span(agree(full, efull, other))),
            star_amplitude_over_streak_sine_in_that_part=[R(np.average(mine[0][agree(amp, eamp, mine)]) / amp, 2), R(np.hypot(0.2, eamp) / amp, 2)])
        print(k, json.dumps(out["streaks"][k], indent=1))
    save("d_amplitude", out)


# ====================================================================================== answers
def answers():
    J = json.load(open(OUT))
    need = ("a_site_and_clock", "b_time_between_frames", "c_width_measured", "c_drift_predicted", "c_light", "d_amplitude")
    if any(k not in J for k in need):
        return
    a, b, w, d, l, s = (J[k] for k in need)
    f, W, D = a["site_from_satellites_alone"], w["streaks"], d["streaks"]
    e = l["delayed_light"]["streaks"]["spiral"]
    pm = lambda v: f"{v[0]:+.2f} +- {v[1]:.2f}"
    A = dict(
        a=f"50 s is right: the camera clock was fast by {a['camera_clock_fast_s']} +- {a['camera_clock_fast_err_s']} s (true mid-exposure {a['true_mid_exposure_utc'][11:]} UTC). The terrain value of 60 +- 12 s agrees within "
          f"{a['terrain_clock']['in_sigma']} sigma but is less precise. At the terrain-matched site the two satellites pass {abs(a['tracks_at_terrain_site']['cross_track_km'][0]):.2f} and {abs(a['tracks_at_terrain_site']['cross_track_km'][1]):.2f} km "
          f"from their predicted tracks (first assumed site: {abs(a['tracks_at_first_assumption']['cross_track_km'][0]):.2f} and {abs(a['tracks_at_first_assumption']['cross_track_km'][1]):.2f} km). The satellites alone put the camera {f['north_of_terrain_site_km']} +- {f['north_sigma_km']} km north "
          f"and {f['east_of_terrain_site_km']} +- {f['east_sigma_km']} km east of the terrain site.",
        b=f"The spiral picture was taken {-b['value_s']} +- {b['sigma_s']} s before the 1dx frame. The 2.3 min of M1 is a zero-point error: its refraction clock gives {b['M1_check']['same_stars_in_1dx_should_be_zero']['minutes']} min instead of 0 for the 1dx frame itself.",
        c="A drifting afterglow (H4) is excluded as the cause of the wave in 1dx, spiral and 6194. Correlation of width^2 with offset^2: " + ", ".join(f"{k} {pm(W[k]['corr'])}" for k in W)
          + "; simulated trains (fade 0.3, 1, 3 s; 70 to 100 % of the light in the train; 1 to 5 s of exposure left) give " + ", ".join(f"{k} {min(c['corr'][0] for c in D[k]['drifting_train']):+.2f} to {max(c['corr'][0] for c in D[k]['drifting_train']):+.2f}" for k in W)
          + ", at least " + ", ".join(f"{D[k]['smallest_sigma_above_data']['corr']} ({k})" for k in W) + " sigma away. Drift can supply at most "
          + ", ".join(f"{100 * D[k]['at_most_this_fraction_of_the_offset_can_be_drift_2sigma']:.0f} % ({k})" for k in W) + " of the offsets (2 sigma). The one-sided wing of 1dx is constant along the wave and is present in the stars around it: "
          f"lens, not meteor light. spiral has a weak tail on the INNER side of the wave, the opposite of a drift: {100 * e['R']['later_and_earlier_15ms'][0][0]:.0f} to {100 * e['B']['later_and_earlier_15ms'][0][0]:.0f} % "
          "of its light (+-4 %) comes 10 to 60 ms late and lands where the picture has moved by then.",
        d="Yes, if the 1dx meteor came later than about {:.1f} s after the start of its {:.1f} s exposure and the spiral meteor earlier than about {:.1f} s. ".format(
            s["streaks"]["1dx"]["part_of_the_exposure_where_stars_and_streak_agree_within_2sigma"]["this_script_sine"]["from_to_s"][0], s["exposure_s"],
            s["streaks"]["spiral"]["part_of_the_exposure_where_stars_and_streak_agree_within_2sigma"]["this_script_sine"]["from_to_s"][1])
          + "; ".join(f"{k}: streak {v['streak_sine_amplitude_px'][0]} +- {v['streak_sine_amplitude_px'][1]} px, stars {', '.join(str(a) for a in v['stars'][MAIN[k]]['amplitude_px'])} px at 0, 1/3, 2/3 and the end of the exposure" for k, v in s["streaks"].items())
          + " (model error 0.2 px). The moment of the meteors within the exposures is not known.")
    J["_about"] = dict(task="R1b, loose ends between the first measurement reports", script="analysis/meteor/loose_ends.py", errors="1 sigma unless stated; angles in the picture frame, pixels 0-based")
    J["answers"] = A
    with open(OUT, "w") as fh:
        json.dump(J, fh, indent=1)
    order = ["_about", "answers"] + list(need)
    with open(OUT, "w") as fh:
        json.dump({k: J[k] for k in order + [k for k in J if k not in order]}, fh, indent=1)
    print("\n".join(f"({k}) {v}" for k, v in A.items()))


def pictures(folder):
    """Diagnostic picture: extra width against squared offset, and the cross-section residuals folded on the wave, for data and simulations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 5, figsize=(25, 15), constrained_layout=True)
    for row, k in enumerate(("1dx", "spiral", "6194")):
        q = setup(k)
        y, path = offsets(q)
        e, rng = estimate(q, MAIN[k]), np.random.default_rng(3)
        st = Strip(q, MAIN[k], e, y, path)
        a, _ = st.drift_scale(1.0, 3.0)
        sets = [("data", [(q, e, y)])] + [(n, [st.observe(m, rng) for _ in range(4)]) for n, m in
                (("moving point", st.moving_point()), ("moving point, 22 % delayed by 15 ms", st.moving_point(0.22)), ("drifting train, fade 1 s, 3 s left", st.train(a, 1.0, 3.0)))]
        for j, (name, runs) in enumerate(sets):
            maps, X, Y, W = [], [], [], []
            for q_, e_, y_ in runs:
                S, g = q_["Sg"], np.isfinite(y_)
                yy, w0 = np.interp(S, S[g], y_[g]), 2 * np.pi * S / PER[k]
                c = []
                for s0 in S:                                                      # local phase: 0 = largest +offset
                    w = np.sqrt(np.exp(-0.5 * ((S - s0) / 0.6 / PER[k]) ** 2) * g)
                    c.append(np.linalg.lstsq(np.c_[np.cos(w0), np.sin(w0), np.ones_like(S)] * w[:, None], yy * w, rcond=None)[0])
                ph = np.mod(w0 - np.arctan2(np.array(c)[:, 1], np.array(c)[:, 0]), 2 * np.pi)
                Z = (e_["V"] - e_["B0"][:, None] - e_["B1"][:, None] * e_["U"]) / e_["Fs"][:, None] - e_["tp"](e_["U"])
                ww = np.where((e_["W"] > 0) & np.isfinite(Z), e_["W"] * e_["Fs"][:, None] ** 2, 0)
                b = [np.broadcast_to(ph[:, None], Z.shape).ravel(), e_["U"].ravel()]
                B = [np.linspace(0, 2 * np.pi, 17), np.linspace(-WD[k], WD[k], 31)]
                maps.append(np.histogram2d(*b, B, weights=(ww * np.nan_to_num(Z)).ravel())[0] / np.maximum(np.histogram2d(*b, B, weights=ww.ravel())[0], 1e-9))
                v = np.where(e_["good"], e_["dv"], np.nan)
                med = np.array([np.nanmedian(v[max(0, i - 25):i + 26]) for i in range(len(v))])
                ok = np.isfinite(v) & np.isfinite(y_)
                X, Y, W = np.r_[X, y_[ok] ** 2], np.r_[Y, (v - med)[ok]], np.r_[W, 1 / (e_["edv"][ok] ** 2 + 0.05 ** 2)]
            A = ax[row, j + 1]
            M = np.mean(maps, 0)
            im = A.imshow(np.vstack([M, M]), aspect="auto", origin="lower", extent=(-WD[k], WD[k], 0, 720), cmap="RdBu_r", vmin=-0.04, vmax=0.04)
            t = np.linspace(0, 720, 300)
            A.plot(-np.sqrt(2 * np.nanmean(y ** 2)) * np.cos(np.radians(t)), t, "k--", lw=0.8)
            A.set(title=f"{k}: {name}", xlabel="distance from the ridge (px, +n); dashed: mean path", ylabel="phase of the wave (deg)")
            ed = np.quantile(X, np.linspace(0, 1, 8))
            m = [np.average(Y[(X >= p) & (X <= r)], weights=W[(X >= p) & (X <= r)]) for p, r in zip(ed[:-1], ed[1:])]
            er = [np.sqrt(1 / np.sum(W[(X >= p) & (X <= r)])) * 1.5 for p, r in zip(ed[:-1], ed[1:])]
            ax[row, 0].errorbar(0.5 * (ed[1:] + ed[:-1]), m, er, marker="o", label=name, color=("k", "tab:blue", "tab:green", "tab:red")[j])
        ax[row, 0].set(title=f"{k}: extra variance of the cross-section (px$^2$)", xlabel="squared offset (px$^2$)")
        ax[row, 0].legend()
        ax[row, 0].grid(alpha=0.4)
    fig.colorbar(im, ax=ax[:, 4], label="data minus mean cross-section (1/px)")
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, "loose_ends_c.png"), dpi=48)


STAGES = dict(a=stage_a, b=stage_b, width=stage_width, drift=stage_drift, light=stage_light, d=stage_d)

if __name__ == "__main__":
    todo = [a for a in sys.argv[1:] if a in STAGES] or ([] if PLOTS else list(STAGES))
    if PLOTS:
        pictures(PLOTS)
    for name in todo:
        t_ = time.time()
        STAGES[name]()
        print(f"--- stage {name}: {time.time() - t_:.0f} s")
    answers()
