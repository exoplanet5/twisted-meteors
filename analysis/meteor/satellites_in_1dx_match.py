#!/usr/bin/env python
"""satellites_in_1dx_match.py - clock and site of the 1D X frame _44P8490-2.jpg from two satellites in the picture.

    OMP_NUM_THREADS=2 ~/.venvs/astro313/bin/python analysis/meteor/satellites_in_1dx_match.py            (~40 s)
    ... satellites_in_1dx_match.py --catalog FILE   also repeats the search through a whole 3-line TLE catalogue
                                                    (not kept in the project; the last result stays in the JSON)

Two faint trails belong to COSMOS 676 (7433) and SL-14 R/B (16194).  A satellite moves along its trail at a known
time, so the middle of the trail gives the clock; its distance from the predicted track gives the site.

1  Each trail is fitted on the picture as a finite straight line (ends free, stars masked).  Artificial copies put
   on blank sky next to it give the errors of the ends.
2  Pixel -> star that lies there at mid-exposure (camera model of timeaxis.py; check with ../wcs/c1dx.wcs) ->
   Earth-fixed direction.  Refraction cancels, because star and satellite share the pixel.
3  SGP4 track from the TLEs in the JSON file, light time included, for a trial clock and a trial site.
4  Least squares: clock, exposure time and (if free) site, with the TLE errors as nuisance parameters.

Everything is read from inside the project.  Updates satellites_in_1dx.json (keys of the width script are kept).
"""
import json
import os
import sys
import warnings

import cv2
import numpy as np
import sep
from scipy.ndimage import binary_dilation
from scipy.optimize import least_squares
from scipy.special import erf

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
import astropy.units as u                                                       # noqa: E402
from astropy.coordinates import ITRS, TEME, CartesianRepresentation             # noqa: E402
from astropy.io import fits                                                     # noqa: E402
from astropy.time import Time                                                   # noqa: E402
from astropy.wcs import WCS                                                     # noqa: E402
from sgp4.api import Satrec, SatrecArray                                        # noqa: E402
import timeaxis as TA                                                           # noqa: E402
from twist import geometry as G                                                 # noqa: E402

FRAME = os.path.join(ROOT, "twisted_meteors_images", "_44P8490-2.jpg")
WCS_FILE = os.path.join(ROOT, "analysis", "wcs", "c1dx.wcs")
JSON_FILE = os.path.join(HERE, "satellites_in_1dx.json")
EXIF_START = Time("2013-12-13T20:40:48.64", scale="utc")        # camera clock, DateTimeOriginal + SubSecTimeOriginal, UTC+8
SITES = {"terrain match": (40.6942, 117.1790, 377.0), "first assumption": (40.68, 117.24, 600.0)}
OBJECTS = {7433: ("COSMOS 676", ((735, 534.5), (985, 503.5))), 16194: ("SL-14 R/B", ((150, 690), (331, 692)))}   # name, rough ends [px]
# 1 sigma of a fresh TLE in km (radial, in-track, cross-track).  Flohrer et al. 2009 (5th Europ. Conf. Space Debris, ESA SP-672,
# Table 1) give 0.10, 0.47, 0.13 km as the mean of 8454 LEO objects; slightly larger values are used.
TLE_SIGMA = (0.15, 0.5, 0.2)
KM_DEG, C_KM_S, ASEC = 111.0, 299792.458, 180 * 3600 / np.pi


# ------------------------------------------------------------------ the trails on the picture
def luminance():
    v = cv2.imread(FRAME).astype(np.float32) / 255
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return (v @ np.array([0.0722, 0.7152, 0.2126], np.float32)).astype(np.float32)


def line(p, X, Y):
    """ends (4), peak, sigma across, sigma of the ends, brightness slope"""
    a, d = p[:2], p[2:4] - p[:2]
    D = np.hypot(*d)
    t = d / D
    s, w = (X - a[0]) * t[0] + (Y - a[1]) * t[1], -(X - a[0]) * t[1] + (Y - a[1]) * t[0]
    return (p[4] * np.exp(-0.5 * (w / p[5]) ** 2) * 0.5 * (erf(s / p[6] / 2 ** 0.5) - erf((s - D) / p[6] / 2 ** 0.5))
            * (1 + p[7] * (s / D - 0.5)))


def fit_trail(L, a, b, add=None, starts=(-20, 0, 20)):
    """Finite line near a..b; `add` = parameters of an artificial trail put on the picture first."""
    A, B = np.array(a, float), np.array(b, float)
    x0, y0 = (np.maximum(np.minimum(A, B) - (110, 45), 0)).astype(int)
    x1, y1 = (np.maximum(A, B) + (110, 45)).astype(int)
    sub = L[y0:y1, x0:x1].copy(order="C")
    Y, X = np.mgrid[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]].astype(float)
    if add is not None:
        sub += line(add, X, Y).astype(np.float32)
    D = np.hypot(*(B - A))
    t = (B - A) / D
    n = np.array([-t[1], t[0]])
    s, w = (X - A[0]) * t[0] + (Y - A[1]) * t[1], (X - A[0]) * n[0] + (Y - A[1]) * n[1]
    bk = sep.Background(sub, bw=24, bh=24, fw=3, fh=3)
    d = sub - bk.back()
    o, seg = sep.extract(d, 3.0, err=bk.globalrms, minarea=6, segmentation_map=True)
    on_trail = (np.abs((o["x"] + x0 - A[0]) * n[0] + (o["y"] + y0 - A[1]) * n[1]) < 4) & (o["peak"] < 9 * bk.globalrms)
    stars = binary_dilation(np.isin(seg, np.where(~on_trail)[0] + 1), iterations=3)
    use = ~stars & (np.abs(w) < 14) & (s > -70) & (s < D + 70)
    off = use & (np.abs(w) > 5)
    d = d - np.polyval(np.polyfit(s[off], d[off], 2), s)
    sd = 1.4826 * np.median(np.abs(d[off] - np.median(d[off])))
    x, y, v = X[use], Y[use], d[use]
    f = lambda p: np.r_[(line(p, x, y) - v + p[8]) / sd, (p[6] - p[5]) / 0.3, (p[5] - 1.3) / 0.4]
    fits_ = [least_squares(f, np.r_[A + i * t, B + j * t, 0.02, 1.3, 1.3, 0, 0], x_scale=[2, .3, 2, .3, .005, .2, .2, .3, .002],
                           bounds=([-1e4] * 4 + [0, .6, .6, -1.8, -1], [1e4] * 4 + [1, 4, 4, 1.8, 1])) for i in starts for j in starts]
    return min(fits_, key=lambda r: r.cost).x


def measure_trails(L, n_copies=9, seed=5):
    """Ends of both trails; errors (along, across) from artificial copies of the same brightness on nearby sky."""
    rng, out = np.random.default_rng(seed), {}
    for k, (name, (a, b)) in OBJECTS.items():
        p = fit_trail(L, a, b)
        D = np.hypot(*(p[2:4] - p[:2]))
        t = (p[2:4] - p[:2]) / D
        n, R = np.array([-t[1], t[0]]), []
        for i in range(n_copies):
            q = p.copy()
            q[:4] += np.tile((1 if i % 2 else -1) * rng.uniform(22, 68) * n + rng.uniform(-60 if k == 7433 else 0, 80) * t, 2)
            r = fit_trail(L, q[:2] + rng.normal(0, 4) * t, q[2:4] + rng.normal(0, 4) * t, add=q, starts=(-8, 8))
            R.append([(r[:2] - q[:2]) @ t, (r[:2] - q[:2]) @ n, (r[2:4] - q[2:4]) @ t, (r[2:4] - q[2:4]) @ n, np.hypot(*(r[2:4] - r[:2])) - D])
        R = np.array(R)
        rob = 1.4826 * np.median(np.abs(R - np.median(R, 0)), 0)
        # 40 copies of each trail (development run, 3 min) gave along-trail scatters of 2.4/1.8 px (7433) and 3.1/1.0 px (16194), no bias
        out[k] = dict(p=p, scatter=rob, bias=np.median(R, 0), err=np.array([[3.0, 0.4], [2.0, 0.4]]))      # (end A, end B) x (along, across)
    return out


# ------------------------------------------------------------------ orbits
def satellites(tles):
    return {k: Satrec.twoline2rv(*tles[str(k)][0][1:3]) for k in OBJECTS}


def ecef(s, t):
    e, r, _ = s.sgp4_array(np.atleast_1d(t.utc.jd1), np.atleast_1d(t.utc.jd2))
    if e.any():
        raise RuntimeError("SGP4 error")
    return TEME(CartesianRepresentation(*(r.T * u.km)), obstime=t).transform_to(ITRS(obstime=t)).cartesian.xyz.to_value(u.km).T


def track(s, tm, dt, site, shift=(0, 0, 0)):
    """Unit vectors (Earth-fixed) and ranges at the times  EXIF start + tm + dt ; shift = radial, in-track, cross-track [km]."""
    t = EXIF_START + (tm + np.asarray(dt, float)) * u.s
    o, lt = G.geodetic_to_ecef(site[0], site[1], site[2] / 1e3), np.zeros(len(dt))
    for _ in range(2):
        x = ecef(s, t - lt * u.s)
        v = ecef(s, t + (0.5 - lt) * u.s) - ecef(s, t - (0.5 + lt) * u.s) + np.cross([0, 0, G.OMEGA_EARTH], x)
        er = x / np.linalg.norm(x, axis=1)[:, None]
        ec = np.cross(x, v)
        ec /= np.linalg.norm(ec, axis=1)[:, None]
        d = x + shift[0] * er + shift[1] * np.cross(ec, er) + shift[2] * ec - o
        rg = np.linalg.norm(d, axis=1)
        lt = rg / C_KM_S
    return d / rg[:, None], rg


def star_positions(trails, how="camera"):
    """RA, Dec of the stars that sit on the trail ends at mid-exposure."""
    out = {}
    for k, m in trails.items():
        x, y = m["p"][[0, 2]], m["p"][[1, 3]]
        if how == "camera":
            out[k] = TA.pixel_to_radec(x, y, "1dx")
        else:
            c = WCS(fits.getheader(WCS_FILE)).pixel_to_world(x, y)
            out[k] = (c.ra.deg, c.dec.deg)
    return out


# ------------------------------------------------------------------ one satellite, given site
def match_one(s, rd, site):
    """Clock (true mid-exposure minus EXIF start) and distance from the predicted track, for a fixed site."""
    tm = -46.0
    g = np.arange(-6, 6.01, 0.1)
    for _ in range(6):
        ends = G.sky_to_ecef(*rd, EXIF_START + tm * u.s, site)
        U, rg = track(s, tm, g, site)
        h = (U[-1] - U[0]) / np.linalg.norm(U[-1] - U[0])
        tA, tB = np.interp(ends @ h, U @ h, g)
        tm += (tA + tB) / 2
    n = np.cross(ends[0], ends[1])
    n /= np.linalg.norm(n)
    x = np.degrees(np.arcsin(np.array([[np.interp(q, g, U[:, i]) for i in range(3)] for q in (tA, tB)]) @ n))
    j = len(g) // 2
    chord = ends[1] - ends[0]
    alt, az = G.enu_to_altaz(U[j] @ G.enu_matrix(*site[:2]).T)
    # a common sign: positive = the predicted track lies on the +n side, n = trail direction A->B turned towards larger y
    return dict(mid=tm, exposure=abs(tA - tB), cross_deg=float(x.mean()), cross_km=float(np.radians(x.mean()) * rg[j]),
                direction_diff_deg=float(np.degrees(np.arccos(min(abs(h @ chord) / np.linalg.norm(chord), 1)))),
                speed_deg_s=float(np.degrees(np.linalg.norm(U[j + 5] - U[j - 5]))), range_km=float(rg[j]),
                length_deg=float(np.degrees(np.linalg.norm(chord))), alt_deg=float(alt), az_deg=float(az), moves_towards="A (left)" if tA > tB else "B (right)")


# ------------------------------------------------------------------ both satellites together
def joint(sats, trails, rd, base, free_site, tle=TLE_SIGMA, height_sigma_km=0.2):
    """Unknowns: mid-exposure, exposure time, site shift north / east / up [km]; nuisance: TLE shifts."""
    err = np.concatenate([np.hypot(trails[k]["err"], 0.2).ravel() for k in sats])             # px; 0.2 px for the star solution

    def residual(z):
        site = (base[0] + z[2] / KM_DEG, base[1] + z[3] / KM_DEG / np.cos(np.radians(base[0])), base[2] + 1e3 * z[4])
        r = []
        for j, (k, s) in enumerate(sats.items()):
            ends = G.sky_to_ecef(*rd[k], EXIF_START + z[0] * u.s, site)
            U, _ = track(s, z[0], [z[1] / 2, -z[1] / 2], site, z[5 + 3 * j:8 + 3 * j])        # end A = end of the exposure
            d = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
            for q in (0, 1):
                r += [(U[q] - ends[q]) @ d * ASEC / 17.2, (U[q] - ends[q]) @ np.cross(ends[q], d) * ASEC / 17.2]
        prior = np.r_[z[4] / height_sigma_km, z[5:] / np.tile(tle, len(sats))]
        if not free_site:
            prior = np.r_[prior, z[2:4] / 1e-3]
        return np.r_[np.array(r) / err, prior]
    s = least_squares(residual, np.r_[-46.0, 6.2, np.zeros(9)], x_scale=np.r_[1, 1, 1, 1, .2, np.full(6, .2)], diff_step=1e-3)
    return s.x, np.linalg.inv(s.jac.T @ s.jac), 2 * s.cost


def catalogue_search(path, rd, site):
    """Every object that passes along a trail within 7 minutes of the camera clock."""
    L = [q.rstrip("\n") for q in open(path)]
    best = {}
    for i in range(len(L) - 2):
        if L[i + 1].startswith("1 ") and L[i + 2].startswith("2 "):
            s = Satrec.twoline2rv(L[i + 1], L[i + 2])
            d = abs(s.jdsatepoch - EXIF_START.jd1 + s.jdsatepochF - EXIF_START.jd2)
            if s.satnum not in best or d < best[s.satnum][0]:
                best[s.satnum] = (d, s, L[i][2:].strip())
    ids = list(best)
    arr, o = SatrecArray([best[k][1] for k in ids]), G.geodetic_to_ecef(site[0], site[1], site[2] / 1e3)
    near = {k: set() for k in rd}
    sec = np.arange(-420, 421, 1.5)
    for q in range(0, len(sec), 40):
        t = EXIF_START + sec[q:q + 40] * u.s
        e, r, _ = arr.sgp4(t.utc.jd1, t.utc.jd2)
        ax = [TEME(CartesianRepresentation(np.tile(np.eye(3)[i][:, None], len(t)) * u.km), obstime=t).transform_to(ITRS(obstime=t)).cartesian.xyz.to_value(u.km) for i in range(3)]
        for j in range(len(t)):
            d = np.where(e[:, j, None] == 0, r[:, j], 1e9) @ np.array([a[:, j] for a in ax]) - o
            d /= np.linalg.norm(d, axis=1)[:, None]
            for k in rd:
                m = G.sky_to_ecef(*rd[k], t[j], site).sum(0)
                near[k] |= {(ids[i], float(sec[q + j])) for i in np.where(d @ (m / np.linalg.norm(m)) > np.cos(np.radians(1.2)))[0]}
    out = {}
    for k in rd:
        rows = []
        for n in {i for i, _ in near[k]}:
            times = [t for i, t in near[k] if i == n]
            s, tm, g = best[n][1], float(np.median(times)), np.array([-3., -1.5, 0, 1.5, 3.])
            for _ in range(5):
                ends = G.sky_to_ecef(*rd[k], EXIF_START + tm * u.s, site)
                U, rg = track(s, tm, g, site)
                h = (U[-1] - U[0]) / np.linalg.norm(U[-1] - U[0])
                tm += float(np.clip((ends.mean(0) - U[2]) @ h / np.linalg.norm(U[-1] - U[0]) * 6, -20, 20))
            c = ends[1] - ends[0]
            nn = np.cross(ends[0], ends[1])
            x = np.degrees(np.arcsin(U[2] @ nn / np.linalg.norm(nn)))
            ang = np.degrees(np.arccos(min(abs(h @ c) / np.linalg.norm(c), 1)))
            T = 6 * np.linalg.norm(c) / np.linalg.norm(U[-1] - U[0])
            if abs(x) < 0.6 and ang < 6 and 4 < T < 9:
                rows.append(dict(norad=int(n), name=best[n][2], mid_minus_exif_start_s=round(tm, 1), cross_track_deg=round(float(x), 3),
                                 direction_diff_deg=round(float(ang), 2), exposure_needed_s=round(float(T), 2)))
        out[OBJECTS[k][0]] = dict(objects_within_1p2_deg=len({i for i, _ in near[k]}), candidates=sorted(rows, key=lambda r: abs(r["cross_track_deg"])))
    a, b = (out[OBJECTS[k][0]]["candidates"] for k in OBJECTS)
    return dict(objects_searched=len(ids), window_s=[-420, 420], per_trail=out,
                pairs_with_equal_clock_within_2s=[[x["name"], y["name"]] for x in a for y in b if abs(x["mid_minus_exif_start_s"] - y["mid_minus_exif_start_s"]) < 2])


def main():
    J = json.load(open(JSON_FILE))
    sats, trails = satellites(J["tles"]), measure_trails(luminance())
    rd, rd_w = star_positions(trails), star_positions(trails, "wcs")
    one = {n: {k: match_one(sats[k], rd[k], site) for k in sats} for n, site in SITES.items()}
    wcs = {k: match_one(sats[k], rd_w[k], SITES["terrain match"]) for k in sats}
    new, old = one["terrain match"], one["first assumption"]
    fixed = {n: joint(sats, trails, rd, site, False) for n, site in SITES.items()}
    base = SITES["terrain match"]
    free = {f: joint(sats, trails, rd, base, True, tuple(f * q for q in TLE_SIGMA)) for f in (1.0, 0.5, 2.0)}
    x, C, chi = fixed["terrain match"]
    e = np.sqrt(np.diag(C))
    # exposure: both trail lengths, errors from the artificial copies (3.6 and 5 px in the development run)
    px_s = {k: np.hypot(*(trails[k]["p"][2:4] - trails[k]["p"][:2])) / new[k]["exposure"] for k in sats}
    T_err = {7433: 5.0 / px_s[7433], 16194: 3.6 / px_s[16194]}
    w = np.array([T_err[k] ** -2 for k in sats])
    T = float(np.sum(w * [new[k]["exposure"] for k in sats]) / w.sum())
    eT = float(w.sum() ** -0.5)
    fast, efast = -(x[0] - T / 2), float(np.hypot(e[0], eT / 2))
    zf, Cf, chif = free[1.0]
    ef, S = np.sqrt(np.diag(Cf)), Cf[2:4, 2:4]
    d_old = np.array([(SITES["first assumption"][0] - base[0]) * KM_DEG, (SITES["first assumption"][1] - base[1]) * KM_DEG * np.cos(np.radians(base[0]))]) - zf[2:4]
    ev, V = np.linalg.eigh(S)
    r = lambda v, n=3: round(float(v), n)
    objects = []
    for k, (name, _) in OBJECTS.items():
        p, m = trails[k]["p"], new[k]
        prev = next((o for o in J["objects"] if o["norad"] == k), {})
        objects.append({**dict(
            norad=k, name=name, streak_px=[[r(p[0], 1), r(p[1], 1)], [r(p[2], 1), r(p[3], 1)]], streak_px_err_along_across=trails[k]["err"].tolist(),
            artificial_copies=dict(n=9, scatter_px_A_along_A_across_B_along_B_across_length=[r(q, 2) for q in trails[k]["scatter"]],
                                   bias_px=[r(q, 2) for q in trails[k]["bias"]]),
            clock_offset_s=r(m["mid"], 2), clock_offset_meaning="true mid-exposure minus EXIF start 20:40:48.64", cross_track_deg=r(m["cross_deg"], 4),
            cross_track_km=r(m["cross_km"], 2), direction_diff_deg=r(m["direction_diff_deg"], 2), speed_deg_s=r(m["speed_deg_s"], 4),
            predicted_len_6s_deg=r(6 * m["speed_deg_s"], 3), measured_len_deg=r(m["length_deg"], 3), exposure_from_length_s=r(m["exposure"], 2),
            exposure_err_s=r(T_err[k], 2), range_km=r(m["range_km"], 0), alt_deg=r(m["alt_deg"], 2), az_deg=r(m["az_deg"], 2), end_of_exposure_at=m["moves_towards"]),
            **{q: prev[q] for q in prev if q.startswith(("sigma", "star_", "width"))}})
    J.update(
        source="TLEs: Space-Track.org, gp_history 2013-12-13/14", objects=objects,
        site_used=dict(lat_deg=base[0], lon_deg=base[1], height_m=base[2], origin="terrain match, timeaxis.py"),
        true_mid_exposure_utc=(EXIF_START + x[0] * u.s).isot[:22], true_mid_exposure_err_s=r(e[0], 2),
        camera_clock_fast_s=r(fast, 1), camera_clock_fast_err_s=r(efast, 1),
        exposure_from_trails_s=dict(value=r(T, 2), sigma=r(eT, 2), nominal=6.0, note="6.35 s is the exact third-stop value behind a nominal 6 s"),
        same_with_wcs_file=dict(file="analysis/wcs/c1dx.wcs", clock_offset_s=[r(wcs[k]["mid"], 2) for k in sats], cross_track_km=[r(wcs[k]["cross_km"], 2) for k in sats],
                                note="this plate solution is off by 1 to 2 px at the trails; the camera model of timeaxis.py agrees with a Gaia solution to 0.2 px"),
        joint_solution=dict(
            tle_sigma_km_radial_intrack_crosstrack=list(TLE_SIGMA), tle_sigma_source="Flohrer et al. 2009, ESA SP-672, Table 1: 0.102, 0.471, 0.126 km for LEO; rounded up",
            site_fixed={n: dict(mid_exposure_minus_exif_start_s=r(q[0][0], 2), sigma_s=r(np.sqrt(q[1][0, 0]), 2), chi2=r(q[2], 1), degrees_of_freedom=6,
                                cross_track_km=[r(one[n][k]["cross_km"], 2) for k in sats]) for n, q in fixed.items()},
            site_free=dict(mid_exposure_minus_exif_start_s=r(zf[0], 2), sigma_s=r(ef[0], 2), north_of_terrain_site_km=r(zf[2], 1), north_sigma_km=r(ef[2], 1),
                           east_of_terrain_site_km=r(zf[3], 1), east_sigma_km=r(ef[3], 1), correlation=r(S[0, 1] / ef[2] / ef[3], 2), lat_deg=r(base[0] + zf[2] / KM_DEG, 3),
                           lon_deg=r(base[1] + zf[3] / KM_DEG / np.cos(np.radians(base[0])), 3), error_ellipse_km=[r(q, 1) for q in np.sqrt(ev)],
                           long_axis_azimuth_deg=r(np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180, 0), chi2=r(chif, 1),
                           chi2_distance_terrain_site_2dof=r(zf[2:4] @ np.linalg.solve(S, zf[2:4]), 2), chi2_distance_first_assumption_2dof=r(d_old @ np.linalg.solve(S, d_old), 1),
                           if_tle_errors_are_scaled={str(f): dict(clock_sigma_s=r(np.sqrt(q[1][0, 0]), 2), north_east_sigma_km=[r(np.sqrt(q[1][i, i]), 1) for i in (2, 3)],
                                                                   first_assumption_chi2=r((lambda d, M: d @ np.linalg.solve(M, d))(d_old + zf[2:4] - q[0][2:4], q[1][2:4, 2:4]), 1)) for f, q in free.items() if f != 1})),
        clock_60s_instead_of_50s=dict(misses_along_track_deg=[r((60.0 - fast) * new[k]["speed_deg_s"], 2) for k in sats], in_px=[r((60.0 - fast) * px_s[k], 0) for k in sats]),
        site_check=f"terrain site: predicted tracks pass {abs(new[7433]['cross_km']):.2f} and {abs(new[16194]['cross_km']):.2f} km from the trails; "
                   f"40.68N 117.24E: {abs(old[7433]['cross_km']):.2f} and {abs(old[16194]['cross_km']):.2f} km")
    if "--catalog" in sys.argv:
        J["catalogue_search"] = dict(source="Space-Track.org gp_history, element sets of 2013-12-13/14 (file not kept in the project)", **catalogue_search(sys.argv[sys.argv.index("--catalog") + 1], rd, base))
    with open(JSON_FILE, "w") as fh:
        json.dump(J, fh, indent=1)
    print(f"mid-exposure {J['true_mid_exposure_utc']} UTC +- {e[0]:.2f} s; exposure {T:.2f} +- {eT:.2f} s; camera clock fast by {fast:.1f} +- {efast:.1f} s")
    for n in SITES:
        print(f"  {n:16s}", {OBJECTS[k][0]: (r(one[n][k]["mid"], 2), "cross " + str(r(one[n][k]["cross_km"], 2)) + " km") for k in sats}, "chi2 %.1f" % fixed[n][2])
    print("  free site:", J["joint_solution"]["site_free"])
    if "--catalog" in sys.argv:
        print(json.dumps(J["catalogue_search"], indent=1))


if __name__ == "__main__":
    main()
