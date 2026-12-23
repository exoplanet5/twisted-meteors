"""geometry.py - the clock of a shower meteor photographed by ONE camera.

A single photograph gives directions only.  If the meteor belongs to a known shower, the
direction of flight in space is known (away from the radiant) and so is the entry speed, and
ONE assumed height (that of the first visible point) then fixes everything else: range,
height, distance along the path and time for every point of the streak.

    P(L) = P0 + L u          straight path; u = unit vector away from the apparent radiant
    P0   = site + rho0 * d0  first visible point, placed where its height is `begin_height_km`
    t(L) = L / v             (optionally with a small loss of speed near the end)

Frames.  Everything is computed in the Earth-fixed WGS84 frame (ECEF / ITRS, km).  A star and
a meteor on the same pixel arrive from the same direction, therefore the catalogue (ICRS,
J2000) position read from the star field is passed through the full stellar transformation
(precession, nutation, annual and diurnal aberration, Earth rotation) to get the direction in
the ground frame.  Refraction must already be removed, which a star-calibrated WCS does.

What is neglected (sizes for a 1 s path at 500 km): fall under gravity and Coriolis
deflection, < 8 m or 3"; parallactic refraction (the object is not at infinity), about 30" at
8 deg and 45" at 5 deg altitude; light time, a constant shift of < 70 m along the path; polar
motion < 0.5".

Main entry point: meteor_time_axis().   `python geometry.py` runs the self-test.
"""
from __future__ import annotations

import numpy as np
import erfa
import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

# The bundled IERS-B table covers past dates; never go to the network for it.
iers.conf.auto_download = False

WGS84_A = 6378.137                    # km
WGS84_F = 1.0 / 298.257223563
SPHERE_R = 6371.0088                  # km, used only for the earth="sphere" comparison
GM_EARTH = 398600.4418                # km^3 s^-2
OMEGA_EARTH = 7.292115e-5             # rad s^-1
ARCSEC = 180.0 * 3600.0 / np.pi       # arcsec per radian


# ------------------------------------------------------------------ Earth figure
def geodetic_to_ecef(lat_deg, lon_deg, h_km, earth="wgs84"):
    """Geodetic latitude, longitude [deg] and height [km] -> ECEF vector(s) [km]."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    h = np.asarray(h_km, float)
    if earth == "sphere":
        r = SPHERE_R + h
        return np.stack(np.broadcast_arrays(r * np.cos(la) * np.cos(lo),
                                            r * np.cos(la) * np.sin(lo),
                                            r * np.sin(la)), -1)
    e2 = WGS84_F * (2 - WGS84_F)
    n = WGS84_A / np.sqrt(1 - e2 * np.sin(la) ** 2)
    return np.stack(np.broadcast_arrays((n + h) * np.cos(la) * np.cos(lo),
                                        (n + h) * np.cos(la) * np.sin(lo),
                                        (n * (1 - e2) + h) * np.sin(la)), -1)


def ecef_to_geodetic(xyz, earth="wgs84"):
    """ECEF [km] -> (lat [deg], lon [deg], height [km]); array-friendly, error < 1 mm."""
    xyz = np.asarray(xyz, float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.degrees(np.arctan2(y, x))
    p = np.hypot(x, y)
    if earth == "sphere":
        r = np.sqrt(p * p + z * z)
        return np.degrees(np.arcsin(z / r)), lon, r - SPHERE_R
    e2 = WGS84_F * (2 - WGS84_F)
    lat = np.arctan2(z, p * (1 - e2))
    for _ in range(6):
        n = WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + e2 * n * np.sin(lat), p)
    n = WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    # this form of the height is well behaved at every latitude
    h = p * np.cos(lat) + z * np.sin(lat) - WGS84_A ** 2 / n
    return np.degrees(lat), lon, h


def enu_matrix(lat_deg, lon_deg):
    """Rows = unit vectors East, North, Up (ellipsoid normal) in ECEF.  enu = M @ ecef."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([[-np.sin(lo), np.cos(lo), 0.0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def altaz_to_enu(alt_deg, az_deg):
    a, z = np.radians(alt_deg), np.radians(az_deg)
    return np.stack(np.broadcast_arrays(np.cos(a) * np.sin(z), np.cos(a) * np.cos(z), np.sin(a)), -1)


def enu_to_altaz(v):
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(v[..., 2])), np.degrees(np.arctan2(v[..., 0], v[..., 1])) % 360.0


# ------------------------------------------------------------------ sky directions
def _time(t):
    return t if isinstance(t, Time) else Time(t, scale="utc")


def sky_to_ecef(ra_deg, dec_deg, time_utc, site):
    """Catalogue (ICRS, J2000) star positions -> unit vectors, Earth-fixed frame, as seen
    from `site` = (lat_deg, lon_deg, height_m) without refraction, aberration included."""
    loc = EarthLocation(lat=site[0] * u.deg, lon=site[1] * u.deg, height=site[2] * u.m)
    aa = SkyCoord(np.asarray(ra_deg, float) * u.deg, np.asarray(dec_deg, float) * u.deg).transform_to(
        AltAz(obstime=_time(time_utc), location=loc, pressure=0 * u.hPa))
    return altaz_to_enu(aa.alt.deg, aa.az.deg) @ enu_matrix(site[0], site[1])


def ecef_to_sky(v, time_utc, site):
    """Inverse of sky_to_ecef: Earth-fixed unit vectors -> ICRS (ra_deg, dec_deg)."""
    alt, az = enu_to_altaz(np.asarray(v) @ enu_matrix(site[0], site[1]).T)
    loc = EarthLocation(lat=site[0] * u.deg, lon=site[1] * u.deg, height=site[2] * u.m)
    c = SkyCoord(alt=alt * u.deg, az=az * u.deg, frame=AltAz(
        obstime=_time(time_utc), location=loc, pressure=0 * u.hPa)).transform_to("icrs")
    return c.ra.deg, c.dec.deg


def celestial_to_terrestrial(time_utc):
    """3x3 rotation, GCRS axes -> ITRS axes (IAU 2006/2000A, polar motion ignored)."""
    t = _time(time_utc)
    return erfa.c2t06a(t.tt.jd1, t.tt.jd2, t.ut1.jd1, t.ut1.jd2, 0.0, 0.0)


# ------------------------------------------------------------------ radiant
def apparent_radiant(ra_deg, dec_deg, vg_km_s, time_utc, r_ecef_km):
    """Geocentric radiant -> direction from which the meteor really arrives over the ground.

    1. gravity (zenith attraction, exact two-body relation of Schiaparelli) at the point
       r_ecef_km, i.e. at the METEOR, not at the camera: at 500 km the verticals differ by
       4.5 deg;
    2. diurnal aberration: the co-rotating velocity of that point is subtracted.

    ra_deg, dec_deg : geocentric radiant, J2000;  vg_km_s : geocentric speed.
    Returns (unit vector towards the apparent radiant in ECEF, speed relative to the ground
    [km/s], dict with the size of both corrections in degrees and the inertial entry speed).
    """
    r = np.asarray(r_ecef_km, float)
    ra, de = np.radians(ra_deg), np.radians(dec_deg)
    g = celestial_to_terrestrial(time_utc) @ np.array(
        [np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)])
    return _attract(g, vg_km_s, r)


def _attract(g, vg, r):
    rn = np.linalg.norm(r)
    z = r / rn
    v_in = np.sqrt(vg ** 2 + 2 * GM_EARTH / rn)
    zg = np.arccos(np.clip(g @ z, -1, 1))
    k = (v_in - vg) / (v_in + vg)
    za = zg
    for _ in range(50):                      # z_g = z_a + 2 atan(k tan(z_a/2))
        th = np.tan(za / 2)
        f = za + 2 * np.arctan(k * th) - zg
        df = 1 + k * (1 + th * th) / (1 + (k * th) ** 2)
        step = f / df
        za -= step
        if abs(step) < 1e-13:
            break
    side = g - (g @ z) * z
    ns = np.linalg.norm(side)
    a = np.cos(za) * z + (np.sin(za) * side / ns if ns > 1e-12 else 0.0)
    v = -v_in * a - np.cross([0.0, 0.0, OMEGA_EARTH], r)
    speed = np.linalg.norm(v)
    app = -v / speed
    info = dict(v_inertial_km_s=v_in, zenith_attraction_deg=np.degrees(zg - za),
                diurnal_aberration_deg=np.degrees(np.arccos(np.clip(app @ a, -1, 1))),
                zenith_distance_deg=np.degrees(np.arccos(np.clip(app @ z, -1, 1))))
    return app, speed, info


# ------------------------------------------------------------------ range from a height
def range_to_height(site_ecef, d, height_km, earth="wgs84"):
    """Distance [km] from the site along unit vector d (ECEF) to the given height [km]."""
    s = np.asarray(site_ecef, float)
    d = np.asarray(d, float)
    r = np.linalg.norm(s)
    b = s @ d
    rho = -b + np.sqrt(max(b * b + (r + height_km) ** 2 - r * r, 0.0))
    for _ in range(12):
        _, _, h = ecef_to_geodetic(s + rho * d, earth)
        p = s + rho * d
        up = p / np.linalg.norm(p)
        step = (height_km - float(h)) / max(d @ up, 1e-3)
        rho += step
        if abs(step) < 1e-9:
            break
    return rho


# ------------------------------------------------------------------ the great circle of the streak
def fit_plane(d):
    """Least-squares great circle through unit vectors d (N,3) ordered begin -> end.
    Returns e1 (first point, moved onto the circle), e2 (in-plane, towards the end), normal n."""
    d = np.asarray(d, float)
    if len(d) == 2:
        n = np.cross(d[0], d[1])
    else:
        n = np.linalg.svd(d, full_matrices=False)[2][2]          # normal of the best plane through the site
    n = n / np.linalg.norm(n)
    if n @ np.cross(d[0], d[-1]) < 0:
        n = -n
    e1 = d[0] - (d[0] @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def solve_track(site_ecef, e1, e2, flight, begin_height_km, s_rad, speed_km_s,
                speed_loss_km_s=0.0, loss_scale_km=6.0, earth="wgs84"):
    """Core solver in pure numpy (used by the Monte Carlo).  All vectors in ECEF.

    e1, e2 : unit vectors in the plane of the streak; angle s is counted from e1 to e2
    flight : unit vector of the direction of flight
    s_rad  : angles along the streak, first element normally 0
    Returns dict of arrays: path_km, t_s, omega_rad_s, range_km, height_km, speed_km_s, xyz_km.
    """
    s = np.atleast_1d(np.asarray(s_rad, float))
    rho0 = range_to_height(site_ecef, e1, begin_height_km, earth)
    a1, a2 = flight @ e1, flight @ e2
    den = a2 * np.cos(s) - a1 * np.sin(s)
    if a2 <= 0 or np.any(den <= 0):
        raise ValueError("the streak does not move away from this radiant "
                         "(check the order of the points, or the radiant)")
    L = rho0 * np.sin(s) / den
    x = site_ecef + rho0 * e1 + L[:, None] * flight
    h = ecef_to_geodetic(x, earth)[2]
    if speed_loss_km_s:
        # drag grows with air density: loss ~ exp(-h/H), normalised at the last point
        i = int(np.argmax(L))
        l_f = np.linspace(min(L.min(), 0.0), L[i], 400)
        h_f = np.interp(l_f, np.sort(L), h[np.argsort(L)])
        v_f = speed_km_s - speed_loss_km_s * np.exp(-(h_f - h[i]) / loss_scale_km)
        t_f = np.concatenate([[0.0], np.cumsum(0.5 * (1 / v_f[1:] + 1 / v_f[:-1]) * np.diff(l_f))])
        t_f -= np.interp(0.0, l_f, t_f)
        t, v = np.interp(L, l_f, t_f), np.interp(L, l_f, v_f)
    else:
        t, v = L / speed_km_s, np.full_like(L, speed_km_s)
    x1, x2 = rho0 + L * a1, L * a2
    omega = v * a2 * rho0 / (x1 * x1 + x2 * x2)
    return dict(path_km=L, t_s=t, omega_rad_s=omega,
                range_km=np.linalg.norm(x - site_ecef, axis=1), height_km=h, speed_km_s=v, xyz_km=x)


# ------------------------------------------------------------------ public function
def meteor_time_axis(site, time_utc, path_radec_deg, radiant, speed_km_s, begin_height_km,
                     *, radiant_kind="geocentric", speed_kind="entry", snap_radiant=True,
                     n_samples=None, speed_loss_km_s=0.0, loss_scale_km=6.0, earth="wgs84"):
    """Time, range and height along a shower-meteor streak seen from one site.

    Parameters
    ----------
    site : (lat_deg, lon_deg, height_m)      WGS84 geodetic position of the camera
    time_utc : astropy Time or ISO string    epoch to which the star positions refer
                                             (mid-exposure for a camera on a fixed tripod)
    path_radec_deg : (N, 2) array            J2000 RA, Dec of points along the streak, in the
                                             order of flight (begin first), N >= 2.  Points may
                                             scatter about the mean path; they are projected on
                                             the best great circle.
    radiant : (ra_deg, dec_deg)              J2000 radiant
    speed_km_s : float                       see speed_kind
    begin_height_km : float                  WGS84 height of the first point of the path
    radiant_kind : 'geocentric' | 'apparent' 'geocentric': zenith attraction (at the meteor)
                                             and diurnal aberration are applied here
    speed_kind : 'entry' | 'geocentric'      'entry' = speed relative to the ground before
                                             deceleration (Geminids 35-36 km/s); 'geocentric' =
                                             v_g (Geminids 33.9 km/s), needs a geocentric radiant
    snap_radiant : bool                      True: slide the radiant perpendicularly onto the
                                             great circle of the streak, so that motion and
                                             picture are strictly consistent
    n_samples : int or None                  resample the great circle uniformly at n points;
                                             None = one output value per input point
    speed_loss_km_s, loss_scale_km           speed lost by the last point and the e-folding
                                             height of that loss (0 = constant speed)
    earth : 'wgs84' | 'sphere'               'sphere' only for comparison

    Returns
    -------
    dict with arrays s_arcsec, t_s, omega_arcsec_per_s, range_km, height_km, alt_deg, az_deg
    (geometric altitude, no refraction) and ra_deg, dec_deg, path_km, speed_km_s, theta_deg
    (angle from the apparent radiant), lat_deg, lon_deg (sub-meteor point); and scalars
    miss_deg (signed distance of the apparent radiant from the great circle),
    radiant_apparent_deg (ra, dec), entry_speed_km_s, zenith_attraction_deg,
    diurnal_aberration_deg, radiant_zenith_distance_deg, cross_track_rms_arcsec.
    s = 0 and t = 0 at the first point.
    """
    t = _time(time_utc)
    path = np.asarray(path_radec_deg, float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError("path_radec_deg must have shape (N>=2, 2)")
    m = enu_matrix(site[0], site[1])
    o = geodetic_to_ecef(site[0], site[1], site[2] / 1000.0, earth)
    d = sky_to_ecef(path[:, 0], path[:, 1], t, site)
    e1, e2, n = fit_plane(d)
    s = np.arctan2(d @ e2, d @ e1)
    s = s - s[0]
    cross = np.arcsin(np.clip(d @ n, -1, 1)) * ARCSEC
    if n_samples:
        s = np.linspace(0.0, s[-1], n_samples)

    info = dict(zenith_attraction_deg=0.0, diurnal_aberration_deg=0.0, zenith_distance_deg=np.nan)
    if radiant_kind == "geocentric":
        p0 = o + range_to_height(o, e1, begin_height_km, earth) * e1
        if speed_kind == "geocentric":
            vg = speed_km_s
        else:                                      # find v_g that gives this ground speed
            vg = np.sqrt(speed_km_s ** 2 - 2 * GM_EARTH / np.linalg.norm(p0))
            for _ in range(20):
                v_try = apparent_radiant(*radiant, vg, t, p0)[1]
                vg += speed_km_s - v_try
        rad, v0, info = apparent_radiant(radiant[0], radiant[1], vg, t, p0)
    elif radiant_kind == "apparent":
        if speed_kind != "entry":
            raise ValueError("an apparent radiant needs speed_kind='entry'")
        rad, v0 = sky_direction_plain(radiant, t), speed_km_s
    else:
        raise ValueError("radiant_kind must be 'geocentric' or 'apparent'")

    miss = np.degrees(np.arcsin(np.clip(rad @ n, -1, 1)))
    used = rad
    if snap_radiant:
        used = rad - (rad @ n) * n
        used /= np.linalg.norm(used)
    k = solve_track(o, e1, e2, -used, begin_height_km, s, v0, speed_loss_km_s, loss_scale_km, earth)

    dirs = np.cos(s)[:, None] * e1 + np.sin(s)[:, None] * e2
    alt, az = enu_to_altaz(dirs @ m.T)
    ra, dec = ecef_to_sky(dirs, t, site)
    la, lo, _ = ecef_to_geodetic(k["xyz_km"], earth)
    c2t = celestial_to_terrestrial(t)
    q = c2t.T @ rad
    return dict(
        s_arcsec=s * ARCSEC, t_s=k["t_s"], omega_arcsec_per_s=k["omega_rad_s"] * ARCSEC,
        range_km=k["range_km"], height_km=k["height_km"], alt_deg=alt, az_deg=az,
        ra_deg=ra, dec_deg=dec, path_km=k["path_km"], speed_km_s=k["speed_km_s"],
        theta_deg=np.degrees(np.arccos(np.clip(dirs @ used, -1, 1))), lat_deg=la, lon_deg=lo,
        miss_deg=float(miss),
        radiant_apparent_deg=(float(np.degrees(np.arctan2(q[1], q[0])) % 360), float(np.degrees(np.arcsin(q[2])))),
        entry_speed_km_s=float(v0), zenith_attraction_deg=float(info["zenith_attraction_deg"]),
        diurnal_aberration_deg=float(info["diurnal_aberration_deg"]),
        radiant_zenith_distance_deg=float(info["zenith_distance_deg"]),
        cross_track_rms_arcsec=float(np.sqrt(np.mean(cross ** 2))))


def sky_direction_plain(radec_deg, time_utc):
    """J2000 direction -> ECEF unit vector by rotation only (for velocities: no aberration)."""
    ra, de = np.radians(radec_deg[0]), np.radians(radec_deg[1])
    return celestial_to_terrestrial(time_utc) @ np.array(
        [np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)])


# ------------------------------------------------------------------ small optical helpers
def refraction_deg(alt_true_deg, pressure_hpa=1010.0, temp_c=10.0):
    """Astronomical refraction for a TRUE altitude (Saemundsson 1986), good to about 0.1'."""
    a = np.asarray(alt_true_deg, float)
    return (1.02 / np.tan(np.radians(a + 10.3 / (a + 5.11))) / 60.0
            * pressure_hpa / 1010.0 * 283.0 / (273.0 + temp_c))


def airmass(alt_apparent_deg):
    """Relative air mass for an APPARENT altitude (Kasten & Young 1989)."""
    a = np.asarray(alt_apparent_deg, float)
    return 1.0 / (np.sin(np.radians(a)) + 0.50572 * (a + 6.07995) ** -1.6364)


# ------------------------------------------------------------------ self-test
def _two_body_backwards(r0, v0, t_end=-4.0e5):
    """Integrate a meteoroid back in time in the inertial frame; asymptotic direction and speed."""
    from scipy.integrate import solve_ivp
    f = lambda _, y: np.r_[y[3:], -GM_EARTH * y[:3] / np.linalg.norm(y[:3]) ** 3]
    y = solve_ivp(f, (0, t_end), np.r_[r0, v0], rtol=1e-11, atol=1e-9, method="DOP853").y[:, -1]
    r, v = np.linalg.norm(y[:3]), y[3:]
    vinf = np.sqrt(v @ v - 2 * GM_EARTH / r)
    return v / np.linalg.norm(v), vinf


def self_test(verbose=True):
    """Synthetic meteors with a known clock, plus an integration test of the zenith attraction."""
    out = {}
    rng = np.random.default_rng(3)
    worst = dict(t=0.0, rng=0.0, h=0.0, om=0.0)
    for case in range(6):
        site = (40.0 + rng.uniform(-1, 1), 117.0 + rng.uniform(-1, 1), 500.0)
        t = Time("2013-12-13T20:39:51", scale="utc") + rng.uniform(-6, 0) * u.hour
        o = geodetic_to_ecef(site[0], site[1], site[2] / 1e3)
        d0 = altaz_to_enu(rng.uniform(8, 60), rng.uniform(0, 360)) @ enu_matrix(site[0], site[1])
        p0 = o + range_to_height(o, d0, 97.0) * d0
        rad, v0, _ = apparent_radiant(113.2, 32.4, 33.9, t, p0)
        tt = np.linspace(0, 0.6, 31)
        x = p0 - rad * v0 * tt[:, None]                       # the true straight path
        dx = x - o
        rho = np.linalg.norm(dx, axis=1)
        ra, dec = ecef_to_sky(dx / rho[:, None], t, site)
        g = meteor_time_axis(site, t, np.c_[ra, dec], (113.2, 32.4), 33.9, 97.0, speed_kind="geocentric")
        w = np.gradient(g["s_arcsec"], tt, edge_order=2)
        worst["t"] = max(worst["t"], np.abs(g["t_s"] - tt).max())
        worst["rng"] = max(worst["rng"], np.abs(g["range_km"] - rho).max())
        worst["h"] = max(worst["h"], np.abs(g["height_km"] - ecef_to_geodetic(x)[2]).max())
        worst["om"] = max(worst["om"], np.abs(g["omega_arcsec_per_s"] / w - 1)[2:-2].max())
    out["max |t error| [s]"] = worst["t"]
    out["max |range error| [km]"] = worst["rng"]
    out["max |height error| [km]"] = worst["h"]
    out["max |omega/numerical derivative - 1|"] = worst["om"]
    # zenith attraction against a numerical two-body orbit
    r0 = geodetic_to_ecef(40.7, 122.0, 97.0)
    g = np.array([np.cos(0.4) * np.cos(1.9), np.cos(0.4) * np.sin(1.9), np.sin(0.4)])
    a, _, info = _attract(g, 33.9, r0)
    v_ground = -np.linalg.norm(_ground_velocity(a, info, r0)) * a
    v_inertial = v_ground + np.cross([0, 0, OMEGA_EARTH], r0)
    back, vinf = _two_body_backwards(r0, v_inertial)
    ang = lambda p, q: np.degrees(np.arctan2(np.linalg.norm(np.cross(p, q)), p @ q)) * 3600
    out["zenith attraction applied in the test [deg]"] = info["zenith_attraction_deg"]
    out["  radiant recovered by orbit integration, error [arcsec]"] = ang(-back, g)
    out["  same without the attraction (control) [arcsec]"] = ang(a, g)
    out["geocentric speed recovered [km/s] (33.9 put in)"] = vinf
    # geodetic round trip
    q = ecef_to_geodetic(geodetic_to_ecef(np.array([-70.0, 0.0, 40.7]), np.array([10.0, 120.0, -5.0]), 97.0))
    out["geodetic round trip, height error [m]"] = float(np.abs(q[2] - 97.0).max() * 1e3)
    if verbose:
        for k, v in out.items():
            print(f"{k:60s} {v:.3g}" if abs(v) < 1 else f"{k:60s} {v:.5f}")
    return out


def _ground_velocity(app, info, r):
    """Speed along -app such that adding Earth rotation returns the inertial entry speed."""
    w = np.cross([0.0, 0.0, OMEGA_EARTH], r)
    b = -app @ w
    s = -b + np.sqrt(b * b + info["v_inertial_km_s"] ** 2 - w @ w)
    return s * app


if __name__ == "__main__":
    self_test()
