"""The real atmosphere on the observing nights: radiosonde ascents, ERA5 reanalysis and surface reports.

Data files (analysis/weather/). Times are UTC, heights are geopotential metres above sea level, wind direction is
where the wind blows FROM, u is eastward and v northward [m/s].

  sounding_{station}_{yyyymmddhh}.csv  one ascent, all reported levels. The 2013 ascents (FM-35 TEMP code) report temperature
                                       and wind on different levels; the gaps are filled by interpolation and flagged
                                       (T_obs, wind_obs, z_obs: 1 = reported, 0 = filled). Use the reported rows for statistics.
  era5_{site}_{yyyymmdd}.csv           hourly surface and low-level fields, nearest 0.25 deg cell, two days. gust_10m: largest gust of the hour ending
                                       at the stamp; gust_inst_10m: gust at the stamp; ps_model_hPa: pressure at the model orography (630 m at
                                       jinshanling, 784 m at baihuashan); shf_up_Wm2: sensible heat flux, upward positive; ustar_mps leaves out the
                                       drag of unresolved hills, ustar_total_mps (from stress_Nm2) includes it; *_lo, *_hi: range over the
                                       3x3 cells around the site; *_lo1, *_hi1: range over the mountain cells (>300 m) within 1 deg
  era5pl_{site}_{yyyymmdd}.csv         hourly profiles on pressure levels
  era5ml_{site}_{yyyymmdd}.csv         native model levels (20 m apart near the ground, 270-300 m aloft) at the hours nearest to the exposures
  ifs9km_baihuashan_20240313.csv       ECMWF 9 km analysis and short forecast at the satellite site, surface fields only (second opinion)
  surface_obs_{yyyymmdd}.csv           SYNOP and METAR reports of the nearest stations
  weather_summary.json                 derived numbers (made by make_products.py from the tables above and context.json)

  from twist import weather as w
  s = w.load_sounding("54511", "2013121312");  z, P, T, u, v = w.arrays(s)     # ready for atmosphere.cn2_from_sounding
  p = w.load_era5_profile("jinshanling", "20131213", "2013-12-13 15:00", kind="ml")
  g = w.grid(s, dz=250.);  w.jet(s);  w.tropopause(s);  w.surface_inversion(s);  w.bulk_layer(s, 0, 1000)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

WDIR = Path(__file__).resolve().parents[2] / "analysis" / "weather"
G, RD, CP, KAPPA, VONK = 9.80665, 287.05, 1004.7, 0.2857, 0.4

STATIONS = {"54511": ("Beijing", 39.93, 116.28), "54218": ("Chifeng", 42.30, 118.83)}            # as listed by WMO / IGRA
SITES = {"jinshanling": (40.68, 117.24, 600.0), "baihuashan": (39.837, 115.572, 1165.0)}         # lat, lon, height [m]
EXPOSURES = {                                                                                    # key: start (UTC), length [s], site, night
    "4861": ("2013-12-13 14:59:49", 8.0, "jinshanling", "20131213"),
    "6194": ("2013-12-13 18:47:14", 8.0, "jinshanling", "20131213"),
    "1dx": ("2013-12-13 20:40:48", 6.0, "jinshanling", "20131213"),
    "satellite": ("2024-03-13 21:02:59", 300.0, "baihuashan", "20240313"),
}


# ---------------------------------------------------------------- thermodynamics
def theta(T, p_hPa):
    """Potential temperature [K]."""
    return np.asarray(T, float) * (1000.0 / np.asarray(p_hPa, float)) ** KAPPA


def e_sat(T):
    """Saturation vapour pressure over water [hPa] (Bolton 1980)."""
    c = np.asarray(T, float) - 273.15
    return 6.112 * np.exp(17.67 * c / (c + 243.5))


def dewpoint_from_rh(T, rh_pct):
    x = np.log(np.maximum(np.asarray(rh_pct, float), 1e-3) / 100.0 * e_sat(T) / 6.112)
    return 273.15 + 243.5 * x / (17.67 - x)


def virtual(T, p_hPa, Td=None):
    """Virtual temperature [K]; a missing dew point counts as dry air."""
    T = np.asarray(T, float)
    if Td is None: return T
    e = np.where(np.isfinite(Td), e_sat(np.where(np.isfinite(Td), Td, 200.0)), 0.0)
    r = 0.622 * e / np.maximum(np.asarray(p_hPa, float) - e, 1e-3)
    return T * (1 + 0.608 * r)


def wind_uv(wdir, wspd):
    d = np.radians(np.asarray(wdir, float)); s = np.asarray(wspd, float)
    return -s * np.sin(d), -s * np.cos(d)


def wind_dir_speed(u, v):
    return np.degrees(np.arctan2(-np.asarray(u, float), -np.asarray(v, float))) % 360.0, np.hypot(u, v)


def obukhov_length(ustar, shf_up, T, p_hPa):
    """Obukhov length [m]; positive = stable. shf_up: upward sensible heat flux [W/m2] (ERA5 counts it positive downward)."""
    rho = 100.0 * np.asarray(p_hPa, float) / RD / np.asarray(T, float)
    return -rho * CP * np.asarray(T, float) * np.asarray(ustar, float) ** 3 / (VONK * G * np.asarray(shf_up, float))


# ---------------------------------------------------------------- raw IGRA v2 -> complete table
def read_igra(path, station, stamp):
    """One ascent from an IGRA v2 text file (period-of-record or a subset of it). stamp = yyyymmddhh (nominal hour)."""
    head = f"{int(stamp[:4])} {stamp[4:6]} {stamp[6:8]} {stamp[8:10]}"; rows, on, rel = [], False, None
    for ln in open(path, encoding="ascii", errors="replace"):
        if ln[0] == "#":
            if on: break
            on = ln[1:12].endswith(station) and ln[13:26] == head
            if on: rel = ln[27:31]
        elif on:
            f = lambda a, b: float(ln[a:b]) if int(ln[a:b]) > -8000 else np.nan
            t = f(3, 8)
            rows.append((int(ln[0]), int(ln[1]), t // 100 * 60 + t % 100, f(9, 15) / 100, f(16, 21), f(22, 27) / 10 + 273.15,
                         f(28, 33) / 10, f(34, 39) / 10, f(40, 45), f(46, 51) / 10))
    d = pd.DataFrame(rows, columns=["major", "minor", "t_s", "p_hPa", "z_m", "T_K", "RH_pct", "dpd", "wdir_deg", "wspd_mps"])
    d.attrs.update(station=station, stamp=stamp, release=rel)
    return d[np.isfinite(d.p_hPa)].reset_index(drop=True)


def complete_levels(d):
    """Fill temperature, dew point and wind (linear in ln p, wind as speed and short-arc direction) and height (hypsometric,
    tied to the reported heights). Never extrapolates. Adds the *_obs flags."""
    d = d.copy(); x = -np.log(d.p_hPa.to_numpy()); o = {}
    o["T_obs"], o["wind_obs"], o["z_obs"] = np.isfinite(d.T_K), np.isfinite(d.wspd_mps) & np.isfinite(d.wdir_deg), np.isfinite(d.z_m)
    def fill(y, ok):
        return np.interp(x, x[ok], y[ok], left=np.nan, right=np.nan) if ok.sum() > 1 else y
    d["T_K"] = fill(d.T_K.to_numpy(), o["T_obs"].to_numpy())
    dpd = d.dpd.to_numpy(); ok = np.isfinite(dpd); d["Td_K"] = d.T_K - fill(dpd, ok) if ok.any() else np.nan
    w = o["wind_obs"].to_numpy(); ang = np.full(len(d), np.nan); ang[w] = np.degrees(np.unwrap(np.radians(d.wdir_deg[w])))
    d["wdir_deg"] = fill(ang, w) % 360.0; d["wspd_mps"] = fill(d.wspd_mps.to_numpy(), w)
    Tv = virtual(d.T_K, d.p_hPa, d.Td_K); Tv = np.interp(x, x[np.isfinite(Tv)], Tv[np.isfinite(Tv)])
    zc = np.concatenate([[0.0], np.cumsum(RD / G * 0.5 * (Tv[1:] + Tv[:-1]) * np.diff(x))]); k = o["z_obs"].to_numpy()
    d["z_m"] = np.where(k, d.z_m, zc + np.interp(x, x[k], (d.z_m.to_numpy() - zc)[k]))
    d["RH_pct"] = 100.0 * e_sat(d.Td_K) / e_sat(d.T_K); d["u"], d["v"] = wind_uv(d.wdir_deg, d.wspd_mps); d["theta_K"] = theta(d.T_K, d.p_hPa)
    d["level"] = np.select([d.minor == 1, d.minor == 2, d.major == 1], ["surface", "tropopause", "mandatory"], "significant")
    for c in o: d[c] = o[c].astype(int)
    return d[["p_hPa", "z_m", "T_K", "Td_K", "RH_pct", "wdir_deg", "wspd_mps", "u", "v", "theta_K", "t_s", "level", "T_obs", "wind_obs", "z_obs"]]


# ---------------------------------------------------------------- loaders
def load_sounding(station, stamp, directory=WDIR):
    """One ascent as a DataFrame, bottom to top. stamp = yyyymmddhh, nominal hour (balloons leave 45 min earlier)."""
    d = pd.read_csv(Path(directory) / f"sounding_{station}_{stamp}.csv"); d.attrs.update(station=str(station), stamp=str(stamp)); return d


def load_era5_surface(site, date, directory=WDIR):
    """Hourly ERA5 surface table indexed by UTC time. gust_10m is the largest gust of the hour that ENDS at the time stamp."""
    return pd.read_csv(Path(directory) / f"era5_{site}_{date}.csv", parse_dates=["time"], index_col="time")


def load_era5_profile(site, date, time=None, kind="pl", directory=WDIR, above_ground=True):
    """ERA5 profile (kind 'pl' = pressure levels, 'ml' = model levels), bottom to top. time=None returns all hours,
    otherwise the nearest hour in the file. Pressure levels below the model surface are dropped."""
    d = pd.read_csv(Path(directory) / f"era5{kind}_{site}_{date}.csv", parse_dates=["time"])
    if above_ground and "below_ground" in d: d = d[d.below_ground == 0]
    if time is not None:
        t = pd.Timestamp(time); h = d.time.unique(); d = d[d.time == h[np.argmin(np.abs(h - t))]]
    d = d.assign(T_obs=1, wind_obs=1, z_obs=1)                                                   # every level carries all fields
    return d.sort_values(["time", "z_m"]).reset_index(drop=True)


def load_surface_obs(date, directory=WDIR):
    return pd.read_csv(Path(directory) / f"surface_obs_{date}.csv", parse_dates=["time"], dtype={"station": str})


def load_summary(directory=WDIR):
    return json.load(open(Path(directory) / "weather_summary.json"))


def arrays(d, which="both"):
    """z [m], P [hPa], T [K], u, v [m/s] of the levels that have every field, heights strictly increasing.
    which = 'T' or 'wind' keeps only levels where that quantity was reported."""
    ok = np.isfinite(d[["z_m", "p_hPa", "T_K", "u", "v"]]).all(axis=1)
    if which == "T": ok &= d.T_obs == 1
    if which == "wind": ok &= d.wind_obs == 1
    q = d[ok].sort_values("z_m"); q = q[np.r_[True, np.diff(q.z_m) > 0]]
    return tuple(q[c].to_numpy(float) for c in ("z_m", "p_hPa", "T_K", "u", "v"))


# ---------------------------------------------------------------- derived quantities
def _curves(d):
    """Piecewise-linear T and wind through their own reported levels."""
    t = d[(d.T_obs == 1) & np.isfinite(d.T_K)].sort_values("z_m"); w = d[(d.wind_obs == 1) & np.isfinite(d.u)].sort_values("z_m")
    zp, lp = d.z_m.to_numpy(float), np.log(d.p_hPa.to_numpy(float)); i = np.argsort(zp)
    f = lambda a, y: (lambda z: np.interp(z, a, y, left=np.nan, right=np.nan))
    Tv = virtual(t.T_K, t.p_hPa, t.Td_K if "Td_K" in t else None)
    return dict(T=f(t.z_m, t.T_K), Tv=f(t.z_m, Tv), p=lambda z: np.exp(np.interp(z, zp[i], lp[i], left=np.nan, right=np.nan)),
                u=f(w.z_m, w.u), v=f(w.z_m, w.v), zT=t.z_m.to_numpy(float), zw=w.z_m.to_numpy(float), z0=float(zp.min()))


def _n2(Tv0, Tv1, dz):
    """Buoyancy frequency squared from temperature and height alone. The 2024 files hold pressures that disagree with the (smoother)
    heights by 4-23 m rms and up to 100 m, so potential temperature from pressure would add a false gradient."""
    return G / (0.5 * (Tv0 + Tv1)) * ((Tv1 - Tv0) / dz + G / CP)


def grid(d, dz=250.0, zmax=20000.0, window=None):
    """Regular profile (z above sea level, h above the lowest level): T, p, theta, wind, N2, shear, Ri and the refractivity gradient.
    Gradients are differences over `window` (default dz) of straight lines drawn through the reported levels. Where the levels are
    further apart than the window the result is a bulk value of a thicker layer: small Ri is a real warning, large Ri proves nothing."""
    c = _curves(d); W = window or dz; z = np.arange(np.ceil(c["z0"] / dz) * dz + (dz if W > dz else 0), zmax + 1, dz)
    a, b = np.maximum(z - W / 2, c["z0"]), z + W / 2; S = np.hypot(c["u"](b) - c["u"](a), c["v"](b) - c["v"](a)) / (b - a)
    N2 = _n2(c["Tv"](a), c["Tv"](b), b - a)
    n = lambda q: 79e-6 * c["p"](q) / c["T"](q); p, T = c["p"](z), c["T"](z); wd, ws = wind_dir_speed(c["u"](z), c["v"](z))
    with np.errstate(divide="ignore", invalid="ignore"): Ri = N2 / S ** 2
    count = lambda q: np.array([np.sum((q >= i) & (q <= j)) for i, j in zip(a, b)])
    return pd.DataFrame(dict(z_m=z, h_m=z - c["z0"], p_hPa=p, T_K=T, theta_K=theta(T, p), wdir_deg=wd, wspd_mps=ws, u=c["u"](z), v=c["v"](z),
                             N2=N2, shear=S, Ri=Ri, dn_dz=(n(b) - n(a)) / (b - a), n_T_levels=count(c["zT"]), n_wind_levels=count(c["zw"])))


def bulk_layer(d, h0, h1):
    """Bulk stability between two heights above the lowest level: potential-temperature step, N, buoyancy period, shear, Ri."""
    c = _curves(d); a, b = c["z0"] + h0, c["z0"] + h1; th = lambda q: c["Tv"](q) * (1000 / c["p"](q)) ** KAPPA
    N2 = _n2(c["Tv"](a), c["Tv"](b), b - a); du, dv = c["u"](b) - c["u"](a), c["v"](b) - c["v"](a); S = np.hypot(du, dv) / (b - a)
    return dict(h0_m=float(h0), h1_m=float(h1), z0_m=float(a), z1_m=float(b), T0_K=float(c["T"](a)), T1_K=float(c["T"](b)), dtheta_v_K=float(th(b) - th(a)),
                lapse_K_per_km=float(-(c["T"](b) - c["T"](a)) / (b - a) * 1e3), N_per_s=float(np.sign(N2) * np.sqrt(abs(N2))),
                buoyancy_period_s=float(2 * np.pi / np.sqrt(N2)) if N2 > 0 else None, shear_per_s=float(S), dV_mps=float(np.hypot(du, dv)),
                Ri=float(N2 / S ** 2) if S > 0 else None, n_T_levels=int(np.sum((c["zT"] >= a) & (c["zT"] <= b))), n_wind_levels=int(np.sum((c["zw"] >= a) & (c["zw"] <= b))))


def inversions(d, min_dT=0.5, zmax=12000.0):
    """Layers in which temperature rises with height: base, top, temperature and potential-temperature step, wind change, and
    dn = 79e-6 p dtheta/(T theta), the refractive-index step an air parcel keeps when the layer is displaced."""
    t = d[(d.T_obs == 1) & np.isfinite(d.T_K)].sort_values("z_m"); c = _curves(d); z, T, p = (t[k].to_numpy(float) for k in ("z_m", "T_K", "p_hPa")); out = []; i = 0
    while i < len(z) - 1:
        if T[i + 1] <= T[i]: i += 1; continue
        j = i + 1
        while j < len(z) - 1 and T[j + 1] > T[j]: j += 1
        if T[j] - T[i] >= min_dT and z[i] < zmax:
            th = theta(T, p); pm, Tm, tm = 0.5 * (p[i] + p[j]), 0.5 * (T[i] + T[j]), 0.5 * (th[i] + th[j])
            out.append(dict(base_m=float(z[i]), top_m=float(z[j]), depth_m=float(z[j] - z[i]), dT_K=float(T[j] - T[i]), dtheta_K=float(th[j] - th[i]),
                            gradient_K_per_100m=float((T[j] - T[i]) / (z[j] - z[i]) * 100), dV_mps=float(np.hypot(c["u"](z[j]) - c["u"](z[i]), c["v"](z[j]) - c["v"](z[i]))),
                            dn=float(79e-6 * pm / Tm * (th[j] - th[i]) / tm), surface_based=bool(i == 0)))
        i = j
    return out


def surface_inversion(d):
    """Surface-based inversion: strength (T at its top minus surface T) and depth; zeros when temperature falls from the ground up."""
    for q in inversions(d, min_dT=1e-6):
        if q["surface_based"]: return q
    return dict(base_m=float(_curves(d)["zT"][0]), top_m=None, depth_m=0.0, dT_K=0.0, dtheta_K=0.0, surface_based=False)


def tropopause(d, zmin=5000.0):
    """WMO (1957) lapse-rate tropopause: lowest level where the lapse rate falls to 2 K/km or less and its mean to every higher level within 2 km stays <= 2 K/km."""
    t = d[(d.T_obs == 1) & np.isfinite(d.T_K)].sort_values("z_m"); z, T, p = (t[k].to_numpy(float) for k in ("z_m", "T_K", "p_hPa"))
    for i in range(len(z) - 1):
        if z[i] < zmin or z[i] + 2000 > z[-1]: continue
        zz = np.append(z[(z > z[i]) & (z < z[i] + 2000)], z[i] + 2000.0)
        if np.all((T[i] - np.interp(zz, z, T)) / (zz - z[i]) <= 2.0e-3): return dict(z_m=float(z[i]), p_hPa=float(p[i]), T_K=float(T[i]), theta_K=float(theta(T[i], p[i])))
    return None


def jet(d, zmin=5000.0, zmax=16000.0):
    """Strongest reported wind between two heights."""
    q = d[(d.wind_obs == 1) & d.z_m.between(zmin, zmax) & np.isfinite(d.wspd_mps)]; r = q.loc[q.wspd_mps.idxmax()]
    return dict(z_m=float(r.z_m), p_hPa=float(r.p_hPa), wspd_mps=float(r.wspd_mps), wdir_deg=float(r.wdir_deg))


def wind_at(d, z):
    """Wind direction and speed at height z above sea level."""
    c = _curves(d); a, b = wind_dir_speed(c["u"](z), c["v"](z)); return a, b


def resolution(d, bands=((0, 1000), (1000, 5000), (5000, 12000), (12000, 20000))):
    """Number of levels with reported T and wind and their median and largest spacing, by height above the lowest level."""
    c = _curves(d); out = {}
    for lo, hi in bands:
        r = {}
        for k, q in (("T", c["zT"]), ("wind", c["zw"])):
            h = q - c["z0"]; inside = h[(h >= lo) & (h <= hi)]; e = np.unique(np.clip(np.append(h, [lo, hi]), lo, hi)); g = np.diff(e)
            r[k] = dict(n=int(len(inside)), median_spacing_m=float(np.median(g)), largest_gap_m=float(g.max()))
        out[f"{lo}-{hi} m"] = r
    return out


def at_time(tab, t):
    """Hourly table -> values at time t. Scalars and wind vectors are interpolated linearly; the gust is that of the hour containing t
    (ERA5 stamps the largest gust of an hour at its end)."""
    t = pd.Timestamp(t); x = (tab.index - t).total_seconds().to_numpy(); o = {}
    for c in tab.columns:
        if tab[c].dtype.kind in "fi" and not c.startswith(("wdir", "wspd", "gust")): o[c] = float(np.interp(0.0, x, tab[c]))
    for h in ("10m", "100m"):
        if f"wspd_{h}" in tab:
            u, v = wind_uv(tab[f"wdir_{h}"], tab[f"wspd_{h}"]); a, b = wind_dir_speed(np.interp(0.0, x, u), np.interp(0.0, x, v)); o[f"wdir_{h}"], o[f"wspd_{h}"] = float(a), float(b)
    if "gust_10m" in tab: o["gust_10m"] = float(tab.gust_10m[tab.index >= t].iloc[0])
    return o


def transverse_wind(u, v, alt_deg, az_deg):
    """Wind across a line of sight: components towards increasing azimuth and increasing altitude, and their modulus [m/s]."""
    h, a = np.radians(alt_deg), np.radians(az_deg); u, v = np.asarray(u, float), np.asarray(v, float)
    wa, wh = u * np.cos(a) - v * np.sin(a), -np.sin(h) * (u * np.sin(a) + v * np.cos(a))
    return wa, wh, np.hypot(wa, wh)
