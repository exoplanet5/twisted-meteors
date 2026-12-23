"""CSV tables in this folder -> weather_summary.json and one diagnostic figure per night.
Run: ~/.venvs/astro313/bin/python analysis/weather/make_products.py      (no network, about 15 s)

The CSVs were made from IGRA v2 text (sondes), the ARCO-ERA5 cloud archive and Open-Meteo (ERA5), Ogimet, NOAA ISD and IEM (surface reports).
context.json holds two inputs that do not come from the CSVs: line-of-sight directions from the plate solutions and the rank of each
ascent in the Beijing record of the same month."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "src"))
from twist import weather as w
from twist.plotstyle import plt, INK, INK2, BLUE, ORANGE, AQUA

CTX = json.load(open(HERE / "context.json"))
ST_T, ST_V = 0.5, 1.5                                                          # assumed 1-sigma sonde errors: temperature [K], each wind component [m/s]
NIGHTS = {"20131213": dict(site="jinshanling", stamps=("2013121312", "2013121400"), images=("4861", "6194", "1dx")),
          "20240313": dict(site="baihuashan", stamps=("2024031312", "2024031400"), images=("satellite",))}


def r(x, n=3):
    """Round recursively: 3 significant digits, one decimal from 100, units from 1000."""
    if isinstance(x, dict): return {k: r(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [r(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x): return None
        return float(round(x)) if abs(x) >= 1000 else round(float(x), 1) if abs(x) >= 100 else float(f"{x:.{n}g}")
    return int(x) if isinstance(x, np.integer) else x


def km(a, b):
    la, lo, lb, mo = np.radians([a[0], a[1], b[0], b[1]]); return 6371 * np.arccos(np.sin(la) * np.sin(lb) + np.cos(la) * np.cos(lb) * np.cos(lo - mo))


def bulk_with_error(d, h0, h1, rng, n=400):
    """Bulk layer plus the 16-84 % range of Ri when the end-point temperatures and winds carry the assumed sonde errors."""
    b = w.bulk_layer(d, h0, h1); dz = h1 - h0; N2 = b["N_per_s"] * abs(b["N_per_s"]) + w.G / (0.5 * (b["T0_K"] + b["T1_K"])) * ST_T * np.sqrt(2) * rng.standard_normal(n) / dz
    dv = np.hypot(b["dV_mps"] + ST_V * np.sqrt(2) * rng.standard_normal(n), ST_V * np.sqrt(2) * rng.standard_normal(n))
    b["Ri_16_84"] = [float(q) for q in np.percentile(N2 * dz ** 2 / dv ** 2, [16, 84])]; b["dV_error_mps"] = ST_V * np.sqrt(2); return b


def profile_block(d, rng, sonde=True):
    g = w.grid(d, dz=250.0, window=500.0); q = g[(g.h_m <= 16000) & np.isfinite(g.Ri)]; low = q[q.Ri < 1.0]; lay = []
    for z in low.z_m:                                                          # join neighbouring grid heights into layers
        if lay and z - lay[-1][1] <= 250: lay[-1][1] = z
        else: lay.append([z, z])
    mc = []
    if sonde and lay:                                                          # same grid from 100 ascents with the assumed errors on every level
        for _ in range(100):
            x = d.copy(); x["T_K"] += ST_T * rng.standard_normal(len(d)); x["u"] += ST_V * rng.standard_normal(len(d)); x["v"] += ST_V * rng.standard_normal(len(d)); mc.append(w.grid(x, dz=250.0, window=500.0).set_index("z_m").Ri)
        mc = pd.concat(mc, axis=1)
    out = []
    for a, b in lay:
        i = q.Ri[q.z_m.between(a, b)].idxmin(); e = dict(z0_m=a - 250, z1_m=b + 250, min_Ri=float(q.Ri[i]), at_z_m=float(q.z_m[i]), shear_there_per_s=float(q.shear[i]), N2_there_per_s2=float(q.N2[i]),
                                                          neutral_within_error=bool(q.N2[i] < w.G / 270 * ST_T * np.sqrt(2) / 500))
        if sonde: e["Ri_16_84"] = [float(k) for k in np.nanpercentile(mc.loc[q.z_m[i]], [16, 84])]
        out.append(e)
    lay = out
    lo = d[(d.wind_obs == 1) & (d.z_m - d.z_m.min() <= 3000)]; i = lo.wspd_mps.idxmax()
    f = (lambda a, b: bulk_with_error(d, a, b, rng)) if sonde else (lambda a, b: w.bulk_layer(d, a, b))
    return dict(surface_height_m=float(d.z_m.min()), surface_inversion=w.surface_inversion(d), inversions_below_6km=w.inversions(d, 0.5, 6000.0),
                tropopause=w.tropopause(d), jet_5_16km=w.jet(d), strongest_wind_lowest_3km=dict(z_m=float(lo.z_m[i]), wspd_mps=float(lo.wspd_mps[i]), wdir_deg=float(lo.wdir_deg[i])),
                lowest_100m=f(0, 100), lowest_1km=f(0, 1000), layer_1_3km=f(1000, 3000), layers_with_Ri_below_1_500m_window=lay)


def sounding_block(st, stamp, site, rng):
    d = w.load_sounding(st, stamp); o = profile_block(d, rng); t = d.t_s.to_numpy(float); z = d.z_m.to_numpy(float)
    if not np.isfinite(t[1:]).any(): t = (z - z[0]) / 6.2                       # FM-35 gives no times: mean ascent rate of the 2024 flights
    ok = np.isfinite(d.u); x = np.concatenate([[0], np.cumsum(np.diff(t[ok]) * 0.5 * (d.u[ok].to_numpy()[1:] + d.u[ok].to_numpy()[:-1]))]); y = np.concatenate([[0], np.cumsum(np.diff(t[ok]) * 0.5 * (d.v[ok].to_numpy()[1:] + d.v[ok].to_numpy()[:-1]))])
    o.update(station=w.STATIONS[st][0], release_utc="about 11:15" if stamp.endswith("12") else "about 23:15 on the previous day", n_levels=len(d), n_T_levels=int(d.T_obs.sum()), n_wind_levels=int(d.wind_obs.sum()),
             vertical_resolution=w.resolution(d), balloon_drift_km={f"{h} km": float(np.hypot(np.interp(h * 1e3, z[ok], x), np.interp(h * 1e3, z[ok], y)) / 1e3) for h in (5, 10, 16)},
             distance_to_site_km=float(km(w.STATIONS[st][1:3], w.SITES[site][:2])), code="FM-35 TEMP (selected levels only)" if stamp < "2016" else "BUFR (selected levels, wind once per minute)")
    if f"{stamp}" in CTX["rank_in_beijing_record"] and st == "54511": o["rank_in_beijing_record_same_month_and_hour"] = CTX["rank_in_beijing_record"][stamp]
    return o


def exposure_block(key, obs, rng):
    t0, L, site, night = w.EXPOSURES[key]; t = pd.Timestamp(t0) + pd.Timedelta(seconds=L / 2); e = w.load_era5_surface(site, night); s = w.at_time(e, t); nxt = e[e.index >= t].iloc[0]; near = e[(e.index >= t - pd.Timedelta("1h")) & (e.index <= t + pd.Timedelta("1h"))]
    wide = key in ("4861", "6194"); a, b = ("_lo1", "_hi1") if wide else ("_lo", "_hi")
    o = dict(start_utc=t0, length_s=L, site=site, local_time=str(t + pd.Timedelta("8h"))[:19],
             wind_10m=dict(wspd_mps=s["wspd_10m"], wdir_deg=s["wdir_10m"], range_mps=[near["wspd_10m" + a].min(), near["wspd_10m" + b].max()]),
             gust_10m=dict(gust_mps=s["gust_10m"], hour_ending=str(nxt.name)[:16], range_mps=[nxt["gust_10m" + a], nxt["gust_10m" + b]]),
             wind_100m=dict(wspd_mps=s["wspd_100m"], wdir_deg=s["wdir_100m"], range_mps=[near["wspd_100m" + a].min(), near["wspd_100m" + b].max()]),
             range_is="smallest and largest value within 1 hour and " + ("all mountain cells (>300 m) within 1 deg, because the site is not known" if wide else "the 3x3 cells around the site"),
             T_2m_C=s["T_2m_K"] - 273.15, T_skin_C=s["T_skin_K"] - 273.15, RH_2m_pct=s["RH_2m_pct"], msl_hPa=s["msl_hPa"], cloud_pct=s["cloud_pct"], precipitable_water_mm=s["tcwv_kgm2"],
             boundary_layer_height_m=s["blh_m"], friction_velocity_mps=s["ustar_mps"], sensible_heat_flux_up_Wm2=s["shf_up_Wm2"], obukhov_length_m=s["L_obukhov_m"],
             with_orographic_drag=dict(friction_velocity_mps=s["ustar_total_mps"], obukhov_length_m=float(w.obukhov_length(s["ustar_total_mps"], s["shf_up_Wm2"], s["T_2m_K"], s["ps_model_hPa"]))))
    m = w.load_era5_profile(site, night, t, "ml"); q = m[m.h_m <= 500]; i = q.T_K.idxmax()
    o["inversion_from_2m"] = dict(dT_K=float(q.T_K[i] - s["T_2m_K"]), top_above_ground_m=float(q.h_m[i]))
    z = [700, 1000] if site == "jinshanling" else [1165]; f2 = lambda d: {f"{a} m": dict(zip(("wdir_deg", "wspd_mps"), map(float, w.wind_at(d, a)))) for a in z}
    o["free_air_wind_at_site_height"] = dict(ERA5_nearest_hour=f2(m), **{f"Beijing_sonde_{k}": f2(w.load_sounding("54511", k)) for k in NIGHTS[night]["stamps"]}); o["profile_hour"] = str(m.time.iloc[0])[:16]; o["profile"] = profile_block(m, rng, sonde=False)
    p = w.load_era5_profile(site, night, None, "pl"); h = np.sort(p.time.unique()); i = int(np.searchsorted(h, t)); f = float((t - h[i - 1]) / (h[i] - h[i - 1])); pr = [w._curves(p[p.time == h[j]]) for j in (i - 1, i)]
    los = CTX["line_of_sight"][key]; o["line_of_sight"] = dict(alt_deg=los["alt_deg"], az_deg=los["az_deg"]); rows = []; zs = w.SITES[site][2]
    for z in (800, 1000, 1200, 1500, 2000, 3000, 5000, 7000, 9000, 11000, 13000, 15000):
        u, v = ((1 - f) * pr[0][c](z) + f * pr[1][c](z) for c in "uv"); a1, a2, a3 = w.transverse_wind(u, v, los["alt_deg"], los["az_deg"]); wd, ws = w.wind_dir_speed(u, v)
        if np.isfinite(ws) and z > zs: rows.append(dict(z_m=z, wspd_mps=float(ws), wdir_deg=float(wd), range_km=(z - zs) / 1e3 / np.sin(np.radians(los["alt_deg"])), across_sightline_mps=float(a3), across_in_azimuth_mps=float(a1), across_in_altitude_mps=float(a2)))
    o["wind_aloft_at_exposure_time"] = rows
    q = obs[(obs.time - t).abs() <= pd.Timedelta("95min")].assign(dt_min=lambda x: ((x.time - t).dt.total_seconds() / 60).round()); q = q.loc[q.dt_min.abs().groupby(q.station).idxmin()]
    o["nearest_surface_reports"] = [dict(station=a.station, name=a["name"], elev_m=int(a.elev_m), distance_km=float(km((a.lat, a.lon), w.SITES[site][:2])), minutes_from_exposure=float(a.dt_min), wspd_mps=a.wspd_mps, wdir_deg=a.wdir_deg, gust_mps=a.gust_mps, T_C=a.T_K - 273.15) for _, a in q.iterrows()]
    return o


def summary():
    rng = np.random.default_rng(1); S = dict(meta=CTX["meta"], assumed_sonde_errors=dict(T_K=ST_T, wind_component_mps=ST_V), nights={})
    for n, c in NIGHTS.items():
        obs = w.load_surface_obs(n)
        S["nights"][n] = dict(site=c["site"], site_lat_lon_height=list(w.SITES[c["site"]]), exposures={k: exposure_block(k, obs, rng) for k in c["images"]},
                              soundings={f"{st}_{s}": sounding_block(st, s, c["site"], rng) for st in w.STATIONS for s in c["stamps"]},
                              era5_minus_observations=CTX["era5_minus_observations"][n])
    json.dump(r(S), open(HERE / "weather_summary.json", "w"), indent=1); return S


# ---------------------------------------------------------------- figure
def figure(night):
    c = NIGHTS[night]; site = c["site"]; zs = w.SITES[site][2]; col = (BLUE, ORANGE); obs = w.load_surface_obs(night); e = w.load_era5_surface(site, night)
    lab = ("before", "after"); S = [w.load_sounding("54511", s) for s in c["stamps"]]; G = [w.grid(s, 250.0, 18000.0, 500.0) for s in S]; X = [w.load_sounding("54218", s) for s in c["stamps"]]
    ml = w.load_era5_profile(site, night, None, "ml"); hrs = np.sort(ml.time.unique()); E = [ml[ml.time == h].sort_values("z_m") for h in hrs]; mid = E[len(E) // 2]; GE = [w.grid(q.assign(T_obs=1, wind_obs=1), 250.0, 18000.0, 500.0) for q in E]
    fig, ax = plt.subplots(2, 4, figsize=(17, 11.4), constrained_layout=False); fig.subplots_adjust(left=0.05, right=0.962, top=0.875, bottom=0.065, wspace=0.27, hspace=0.27); Lk = dict(lw=1.8)
    zg = np.arange(np.ceil(E[0].z_m.min() / 50) * 50, 18001, 50.0)
    def era(a, f, **k):
        Y = np.array([np.interp(zg, q.z_m, f(q), left=np.nan, right=np.nan) for q in E]); sc = k.get("sc", 1.0)
        if len(E) > 1: a.fill_betweenx(zg / 1e3, Y.min(0) * sc, Y.max(0) * sc, color=AQUA, alpha=0.22, lw=0)
        a.plot(f(mid) * sc, mid.z_m / 1e3, color=AQUA, **Lk)
    def sondes(a, f, flag, ctx=True):
        if ctx:
            for x in X: q = x[x[flag] == 1]; a.plot(f(q), q.z_m / 1e3, color="#b5b5b5", lw=0.9, zorder=1)
        for s, k in zip(S, col): q = s[s[flag] == 1]; a.plot(f(q), q.z_m / 1e3, color=k, marker="o", ms=3.0, mew=0, **Lk)
    a = ax[0, 0]; T = lambda q: q.T_K - 273.15; sondes(a, T, "T_obs"); era(a, T); a.set(title="Temperature", xlabel="°C", ylabel="Height above sea level (km)", xlim=(-75, 22), ylim=(0, 18))
    for s, k in zip(S, col):
        tp = w.tropopause(s); a.plot([tp["T_K"] - 273.15], [tp["z_m"] / 1e3], marker="D", ms=8, color=k, mec="white", mew=1.6, zorder=5)
    zt = np.mean([w.tropopause(s)["z_m"] for s in S]) / 1e3; a.annotate(f"tropopause {zt:.1f} km", (-60, zt), (-32, zt + 1.4), color=INK2, fontsize=9.5, arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.8))
    a = ax[0, 1]; sp = lambda q: q.wspd_mps; sondes(a, sp, "wind_obs"); era(a, sp); a.set(title="Wind speed", xlabel="m/s", xlim=(0, 55), ylim=(0, 18))
    a = ax[0, 2]
    for s, k in zip(S, col): q = s[s.wind_obs == 1]; a.plot(q.wdir_deg, q.z_m / 1e3, ls="none", marker="o", ms=4.2, mew=0, color=k)
    a.plot(mid.wdir_deg, mid.z_m / 1e3, ls="none", marker="o", ms=3.0, mew=0, color=AQUA); a.set(title="Wind direction (blowing from)", xlabel="degrees", xlim=(0, 360), ylim=(0, 18)); a.set_xticks([0, 90, 180, 270, 360], ["N", "E", "S", "W", "N"])
    a = ax[0, 3]
    for g, k in list(zip(G, col)) + [(GE[len(E) // 2], AQUA)]: a.plot(np.clip(g.Ri, 0.05, 1e3), g.z_m / 1e3, color=k, **Lk)
    a.set(title="Richardson number across 500 m", xscale="log", xlim=(0.1, 300), ylim=(0, 18), xlabel="Ri (log scale)")
    for x, t in ((0.25, "0.25"), (1.0, "1")): a.axvline(x, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=0); a.text(x * 1.08, 17.6, t, color=INK2, fontsize=9.5, va="top")
    top = 3.0
    a = ax[1, 0]; th = lambda q: q.theta_K; sondes(a, th, "T_obs", False); era(a, th); lo = [np.nanmin(s.theta_K[s.z_m < 3000]) for s in S + [mid]]; hi = [np.nanmax(s.theta_K[s.z_m < 3000]) for s in S + [mid]]
    a.set(title="Potential temperature, lowest 3 km", xlabel="K", ylabel="Height above sea level (km)", ylim=(0, top), xlim=(min(lo) - 1.5, max(hi) + 1.5))
    b = ax[1, 1]; sondes(b, sp, "wind_obs", False); era(b, sp); m = max(np.nanmax(s.wspd_mps[s.z_m < 3000]) for s in S + [mid]); b.set(title="Wind speed, lowest 3 km", xlabel="m/s", ylim=(0, top), xlim=(0, m * 1.08))
    for q in (a, b): q.axhline(zs / 1e3, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=0); left = q is a and night == "20240313"; q.text(q.get_xlim()[0 if left else 1], zs / 1e3 + 0.03, f" site {zs:.0f} m ", color=INK2, fontsize=9.5, ha="left" if left else "right", va="bottom")
    # hourly evolution at the site: one hue (ERA5), light to dark, named at the line ends
    t0, t1 = pd.Timestamp(c["stamps"][0][:8]) + pd.Timedelta("12h"), pd.Timestamp(c["stamps"][1][:8]) + pd.Timedelta("1h"); hh = lambda t: (pd.DatetimeIndex(t) - t0.normalize()).total_seconds() / 3600; q = e.loc[t0:t1]; shade = ("#4fc9ae", "#00997a", "#005c4a")
    a = ax[1, 2]; a.fill_between(hh(q.index), q.wspd_10m_lo, q.wspd_10m_hi, color=shade[0], alpha=0.25, lw=0); ends = []
    for y, k, n in ((q.wspd_10m, shade[0], "10 m"), (q.wspd_100m, shade[1], "100 m"), (q.gust_10m, shade[2], "gust")): a.plot(hh(q.index), y, color=k, **Lk); ends.append([float(y.iloc[-1]), n])
    o = obs[(obs.time >= t0) & (obs.time <= t1)]; a.plot(hh(o.time), o.wspd_mps, ls="none", marker="o", ms=5.5, color="#8a8a8a", mec="white", mew=0.8, zorder=2)
    a.set(title="Surface wind: ERA5 at the site, stations", ylabel="m/s", xlabel="Hour UTC", xlim=(12, 25), ylim=(0, max(9.0, q.gust_10m.max() * 1.25)))
    P = w.load_era5_profile(site, night, None, "pl"); hp = np.sort(P.time.unique()); b = ax[1, 3]; ends2 = []
    for z, k in ((1000, shade[0]), (1500, shade[1]), (3000, shade[2])): y = [np.hypot(*(w._curves(P[P.time == h])[u](z) for u in "uv")) for h in hp]; b.plot(hh(hp), y, color=k, **Lk); ends2.append([float(y[-1]), f"{z / 1000:g} km"])
    ymax = max(6.0, max(max(l.get_ydata()) for l in b.lines) * 1.25); b.set(title="Wind over the site by height, ERA5", ylabel="m/s", xlabel="Hour UTC", xlim=(12, 25), ylim=(0, ymax))
    for q2, en in ((a, ends), (b, ends2)):
        q2.set_xticks([12, 15, 18, 21, 24], ["12", "15", "18", "21", "00"]); y1 = q2.get_ylim()[1]; en.sort(); gap = 0.045 * y1
        for i in range(1, len(en)): en[i][0] = max(en[i][0], en[i - 1][0] + gap)
        for y, n in en: q2.annotate(n, (25, y), (4, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK2, annotation_clip=False)
        for key in c["images"]:
            t = pd.Timestamp(w.EXPOSURES[key][0]); x = float(hh([t])[0]); q2.axvline(x, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=0); q2.text(x - 0.12, y1 * 0.985, key, rotation=90, ha="right", va="top", fontsize=9.5, color=INK2)
    H = [plt.Line2D([], [], color=k, lw=2.2, marker="o", ms=4) for k in col] + [plt.Line2D([], [], color=AQUA, lw=2.2), plt.Line2D([], [], color="#b5b5b5", lw=1.2), plt.Line2D([], [], color="#8a8a8a", marker="o", ls="none", ms=6)]
    dk = [km((x.lat, x.lon), w.SITES[site][:2]) for x in obs.drop_duplicates("station").itertuples()]
    f = lambda s: f"{s[8:]} UTC {int(s[6:8])} {'Dec' if s[4:6] == '12' else 'Mar'}"; hr = ", ".join(str(h)[11:13] for h in hrs)
    fig.legend(H, [f"Beijing sonde {f(c['stamps'][0])}", f"Beijing sonde {f(c['stamps'][1])}", f"ERA5 at the site, {hr} UTC" + (" (line: middle hour, band: range)" if len(hrs) > 1 else ""), "Chifeng sondes, same hours", f"Station reports, {min(dk):.0f}-{max(dk):.0f} km away"], loc="upper left", bbox_to_anchor=(0.043, 0.947), ncol=5, fontsize=10.5, handlelength=1.8, columnspacing=1.6)
    name = {"20131213": "Night of 13/14 December 2013, meteor images, site near Jinshanling (assumed)", "20240313": "Night of 13/14 March 2024, satellite frame, Baihuashan"}[night]
    fig.text(0.05, 0.965, name, fontsize=15, fontweight="bold", color=INK); fig.savefig(HERE / f"weather_{night}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    summary()
    for n in NIGHTS: figure(n)
