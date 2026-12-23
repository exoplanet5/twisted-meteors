#!/usr/bin/env python
"""
satellite.py - the two satellite trails (T1, T2) in the 300 s frame of NGC 4151

Usage:   ~/.venvs/astro313/bin/python -I satellite.py STEP [STEP ...]      (or "all")
Steps:   astrom gain extract ident stack series spectra ring stars lsf aoa mc wind slow resolved aperture figures summary
Each step stores its result in CACHE; "summary" writes satellite_summary.json, "figures" the PNGs.

Inputs (read only)
  P/satellite_trails_fits/*.fit            raw frame, master bias, master flat
  S/data/sat_sub.npy, sat_sub.wcs          calibrated and sky-subtracted frame, start solution for the astrometry
  S/data/leo_3le.txt, sl_3le.txt, heo_gp.json   Space-Track element sets around the date
  S/M5/dl_gaia/gaia_esa.csv                Gaia DR3 stars, 1.4 deg around RA 182.5638 Dec +39.6047, G<20.6 (ESA archive TAP)
  S/M5/dl_sounding/w_*.html                Beijing radiosonde (54511), 2024-03-13 12 UTC and 2024-03-14 00 UTC (Univ. Wyoming)
Conventions
  pixels are 0-based numpy (x = column, y = row). s runs along the trail, w across it.
  unit vector along the trail u, across n = (-u_y, u_x) in array coordinates; positive offset = +n (position angle 121 deg, SE).
  time t is counted from the header DATE-OBS (2024-03-13 21:02:59 UTC) unless it is called t_exp (from the shutter opening).
"""
import sys, os, re, csv, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "2")
from scipy import ndimage as ndi
from scipy.optimize import least_squares, nnls, minimize
from scipy.signal import fftconvolve, butter, sosfiltfilt
from scipy.signal.windows import dpss
from scipy.special import j1, gamma, erf
from scipy.spatial import cKDTree

P = "~/atmosphere/twisted-meteor-research/"
S = "/private/tmp/claude-502/s/779143648897/scratchpad/"
D, M5 = S + "data/", S + "M5/"
OUT, CACHE = P + "analysis/satellite/", M5 + "cache/"
os.makedirs(CACHE, exist_ok=True)
W, H = 6252, 4176
RA0, DE0, R2A = 182.5638, 39.6047, 206264.806
SITE_LL = (39 + 50/60 + 13.08/3600, 115 + 34/60 + 19.22/3600, 1165.0)
TRAIL = {"T1": ((4070.3, 6.0), (1396.0, 4173.3)), "T2": ((1383.4, 869.2), (8.8, 2955.1))}      # T2 start: from the fitted leading edge
SATNUM = {"T1": 56412, "T2": 57788}
BLUE, ORANGE, AQUA, YELL, MAG, VIO, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_mem = {}


def cache(name, val=None):
    """store or load a dictionary of arrays / a json object"""
    fn = CACHE + name
    if val is not None:
        if name.endswith(".npz"): np.savez(fn, **val)
        else: json.dump(val, open(fn, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        return val
    if name.endswith(".npz"): z = np.load(fn, allow_pickle=True); return {k: z[k] for k in z.files}
    return json.load(open(fn))


def image():
    if "im" not in _mem: _mem["im"] = np.load(D + "sat_sub.npy")
    return _mem["im"]


# ---------------------------------------------------------------- astrometry
def tan_plane(ra, de):
    a, d, a0, d0 = np.radians(ra), np.radians(de), np.radians(RA0), np.radians(DE0)
    c = np.sin(d0)*np.sin(d) + np.cos(d0)*np.cos(d)*np.cos(a - a0)
    return np.cos(d)*np.sin(a - a0)/c*R2A, (np.cos(d0)*np.sin(d) - np.sin(d0)*np.cos(d)*np.cos(a - a0))/c*R2A


def untan(xi, eta):
    xi, eta, a0, d0 = np.asarray(xi)/R2A, np.asarray(eta)/R2A, np.radians(RA0), np.radians(DE0)
    q = np.cos(d0) - eta*np.sin(d0)
    return np.degrees(a0 + np.arctan2(xi, q)) % 360, np.degrees(np.arctan2(np.sin(d0) + eta*np.cos(d0), np.hypot(xi, q)))


def poly(x, y, n=3):
    u, v = np.asarray(x, float)/3126. - 1, np.asarray(y, float)/2088. - 1
    return np.stack([u**a*v**b for a in range(n + 1) for b in range(n + 1 - a)], -1)


def step_astrom():
    """cubic pixel -> tangent-plane solution on Gaia DR3; positions of all Gaia stars on the detector"""
    import sep
    from astropy.wcs import WCS
    from astropy.io import fits
    r = image().copy(order="C")
    o = sep.extract(r, 25, err=108.6, minarea=6)
    x, y = o["x"].copy(), o["y"].copy()
    wx, wy, _ = sep.winpos(r, x, y, 1.3*np.ones(len(x)))
    g = np.hypot(wx - x, wy - y) < 2; x, y = np.where(g, wx, x), np.where(g, wy, y)
    f = lambda v: float(v) if v not in ("", "null") else np.nan
    G = np.array([[f(q[k]) for k in ("ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "pmra", "pmdec")]
                  for q in csv.DictReader(open(M5 + "dl_gaia/gaia_esa.csv"))])
    dt = 2024.198 - 2016.0
    ra = G[:, 0] + np.nan_to_num(G[:, 5])*dt/3.6e6/np.cos(np.radians(G[:, 1])); de = G[:, 1] + np.nan_to_num(G[:, 6])*dt/3.6e6
    w0 = WCS(fits.getheader(D + "sat_sub.wcs")); gx, gy = w0.all_world2pix(ra, de, 0)
    br = (G[:, 2] < 17) & (gx > -20) & (gx < W + 20) & (gy > -20) & (gy < H + 20)
    d, i = cKDTree(np.c_[gx[br], gy[br]]).query(np.c_[x, y]); m = d < 5
    xi, eta = tan_plane(ra[br][i], de[br][i]); B = poly(x, y); sel = m.copy()
    for _ in range(8):
        cxi, ceta = np.linalg.lstsq(B[sel], xi[sel], rcond=None)[0], np.linalg.lstsq(B[sel], eta[sel], rcond=None)[0]
        rr = np.hypot(xi - B@cxi, eta - B@ceta); sel = m & (rr < 4*1.4826*np.median(rr[sel]))
    res = np.std((xi - B@cxi)[sel]), np.std((eta - B@ceta)[sel])
    # stars on the detector by Newton iteration
    X, Y = tan_plane(ra, de); px, py = gx.copy(), gy.copy()
    for _ in range(6):
        a, b = poly(px, py)@cxi - X, poly(px, py)@ceta - Y
        px, py = px + a/1.2568*1.0, py - b/1.2568                                   # xi decreases with x, eta grows with y
    k = np.hypot(poly(px, py)@cxi - X, poly(px, py)@ceta - Y) < .05
    cache("astrom.npz", dict(cxi=cxi, ceta=ceta, gx=px, gy=py, ok=k, ra=ra, de=de, G=G[:, 2], col=G[:, 3] - G[:, 4], resid=np.array(res), n=sel.sum()))
    print("astrometry: stars", sel.sum(), "rms residual arcsec (xi, eta)", np.round(res, 3))


def A():
    if "A" not in _mem: _mem["A"] = cache("astrom.npz")
    return _mem["A"]


def pix2tan(x, y): B = poly(x, y); return B@A()["cxi"], B@A()["ceta"]
def pix2sky(x, y): return untan(*pix2tan(x, y))
def unit(ra, de): ra, de = np.radians(ra), np.radians(de); return np.stack([np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de)], -1)


def sky2pix(ra, de):
    X, Y = tan_plane(np.asarray(ra, float), np.asarray(de, float)); x, y = 3126 - X/1.2568, 2088 + Y/1.2568
    for _ in range(12): a, b = pix2tan(x, y); x, y = x + (a - X)/1.2568, y - (b - Y)/1.2568
    return x, y


# ---------------------------------------------------------------- detector gain
def step_gain():
    """photon-transfer gain from sky pixel pairs of the single frame"""
    import sep
    from astropy.io import fits
    F = P + "satellite_trails_fits/"
    b = fits.getdata(F + "MASTER_bias_-20C_bin1_20240306.fit").astype(np.float32); f = fits.getdata(F + "MASTER_flat_-20C_bin1_20240308.fit").astype(np.float32) - b
    l = fits.getdata(F + "NGC4151_2024-03-14_300sec_0117.fit").astype(np.float32) - b; fl = f/np.median(f)
    m = ndi.binary_dilation(sep.extract(image().copy(order="C"), 2.5, err=108.6, minarea=5, segmentation_map=True)[1] > 0, iterations=5)
    dn = l/fl; dx = (dn[:, 1:] - dn[:, :-1])/np.sqrt(1/fl[:, 1:] + 1/fl[:, :-1]); ok = ~(m[:, 1:] | m[:, :-1]); B = 58; lev, var = [], []
    for i in range(H//B):
        for j in range(W//B):
            s = (slice(i*B, (i + 1)*B), slice(j*B, (j + 1)*B)); k = ok[s]; q = dx[s][k[:, :dx[s].shape[1]]]
            if len(q) < 1500: continue
            p = np.percentile(q, [15.865, 84.135]); lev.append(np.median(l[s][~m[s]])); var.append(((p[1] - p[0])/2)**2*np.median(fl[s]))
    lev, var = np.array(lev), np.array(var); g = [float(np.median(lev/(var - (rn/.33)**2))) for rn in (0, 1.5, 3.5)]
    cache("gain.json", dict(gain_e_per_adu=round(g[1], 4), gain_for_read_noise_0_1p5_3p5=g, ptc_slope_gain=float(1/np.polyfit(lev, var, 1)[0]), sky_level_adu=float(np.median(lev)), sky_rms_adu=float(np.sqrt(np.median(var))), cells=len(lev),
                           flat_corner_over_centre=float(np.median(fl[:200, :200])/np.median(fl[H//2-100:H//2+100, W//2-100:W//2+100]))))
    print("gain", g, "slope gain", 1/np.polyfit(lev, var, 1)[0])


GAIN = .333


# ---------------------------------------------------------------- stars as contaminants
def star_flux_adu(G, col):
    """ADU in 300 s from Gaia photometry (colour term fitted in step_aperture)"""
    c = np.where(np.isfinite(col), col, 1.2); return 10**(-.4*(G + .422*(np.clip(c, .3, 2.5) - .8) - 21.633))*300/GAIN


def radial_profile():
    """empirical star profile per unit flux; core from stars of G 12.8-14.5, halo from the brightest stars"""
    r, a = image(), A(); gx, gy, G = a["gx"], a["gy"], a["G"]; T = cKDTree(np.c_[gx, gy][G < 18]); e = np.r_[np.arange(0, 11, 1.), np.arange(11, 41, 3.), np.arange(41, 100, 6.)]
    def one(i, R):
        x, y = int(round(gx[i])), int(round(gy[i])); c = r[y-R:y+R+1, x-R:x+R+1].astype(float); Y, X = np.mgrid[-R:R+1, -R:R+1]; d = np.hypot(X - (gx[i] - x), Y - (gy[i] - y))
        return np.array([np.median(c[(d >= p) & (d < q)]) for p, q in zip(e[:-1], e[1:]) if q <= R]), c, d
    ins = lambda R: (gx > R + 2) & (gx < W - R - 2) & (gy > R + 2) & (gy < H - R - 2); core, halo = [], []
    for i in np.where((G > 12.8) & (G < 14.5) & ins(42))[0]:
        if len(T.query_ball_point((gx[i], gy[i]), 35)) > 1: continue
        p, c, d = one(i, 41)
        if c.max() < 50000: core.append(p/c[d < 8].sum())
    fl = star_flux_adu(G, a["col"])
    for i in np.where((G < 9.6) & ins(97))[0]: p, c, d = one(i, 95); halo.append(p/fl[i])
    core, halo = np.median(core, 0), np.median(halo, 0); n = len(halo); mid = .5*(e[1:] + e[:-1])[:n]; pr = halo.copy(); pr[:12] = core[:12]
    return mid, np.clip(np.minimum.accumulate(np.clip(pr, 0, None)), 0, None)


def star_model(X, Y, rc, rp):
    a = A(); G, gx, gy, ok = a["G"], a["gx"], a["gy"], a["ok"]; fl = star_flux_adu(G, a["col"]); T = cKDTree(np.c_[X, Y])
    c, near, sat = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X), bool)
    for i in np.where(ok & (G < 20.4) & (gx > X.min() - 95) & (gx < X.max() + 95) & (gy > Y.min() - 95) & (gy < Y.max() + 95))[0]:
        rad = np.clip(np.interp(-3., -rp*fl[i], rc, left=0, right=92), 3, 92); j = np.array(T.query_ball_point((gx[i], gy[i]), rad), int)
        if len(j) == 0: continue
        d = np.hypot(X[j] - gx[i], Y[j] - gy[i]); m = fl[i]*np.interp(d, rc, rp, right=0); c[j] += m; near[j] += np.where(d < 10, m, 0); sat[j] |= m > 25000
    return c, near, sat


# ---------------------------------------------------------------- trail extraction
def extract_trail(p0, p1, a0, beta, hw=18., half=9.5, s_from=0.):
    """fit a Moffat line profile (free flux, centre, width) to the pixels of every 1 px step along the trail; every pixel is used once"""
    r = image(); p0, p1 = np.array(p0, float), np.array(p1, float); L = np.hypot(*(p1 - p0)); u = (p1 - p0)/L; n = np.array([-u[1], u[0]])
    X, Y = [], []
    for y in range(max(0, int(min(p0[1], p1[1]) - 30)), min(H, int(max(p0[1], p1[1]) + 31))):
        xc = p0[0] + (y - p0[1])/u[1]*u[0]; d = 32/abs(u[1]); a, b = max(0, int(xc - d)), min(W, int(xc + d) + 1)
        if b > a: X.append(np.arange(a, b)); Y.append(np.full(b - a, y))
    X, Y = np.concatenate(X), np.concatenate(Y); s = (X - p0[0])*u[0] + (Y - p0[1])*u[1]; w = (X - p0[0])*n[0] + (Y - p0[1])*n[1]
    k = (abs(w) <= hw) & (s > -12) & (s < L + 12); X, Y, s, w = X[k], Y[k], s[k], w[k]
    rc, rp = radial_profile(); c, near, sat = star_model(X, Y, rc, rp); I = r[Y, X].astype(float) - c
    nb = int(np.floor(L)) + 1; k = np.floor(s).astype(int); ok = (k >= 0) & (k < nb); grid = np.arange(nb) + .5
    q = (abs(w) > 9) & (c < 30); sky = 1.4826*np.array([np.median(abs(I[q & (abs(s - g) < 90)])) for g in grid[::100]]); sky = np.interp(s, grid[::100], sky)
    V = sky**2 + c/GAIN + (.12*near)**2 + (.04*(c - near))**2 + np.where(sat, 1e12, 0)
    # centre line: iterated weighted centroid in 5 px
    cen = np.zeros(nb)
    def centre(cen, I, it=14):
        for _ in range(it):
            d = w - np.interp(s, grid, cen); g = np.exp(-.5*(d/2.2)**2); gw = g*sky**2/V
            num, den = [ndi.uniform_filter1d(np.bincount(k[ok], v[ok], nb), 5) for v in (I*gw*d, I*gw)]; fr = np.bincount(k[ok], gw[ok], nb)/np.maximum(np.bincount(k[ok], g[ok], nb), 1e-9)
            st = np.where((den > 0) & (fr > .5), 1.6*num/np.where(den > 0, den, 1), np.nan); b = np.isfinite(st)
            cen = cen + np.where(b, np.clip(np.nan_to_num(st), -1.5, 1.5), 0); cen = ndi.median_filter(np.interp(grid, grid[b], cen[b]), 5)
        return cen
    cen = centre(cen, I)
    # local linear background from the wings of the strip
    d = w - np.interp(s, grid, cen); ng = np.arange(0, nb + 1, 6.); b0, b1 = np.zeros(len(ng)), np.zeros(len(ng)); wing = (abs(d) > 7) & (abs(d) < 15.5) & (V < 1e6); od = np.argsort(s); so = s[od]
    for j, g in enumerate(ng):
        a, b = np.searchsorted(so, [g - 14, g + 14]); i = od[a:b]; i = i[wing[i]]
        if len(i) < 60: b0[j] = b1[j] = np.nan; continue
        for _ in range(2): wt = 1/V[i]; M = np.c_[np.ones(len(i)), d[i]]; z = np.linalg.solve((M*wt[:, None]).T@M, (M*wt[:, None]).T@I[i]); rs = I[i] - M@z; i = i[abs(rs) < 4*np.sqrt(V[i])]
        b0[j], b1[j] = z
    f = np.isfinite(b0); b0, b1 = [ndi.gaussian_filter1d(np.interp(ng, ng[f], v[f]), 1.) for v in (b0, b1)]; I = I - np.interp(s, ng, b0) - np.interp(s, ng, b1)*d
    cen = centre(cen, I, 6); d = w - np.interp(s, grid, cen)
    use = ok & (abs(d) <= half); ki = k[use]; od = np.argsort(ki, kind="stable"); ki = ki[od]; cnt = np.bincount(ki, minlength=nb); pos = np.arange(len(ki)) - np.repeat(np.r_[0, np.cumsum(cnt)[:-1]], cnt)
    def pad(v): a = np.zeros((nb, cnt.max())); a[ki, pos] = v[use][od]; return a
    PI, Pw, Pv, Pn = pad(I), pad(w), pad(V), pad(near); good = Pv > 0; kn = gamma(beta)/(np.sqrt(np.pi)*gamma(beta - .5))
    F0 = np.median(np.bincount(ki, (I*(abs(d) < 4))[use][od], nb)); F, cc, la = np.full(nb, F0), cen.copy(), np.full(nb, np.log(a0)); la0, PR = np.log(a0), 1/.35**2
    prof = lambda cc, la: (lambda a, z: (kn/a*(1 + z*z)**-beta, z, 1 + z*z, a))(np.exp(la)[:, None], (Pw - cc[:, None])/np.exp(la)[:, None])
    for it in range(30):
        e, z, q, a = prof(cc, la); m = F[:, None]*e; v = np.where(Pv > 0, Pv + np.clip(m, 0, None)/GAIN, 1); wt = np.where(good, 1/v, 0); res = PI - m
        if it in (10, 18): good = (Pv > 0) & (abs(res) < 5*np.sqrt(v))
        J = np.stack([e, m*2*beta*z/q/a, m*(2*beta*z*z/q - 1)], -1); N = np.einsum("bpi,bp,bpj->bij", J, wt, J); g = np.einsum("bpi,bp,bp->bi", J, wt, res)
        N[:, 2, 2] += PR; g[:, 2] -= (la - la0)*PR; N[:, 1, 1] += 1/9.; g[:, 1] -= (cc - cen)/9.; N[:, 0, 0] += 1e-9
        dl = np.linalg.solve(N, g[..., None])[..., 0]; F = np.clip(F + np.clip(dl[:, 0], -3000, 3000), 50, None); cc = cc + np.clip(dl[:, 1], -.7, .7); la = np.clip(la + np.clip(dl[:, 2], -.3, .3), la0 - 1.2, la0 + 1.2)
    C = np.linalg.inv(N); e, z, q, a = prof(cc, la); m = F[:, None]*e; v = np.where(Pv > 0, Pv + np.clip(m, 0, None)/GAIN, 1); chi = np.where(good, (PI - m)**2/v, 0).sum(1)/np.maximum(good.sum(1) - 3, 1)
    core = (abs(Pw - cc[:, None]) < 1.6*a0) & (Pv > 0); infl = np.where(core, Pv, 0).sum(1)/np.maximum(core.sum(1), 1)/np.interp(grid, s[np.argsort(s)], sky[np.argsort(s)])**2; rej = ((~good) & core).sum(1); cont = (Pn*core).sum(1)/F
    fw = 2*np.exp(la)*np.sqrt(2**(1/beta) - 1); eF, ec, ew = np.sqrt(C[:, 0, 0]), np.sqrt(C[:, 1, 1]), fw*np.sqrt(C[:, 2, 2])
    ok = (infl < 1.6) & (cont < .10) & (rej < 2); mF, mw = np.median(F[ok]), np.median(fw[ok]); ok &= (F < 1.6*mF) & (F > .45*mF) & (fw < 1.7*mw) & (ec < 2.5*np.median(ec[ok])); ok &= ~ndi.binary_dilation(~ok, iterations=1) | False
    # an unflagged point that jumps by more than 6 sigma from both neighbours' median is a blend that Gaia does not list
    md = ndi.median_filter(cc, 9); ok &= abs(cc - md) < np.maximum(6*ec, .6)
    return dict(grid=grid, F=F, eF=eF, c=cc, ec=ec, fwhm=fw, efw=ew, chi=chi, ok=ok, cont=cont, infl=infl, rej=rej, L=L, u=u, n=n, p0=p0, p1=p1, s=s, w=w, I=I, V=V, near=near, cen=cen, sky=np.median(sky), beta=beta)


def step_extract():
    for name, a0, beta in (("T1", 2.2, 2.9), ("T2", 7.5, 8.0)):
        o = extract_trail(*TRAIL[name], a0, beta); o["ok"][slice(0, 6) if name == "T2" else slice(-6, None)] = False; cache(name + "_ext.npz", o); g = o["ok"]      # leading edge of T2, truncated last bins of T1
        hf = np.diff(o["c"], 2)[g[2:] & g[1:-1] & g[:-2]]/np.sqrt(6)
        print(f"{name}: bins {len(g)} usable {g.sum()}  flux {np.median(o['F'][g]):.0f} ADU/px  FWHM {np.median(o['fwhm'][g]):.3f} px  centroid error {np.median(o['ec'][g]):.3f} px (second-difference scatter {1.4826*np.median(abs(hf)):.3f})  flux error {np.median(o['eF'][g]):.0f}  chi2/dof {np.median(o['chi'][g]):.2f}")


# ---------------------------------------------------------------- satellites
def sky_tools():
    if "sky" not in _mem:
        from skyfield.api import load, wgs84
        from skyfield.sgp4lib import TEME
        from sgp4.api import jday
        ts = load.timescale(builtin=True); jd, fr = jday(2024, 3, 13, 21, 2, 59.0)
        _mem["sky"] = (ts, wgs84.latlon(*SITE_LL[:2], SITE_LL[2]), TEME, jd, fr)
    return _mem["sky"]


V_EARTH = np.array([-3.86903451, -27.27438266, -11.82437011])           # km/s, barycentric, for the annual aberration of the satellite relative to catalogue stars


def track(sat, sc):
    """astrometric direction (comparable with catalogue star positions), range and geocentric position at sc seconds from DATE-OBS"""
    ts, site, TEME, jd, fr = sky_tools(); sc = np.asarray(sc, float); e, r, v = sat.sgp4_array(np.full(len(sc), jd), fr + sc/86400)
    T = ts.utc(2024, 3, 13, 21, 2, 59 + sc); R = np.moveaxis(TEME.rotation_at(T), -1, 0); g, gv = np.einsum("tji,tj->ti", R, r), np.einsum("tji,tj->ti", R, v)
    p = g - site.at(T).position.km.T; tau = np.linalg.norm(p, axis=1)/299792.458; p = p - (gv + V_EARTH[None])*tau[:, None]; d = np.linalg.norm(p, axis=1); return p/d[:, None], d, g


def element_sets():
    """all element sets: {number: [(epoch offset in days from DATE-OBS, Satrec, name, line1, line2), ...]} sorted by |offset|"""
    from sgp4.api import Satrec
    _, _, _, jd, fr = sky_tools(); E = {}
    def add(a, b, n):
        if not (a.startswith("1 ") and b.startswith("2 ")): return
        try: s = Satrec.twoline2rv(a, b)
        except Exception: return
        E.setdefault(s.satnum, {})[round(s.jdsatepoch + s.jdsatepochF, 6)] = (s.jdsatepoch - jd + s.jdsatepochF - fr, s, n, a, b)
    for fn in ("leo_3le.txt", "sl_3le.txt"):
        L = [l.rstrip("\n") for l in open(D + fn)]
        for i in range(0, len(L) - 2, 3): add(L[i+1], L[i+2], L[i][2:])
    for q in json.load(open(D + "heo_gp.json")):
        if q.get("TLE_LINE1"): add(q["TLE_LINE1"], q["TLE_LINE2"], q["OBJECT_NAME"])
    return {k: sorted(v.values(), key=lambda t: abs(t[0])) for k, v in E.items()}


def trail_frame(name, p0=None, p1=None):
    a, b = [unit(*pix2sky(*p)) for p in (TRAIL[name] if p0 is None else (p0, p1))]; pole = np.cross(a, b); pole /= np.linalg.norm(pole); mid = a + b; return a, b, pole, mid/np.linalg.norm(mid)


def step_ident():
    from sgp4.api import SatrecArray
    ts, site, TEME, jd, fr = sky_tools(); E = element_sets(); keys = list(E); arr = SatrecArray([E[k][0][1] for k in keys]); t0 = time.time(); print("objects", len(keys))
    FR = {n: trail_frame(n) for n in TRAIL}; near, field = {n: {} for n in TRAIL}, {}; c0 = unit(RA0, DE0)
    sec = np.arange(-900, 1201, 1.5)
    for q in range(0, len(sec), 60):
        sc = sec[q:q+60]; T = ts.utc(2024, 3, 13, 21, 2, 59 + sc); R = np.moveaxis(TEME.rotation_at(T), -1, 0); ob = site.at(T).position.km.T; e, r, v = arr.sgp4(np.full(len(sc), jd), fr + sc/86400)
        p = np.einsum("tji,stj->sti", R, r) - ob[None]; d = np.linalg.norm(p, axis=2)
        for n in FR:
            for i, j in zip(*np.where((e == 0) & (p@FR[n][3] > np.cos(np.radians(4.))*d))): near[n].setdefault(keys[i], []).append(sc[j])
        for i, j in zip(*np.where((e == 0) & (p@c0 > np.cos(np.radians(1.7))*d))): field.setdefault(keys[i], []).append(sc[j])
    rows = []
    for n in FR:
        a, b, pole, mid = FR[n]; al = np.cross(pole, mid)
        for k, tl in near[n].items():
            for grp in np.split(np.array(tl), np.where(np.diff(tl) > 15)[0] + 1):
                tc = np.linspace(grp[0] - 2, grp[-1] + 2, 1201); u, d, _ = track(E[k][0][1], tc); j = int(np.clip((u@mid).argmax(), 1, len(tc) - 2)); du = (u[j+1] - u[j-1])/(tc[j+1] - tc[j-1])
                rows.append(dict(trail=n, norad=int(k), name=E[k][0][2], epoch_h=round(E[k][0][0]*24, 1), t_mid_s=round(float(tc[j]), 2), xtrack_deg=round(float(np.degrees(np.arcsin(u[j]@pole))), 4),
                                 dPA_deg=round(float(np.degrees(np.arctan2(du@pole, abs(du@al)))), 3), direction=int(np.sign(du@al)), speed_as_s=round(float(np.linalg.norm(du)*R2A), 1), range_km=round(float(d[j]), 1)))
    good = [x for x in rows if abs(x["xtrack_deg"]) < 1 and abs(x["dPA_deg"]) < 4]
    for x in sorted(good, key=lambda x: (x["trail"], abs(x["xtrack_deg"]) + abs(x["dPA_deg"])/4)): print("  ", x)
    # every element set of the three candidates
    fine = []
    for k, n, tm in ((56412, "T1", -100.7), (57788, "T2", -299.8), (57778, "T2", .9)):
        a, b, pole, mid = FR[n]
        for ep, s, nm, l1, l2 in sorted(E[k], key=lambda t: t[0]):
            if (k == 57778 and abs(ep) > 1): continue
            tc = tm + np.arange(-6, 6.001, .01); u, d, _ = track(s, tc); ja, jb = (u@a).argmax(), (u@b).argmax()
            fine.append(dict(trail=n, norad=k, name=nm, epoch_days=round(ep, 3), t_start=round(float(tc[ja]), 2), t_end=round(float(tc[jb]), 2), xtrack_start_as=round(float(np.degrees(np.arcsin(u[ja]@pole))*3600), 1), xtrack_end_as=round(float(np.degrees(np.arcsin(u[jb]@pole))*3600), 1), range_km=round(float(d[(ja + jb)//2]), 1)))
    # passes through the frame in either exposure window
    infr = []
    for k, tl in field.items():
        for grp in np.split(np.array(tl), np.where(np.diff(tl) > 15)[0] + 1):
            tc = np.linspace(grp[0] - 2, grp[-1] + 2, 4001); u, d, _ = track(E[k][0][1], tc); x, y = sky2pix(np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360, np.degrees(np.arcsin(u[:, 2]))); m = (x > 0) & (x < W - 1) & (y > 0) & (y < H - 1) & (tc > -320) & (tc < 320)
            if not m.any(): continue
            w = np.linalg.norm(np.diff(u, axis=0), axis=1).mean()/(tc[1] - tc[0])*R2A
            infr.append(dict(norad=int(k), name=E[k][0][2], t_in=round(float(tc[m][0]), 2), t_out=round(float(tc[m][-1]), 2), speed_as_s=round(float(w), 1), range_km=round(float(d[m].mean())), p_in=[round(float(x[m][0]), 1), round(float(y[m][0]), 1)], p_out=[round(float(x[m][-1]), 1), round(float(y[m][-1]), 1)]))
    infr.sort(key=lambda z: z["t_in"])
    for z in infr: print("  in frame", z)
    st = {n: {q: float(np.median([f[q] for f in fine if f["norad"] == SATNUM[n]])) for q in ("t_start", "t_end")} for n in TRAIL}
    tles = {str(k): [E[k][0][2], E[k][0][3], E[k][0][4]] for k in (56412, 57788, 57778, 22275)}
    cache("ident.json", dict(objects=len(keys), passes_within_4deg=len(rows), candidates=good, fine=fine, in_frame=infr, times=st, tle_used=tles)); print("times", st, "elapsed", round(time.time() - t0, 1))


def _sat(num):
    from sgp4.api import Satrec
    n, a, b = cache("ident.json")["tle_used"][str(num)]; return Satrec.twoline2rv(a, b)


def step_stack():
    """add up the image along every track predicted for the header window and for the shifted window"""
    r = image(); a = A(); rc, rp = radial_profile(); fl = star_flux_adu(a["G"], a["col"]); mask = np.zeros((H, W), bool)
    for x, y, f, g in zip(a["gx"], a["gy"], fl, a["G"]):
        if -60 < x < W + 60 and -60 < y < H + 60 and g < 20:
            rad = np.interp(-15., -rp*f, rc, left=0, right=92)
            if rad <= 0: continue
            rad = max(rad, 2.5); y0, y1, x0, x1 = max(0, int(y - rad)), min(H, int(y + rad) + 2), max(0, int(x - rad)), min(W, int(x + rad) + 2)
            if y1 > y0 and x1 > x0: Y, X = np.ogrid[y0:y1, x0:x1]; mask[y0:y1, x0:x1] |= (X - x)**2 + (Y - y)**2 <= rad**2
    yy, xx = np.ogrid[0:H, 0:W]
    for n in TRAIL:
        p, q = np.array(TRAIL[n][0]), np.array(TRAIL[n][1]); u = (q - p)/np.hypot(*(q - p)); mask |= (abs(-(xx - p[0])*u[1] + (yy - p[1])*u[0]) < 22) & ((xx - p[0])*u[0] + (yy - p[1])*u[1] > -20)
    im = np.where(mask | (abs(r) > 5*108.6), np.nan, r); out = []; E = element_sets(); idj = cache("ident.json"); prof = {}
    import skyfield.api as sf
    eph = sf.load(os.path.expanduser("~/JPLDE/de440s.bsp")); ts = sky_tools()[0]
    for z in idj["in_frame"]:
        k = z["norad"]; tc = np.linspace(z["t_in"], z["t_out"], 3001); u, dist, g = track(E[k][0][1], tc); x, y = sky2pix(np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360, np.degrees(np.arcsin(u[:, 2])))
        ss = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]; g1 = np.arange(0, ss[-1], 1.); X, Y = np.interp(g1, ss, x), np.interp(g1, ss, y); tx, ty = np.gradient(X), np.gradient(Y); q = np.hypot(tx, ty); nx, ny = -ty/q, tx/q
        off = np.arange(-260, 261, 1.); I = np.array([ndi.map_coordinates(im, [Y + o*ny, X + o*nx], order=0, cval=np.nan) for o in off]); sc = np.arange(len(g1)) - len(g1)/2; best = (0,); keep = None
        for rot in np.arange(-.03, .0301, .0015 if len(g1) > 1500 else .003):
            sh = np.round(rot*sc).astype(int); J = np.full_like(I, np.nan)
            for v in np.unique(sh): J[:, sh == v] = np.roll(I[:, sh == v], -v, axis=0)
            m = np.nanmean(J, 1); m = np.where(np.isfinite(J).sum(1) > .3*len(g1), m, np.nan); m = m - ndi.median_filter(np.nan_to_num(m), 41)
            if abs(rot) < 1e-9: keep = m
            for sg in (1.5, 2.5, 4.):
                ker = np.exp(-.5*(np.arange(-12, 13)/sg)**2); f = ndi.convolve1d(np.nan_to_num(m), ker)/(ker**2).sum()*sg*2.5066; e = 1.4826*np.nanmedian(abs(f - np.nanmedian(f))); i = np.nanargmax(f[20:-20]) + 20
                if f[i]/e > best[0]: best = (f[i]/e, off[i], np.degrees(rot), sg, f[i], e)
        tm = tc.mean(); T = ts.utc(2024, 3, 13, 21, 2, 59 + tm); sun = eph["earth"].at(T).observe(eph["sun"]).apparent().position.km; su = sun/np.linalg.norm(sun); gm = g[len(g)//2]; al = gm@su; h = np.linalg.norm(gm - al*su) - 6378; lit = bool(al > 0 or h > 25)
        lim = 5*best[5]; ml = lambda f: 22.97 - 2.5*np.log10(f*z["speed_as_s"]/1.2573)                   # V magnitude of f ADU per px of trail
        out.append(dict(norad=k, name=z["name"], window="header 0..300 s" if z["t_out"] > .5 else "shifted -300.7..-0.7 s", t=[z["t_in"], z["t_out"]], length_px=len(g1), best_snr=round(float(best[0]), 1), best_offset_px=float(best[1]), best_rot_deg=round(float(best[2]), 2), limit_5sigma_adu_per_px=round(float(lim), 1), limit_V_mag=round(float(ml(lim)), 1), sunlit=lit, grazing_height_km=round(float(h)) if al < 0 else None, speed_as_s=z["speed_as_s"], range_km=z["range_km"], px_in=z["p_in"], px_out=z["p_out"]))
        prof[str(k)] = keep; print("  ", out[-1])
    cache("stack.json", out); cache("stack.npz", dict(off=off, **{"p" + k: v for k, v in prof.items()}))


# ---------------------------------------------------------------- centroid series on the sky and in time
def step_series():
    out = {}
    for n in TRAIL:
        o = cache(n + "_ext.npz"); g, s, c, u, nn, p0 = o["ok"], o["grid"], o["c"], o["u"], o["n"], o["p0"]; x, y = p0[0] + s*u[0] + c*nn[0], p0[1] + s*u[1] + c*nn[1]; xi, eta = pix2tan(x, y)
        t0, t1 = cache("ident.json")["times"][n]["t_start"], cache("ident.json")["times"][n]["t_end"]; tc = np.arange(t0 - 1.5, t1 + 1.5, .01); uu, dd, _ = track(_sat(SATNUM[n]), tc); a, b = tan_plane(np.degrees(np.arctan2(uu[:, 1], uu[:, 0])) % 360, np.degrees(np.arcsin(uu[:, 2])))
        Q0, Q1 = np.array(pix2tan(*TRAIL[n][0])), np.array(pix2tan(*TRAIL[n][1])); U = (Q1 - Q0)/np.hypot(*(Q1 - Q0)); N = np.array([U[1], -U[0]])        # N = +n on the sky (xi grows towards -x)
        chk = np.array(pix2tan(p0[0] + nn[0], p0[1] + nn[1])) - Q0; N = N if chk@N > 0 else -N; pxs = np.hypot(*chk)
        al, ac, at, xt = [(v[0] - Q0[0])*w[0] + (v[1] - Q0[1])*w[1] for v, w in (((xi, eta), U), ((xi, eta), N), ((a, b), U), ((a, b), N))]
        d = ac - np.interp(al, at, xt); t = np.interp(al, at, tc); k = np.polyfit(al[g], d[g], 1); off = d - np.polyval(k, al); v = np.gradient(al, t)
        out.update({f"{n}_{q}": w for q, w in dict(s_px=s, s_as=al, t=t, off_px=c, off=off, err=o["ec"]*pxs, ok=g, F=o["F"], eF=o["eF"], fw=o["fwhm"], efw=o["efw"], xtrack=k[1], tilt_as_per_as=k[0], speed=(al[-1] - al[0])/(t[-1] - t[0]), v0=v[5:60].mean(), v1=v[-60:-5].mean(), range=np.interp(t, tc, dd), pxs=pxs).items()})
        # sagitta of the satellite path against a straight line
        q = np.polyfit(at[(at > 0) & (at < al[-1])], xt[(at > 0) & (at < al[-1])], 2); out[n + "_sagitta"] = q[0]*al[-1]**2/4
        print(f"{n}: speed {out[n+'_speed']:.1f} \"/s ({out[n+'_v0']:.0f} -> {out[n+'_v1']:.0f}), duration {t[-1]-t[0]:.3f} s, cross-track offset of the element set {k[1]:+.1f}\", rotation {np.degrees(k[0]):+.4f} deg, path sagitta {out[n+'_sagitta']:.2f}\", rms offset {off[g].std():.3f}\", mean error {np.sqrt(np.mean((o['ec'][g]*pxs)**2)):.3f}\"")
    cache("series.npz", out); t_open = float(np.interp(0, out["T2_s_as"], out["T2_t"], left=None) if out["T2_s_as"][0] <= 0 else out["T2_t"][0] - out["T2_s_as"][0]/out["T2_speed"])
    print("shutter opening relative to DATE-OBS:", round(t_open, 3), "s"); cache("times.json", dict(t_open=t_open))
    for n in TRAIL:
        q = {k: out[f"{n}_{k}"] for k in ("s_px", "s_as", "t", "off_px", "off", "err", "F", "eF", "fw", "ok")}
        with open(OUT + n + "_series.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow("s_px s_arcsec t_s off_px off_arcsec off_err_arcsec flux sigma_px masked flux_err".split())
            for i in range(len(q["t"])): w.writerow([f"{q['s_px'][i]:.1f}", f"{q['s_as'][i]:.3f}", f"{q['t'][i]-t_open:.6f}", f"{q['off_px'][i]:.4f}", f"{q['off'][i]:.4f}", f"{q['err'][i]:.4f}", f"{q['F'][i]:.1f}", f"{q['fw'][i]/2.35482:.4f}", int(not q["ok"][i]), f"{q['eF'][i]:.1f}"])


def ser(n):
    """series of trail n on a regular time grid (masked bins bridged linearly, then cubic spline); yn, Fn = the native 1 px samples"""
    from scipy.interpolate import CubicSpline
    if "ser" not in _mem: _mem["ser"] = cache("series.npz")
    Z = _mem["ser"]; g = Z[n + "_ok"]; t = Z[n + "_t"] - Z[n + "_t"][0]; dt = float(np.mean(np.diff(t))); tu = np.arange(0, t[-1], dt); F = Z[n + "_F"]/np.median(Z[n + "_F"][g]) - 1; yn, Fn = np.interp(t, t[g], Z[n + "_off"][g]), np.interp(t, t[g], F[g])
    return dict(t=tu, dt=dt, y=CubicSpline(t, yn)(tu), F=CubicSpline(t, Fn)(tu), yn=yn, Fn=Fn, ey=float(np.sqrt(np.mean(Z[n + "_err"][g]**2))), eF=float(np.sqrt(np.mean((Z[n + "_eF"][g]/np.median(Z[n + "_F"][g]))**2))), v=float(Z[n + "_speed"]), raw=(t[g], Z[n + "_off"][g], F[g], Z[n + "_err"][g]), frac=g.mean())


# ---------------------------------------------------------------- spectra
def mtm(v, dt, NW=3., K=5):
    n = len(v); i = np.arange(n); v = v - np.polyval(np.polyfit(i, v, 1), i); w = dpss(n, NW, K); return np.fft.rfftfreq(n, dt)[1:], (2*dt*np.mean([abs(np.fft.rfft(v*q))**2 for q in w], 0))[1:]


def lsamp(t, y, f):
    """least-squares sinusoid (amplitude, phase) at frequencies f"""
    o = []
    for q in np.atleast_1d(f): c, s = np.cos(2*np.pi*q*t), np.sin(2*np.pi*q*t); p = np.linalg.solve([[c@c, c@s], [c@s, s@s]], [y@c, y@s]); o.append((np.hypot(*p), np.degrees(np.arctan2(p[0], p[1]))))
    return np.array(o)


BANDS = ((.6, 5), (5, 8), (8, 11), (11, 15), (15, 70), (80, 200))


def floor(q, lo=350, hi=600):
    """white-noise level of offset and flux, from the native 1 px samples (no resampling)"""
    f, Py = mtm(q["yn"], q["dt"]); f, PF = mtm(q["Fn"], q["dt"]); h = (f > lo) & (f < hi); return Py[h].mean()/q["frac"], PF[h].mean()/q["frac"]


def bandrms(q, t0=0., t1=1e9, lo_hi=BANDS):
    k = (q["t"] >= t0) & (q["t"] < t1); y, F, dt = q["y"][k], q["F"][k], q["dt"]; f, Py = mtm(y, dt); f, PF = mtm(F, dt); df = f[1] - f[0]; hw = 3/(len(y)*dt); ny, nF = floor(q); a, b = [], []
    for lo, hi in lo_hi: m = (f >= lo) & (f < hi) & ~((f > 72 - hw - .3) & (f < 72 + hw + .3)); a.append(np.sqrt(max((Py[m] - ny).sum()*df, 0))); b.append(np.sqrt(max((PF[m] - nF).sum()*df, 0)))
    return np.array(a), np.array(b), ny, nF


def step_spectra():
    out = {}
    for n in TRAIL:
        q = ser(n); t, dt, y, F = q["t"], q["dt"], q["y"], q["F"]; f, Py = mtm(y, dt); f, PF = mtm(F, dt); a, b, ny, nF = bandrms(q); r = dict(duration_s=t[-1], dt_ms=dt*1e3, speed=q["v"], rms_offset=y.std(), rms_offset_noise_subtracted=np.sqrt(max(y.std()**2 - q["ey"]**2, 0)), mean_centroid_error=q["ey"], psd_noise_predicted=2*dt*q["ey"]**2, psd_noise_measured_350_600Hz=ny, flux_rms=F.std(), flux_photon_sky_noise=q["eF"], flux_noise_measured=nF, flux_noise_predicted=2*dt*q["eF"]**2, bands_hz=BANDS, offset_band_rms=a, flux_band_rms=b)
        if n == "T1": r["windows"] = {f"{u}-{w} s": dict(zip(("offset", "flux"), bandrms(q, u, w)[:2])) for u, w in ((0, 1.45), (1.5, 2.6), (2.6, 3.5))}
        # slope of the broad-band part between the narrow lines
        for nm, lo, hi in (("12_60Hz", 12, 60), ("80_200Hz", 80, 200)):
            m = (f > lo) & (f < hi) & ~((f > 29) & (f < 34)) & ~((f > 45) & (f < 51)); z = np.polyfit(np.log(f[m]), np.log(np.clip(Py[m] - ny, 1e-7, None)), 1); r["slope_" + nm] = z[0]
        # lines, on the raw unmasked points after removing motion slower than about 15 Hz
        tt, yy, ff, ee = q["raw"]; sm = lambda v: v - np.interp(tt, t, ndi.gaussian_filter1d(np.interp(t, tt, v), .010/dt)); hy, hF = sm(yy), sm(np.where(abs(ff) > .6, 0, ff)); fr = np.arange(15, 300, .05); Ay, AF = lsamp(tt, hy, fr), lsamp(tt, hF, fr); g = lambda f0: 1 - np.exp(-2*(np.pi*f0*.010)**2)
        pk = []
        for i in np.argsort(Ay[:, 0])[::-1]:
            if all(abs(fr[i] - p[0]) > 2 for p in pk): pk.append((fr[i], Ay[i, 0]/g(fr[i])))
            if len(pk) == 6: break
        fz = np.arange(70.5, 73.5, .005); z = lsamp(tt, hy, fz); f0 = fz[z[:, 0].argmax()]; zF = lsamp(tt, hF, fz); fF = fz[zF[:, 0].argmax()]; bg = np.sqrt(np.mean(Ay[(abs(fr - 72) > 3) & (abs(fr - 72) < 12), 0]**2))
        sig = np.sqrt(6)/(np.pi*t[-1])*(bg/np.sqrt(2))/z[:, 0].max()                                                       # frequency error of a sinusoid with local background amplitude bg
        r.update(line72=dict(f_hz=f0, f_err_hz=sig, amp_arcsec=z[:, 0].max(), background_amp=bg, wavenumber_cyc_per_arcsec=f0/q["v"], flux_f_hz=fF, flux_amp=zF[:, 0].max(), along_amp_arcsec=zF[:, 0].max()*q["v"]/(2*np.pi*fF)), peaks=pk)
        # polarisation of the 72 Hz motion: along-track displacement from the trail brightness, F = F0 v/(v + dx/dt)
        x = -q["v"]*np.cumsum(F - F.mean())*dt; so = butter(3, (66, 78), "band", fs=1/dt, output="sos"); a_, b_ = sosfiltfilt(so, y), sosfiltfilt(so, x); k = slice(int(.08/dt), -int(.08/dt)); C = np.cov(b_[k], a_[k]); e, V = np.linalg.eigh(C); r["line72"].update(corr_across_along=C[0, 1]/np.sqrt(C[0, 0]*C[1, 1]), axis_from_track_deg=np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180, axis_ratio=np.sqrt(e[0]/e[1]))
        out[n] = r; cache(n + "_psd.npz", dict(f=f, Py=Py, PF=PF, fr=fr, Ay=Ay[:, 0], AF=AF[:, 0], xp=x))
        print(n, {k: (np.round(v, 4) if not isinstance(v, (dict, list, tuple)) else v) for k, v in r.items() if k not in ("bands_hz",)})
    # the 72 Hz line as an independent clock: wavenumber ratio gives the speed ratio, and its drift along the trail the acceleration
    Z = cache("series.npz"); k = {}
    for n in TRAIL:
        g = Z[n + "_ok"]; s = Z[n + "_s_as"] - Z[n + "_s_as"][0]; X = s[-1]; dx = np.median(np.diff(s)); hp = Z[n + "_off"] - ndi.gaussian_filter1d(np.interp(s, s[g], Z[n + "_off"][g]), 12/dx); m = g & (abs(hp) < 1.2); s, hp = s[m], hp[m]
        pw = lambda ks, c: abs(np.exp(-1j*np.outer(ks, 2*np.pi*(s + .5*c*s*(s/X - 1))))@hp)**2; ks, cs = np.arange(.0428, .0451, .00002), np.arange(-.08, .0801, .004); R = np.array([pw(ks, c) for c in cs]); i, j = np.unravel_index(R.argmax(), R.shape)
        kf = np.arange(ks[j] - 2.4e-5, ks[j] + 2.4e-5, 1e-6); cf = np.arange(cs[i] - .008, cs[i] + .0081, .0002); Rf = np.array([pw(kf, c) for c in cf]); i2, j2 = np.unravel_index(Rf.argmax(), Rf.shape); kb = np.r_[np.arange(.036, .042, 1/X), np.arange(.047, .053, 1/X)]; B = np.mean([pw(kb, c).mean() for c in (0, cf[i2])]); ok = 2*(Rf.max() - Rf)/B < 1.
        k[n] = dict(k=kf[j2], k_err=np.ptp(kf[ok.any(0)])/2, change=cf[i2], change_err=np.ptp(cf[ok.any(1)])/2, change_from_elements=-(Z[n + "_v1"] - Z[n + "_v0"])/Z[n + "_speed"]*X/(X - 70*dx), snr_power=Rf.max()/B, snr_power_if_speed_were_constant=pw(ks, 0.).max()/B)
    k["speed_ratio_T1_T2_from_line"] = k["T2"]["k"]/k["T1"]["k"]; k["speed_ratio_err"] = k["speed_ratio_T1_T2_from_line"]*np.hypot(k["T1"]["k_err"]/k["T1"]["k"], k["T2"]["k_err"]/k["T2"]["k"]); k["speed_ratio_from_elements"] = float(Z["T1_speed"]/Z["T2_speed"]); out["clock"] = k; print("clock", k); cache("spectra.json", out)


# ---------------------------------------------------------------- ring-down of T1
def ring_model(p, tb, v, knots):
    from scipy.interpolate import BSpline
    kn = np.r_[[knots[0]]*3, knots, [knots[-1]]*3]; Bs = [BSpline.design_matrix(np.clip(tb, knots[0], knots[-1] - 1e-9), kn, 3).toarray()]; ns = Bs[0].shape[1]
    for q in p[2:]: h = (tb >= q)*np.exp(-np.clip(tb - q, 0, None)/p[1]); Bs.append(np.c_[h*np.cos(2*np.pi*p[0]*(tb - q)), h*np.sin(2*np.pi*p[0]*(tb - q))])
    M = np.hstack(Bs); c, *_ = np.linalg.lstsq(M, v, rcond=None); return M, c, ns


def step_ring():
    q = ser("T1"); t, dt = q["t"], q["dt"]; n = 5; m = len(t)//n*n; blk = lambda v: v[:m].reshape(-1, n).mean(1); tb, yb, Fb = blk(t), blk(q["y"]), blk(q["F"]); res = []
    for lab, v0 in (("offset", yb), ("flux", Fb)):
        for b in (3.0, 3.45):
            for dk in (.35, .5):
                for kicks in (1, 2):
                    k = (tb > 1.49) & (tb < b); knots = np.linspace(1.49, b, int(round((b - 1.49)/dk)) + 1); best = None
                    for f0 in (8.9, 9.3, 9.7):
                        for ta in (.5, 1.2):
                            z = least_squares(lambda p: (lambda M, c, _: M@c - v0[k])(*ring_model(p, tb[k], v0[k], knots)), np.r_[f0, ta, [1.505, 1.862][:kicks]], bounds=(np.r_[7, .1, [1.49, 1.80][:kicks]], np.r_[12, 6, [1.56, 1.93][:kicks]]), x_scale=np.r_[.1, .2, [.01]*kicks], diff_step=1e-3)
                            if best is None or z.cost < best.cost: best = z
                    M, c, ns = ring_model(best.x, tb[k], v0[k], knots); r = v0[k] - M@c; slow = M[:, :ns]@np.linalg.lstsq(M[:, :ns], v0[k], rcond=None)[0]; rho = np.array([np.corrcoef(r[:-j], r[j:])[0, 1] for j in range(1, 40)]); cut = np.argmax(rho < .05) if (rho < .05).any() else 40; infl = 1 + 2*rho[:cut].sum()
                    e = np.sqrt(np.diag(np.linalg.pinv(best.jac.T@best.jac))*r.var()*infl); f, tau = best.x[:2]
                    res.append(dict(signal=lab, t_end=b, knot_s=dk, kicks=kicks, f_hz=f, f_err=e[0], tau_s=tau, tau_err=e[1], Q=np.pi*f*tau, onset_s=best.x[2:], amp=[np.hypot(*c[ns+2*i:ns+2*i+2]) for i in range(kicks)], rms_residual=r.std(), variance_explained_beyond_slow=1 - r.var()/np.var(v0[k] - slow)))
    for z in res: print({k: (np.round(v, 3) if not isinstance(v, str) else v) for k, v in z.items()})
    o = [z for z in res if z["signal"] == "offset"]; two = [z for z in o if z["kicks"] == 2]
    # the two jolts: largest change within 8 ms, on 5-point means
    y = ndi.uniform_filter1d(q["y"], 5); L = int(round(.008/dt)); d = y[L:] - y[:-L]; js = []
    for lo, hi in ((1.45, 1.56), (1.80, 1.92)): k = (t[:-L] > lo) & (t[:-L] < hi); i = np.where(k)[0][abs(d[k]).argmax()]; js.append(dict(t_s=t[i] + .004, step_arcsec_in_8ms=d[i], s_px=(t[i] + .004)/dt))
    F = ndi.uniform_filter1d(q["F"], 3); fl = []
    for lo, hi in ((0, 1.45), (1.50, 1.60), (1.60, 1.80), (1.86, 1.96), (1.96, 2.2), (2.6, 3.5)): k = (t >= lo) & (t < hi); fl.append((lo, hi, F[k].std()))
    cache("ring.json", dict(fits=res, f_hz=np.median([z["f_hz"] for z in o]), f_spread=np.ptp([z["f_hz"] for z in o])/2, tau_s=np.median([z["tau_s"] for z in o]), tau_range=[min(z["tau_s"] - z["tau_err"] for z in o), max(z["tau_s"] + z["tau_err"] for z in o)], Q=np.median([z["Q"] for z in o]), Q_range=[min(np.pi*z["f_hz"]*(z["tau_s"] - z["tau_err"]) for z in o), max(np.pi*z["f_hz"]*(z["tau_s"] + z["tau_err"]) for z in o)],
         amp_first=np.median([z["amp"][0] for z in o]), amp_first_two_kick=np.median([z["amp"][0] for z in two]), amp_second=np.median([z["amp"][1] for z in two]), onset=np.median([z["onset_s"][0] for z in two]), onset2=np.median([z["onset_s"][1] for z in two]), jolts=js, flux_rms_windows=fl)); print("jolts", js, "\nflux rms", fl)


# ---------------------------------------------------------------- stars
def step_stars():
    r, a = image(), A(); G, gx, gy = a["G"], a["gx"], a["gy"]; T = cKDTree(np.c_[gx, gy][G < 19.5]); Q = []; Y, X = np.mgrid[-14:15, -14:15]
    for i in np.where((G > 12.2) & (G < 15.8) & (gx > 40) & (gx < W - 40) & (gy > 40) & (gy < H - 40))[0]:
        if len(T.query_ball_point((gx[i], gy[i]), 16)) > 1: continue
        xi, yi = int(round(gx[i])), int(round(gy[i])); s = r[yi-14:yi+15, xi-14:xi+15].astype(float)
        if s.max() > 48000: continue
        cx, cy, M = gx[i] - xi, gy[i] - yi, np.eye(2)*2.2
        for _ in range(80):
            K = np.linalg.inv(M); dx, dy = X - cx, Y - cy; w = np.exp(-.5*(K[0, 0]*dx*dx + 2*K[0, 1]*dx*dy + K[1, 1]*dy*dy)); z = (s*w).sum(); cx += 1.6*(s*w*dx).sum()/z; cy += 1.6*(s*w*dy).sum()/z
            M = .5*M + np.array([[(s*w*dx*dx).sum(), (s*w*dx*dy).sum()], [(s*w*dx*dy).sum(), (s*w*dy*dy).sum()]])/z
            if np.linalg.det(M) <= 0 or not np.isfinite(M).all(): break
        else: Q.append((gx[i], gy[i], G[i], M[0, 0], M[0, 1], M[1, 1], cx + xi - gx[i], cy + yi - gy[i]))
    Q = np.array(Q); ok = np.ones(len(Q), bool)
    for c in (3, 4, 5): m = np.median(Q[:, c]); ok &= abs(Q[:, c] - m) < 5*1.4826*np.median(abs(Q[:, c] - m))
    Q = Q[ok]; out = {}
    def summ(B):
        m = np.median(B[:, 3:6], 0); M = np.array([[m[0], m[1]], [m[1], m[2]]]); e, v = np.linalg.eigh(M); o = dict(n=len(B), minor_px=np.sqrt(e[0]), major_px=np.sqrt(e[1]), major_angle_deg=np.degrees(np.arctan2(v[1, 1], v[0, 1])) % 180, err_px=1.253*np.std(np.sqrt(B[:, 3]))/np.sqrt(len(B)))
        for n in TRAIL: p, q = map(np.array, TRAIL[n]); u = (q - p)/np.hypot(*(q - p)); w = np.array([-u[1], u[0]]); o[f"across_{n}"] = np.sqrt(w@M@w); o[f"along_{n}"] = np.sqrt(u@M@u)
        return o
    out["all"] = summ(Q); R = np.hypot(Q[:, 0] - W/2, Q[:, 1] - H/2)
    for lo, hi in ((0, 1300), (1300, 2300), (2300, 3800)): out[f"radius_{lo}_{hi}"] = summ(Q[(R >= lo) & (R < hi)])
    for n, lim in (("T1", 450), ("T2", 500)):
        p, q = map(np.array, TRAIL[n]); u = (q - p)/np.hypot(*(q - p)); al = (Q[:, 0] - p[0])*u[0] + (Q[:, 1] - p[1])*u[1]; out["near_" + n] = summ(Q[(abs(-(Q[:, 0] - p[0])*u[1] + (Q[:, 1] - p[1])*u[0]) < lim) & (al > -200) & (al < np.hypot(*(q - p)) + 200)])
    # direction to the zenith in the pixel frame at mid exposure
    import astropy.units as un
    from astropy.time import Time
    from astropy.utils import iers
    from astropy.coordinates import SkyCoord, EarthLocation, AltAz
    iers.conf.auto_download = False; fr = AltAz(obstime=Time("2024-03-13T21:00:28"), location=EarthLocation(lat=SITE_LL[0]*un.deg, lon=SITE_LL[1]*un.deg, height=SITE_LL[2]*un.m)); aa = SkyCoord(RA0*un.deg, DE0*un.deg).transform_to(fr); up = SkyCoord(aa.az, aa.alt + .2*un.deg, frame=fr).icrs; x1, y1 = sky2pix(RA0, DE0); x2, y2 = sky2pix(up.ra.deg, up.dec.deg); z = np.array([x2 - x1, y2 - y1]); z /= np.hypot(*z)
    out["zenith_direction_pixel_frame"] = z; an = np.radians(out["all"]["major_angle_deg"]); out["major_axis_to_vertical_deg"] = np.degrees(np.arccos(min(1, abs(z@np.array([np.cos(an), np.sin(an)]))))); out["altitude_deg"] = aa.alt.deg; out["azimuth_deg"] = aa.az.deg
    # line-spread function: project star images on the direction across each trail
    x = np.arange(-12, 12.01, .2); m_ = .5*(x[1:] + x[:-1]); lsf = {}; Yb, Xb = np.mgrid[-15:16, -15:16]
    for n in TRAIL:
        p, q = map(np.array, TRAIL[n]); u = (q - p)/np.hypot(*(q - p)); w = np.array([-u[1], u[0]]); tt, vv = [], []; T2 = cKDTree(np.c_[gx, gy][G < 19]); N = 0
        for i in np.where((G > 12.3) & (G < 15.0) & (gx > 60) & (gx < W - 60) & (gy > 60) & (gy < H - 60))[0]:
            if len(T2.query_ball_point((gx[i], gy[i]), 22)) > 1: continue
            xi, yi = int(round(gx[i])), int(round(gy[i])); c = r[yi-15:yi+16, xi-15:xi+16].astype(float)
            if c.max() > 45000: continue
            dx, dy = Xb + xi - gx[i], Yb + yi - gy[i]
            for _ in range(8): g = np.exp(-.5*(dx**2 + dy**2)/4)*c; dx = dx - 1.8*(g*dx).sum()/g.sum(); dy = dy - 1.8*(g*dy).sum()/g.sum()
            f = c[np.hypot(dx, dy) < 8].sum(); k = abs(dx*u[0] + dy*u[1]) < 9; tt.append((dx*w[0] + dy*w[1])[k]); vv.append(c[k]/f*18); N += 1
        tt, vv = np.concatenate(tt), np.concatenate(vv); j = np.digitize(tt, x) - 1; k = (j >= 0) & (j < len(m_)); q = np.bincount(j[k], vv[k], len(m_))/np.bincount(j[k], minlength=len(m_)); q -= q[abs(m_) > 10.5].mean(); lsf[n] = q/(q.sum()*.2); out["lsf_stars_" + n] = N
    cache("starmom.npz", dict(Q=Q)); cache("lsf_star.npz", dict(x=m_, T1=lsf["T1"], T2=lsf["T2"])); cache("stars.json", out)
    for k, v in out.items(): print("  ", k, {a: np.round(b, 3) for a, b in v.items()} if isinstance(v, dict) else v)


def trail_profile(n, smooth, h=.2):
    """mean transverse profile after recentring every pixel on the smoothed centroid curve (unit area)"""
    o = cache(n + "_ext.npz"); s, w, I, V, g, grid = o["s"], o["w"], o["I"], o["V"], o["ok"], o["grid"]; c = np.interp(grid, grid[g], o["c"][g]); d = w - np.interp(s, grid, ndi.gaussian_filter1d(c, smooth)); k = np.clip(np.floor(s).astype(int), 0, len(grid) - 1)
    use = g[k] & (s > 6) & (s < o["L"] - 6) & (V < 3e4) & (o["near"] < 30); v = I/ndi.median_filter(np.interp(grid, grid[g], o["F"][g]), 151)[k]; e = np.arange(-12, 12.01, h); m = .5*(e[1:] + e[:-1]); j = np.digitize(d, e) - 1; ok = use & (j >= 0) & (j < len(m)); v, j = v[ok], j[ok]
    for _ in range(3): N = np.bincount(j, minlength=len(m)); mu = np.bincount(j, v, len(m))/N; sd = np.sqrt(np.bincount(j, (v - mu[j])**2, len(m))/N); q = abs(v - mu[j]) < 4.5*sd[j]; v, j = v[q], j[q]
    N = np.bincount(j, minlength=len(m)); mu = np.bincount(j, v, len(m))/N; mu = mu - mu[abs(m) > 10.5].mean(); A_ = mu.sum()*h; return m, mu/A_, sd/np.sqrt(N)/A_


def fwhm_of(x, p): q = np.linspace(-9, 9, 9001); v = np.interp(q, x, p); h = q[v > .5*np.sort(p)[-3:].mean()]; return h.max() - h.min()
def gsig(x, p, hw=6): k = abs(x) < hw; z = least_squares(lambda a: a[0]*np.exp(-.5*((x[k] - a[1])/a[2])**2) - p[k], [p.max(), 0, 1.5]); return abs(z.x[2])


# ---------------------------------------------------------------- seeing from the line-spread functions
LAM = 550e-9
_lams = np.linspace(420e-9, 680e-9, 9); _wl = np.interp(_lams*1e9, [420, 500, 550, 600, 680], [.7, 1, 1, .95, .75]); _wl /= _wl.sum()


def mtf_aperture(b, d, eps):
    """diffraction transfer function of a (centrally obstructed) circular aperture at baseline b"""
    f = lambda q: (lambda u: 2/np.pi*(np.arccos(u) - u*np.sqrt(1 - u*u)))(np.clip(q, 0, 1))
    if eps == 0: return f(b/d)
    a, h = d/2, eps*d/2; c = np.zeros_like(b); m1 = b <= a - h; m2 = (b > a - h) & (b < a + h); c[m1] = np.pi*h*h; q = b[m2]
    c[m2] = h*h*np.arccos(np.clip((q*q + h*h - a*a)/(2*q*h), -1, 1)) + a*a*np.arccos(np.clip((q*q + a*a - h*h)/(2*q*a), -1, 1)) - .5*np.sqrt(np.clip((-q + h + a)*(q + h - a)*(q - h + a)*(q + h + a), 0, None))
    return np.clip((f(b/d) + eps**2*f(b/(eps*d)) - 2*c/(np.pi*a*a))/(1 - eps**2), 0, None)


def step_lsf():
    """T1 profile = short exposure (tilt removed), stars = long exposure; Fried parameter and extra blur for several apertures"""
    x, p1, e1 = trail_profile("T1", 1.0); _, p2, e2 = trail_profile("T2", 4.0); L = cache("lsf_star.npz"); st = L["T1"]; st2 = L["T2"]; PX = 1.2573; nu = np.linspace(0, 2.2, 1500); nr = nu/PX*R2A; Cx = lambda v: np.cos(2*np.pi*np.outer(v, nu)); mt = {}
    def otf(r0, d, eps, short, sg):
        o = 0
        for l, w in zip(_lams, _wl):
            b = l*nr; k = (d, eps, l); mt.setdefault(k, mtf_aperture(b, d, eps)); e = 3.44*(b/(r0*(l/LAM)**1.2))**(5/3); o = o + w*mt[k]*np.exp(-e*(1 - np.clip(b/d, 0, 1)**(1/3)) if short else -e)
        return o*np.sinc(nu)*np.exp(-2*np.pi**2*sg**2*nu**2)
    see = lambda r0: .98*LAM/r0*R2A; k = abs(x) < 9; Mx = Cx(x[k])
    def fit(p, d, eps, short):
        z = least_squares(lambda a: (a[2]*2*np.trapezoid(Mx*otf(a[0]*.01, d, eps, short, a[1])[None], nu, axis=1) + a[3] - p[k])/(.01*p.max()), [4, .6, 1, 0], bounds=([.8, 0, .8, -.02], [40, 3, 1.2, .02])); return z.x, np.sqrt(2*z.cost/k.sum())
    out = dict(T1=dict(fwhm_px=fwhm_of(x, p1), gauss_sigma_px=gsig(x, p1)), T2=dict(fwhm_px=fwhm_of(x, p2), gauss_sigma_px=gsig(x, p2)), stars_across_T1=dict(fwhm_px=fwhm_of(x, st), gauss_sigma_px=gsig(x, st)), stars_across_T2=dict(fwhm_px=fwhm_of(x, st2), gauss_sigma_px=gsig(x, st2)), fits=[])
    g = np.geomspace(.012, .25, 60); qx = np.arange(0, 8, .01); Mq = Cx(qx)
    for d, eps in ((.08, 0), (.1, 0), (.155, 0), (.2, .42), (.279, .42)):
        a, ma = fit(p1, d, eps, True); b, mb = fit(st, d, eps, False); fw = []
        for r in g: l = 2*np.trapezoid(Mq*otf(r, d, eps, True, 0)[None], nu, axis=1); fw.append(2*qx[np.argmax(l < .5*l[0])])
        out["fits"].append(dict(D_mm=d*1e3, obstruction=eps, seeing_T1_as=see(a[0]*.01), blur_sigma_as=a[1]*PX, misfit_pct_of_peak=ma, seeing_from_stars_upper_as=see(b[0]*.01), star_misfit_pct=mb, max_seeing_T1_without_other_blur_as=float(see(np.interp(-out["T1"]["fwhm_px"], -np.array(fw), g)))))
    # displacement distribution that turns the T1 profile into the star profile
    xf = np.arange(-12, 12.01, .1); f1 = np.interp(xf, x, p1); f1[abs(xf) > 10] = 0; f1 /= f1.sum(); gg = lambda s: (lambda q: q/q.sum())(np.exp(-.5*(xf/s)**2)); kf = abs(xf) < 9; fs = np.interp(xf, x, st)
    z = least_squares(lambda a: a[1]*fftconvolve(f1, gg(a[0]), mode="same")[kf]/.1 + a[2] - fs[kf], [1., 1., 0]); gr = np.arange(-7, 7.01, .5); Am = np.stack([np.interp(xf - c, xf, f1)[kf]/.1 for c in gr], 1); c, _ = nnls(np.vstack([Am, .02*np.diff(np.eye(len(gr)), 2, axis=0)]), np.r_[fs[kf], np.zeros(len(gr) - 2)]); c /= c.sum()
    out["kernel_T1_to_stars"] = dict(gauss_sigma_px=abs(z.x[0]), gauss_sigma_as=abs(z.x[0])*PX, nnls_rms_px=np.sqrt((c*gr**2).sum() - (c*gr).sum()**2), nnls_fraction_beyond_3p5as=c[abs(gr) >= 2.8].sum(), quadrature_px=np.sqrt(out["stars_across_T1"]["gauss_sigma_px"]**2 - out["T1"]["gauss_sigma_px"]**2))
    Z = cache("series.npz")
    for n in TRAIL: y = Z[n + "_off"][Z[n + "_ok"]]/PX; h, _ = np.histogram(y - y.mean(), np.r_[gr - .25, gr[-1] + .25]); q = Am@(h/h.sum()); out[f"star_fwhm_px_if_whole_exposure_moved_like_{n}"] = fwhm_of(xf[kf], q); out[f"wander_rms_px_{n}"] = y.std()
    cache("lsf.npz", dict(x=x, T1=p1, eT1=e1, T2=p2, eT2=e2, star=st, star2=st2, kern=c, gr=gr)); cache("lsf.json", out)
    for k, v in out.items(): print("  ", k, v if not isinstance(v, dict) else {a: np.round(b, 3) for a, b in v.items()})


# ---------------------------------------------------------------- atmosphere: spectra for a line of sight that follows the satellite
ALT, AZ = np.radians(44.9), np.radians(289.5)
HL = np.array([30, 100, 250, 500, 1000, 1700, 2600, 3700, 5000, 6500, 8000, 9500, 11000, 12500, 14500, 17000, 20000.])      # m above the site
TRACKDIR = {"T1": np.array([.6147, .7887]), "T2": np.array([.6052, .7961])}                                                  # direction of motion in (azimuth, altitude)


def wind_profile():
    """wind at HL (east, north, m/s): Beijing radiosondes of 13 Mar 12 UTC (weight 1/4) and 14 Mar 00 UTC (3/4)"""
    if "wind" in _mem: return _mem["wind"]
    o = np.zeros((len(HL), 2))
    for fn, w in (("w_2024031320120000.html", .25), ("w_2024031420000000.html", .75)):
        a = np.array([[float(p[0]), float(p[1]), float(p[6]), float(p[7])] for p in (l.split() for l in re.sub(r"<[^>]*>", "", open(M5 + "dl_sounding/" + fn).read()).splitlines()) if len(p) == 11 and re.match(r"^\d+\.\d$", p[0])]); a = a[np.argsort(a[:, 1])]
        o += w*np.c_[np.interp(1165 + HL, a[:, 1], -a[:, 3]*np.sin(np.radians(a[:, 2]))), np.interp(1165 + HL, a[:, 1], -a[:, 3]*np.cos(np.radians(a[:, 2])))]
    _mem["wind"] = o; return o


def layers(seeing, fa):
    """r0^(-5/3) of every layer at 550 nm for the total and the free-atmosphere seeing (arcsec, both at the air mass of the frame); Hufnagel-Valley shape"""
    h = np.linspace(1, 25000, 25000); c = 5.94e-53*h**10*np.exp(-h/1000) + 2.7e-16*np.exp(-h/1500); e = np.r_[0, .5*(HL[1:] + HL[:-1]), 25000]; J = np.array([c[(h >= a) & (h < b)].sum() for a, b in zip(e[:-1], e[1:])]); q = lambda th: (.98*LAM/(th/R2A))**(-5/3) if th > 0 else 0.
    m = J/J.sum()*q(fa); m[:3] += np.array([.5, .3, .2])*max(q(seeing) - q(fa), 0); return m


def turb_spectra(f, m, d, eps, name, omega, L0=25.):
    """one-sided spectra: image motion across and along the track (arcsec^2/Hz), scintillation of a point source and brightness of a trail (1/Hz)"""
    ut = TRACKDIR[name]/np.hypot(*TRACKDIR[name]); nn = np.array([-ut[1], ut[0]]); z = HL/np.sin(ALT); wd = np.c_[wind_profile(), np.zeros(len(HL))]
    ea, el = np.array([np.cos(AZ), -np.sin(AZ), 0]), np.array([-np.sin(AZ)*np.sin(ALT), -np.cos(AZ)*np.sin(ALT), np.cos(ALT)]); rel = omega/R2A*z[:, None]*ut[None] - np.c_[wd@ea, wd@el]; vp, vn = rel@ut, rel@nn; V = np.hypot(vp, vn); om = omega/R2A
    x = np.r_[0, np.geomspace(1e-4, 300, 420)]; x = np.r_[-x[:0:-1], x]; out = np.zeros((4, len(f))); air = lambda q: np.where(q > 1e-9, 2*j1(np.pi*q)/np.maximum(np.pi*q, 1e-12), 1.)
    for i in np.where(m > 0)[0]:
        fx = f[:, None]/V[i]; n2 = fx**2 + x[None]**2; nu = np.sqrt(n2); T = (air(nu*d) - eps**2*air(nu*eps*d))/(1 - eps**2) if eps else air(nu*d); ph = .0229*m[i]*(n2 + 1/L0**2)**(-11/6)*T**2; a = np.pi*LAM*z[i]*n2; C, Sn = np.cos(a), np.sin(a); cs, sn = vp[i]/V[i], vn[i]/V[i]; na, nc = fx*cs - x[None]*sn, fx*sn + x[None]*cs
        # trail brightness = irradiance change minus stretching of the trail by the along-track image motion
        for j, q in enumerate(((LAM*nc*C*R2A)**2, (LAM*na*C*R2A)**2, 4*Sn**2, (2*Sn - 2*np.pi*LAM/om*na*f[:, None]*C)**2)): out[j] += 2/V[i]*np.trapezoid(ph*q, x, axis=1)
    return out


def smear(f, name):
    """power transfer of the averaging along the trail: Fourier transform of the measured T1 profile (T2: with an extra along-trail blur, sigma 1.6 px in total)"""
    L = cache("lsf.npz"); k = f/ser(name)["v"]*1.2573; x, p = L["x"], np.clip(L["T1"], 0, None); m = np.abs((p[None]*np.exp(-2j*np.pi*k[:, None]*x[None])).sum(1))/p.sum()
    if name == "T2": m = m*np.exp(-2*np.pi**2*k**2*(1.6**2 - 1.08**2))
    return m**2


def step_aoa():
    f = np.geomspace(.02, 650, 220); rows = []; k2 = [f"{a}-{b}" for a, b in BANDS]
    for n in TRAIL:
        om = ser(n)["v"]; B = smear(f, n)
        for d, eps in ((.08, 0), (.1, 0), (.155, 0), (.2, .42), (.279, .42)):
            for see, fa in ((2, .7), (2, 1.), (3, .7), (3, 1.), (3, 1.5), (4, 1.), (4, 1.5)):
                P4 = turb_spectra(f, layers(see, fa), d, eps, n, om); r0 = .98*LAM/(see/R2A); T = ser(n)["t"][-1]; g = lambda S, lo, hi, b=B: float(np.sqrt(np.trapezoid(np.where((f >= lo) & (f <= hi), S*b, 0), f)))
                rows.append(dict(trail=n, D_mm=d*1e3, obstruction=eps, seeing=see, free_atmosphere=fa, r0_cm=r0*100, tilt_rms_formula=float(np.sqrt(.18*(LAM/d)**2*(d/r0)**(5/3))*R2A), tilt_rms_L0_25m=g(P4[0], 0, 700, 1.), in_trail_rms=g(P4[0], 1/T, 700), bands={k: g(P4[0], a, b) for k, (a, b) in zip(k2, BANDS)}, flux_bands={k: g(P4[3], a, b) for k, (a, b) in zip(k2, BANDS)}, scint_point_source=g(P4[2], 0, 700, 1.), trail_brightness_3_300=g(P4[3], 3, 300)))
    # ground-layer and free-atmosphere seeing that the T2 spectra ask for (72 Hz line and the lowest frequencies left out)
    q = ser("T2"); z = cache("T2_psd.npz"); fz = z["f"]; m = ((fz > 1.5) & (fz < 69)) | ((fz > 75) & (fz < 250)); ny, nF = floor(q); fg = np.geomspace(.3, 650, 140); B = smear(fz, "T2"); fit = {}; qs = lambda th: (.98*LAM/(th/R2A))**(-5/3)
    for d, eps in ((.08, 0), (.155, 0), (.279, .42)):
        a = layers(1., 1.); a = a/a.sum(); g_ = np.zeros(len(HL)); g_[:3] = (.5, .3, .2); PA, PG = [turb_spectra(fg, w, d, eps, "T2", q["v"]) for w in (a, g_)]; J_ = lambda S: np.exp(np.interp(np.log(fz), np.log(fg), np.log(np.maximum(S, 1e-30))))*B; a0, g0, a3, g3 = J_(PA[0]), J_(PG[0]), J_(PA[3]), J_(PG[3])
        def nll(p, u): M0 = qs(np.exp(p[0]))*a0 + qs(np.exp(p[1]))*g0 + ny; M3 = qs(np.exp(p[0]))*a3 + qs(np.exp(p[1]))*g3 + nF; return 5/3*((np.log(M0) + z["Py"]/M0)[m].sum()*("o" in u) + (np.log(M3) + z["PF"]/M3)[m].sum()*("f" in u))
        for u in ("o", "f", "of"): w = minimize(nll, [0, .5], args=(u,), method="Nelder-Mead", bounds=((-3, 2), (-3, 2.3))); fa, gl = np.exp(w.x); fit[f"{d*1e3:.0f} mm {dict(o='motion', f='brightness', of='both')[u]}"] = dict(free_atmosphere=fa, ground=gl, total=(fa**(5/3) + gl**(5/3))**.6, nll=w.fun)
    cache("aoa_fit_T2.json", fit); [print("  T2 needs", k, {a: round(float(b), 2) for a, b in v.items()}) for k, v in fit.items()]
    cache("aoa.json", rows); cache("aoa_wind.json", dict(height_m=HL, wind_east_north=wind_profile()))
    for r in rows:
        if r["trail"] == "T1" and r["D_mm"] in (80, 155, 279): print({k: (np.round(v, 3) if not isinstance(v, (dict, str)) else ({a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else v)) for k, v in r.items()})


MCN = ("rms", "8-11 Hz rms (1.5-2.6 s)", "15-65 Hz rms", "80-200 Hz rms", "largest 8 ms step", "72 Hz line amplitude", "largest excursion")


def mc_stat(t, y, dt):
    y = y - np.polyval(np.polyfit(t, y, 1), t); n = len(y)
    def band(a, b, lo, hi): q = (t >= a) & (t < b); v = y[q] - np.polyval(np.polyfit(t[q], y[q], 1), t[q]); m = len(v); w = np.hanning(m); w /= np.sqrt(np.mean(w**2)); f = np.fft.rfftfreq(m, dt); p = 2*dt/m*abs(np.fft.rfft(v*w))**2; k = (f >= lo) & (f < hi); return np.sqrt(p[k].sum()*(f[1] - f[0]))
    s = ndi.uniform_filter1d(y, 5); L = int(round(.008/dt)); hp = y - ndi.uniform_filter1d(y, int(.02/dt)); E = np.exp(-2j*np.pi*np.outer(72 + np.arange(-1, 1.01, .1), t)); w = (1.5, 2.6) if t[-1] > 2.6 else (0, t[-1])
    return y.std(), band(*w, 8, 11), band(0, t[-1], 15, 65), band(0, t[-1], 80, 200), abs(s[L:] - s[:-L]).max(), 2/n*abs(E@hp).max(), abs(y).max()


def step_mc(nset=40):
    """Gaussian frozen-flow image motion with the predicted spectra, passed through the same statistics as the data"""
    rng = np.random.default_rng(7); out = {}
    for n in TRAIL:
        q = ser(n); t, dt = q["t"], q["dt"]; f0 = cache("spectra.json")[n]["line72"]["f_hz"]; hp = q["y"] - ndi.gaussian_filter1d(q["y"], .010/dt); am, ph = lsamp(t, hp, f0)[0]
        so = np.array(mc_stat(t, q["y"] - am*np.sin(2*np.pi*f0*t + np.radians(ph)), dt)); so[5] = mc_stat(t, q["y"], dt)[5]              # the persistent 72 Hz line is removed before all other statistics
        out[n] = dict(names=MCN, observed=so, runs=[]); N = int(40/dt); fr = np.fft.rfftfreq(N, dt); fg = np.geomspace(.02, 700, 200); print(n, "observed", np.round(so, 3))
        for d, eps in ((.08, 0), (.155, 0), (.279, .42)):
            for see, fa in ((2, 1.), (3, 1.), (4, 1.5)):
                Pw = np.exp(np.interp(np.log(np.maximum(fr, 1e-9)), np.log(fg), np.log(turb_spectra(fg, layers(see, fa), d, eps, n, q["v"])[0])))*np.interp(fr, fg, smear(fg, n)); Pw[0] = 0; st = []; m = len(t)
                for _ in range(nset):
                    x = np.fft.irfft(np.sqrt(Pw*N/(4*dt))*(rng.standard_normal(len(fr)) + 1j*rng.standard_normal(len(fr))), N)
                    st += [mc_stat(t, x[j*m:(j+1)*m] + q["ey"]*rng.standard_normal(m), dt) for j in range(N//m)]
                st = np.array(st); p = [(st[:, i] >= so[i]).mean() for i in range(len(MCN))]; out[n]["runs"].append(dict(D_mm=d*1e3, seeing=see, free_atmosphere=fa, n=len(st), median=np.median(st, 0), p5=np.percentile(st, 5, axis=0), p95=np.percentile(st, 95, axis=0), max=st.max(0), frac_ge_observed=p)); print("  D", d*1e3, "seeing", see, "median", np.round(np.median(st, 0), 3), "p95", np.round(np.percentile(st, 95, axis=0), 3), "frac>=obs", np.round(p, 3), "n", len(st))
    cache("mc.json", out)


# ---------------------------------------------------------------- is T2 resolved?
def step_resolved():
    L = cache("lsf.npz"); x, p2, e2 = L["x"], L["T2"], L["eT2"]; k = abs(x) < 9; xf = np.arange(-20, 20.01, .02); nz = lambda f: f/f.sum(); ef = np.hypot(e2, .01*p2.max()); z = np.load(CACHE + "series.npz"); mpp = float(np.median(z["T2_range"]))*1e3*1.2573/R2A
    def smooth_lsf(p): # Moffat + Gaussian representation of a measured profile
        q = least_squares(lambda a: a[0]*(1 + (x/a[1])**2)**-a[2] + a[3]*np.exp(-.5*(x/a[4])**2) - p, [p.max()*.8, 2.3, 3, p.max()*.2, 1.], bounds=([0, .5, 1.2, 0, .3], [1, 8, 20, 1, 6])).x; return nz(q[0]*(1 + (xf/q[1])**2)**-q[2] + q[3]*np.exp(-.5*(xf/q[4])**2))
    box = lambda B, c=0.: nz(np.clip((B/2 - abs(xf - c))/.02 + .5, 0, 1)); gau = lambda s: nz(np.exp(-.5*(xf/s)**2)); st = lambda l, q: nz(np.interp(xf/q, xf, l)); cv = lambda a, b: fftconvolve(a, b, mode="same"); disk = lambda R: nz(np.sqrt(np.clip(R*R - xf*xf, 0, None))); b30 = 30*.921/mpp
    mod = {"wider seeing (stretched profile)": (lambda q, l: st(l, q[0]), [2.], [.5], [5]), "Gaussian blur": (lambda q, l: cv(l, gau(q[0])), [1.8], [.05], [8]), "defocus disc": (lambda q, l: cv(l, disk(q[0])), [3.], [.1], [10]), "uniform bar, free seeing": (lambda q, l: cv(st(l, q[1]), box(q[0])), [5.5, 1.], [.1, .4], [15, 3]),
           "bar + central body, free seeing": (lambda q, l: cv(st(l, q[2]), q[1]*box(q[0]) + (1 - q[1])*gau(.05)), [6.5, .8, 1.], [.1, 0, .4], [15, 1, 3]), "30 m bar on the orbit normal + body, free seeing": (lambda q, l: cv(st(l, q[1]), q[0]*box(b30) + (1 - q[0])*gau(.05)), [.8, 1.], [0, .4], [1, 3])}
    out = dict(metres_per_px=mpp, bar30m_projected_px=b30, fits={}); curves = {}
    for ln, lp in (("T1", L["T1"]), ("stars", L["star2"])):
        l = smooth_lsf(lp)
        for mn, (f, p0, lo, hi) in mod.items():
            mk = lambda q: np.c_[np.interp(x - q[-1], xf, f(q[:-1], l))/.02, np.ones(len(x))]
            def res(q): B = mk(q); c, *_ = np.linalg.lstsq(B[k]/ef[k][:, None], p2[k]/ef[k], rcond=None); return (B[k]@c - p2[k])/ef[k]
            q = least_squares(res, np.r_[p0, 0], bounds=(np.r_[lo, -1], np.r_[hi, 1])); c, *_ = np.linalg.lstsq(mk(q.x)[k]/ef[k][:, None], p2[k]/ef[k], rcond=None); er = np.sqrt(np.diag(np.linalg.pinv(q.jac.T@q.jac))); out["fits"][f"{ln} | {mn}"] = dict(par=q.x[:-1], err=er[:-1], chi2=2*q.cost, dof=int(k.sum() - len(p0) - 3)); curves[f"{ln}|{mn}"] = mk(q.x)@c
            print(f"  {ln:6s}{mn:50s} par {np.round(q.x[:-1], 3)} +- {np.round(er[:-1], 3)} chi2 {2*q.cost:.0f}/{k.sum()-len(p0)-3}")
    # leading end of T2: spread along the trail
    p0, p1 = map(np.array, TRAIL["T2"]); u = (p1 - p0)/np.hypot(*(p1 - p0)); n = np.array([-u[1], u[0]]); Y, X = np.mgrid[810:1010, 1270:1440]; X, Y = X.ravel(), Y.ravel(); s = (X - p0[0])*u[0] + (Y - p0[1])*u[1]; w = (X - p0[0])*n[0] + (Y - p0[1])*n[1]; m = (abs(w) < 16) & (s > -40) & (s < 110); X, Y, s, w = X[m], Y[m], s[m], w[m]; c, near, _ = star_model(X, Y, *radial_profile()); I = image()[Y, X].astype(float) - c
    o = cache("T2_ext.npz"); cs = ndi.gaussian_filter1d(np.interp(o["grid"], o["grid"][o["ok"]], o["c"][o["ok"]]), 5); d = w - np.interp(s, o["grid"], cs); Pt = np.interp(d, x, np.clip(p2, 0, None)); I -= np.median(I[(abs(d) > 9) & (near < 30)]); V = 108.6**2 + np.clip(5490*Pt, 0, None)/GAIN; kk = (abs(d) < 8) & (near < 60) & (s < 90) & (s > -30); mo = lambda p: p[0]*Pt*.5*(1 + erf((s - p[1])/p[2]/np.sqrt(2)))
    for _ in range(3): q = least_squares(lambda p: ((mo(p) - I)/np.sqrt(V))[kk], [5400, 0, 1.5]); kk &= abs((mo(q.x) - I)/np.sqrt(V)) < 5
    e = np.sqrt(np.diag(np.linalg.inv(q.jac.T@q.jac))); alt = {str(sg): 2*least_squares(lambda p: ((mo([p[0], p[1], sg]) - I)/np.sqrt(V))[kk], [5400, 0]).cost - 2*q.cost for sg in (1.08, 1.27, 1.5, 2.0, 2.3)}
    out["leading_edge"] = dict(s0_px=q.x[1], s0_err=e[1], sigma_along_px=abs(q.x[2]), sigma_err=e[2], dchi2_for_sigma=alt); rng = []
    for smax, deg in ((90, 0), (40, 0), (40, 1), (25, 1), (25, 2), (15, 0), (15, 1)):                                        # the brightness just after the opening is not constant: let it follow a polynomial
        kk = (abs(d) < 8) & (near < 60) & (s < smax) & (s > -30); mp = lambda p: Pt*np.polyval(p[2:], s/20)*.5*(1 + erf((s - p[0])/p[1]/np.sqrt(2)))
        for _ in range(3): qq = least_squares(lambda p: ((mp(p) - I)/np.sqrt(V))[kk], np.r_[0, 1.5, [0]*deg, 5400]); kk &= abs((mp(qq.x) - I)/np.sqrt(V)) < 5
        rng.append(abs(qq.x[1]))
    out["leading_edge"]["sigma_along_range_over_flux_models"] = [min(rng), max(rng)]; kq = (abs(d) < 8) & (near < 60) & (s < 90) & (s > -30); kk = kq; print("  leading edge", out["leading_edge"]); b_ = np.arange(-14, 40, 1.); ed = np.array([(I*Pt)[kk & (s >= a) & (s < a + 1)].sum()/max((Pt*Pt)[kk & (s >= a) & (s < a + 1)].sum(), 1e-9) for a in b_])
    # projection of the satellite axes
    for nme, tm in (("T1", -100.7), ("T2", -299.8)):
        uu, dd, g = track(_sat(SATNUM[nme]), np.array([tm - .05, tm, tm + .05])); v = (g[2] - g[0])/.1; l = uu[1]; ap = uu[2] - uu[0]; ap /= np.linalg.norm(ap); nn = np.cross(l, ap); rh = g[1]/np.linalg.norm(g[1]); ch = np.cross(g[1], v); ch /= np.linalg.norm(ch); out["axes_" + nme] = {a: [float((q_ - (q_@l)*l)@ap), float((q_ - (q_@l)*l)@nn)] for a, q_ in (("orbit normal", ch), ("velocity", np.cross(ch, rh)), ("radial", rh))}; out["m_per_px_" + nme] = float(dd[1]*1e3*1.2573/R2A)
    print(out["axes_T1"], out["axes_T2"]); cache("resolved.json", out); cache("resolved.npz", dict(x=x, bE=b_ + .5, E=ed, **{"c_" + k: v for k, v in curves.items()}))


# ---------------------------------------------------------------- aperture
def step_aperture():
    import sep
    from astropy.io import fits
    r = image().copy(order="C"); a = A(); G, col, gx, gy = a["G"], a["col"], a["gx"], a["gy"]; T = cKDTree(np.c_[gx, gy][G < 19.5]); out = {}
    ix = np.array([i for i in np.where((G > 11.5) & (G < 16.3) & (gx > 40) & (gx < W - 40) & (gy > 40) & (gy < H - 40) & np.isfinite(col))[0] if len(T.query_ball_point((gx[i], gy[i]), 16)) == 1]); ix = ix[[r[int(gy[i])-3:int(gy[i])+5, int(gx[i])-3:int(gx[i])+5].max() < 50000 for i in ix]]
    f, _, _ = sep.sum_circle(r, gx[ix], gy[ix], 10.); mi = -2.5*np.log10(np.clip(f, 1, None)*GAIN/300); g, c = G[ix], col[ix]
    tr = dict(G=0*c, V=-.02704 + .01424*c - .2156*c**2 + .01426*c**3, r=-.09837 + .08592*c + .1907*c**2 - .1701*c**3 + .02263*c**4, g=.2199 - .6365*c - .1548*c**2 + .0064*c**3); K = (c > .4) & (c < 1.6)
    for b, t in tr.items():
        d = mi - (g - t); s = K.copy()
        for _ in range(5): p = np.polyfit(c[s] - .8, d[s], 1); rs = d - np.polyval(p, c - .8); s = K & (abs(rs) < 3*1.4826*np.median(abs(rs[s])))
        out["zp_" + b] = dict(mag_for_1_electron_per_s=-p[1], colour_slope=p[0], slope_err=rs[s].std()/np.sqrt(s.sum())/c[s].std(), scatter=rs[s].std(), n=int(s.sum()))
    zp = out["zp_G"]["mag_for_1_electron_per_s"]; lam = np.arange(340, 1051, 5.); xx = np.linspace(.4, 1.6, 13); gm = -(.2199 - .6365*xx - .1548*xx**2 + .0064*xx**3); rm = -(-.09837 + .08592*xx + .1907*xx**2 - .1701*xx**3 + .02263*xx**4); im = -(-.293 + .6404*xx - .09609*xx**2 - .002104*xx**3); SED = [np.interp(np.log(lam), np.log([355, 477, 623, 762, 913]), [gm[j] + 1 + .6*(gm - rm)[j], gm[j], rm[j], im[j], im[j] - .55*(rm - im)[j]]) for j in range(len(xx))]
    qe = np.interp(lam, [340, 380, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050], [.35, .6, .72, .85, .90, .91, .86, .79, .67, .55, .43, .32, .22, .12, .05, .02]); atm = 10**(-.4*1.42*np.interp(lam, [340, 400, 450, 500, 550, 600, 650, 700, 800, 1000], [.55, .33, .22, .17, .14, .12, .09, .07, .05, .04])); bx = lambda a_, b_: .95/(1 + np.exp(-(lam - a_)/4))/(1 + np.exp((lam - b_)/4)); out["passbands"] = {}
    for n, Fl in {"luminance 400-700 nm": bx(400, 700), "luminance 410-660 nm": bx(410, 660), "red 590-690 nm": bx(590, 690), "green 490-580 nm": bx(490, 580), "no filter": bx(380, 1100)}.items():
        R = np.array([5.48e6*np.trapezoid(10**(-.4*s_)*Fl*qe*atm/lam, lam) for s_ in SED]); sl = np.polyfit(xx - .8, -2.5*np.log10(R), 1)[0]; area = 10**(.4*zp)/np.interp(.8, xx, R); out["passbands"][n] = dict(colour_slope_G=sl, area_times_optics_cm2=area, min_diameter_mm=20*np.sqrt(area/np.pi), min_diameter_obstructed_mm=20*np.sqrt(area/np.pi/(1 - .42**2)), optics_needed_for_155mm=area/(np.pi*7.75**2), optics_needed_for_279_114mm=area/(np.pi/4*(27.9**2 - 11.4**2)))
    # spikes: azimuthal harmonics of the halo of the brightest stars
    Y, X = np.mgrid[-70:71, -70:71]; st = []
    for i in np.where((gx > 120) & (gx < W - 122) & (gy > 120) & (gy < H - 126) & (G < 9.6))[0]:
        x, y = int(round(gx[i])), int(round(gy[i])); q = r[y-70:y+71, x-70:x+71].astype(float); dx, dy = X - (gx[i] - x), Y - (gy[i] - y); R = np.hypot(dx, dy); th = np.degrees(np.arctan2(dy, dx)) % 360; st.append([np.median((q*(R/30)**2)[(R > 16) & (R < 55) & (abs((th - b - 3 + 180) % 360 - 180) <= 3)]) for b in range(0, 360, 6)]); st[-1] = np.array(st[-1])/np.median(st[-1])
    az = np.median(st, 0); an = np.arange(3, 360, 6.); out["halo_harmonics_1_to_6"] = [2*abs(np.sum(az*np.exp(-1j*m*np.radians(an))))/60/az.mean() for m in range(1, 7)]; k = [int(np.argmax(np.where(an < 220, az, 0))), int(np.argmax(np.where(an > 220, az, 0)))]; out["spike_angles_deg"] = [an[k[0]], an[k[1]]]; out["spike_height"] = [az[k[0]], az[k[1]]]
    # dust rings in the flat field
    F = P + "satellite_trails_fits/"; b = fits.getdata(F + "MASTER_bias_-20C_bin1_20240306.fit").astype(np.float32); fl = fits.getdata(F + "MASTER_flat_-20C_bin1_20240308.fit").astype(np.float32) - b; q = fl[:H//4*4, :W//4*4].reshape(H//4, 4, W//4, 4).mean((1, 3)); z = q/(ndi.gaussian_filter(q, 40)/ndi.gaussian_filter(np.ones_like(q), 40)) - 1; out["dust_rings"] = []; cut = {}
    for x0, y0 in ((736, 968), (1359, 801)):
        h = 105; ya, yb, xa, xb = max(y0 - h, 45), min(y0 + h, 1015), max(x0 - h, 45), min(x0 + h, 1515); cu = ndi.gaussian_filter(z, 1.5)[ya:yb, xa:xb]; Y, X = np.mgrid[ya:yb, xa:xb]; u, v = (X - x0)/h, (Y - y0)/h; Q = np.stack([np.ones_like(u), u, v, u*u, v*v, u*v, u**3, v**3, u*u*v, u*v*v], -1).reshape(-1, 10)[::3]; cr = cu.ravel()[::3]; sg = lambda q_: 1/(1 + np.exp(np.clip(q_, -50, 50)))
        def rs(p): R = np.hypot(X - p[0], Y - p[1]).ravel()[::3]; M = np.c_[sg((R - p[2])/p[4]) - sg((R - p[3])/p[4]), Q]; return (M@np.linalg.lstsq(M, cr, rcond=None)[0] - cr)*1e4
        s_ = least_squares(rs, [x0, y0, 78, 32, 2.5], x_scale=[1, 1, 1, 1, .5], bounds=([x0 - 12, y0 - 12, 62, 15, .5], [x0 + 12, y0 + 12, 95, 50, 8])); e = np.sqrt(np.diag(np.linalg.pinv(s_.jac.T@s_.jac)*(2*s_.cost/(len(cr)/12)))); p = s_.x; out["dust_rings"].append(dict(x_px=4*p[0] + 1.5, y_px=4*p[1] + 1.5, outer_radius_px=4*p[2], inner_radius_px=4*p[3], ratio=p[3]/p[2], ratio_err=p[3]/p[2]*np.hypot(e[2]/p[2], e[3]/p[3]))); R = np.hypot(X - p[0], Y - p[1]).ravel()[::3]; M = np.c_[sg((R - p[2])/p[4]) - sg((R - p[3])/p[4]), Q]; co = np.linalg.lstsq(M, cr, rcond=None)[0]; bgm = (np.stack([np.ones_like(u), u, v, u*u, v*v, u*v, u**3, v**3, u*u*v, u*v*v], -1)@co[1:]); cut[f"ring{len(out['dust_rings'])}"] = cu - bgm; cut[f"ext{len(out['dust_rings'])}"] = np.array([xa, xb, yb, ya])*4.
    cache("aperture.json", out); cache("aperture.npz", dict(c=c, d=mi - g, az=az, an=an, **cut)); print(json.dumps(out, indent=0, default=lambda o: np.round(o, 4).tolist())[:3500])


# ---------------------------------------------------------------- figures
def style():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12.5, "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titleweight": "medium", "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.labelcolor": INK, "lines.linewidth": 1.6, "savefig.dpi": 150, "figure.facecolor": "white", "axes.facecolor": "white", "lines.solid_capstyle": "round"}); return plt


def save(plt, fig, name): fig.savefig(OUT + name, bbox_inches="tight", pad_inches=.15); plt.close(fig); print("  wrote", name)


def binned(t, v, w):
    """mean of v in bins of width w"""
    e = np.arange(t[0], t[-1] + w, w); i = np.digitize(t, e) - 1; n = np.bincount(i, minlength=len(e)); k = n > 0; return (np.bincount(i, t, len(e))[k]/n[k]), (np.bincount(i, v, len(e))[k]/n[k])


def rectified(n, hw=8.):
    o = cache(n + "_ext.npz"); r = image(); s = np.arange(0, o["L"], 1.); w = np.arange(-hw, hw + .01, .25); X = o["p0"][0] + s[:, None]*o["u"][0] + w[None]*o["n"][0]; Y = o["p0"][1] + s[:, None]*o["u"][1] + w[None]*o["n"][1]; return s, w, ndi.map_coordinates(r, [Y, X], order=1, mode="constant")


def fig_series(plt):
    Z = cache("series.npz"); topen = cache("times.json")["t_open"]; fig = plt.figure(figsize=(14, 14.5)); G2 = fig.add_gridspec(2, 1, height_ratios=[3.5, 3.], hspace=.2); gs = list(G2[0].subgridspec(3, 1, height_ratios=[.8, 1.75, .9], hspace=.4)) + list(G2[1].subgridspec(3, 1, height_ratios=[.8, 1.3, .9], hspace=.44))
    R = cache("ring.json")
    for j, (n, c) in enumerate((("T1", BLUE), ("T2", ORANGE))):
        t = Z[n + "_t"] - Z[n + "_t"][0]; g = Z[n + "_ok"]; s, w, I = rectified(n); a = fig.add_subplot(gs[3*j]); vm = 3300 if n == "T1" else 1500
        a.imshow(I.T, aspect="auto", cmap="gray", vmin=-150, vmax=vm, extent=[0, t[-1], w[-1]*1.257, w[0]*1.257], interpolation="nearest"); a.grid(False); a.set_ylabel("arcsec"); a.set_xticklabels([])
        bx_ = a.get_position(); st = (Z[n + "_s_as"][-1]/(bx_.width*14))/(16*1.257/(bx_.height*14.5)); a.set_title(f"{n} = {dict(T1='Starlink-6278', T2='Starlink-30387')[n]}, straightened; the width is stretched {st:.0f} times")
        a = fig.add_subplot(gs[3*j+1]); a.plot(t[g], Z[n + "_off"][g], ".", ms=1.8, color=c, alpha=.45, mew=0); q = ser(n); a.plot(q["t"], ndi.gaussian_filter1d(q["y"], 2.2e-3/q["dt"]), color=INK, lw=.8); a.set_xlim(0, t[-1]); a.set_ylim(6, -6) if n == "T1" else a.set_ylim(3, -3); a.set_ylabel("offset across trail (arcsec)"); a.set_xticklabels([])
        a.set_title(f"{n}: transverse centroid against the SGP4 path; dots 1 px, line 2 ms smoothing; rms {Z[n+'_off'][g].std():.2f} arcsec")
        if n == "T1":
            for q_, l in ((R["jolts"][0]["t_s"], "step 1"), (R["jolts"][1]["t_s"], "step 2")): a.annotate(l, (q_, -4.2), xytext=(q_, -5.6), ha="center", va="top", fontsize=10, color=INK2, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=.9))
        a = fig.add_subplot(gs[3*j+2]); F = Z[n + "_F"]/np.median(Z[n + "_F"][g]); a.plot(t[g], F[g], color=c, lw=.6); a.set_xlim(0, t[-1]); a.set_ylim(.4, 1.6); a.set_ylabel("relative flux"); a.set_title(f"{n}: brightness per pixel of trail; rms {100*F[g].std():.1f} %, photon and sky noise {100*np.sqrt(np.mean((Z[n+'_eF'][g]/np.median(Z[n+'_F'][g]))**2)):.1f} %"); a.set_xlabel(f"time after entry (s); entry {Z['T1_t'][0]-topen:.1f} s after the shutter opened, 1 s = {Z['T1_speed']:.0f} arcsec = {Z['T1_speed']/1.2573:.0f} px" if n == "T1" else f"time after the shutter opened (s); 1 s = {Z['T2_speed']:.0f} arcsec = {Z['T2_speed']/1.2573:.0f} px")
    save(plt, fig, "fig1_trail_series.png")


def fig_ident(plt):
    J = cache("ident.json"); r = image(); B = 8; b = r[:H//B*B, :W//B*B].reshape(H//B, B, W//B, B).mean((1, 3)); fig, ax = plt.subplots(1, 2, figsize=(16, 6.3), gridspec_kw=dict(width_ratios=[1.9, 1], wspace=.13)); a = ax[0]
    a.imshow(np.arcsinh(b/25), cmap="gray", vmin=-.6, vmax=4.2, extent=[0, W, H, 0]); a.axis("off"); a.set_xlim(-1650, W + 1750); a.set_ylim(H + 420, -420); lab = set()
    for z in J["in_frame"]:
        sh = z["t_out"] < .5 and z["t_in"] > -302; p, q = z["p_in"], z["p_out"]; star = "STARLINK" in z["name"]; c = (AQUA if sh else RED); l = "predicted if the exposure ended at DATE-OBS" if sh else "predicted if the exposure started at DATE-OBS"
        a.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=2. if star or "NAVSTAR" in z["name"] else 1.1, ls="-" if sh else (0, (5, 3)), label=None if l in lab else l); lab.add(l)
    for t, x, y, ha in (("Cosmos 593", -60, 450, "right"), ("CZ-6A debris", -60, 1045, "right"), ("NAVSTAR 29", -60, 2010, "right"), ("Starlink-30385", -60, 2270, "right"), ("NOAA 16 debris", -60, 2760, "right"), ("Starlink-30387", -60, 3090, "right"), ("Starlink-6268", W + 60, 1716, "left"), ("Shiyan 20A debris", W + 60, 2540, "left"), ("Cosmos 2251 debris", 6037, H + 180, "center"), ("Starlink-6278", 4134, -160, "center")): a.text(x, y, t, fontsize=10.5, ha=ha, va="center", color=INK)
    for t, xy, xt in (("T1", (3420, 1000), (3900, 620)), ("T2", (840, 1690), (1350, 1880))): a.annotate(t, xy, xt, color="white", fontsize=12, va="center", ha="center", arrowprops=dict(arrowstyle="-", color="white", lw=1.2))
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.0), ncol=2); a.set_title("Catalogued satellites in the frame; the two real trails are the thin white lines")
    a = ax[1]; f = J["fine"]
    for k, c, l, mk in ((56412, BLUE, "Starlink-6278 on T1", "o"), (57788, ORANGE, "Starlink-30387 on T2", "o"), (57778, RED, "Starlink-30385 on T2", "s")):
        z = [q for q in f if q["norad"] == k]; L = 6226 if k == 56412 else 3140; a.plot([q["xtrack_start_as"] for q in z], [np.degrees((q["xtrack_end_as"] - q["xtrack_start_as"])/L) for q in z], mk, color=c, ms=8, mec="white", mew=1.2, label=f"{l} ({len(z)} element sets)")
    a.axhline(0, color=AXIS, lw=1); a.axvline(0, color=AXIS, lw=1); a.set_xlabel("cross-track offset, prediction minus trail (arcsec)"); a.set_ylabel("direction, prediction minus trail (deg)"); a.set_title("Fit of the element sets to the trails (0, 0 = exact)"); a.legend(loc="center", bbox_to_anchor=(.55, .55)); a.set_xlim(-700, 250); a.set_ylim(-.15, 1.05); save(plt, fig, "fig2_identification.png")


def fig_spectra(plt):
    sp = cache("spectra.json"); fig, ax = plt.subplots(2, 2, figsize=(14, 11), sharex="col", gridspec_kw=dict(hspace=.24, wspace=.2)); fg = np.geomspace(.3, 400, 160)
    for j, (n, c) in enumerate((("T1", BLUE), ("T2", ORANGE))):
        z = cache(n + "_psd.npz"); f, q = z["f"], ser(n); B = smear(fg, n); ny, nF = floor(q)
        for i, (key, nn, idx) in enumerate((("Py", ny, 0), ("PF", nF, 3))):
            a = ax[i, j]; y = z[key]; k = f < 420; a.loglog(f[k], y[k], color=c, lw=1.1, label=f"{n} measured")
            lo, hi = [turb_spectra(fg, layers(s, fa), .279, .42, n, q["v"])[idx]*B + nn for s, fa in ((2, .7), (4, 1.5))]; a.fill_between(fg, lo, hi, color=AQUA, alpha=.25, lw=0, label="turbulence, seeing 2 to 4 arcsec, 279 mm" )
            lo2, hi2 = [turb_spectra(fg, layers(s, fa), .10, 0, n, q["v"])[idx]*B + nn for s, fa in ((2, .7), (4, 1.5))]; a.plot(fg, lo2, color=INK2, lw=.9, ls=(0, (6, 4))); a.plot(fg, hi2, color=INK2, lw=.9, ls=(0, (6, 4)), label="same range, 100 mm")
            a.axhline(nn, color=AXIS, lw=1.2); a.text(.32, nn*.86, "noise floor", fontsize=9.5, color=INK2, va="top"); a.set_xlim(.3, 420); a.set_ylabel("offset (arcsec²/Hz)" if i == 0 else "relative brightness (1/Hz)")
            a.set_ylim(*((1e-6, 30) if i == 0 else (3e-7, 2e-2))); a.set_title(f"{n}: " + ("image motion across the trail" if i == 0 else "brightness along the trail"))
            for x, l in ((72, "72 Hz"),) + (((9.3, "9.3 Hz"),) if n == "T1" and i == 0 else ()): kk = abs(np.log(f/x)) < .12; a.annotate(l, (x, y[kk].max()), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10, color=INK)
            sec = a.secondary_xaxis("top", functions=(lambda x, v=q["v"]: x/v, lambda x, v=q["v"]: x*v)); sec.tick_params(labelsize=9, colors=INK2); sec.spines["top"].set_color(AXIS)
            if i == 0: sec.set_xlabel("cycles per arcsec along the trail", fontsize=9.5, color=INK2)
            a.legend(loc="upper right", fontsize=9.8)
            if i == 1: a.set_xlabel("frequency (Hz)")
    save(plt, fig, "fig3_spectra.png")


def fig_ring(plt):
    R = cache("ring.json"); q = ser("T1"); t, dt = q["t"], q["dt"]; fig, ax = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw=dict(height_ratios=[1.4, 1, 1], hspace=.36)); a = ax[0]
    z = [w for w in R["fits"] if w["signal"] == "offset" and w["kicks"] == 2 and w["t_end"] == 3.45 and w["knot_s"] == .35][0]; k = (t > 1.49) & (t < 3.45); knots = np.linspace(1.49, 3.45, int(round(1.96/.35)) + 1); M, c, ns = ring_model(np.r_[z["f_hz"], z["tau_s"], z["onset_s"]], t[k], q["y"][k], knots)
    k0 = (t > 1.2) & (t < 3.6); a.plot(t[k0], q["y"][k0], color=BLUE, lw=.8, alpha=.75, label="T1 offset"); a.plot(t[k], M@c, color=INK, lw=1.8, label=f"two damped sines + slow curve: {z['f_hz']:.2f} Hz, decay time {z['tau_s']:.1f} s"); a.plot(t[k], M[:, :ns]@c[:ns], color=INK2, lw=1.2, ls=(0, (6, 4)), label="slow curve alone"); a.legend(loc="upper right", ncol=3); a.set_ylim(6.2, -4.5); a.set_xlim(1.2, 3.6); a.set_ylabel("offset (arcsec)"); a.set_title("Ringing of T1 after two sudden steps")
    a = ax[1]; so = butter(3, (6, 14), "band", fs=1/dt, output="sos"); x = cache("T1_psd.npz")["xp"]; a.plot(t, sosfiltfilt(so, q["y"]), color=BLUE, label="across the trail (centroid)"); a.plot(t, sosfiltfilt(so, x), color=MAG, lw=1.2, label="along the trail (from the brightness; includes scintillation)"); a.set_xlim(0, 3.85); a.set_ylim(-3, 4.2); a.legend(loc="upper left", ncol=2); a.set_title("T1, 6 to 14 Hz"); a.set_ylabel("arcsec"); a.set_xlabel("time after entry (s)")
    a = ax[2]; f = np.arange(55, 90, .02)
    for n, c in (("T1", BLUE), ("T2", ORANGE)):
        w = ser(n); tt, yy, ff, ee = w["raw"]; hp = yy - np.interp(tt, w["t"], ndi.gaussian_filter1d(w["y"], .010/w["dt"])); a.plot(f, lsamp(tt, hp, f)[:, 0], color=c, label=f"{n}, {w['v']:.0f} arcsec/s")
    a.set_xlim(55, 90); a.set_ylim(0, .25); a.legend(loc="upper left"); a.set_title("The same 72 Hz line in both trails, 198 s apart, once each is put on its own satellite's time scale"); a.set_xlabel("frequency (Hz)"); a.set_ylabel("sine amplitude (arcsec)"); save(plt, fig, "fig4_ringdown_and_72Hz.png")


def fig_stars(plt):
    L, S_ = cache("lsf.npz"), cache("lsf.json"); st = cache("stars.json"); Q = cache("starmom.npz")["Q"]; x = L["x"]*1.2573; fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(wspace=.27)); a = ax[0]
    for p, c, l in ((L["T1"], BLUE, f"T1, wander removed: FWHM {S_['T1']['fwhm_px']*1.2573:.1f} arcsec"), (L["star"], AQUA, f"stars, 300 s: {S_['stars_across_T1']['fwhm_px']*1.2573:.1f} arcsec"), (L["T2"], ORANGE, f"T2, wander removed: {S_['T2']['fwhm_px']*1.2573:.1f} arcsec")): a.plot(x, p/np.sort(p)[-3:].mean(), color=c, lw=2, label=l)
    a.set_xlim(-10, 10); a.set_ylim(-.03, 1.38); a.legend(loc="upper center", fontsize=9.8); a.set_xlabel("across the trail (arcsec)"); a.set_ylabel("relative brightness"); a.set_title("Line profiles across the trail direction")
    a = ax[1]; k = L["kern"]; g = L["gr"]*1.2573; Z = cache("series.npz"); a.bar(g, k/k.sum(), width=.5, color=AQUA, label="image motion in 300 s (stars / T1)"); e = np.r_[L["gr"] - .25, L["gr"][-1] + .25]*1.2573
    for n, c in (("T1", BLUE), ("T2", ORANGE)): h, _ = np.histogram(Z[n + "_off"][Z[n + "_ok"]], e); a.step(np.r_[e[0], e], np.r_[0, h/h.sum(), 0], where="post", color=c, lw=1.8, label=f"wander of {n}, rms {Z[n+'_off'][Z[n+'_ok']].std():.2f} arcsec")
    a.set_xlim(-6, 6); a.set_ylim(0, .52); a.legend(loc="upper left", fontsize=9.8); a.set_xlabel("displacement (arcsec)"); a.set_ylabel("fraction of time per 0.63 arcsec"); a.set_title("How far the image moved")
    a = ax[2]; v = st["all"]; th = np.linspace(0, 2*np.pi, 200); an = np.radians(v["major_angle_deg"]); ex, ey = v["major_px"]*np.cos(th)*1.2573, v["minor_px"]*np.sin(th)*1.2573; X, Y = ex*np.cos(an) - ey*np.sin(an), ex*np.sin(an) + ey*np.cos(an); a.plot(X, Y, color=AQUA, lw=2.2); d = np.array([np.cos(an), np.sin(an)])
    for n, c in (("T1", BLUE),): u = np.subtract(TRAIL[n][1], TRAIL[n][0]); u = u/np.hypot(*u); a.plot([-3*u[0], 3*u[0]], [-3*u[1], 3*u[1]], color=c, lw=1.6); a.text(1.72, -2.75, "trails", fontsize=10, color=INK2)
    zen = np.array(st["zenith_direction_pixel_frame"]); a.annotate("", 3.1*zen, 2.15*zen, arrowprops=dict(arrowstyle="-|>", color=INK2)); a.text(-3.2, 1.42, "to zenith", fontsize=10, color=INK2, ha="left"); a.set_aspect("equal"); a.set_xlim(-3.3, 3.3); a.set_ylim(3.3, -3.3); a.set_xlabel("x (arcsec)"); a.set_ylabel("y (arcsec)"); a.set_title(f"Mean star, 1-sigma: {v['minor_px']*1.2573:.2f} x {v['major_px']*1.2573:.2f} arcsec"); save(plt, fig, "fig5_stars_vs_trails.png")


def fig_mc(plt):
    J = cache("mc.json"); fig, ax = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True, gridspec_kw=dict(wspace=.06)); lab = ["rms of offset", "8 to 11 Hz rms", "15 to 65 Hz rms", "80 to 200 Hz rms", "largest step in 8 ms", "72 Hz amplitude", "largest excursion"]
    for a, (n, c) in zip(ax, (("T1", BLUE), ("T2", ORANGE))):
        ob = np.array(J[n]["observed"]); rs = [r for r in J[n]["runs"]]
        for i in range(7):
            for j, (d, col) in enumerate(((279, AQUA), (155, VIO), (80, YELL))):
                s = [r for r in rs if round(r["D_mm"]) == d]; lo, hi = min(r["p5"][i] for r in s), max(r["p95"][i] for r in s); a.plot([lo, hi], [i + .2*(j - 1)]*2, color=col, lw=5, solid_capstyle="butt", label=f"simulated turbulence, {d} mm aperture" if i == 0 and n == "T1" else None)
            a.plot(ob[i], i, "o", color=c, ms=10, mec="white", mew=1.8, zorder=5, label=f"{n} measured" if i == 0 else None)
        a.set_xscale("log"); a.set_xlim(.01, 8); a.set_yticks(range(7)); a.set_yticklabels(lab); a.set_ylim(6.6, -.6); a.set_xlabel("arcsec"); a.set_title(f"{n} against simulated turbulence")
    hs = sum([a.get_legend_handles_labels()[0] for a in ax], []); ls_ = sum([a.get_legend_handles_labels()[1] for a in ax], []); fig.legend(hs, ls_, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.07), fontsize=10)
    fig.text(.5, -.11, "Bars: 5 to 95 % of 400 (T1) or 840 (T2) simulated trails per case, over seeing 2, 3 and 4 arcsec. 8 to 11 Hz for T1: 1.5 to 2.6 s after entry. The 72 Hz line was removed before the other statistics.", ha="center", fontsize=10, color=INK2); save(plt, fig, "fig6_turbulence_monte_carlo.png")


def fig_resolved(plt):
    L, C, J = cache("lsf.npz"), cache("resolved.npz"), cache("resolved.json"); x = L["x"]*J["metres_per_px"]; fig, ax = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw=dict(wspace=.25, width_ratios=[1.3, 1, 1])); a = ax[0]; m = L["T2"].max(); a.errorbar(x, L["T2"]/m, L["eT2"]/m, fmt="o", color=ORANGE, ms=4, mew=0, elinewidth=.8, label="T2 measured"); f = J["fits"]
    for k, c, l in (("T1|bar + central body, free seeing", INK, "bar and central body"), ("T1|Gaussian blur", VIO, "Gaussian blur"), ("T1|wider seeing (stretched profile)", AQUA, "wider seeing")): z = f[k.replace("|", " | ")]; a.plot(x, C["c_" + k]/m, color=c, lw=1.7, label=f"{l}, chi² {z['chi2']:.0f} / {z['dof']}"); ax[1].plot(x, 100*(L["T2"] - C["c_" + k])/m, color=c, lw=1.5)
    a.set_xlim(-42, 42); a.set_ylim(-.03, 1.52); a.legend(loc="upper left", ncol=1, fontsize=9.5); a.set_xlabel("across the trail (m at 753 km)"); a.set_ylabel("relative brightness"); a.set_title("T2 profile and three explanations"); a = ax[1]; a.set_xlim(-42, 42); a.set_xlabel("across the trail (m at 753 km)"); a.set_ylabel("measured minus model (% of peak)"); a.set_title("Residuals")
    a = ax[2]; e = J["leading_edge"]; s = C["bE"]; k = (s > -9) & (s < 12); a.plot(s[k], C["E"][k]/5445, "o", color=ORANGE, ms=6, mec="white", mew=1, label="T2 at shutter opening"); xx = np.linspace(-9, 12, 300)
    for sg, c, l in ((1.27, INK, "spread 1.3 px (bar across the trail)"), (2.31, VIO, "spread 2.3 px (round blur)")): a.plot(xx, .5*(1 + erf((xx - e["s0_px"])/sg/np.sqrt(2))), color=c, lw=1.7, label=l)
    a.set_ylim(-.15, 1.75); a.legend(loc="upper left", fontsize=9.5); a.set_xlabel("along the trail (px)"); a.set_ylabel("relative brightness"); a.set_title("Leading end of T2: does not decide"); save(plt, fig, "fig7_T2_resolved.png")


def fig_aperture(plt):
    J, Q = cache("aperture.json"), cache("aperture.npz"); fig, ax = plt.subplots(1, 4, figsize=(18, 4.7), gridspec_kw=dict(wspace=.33, width_ratios=[1.15, 1, 1, 1.15])); a = ax[0]; a.plot(Q["c"], Q["d"], "o", color=AQUA, ms=4, mec="white", mew=.4); a.set_xlim(.4, 2.6); a.set_ylim(-20.6, -21.9); a.set_xlabel("Gaia BP - RP"); a.set_ylabel("instrumental - G (mag, 1 e/s)"); a.set_title("Zero point and colour term"); xx = np.array([.45, 1.6]); z = J["zp_G"]
    for n, c, l in (("luminance 400-700 nm", INK, "luminance filter"), ("no filter", RED, "no filter"), ("green 490-580 nm", VIO, "green filter")): sl = J["passbands"][n]["colour_slope_G"]; a.plot(xx, -z["mag_for_1_electron_per_s"] + sl*(xx - .8), color=c, lw=1.4, label=l)
    a.legend(loc="lower left", fontsize=9.5)
    for i in (1, 2): a = ax[i]; a.imshow(Q[f"ring{i}"]*100, cmap="gray", vmin=-.16, vmax=.16, extent=Q[f"ext{i}"]); a.grid(False); z = J["dust_rings"][i-1]; a.set_title(f"Dust ring {i}: inner / outer {z['ratio']:.2f}"); th = np.linspace(0, 2*np.pi, 100); [a.plot(z["x_px"] + q*np.cos(th), z["y_px"] + q*np.sin(th), color=YELL, lw=1, ls=(0, (6, 5))) for q in (z["outer_radius_px"], z["inner_radius_px"])]; a.set_xlabel("x (px)")
    a = ax[3]; a.plot(Q["an"], Q["az"], color=AQUA, lw=2); a.set_xlim(0, 360); a.set_xticks([0, 90, 180, 270, 360]); a.set_ylim(0, 2.4); a.set_xlabel("angle in the image (deg)"); a.set_ylabel("halo brightness (median = 1)"); a.set_title("One pair of spikes on bright stars"); save(plt, fig, "fig8_aperture.png")


def fig_stack(plt):
    J = cache("stack.json"); Q = cache("stack.npz"); ks = [22275, 56415, 47059, 6850]; fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw=dict(wspace=.28)); ref = {22275: ("a V = 13.5 object", None), 56415: ("T1 divided by 50", 8276/50)}
    for a, k in zip(ax, ks):
        z = [q for q in J if q["norad"] == k][0]; p = Q["p" + str(k)]; a.plot(Q["off"], p, color=INK, lw=.8); a.set_xlim(-250, 250); y = np.nanmax(abs(p[20:-20])); a.set_title({22275: "NAVSTAR 29", 56415: "Starlink-6268", 47059: "Cosmos 2251 debris", 6850: "Cosmos 593"}[k]); a.set_xlabel("distance from the predicted track (px)")
        if k == 22275: F = 10**(-.4*(13.5 - 22.97))/(z["speed_as_s"]/1.2573); sg = 1.5; l = "V = 13.5 at this speed"
        elif k == 56415: F, sg, l = 8276/50, 1.1, "T1 divided by 50"
        else: F, sg, l = 10**(-.4*(11 - 22.97))/(z["speed_as_s"]/1.2573), 1.5, "V = 11 at this speed"
        g = F/(sg*2.5066)*np.exp(-.5*((Q["off"] - 0)/sg)**2); a.plot(Q["off"], g, color=RED, lw=1.6, label=l); a.set_ylim(-y*1.3, max(y*1.5, g.max()*1.35)); a.legend(loc="upper left", fontsize=9.5)
        if k == 22275: a.set_ylabel("mean along the track (ADU/px)")
    fig.suptitle("Tracks predicted only if the exposure had started at DATE-OBS: nothing is there", x=.125, ha="left", y=1.04, fontsize=13); save(plt, fig, "fig9_control_stacks.png")


def step_figures():
    plt = style(); fs = [k for k in sys.argv[1:] if k.startswith("fig_")] or ["fig_series", "fig_ident", "fig_spectra", "fig_ring", "fig_stars", "fig_mc", "fig_resolved", "fig_aperture", "fig_stack"]
    for k in fs: globals()[k](plt)


# ---------------------------------------------------------------- sensitivity of the turbulence result to the near-ground wind
def step_wind():
    """repeat the T1 Monte Carlo with a stronger wind in the lowest 1.7 km than the radiosonde shows"""
    w0 = wind_profile().copy(); q = ser("T1"); t, dt = q["t"], q["dt"]; f = np.geomspace(.02, 650, 200); B = smear(f, "T1"); rng = np.random.default_rng(3); N = int(40/dt); fr = np.fft.rfftfreq(N, dt); out = []
    for gw in (10., 20.):
        w = w0.copy(); sp = np.hypot(*w0[:6].T); w[:6] = w0[:6]/sp[:, None]*np.maximum(sp, gw)[:, None]; _mem["wind"] = w
        for d, eps, see, fa in ((.279, .42, 3, 1.), (.279, .42, 4, 1.5), (.08, 0, 4, 1.5)):
            S0 = turb_spectra(f, layers(see, fa), d, eps, "T1", q["v"])[0]; Pw = np.exp(np.interp(np.log(np.maximum(fr, 1e-9)), np.log(f), np.log(S0)))*np.interp(fr, f, B); Pw[0] = 0; st = []
            for _ in range(20): x = np.fft.irfft(np.sqrt(Pw*N/(4*dt))*(rng.standard_normal(len(fr)) + 1j*rng.standard_normal(len(fr))), N); st += [mc_stat(t, x[j*len(t):(j+1)*len(t)] + q["ey"]*rng.standard_normal(len(t)), dt) for j in range(N//len(t))]
            st = np.array(st); out.append(dict(ground_wind_m_s=gw, D_mm=d*1e3, seeing=see, free_atmosphere=fa, n=len(st), band_rms=[float(np.sqrt(np.trapezoid(np.where((f >= a) & (f <= b), S0*B, 0), f))) for a, b in BANDS], median=np.median(st, 0), p95=np.percentile(st, 95, axis=0), max=st.max(0))); print("  ", gw, d, see, np.round(np.percentile(st, 95, axis=0), 2), "max", np.round(st.max(0), 2))
    _mem["wind"] = w0; cache("wind.json", dict(names=MCN, runs=out))


# ---------------------------------------------------------------- the same motions on a slow (MEO, GEO) trail
def step_slow():
    """prediction only: what turbulence and the two vibration lines of this frame would do to trails at 31.9 and 15.0 arcsec/s in 300 s"""
    f = np.geomspace(2e-3, 300, 500); out = []; s_as = 1.51*1.2573; R = cache("ring.json"); sp = cache("spectra.json")
    for nm, om in (("MEO, 31.9 arcsec/s", 31.9), ("GEO, 15.0 arcsec/s", 15.04)):
        for see, fa in ((2, .7), (3, 1.), (4, 1.5)):
            S0 = turb_spectra(f, layers(see, fa), .279, .42, "T1", om)[0]*np.exp(-4*np.pi**2*(f/om)**2*s_as**2); k = f > 1/300; v = np.trapezoid(S0[k], f[k]); fm = np.trapezoid((S0*f)[k], f[k])/v; out.append(dict(trail=nm, seeing=see, wander_rms_arcsec=np.sqrt(v), mean_frequency_hz=fm, scale_arcsec=om/fm))
        for f0, a0 in ((R["f_hz"], R["amp_first"]), (sp["T1"]["line72"]["f_hz"], sp["T1"]["line72"]["amp_arcsec"])): out.append(dict(trail=nm, line_hz=f0, amplitude_on_T1_arcsec=a0, amplitude_left_arcsec=a0*np.exp(-2*np.pi**2*(f0*s_as/om)**2)))
    [print("  ", rnd(o, 3)) for o in out]; cache("slow.json", out)


# ---------------------------------------------------------------- summary
def rnd(o, n=4):
    if isinstance(o, dict): return {k: rnd(v, n) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [rnd(v, n) for v in o]
    if isinstance(o, np.ndarray): return rnd(o.tolist(), n)
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(f"{o:.{n}g}")
    if isinstance(o, np.integer): return int(o)
    return o


def step_summary():
    J = {k: cache(k + ".json") for k in ("gain", "ident", "stack", "times", "spectra", "ring", "stars", "lsf", "aoa", "aoa_fit_T2", "aoa_wind", "mc", "wind", "slow", "resolved", "aperture")}; Z = cache("series.npz"); a = A(); I, sp, R = J["ident"], J["spectra"], J["ring"]; to = J["times"]["t_open"]
    ts2 = [f["t_start"] for f in I["fine"] if f["norad"] == 57788]; ts1 = [f["t_start"] for f in I["fine"] if f["norad"] == 56412]; X = lambda k: [f["xtrack_start_as"] for f in I["fine"] if f["norad"] == k]
    from datetime import datetime, timedelta
    u = lambda t: (datetime(2024, 3, 13, 21, 2, 59) + timedelta(seconds=float(t))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-4]
    nv = [z for z in J["stack"] if z["norad"] == 22275][0]; uu, dd, _ = track(_sat(22275), np.array([-300.7, -.7])); nx, ny = sky2pix(np.degrees(np.arctan2(uu[:, 1], uu[:, 0])) % 360, np.degrees(np.arcsin(uu[:, 2])))
    ser_ = {}
    for n in TRAIL:
        g = Z[n + "_ok"]; q = sp[n]; ser_[n] = dict(file=n + "_series.csv", bins=int(len(g)), usable=int(g.sum()), origin_px=TRAIL[n][0], end_px=TRAIL[n][1], length_arcsec=float(Z[n + "_s_as"][-1]), duration_s=q["duration_s"], ms_per_px=q["dt_ms"], speed_arcsec_per_s=float(Z[n + "_speed"]), speed_start_end=[float(Z[n + "_v0"]), float(Z[n + "_v1"])], range_km=float(np.median(Z[n + "_range"])), t_exposure_s=[float(Z[n + "_t"][0] - to), float(Z[n + "_t"][-1] - to)], utc=[u(Z[n + "_t"][0]), u(Z[n + "_t"][-1])],
            flux_adu_per_px=float(np.median(Z[n + "_F"][g])), V_mag=float(22.97 - 2.5*np.log10(np.median(Z[n + "_F"][g])*Z[n + "_speed"]/1.2573)), local_fwhm_px=float(np.median(Z[n + "_fw"][g])), centroid_error_arcsec=q["mean_centroid_error"], rms_offset_arcsec=float(Z[n + "_off"][g].std()), peak_to_peak_arcsec=float(np.ptp(ndi.uniform_filter1d(Z[n + "_off"][g], 5))), path_sagitta_removed_arcsec=float(Z[n + "_sagitta"]), flux_rms=float((Z[n + "_F"][g]/np.median(Z[n + "_F"][g])).std()), flux_noise=q["flux_photon_sky_noise"])
    S = dict(
        frame=dict(header_DATE_OBS="2024-03-13T21:02:59 UTC", exposure_s=300, shutter_opened_utc=u(to), shutter_opened_minus_DATE_OBS_s=to, spread_over_element_sets_s=[min(ts2), max(ts2)], conclusion="DATE-OBS is the end of the exposure, not the start (both satellites, their directions, the 72 Hz clock and the missing Starlink-6268 agree)",
                   header_altitude_deg=44.44845, header_altitude_reached_at_s_from_DATE_OBS=[-4, 1], arcsec_per_px=1.2573, astrometry_rms_arcsec=a["resid"], astrometry_stars=int(a["n"]), plane_coefficients=dict(note="tangent plane at RA 182.5638 Dec +39.6047; xi, eta (arcsec) = sum c u^i v^j, u=x/3126-1, v=y/2088-1, order i=0..3, j=0..3-i", xi=[float(f"{v:.8g}") for v in a["cxi"]], eta=[float(f"{v:.8g}") for v in a["ceta"]])),
        identification=dict(objects_searched=I["objects"], window_s="-900 to +1200 s around DATE-OBS, both directions of motion", T1=dict(name="STARLINK-6278", norad=56412, cospar="2023-061AQ", bus="Starlink v1.5, 2.8 m body, 9 m span (GCAT)", cross_track_arcsec_all_sets=X(56412), t_start_s_from_DATE_OBS=[min(ts1), max(ts1)]), T2=dict(name="STARLINK-30387", norad=57788, cospar="2023-134T", bus="Starlink V2 mini, 4.1 m body, 29 m span (GCAT)", cross_track_arcsec_all_sets=X(57788), t_start_s_from_DATE_OBS=[min(ts2), max(ts2)]),
                            rejected=dict(name="STARLINK-30385", norad=57778, cross_track_arcsec=X(57778), direction_error_deg=[c["dPA_deg"] for c in I["candidates"] if c["norad"] == 57778 and c["trail"] == "T2"][0]), all_candidates_within_1deg_and_4deg=I["candidates"], fine=I["fine"], passes_in_frame=I["in_frame"], element_sets_used=I["tle_used"], independent_clock_72Hz=sp["clock"]),
        navstar29=dict(header_window_path_px=[nv["px_in"], nv["px_out"]], header_window_time_s=nv["t"], speed_arcsec_per_s=nv["speed_as_s"], stack=nv, true_window_position_px=dict(start=[float(nx[0]), float(ny[0])], end=[float(nx[1]), float(ny[1])]), conclusion="outside the frame during the real exposure; no trail found on the path predicted from the header time"),
        control_stacks=J["stack"], series=ser_, spectra={n: {k: v for k, v in sp[n].items()} for n in TRAIL}, ringdown_T1=R, stars=J["stars"], line_profiles=J["lsf"],
        turbulence=dict(model="multi-layer Kolmogorov / von Karman (L0 25 m), Hufnagel-Valley shape for the free atmosphere plus a ground layer (30, 100, 250 m), wind from the Beijing radiosonde, line of sight sweeping with the satellite, averaging along the trail included; seeing and free_atmosphere in arcsec at the air mass of the frame (550 nm)", wind=J["aoa_wind"], predictions=J["aoa"], seeing_that_fits_T2=J["aoa_fit_T2"], monte_carlo=J["mc"], stronger_ground_wind=J["wind"]),
        slow_trails_prediction=J["slow"], T2_resolved=J["resolved"], detector=J["gain"], aperture=J["aperture"],
        notes=["off_px: offset from the straight line origin-end in raw pixels; off_arcsec: offset from the SGP4 path on the sky after removing a constant and a slope; both positive towards smaller x and y (position angle 121 deg)", "t_s in the CSV files counts from the shutter opening derived from the leading end of T2; absolute error about 0.5 s, relative error within a trail about 0.1 %", "flux in ADU per pixel of trail length; sigma_px = FWHM/2.355 of the fitted Moffat profile; masked = 1 where a star, a blend or rejected pixels affect the bin", "s=0 of T2 is the fitted leading end (1383.4, 869.2), 8 px before the end point quoted in the brief"])
    json.dump(rnd(S, 5), open(OUT + "satellite_summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); print("  wrote satellite_summary.json", os.path.getsize(OUT + "satellite_summary.json")//1024, "kB"); print("  NAVSTAR 29 in the real window:", np.round(nx, 0), np.round(ny, 0)); print(json.dumps(rnd(ser_, 5), indent=1))


STEPS = {k[5:]: v for k, v in list(globals().items()) if k.startswith("step_")}
if __name__ == "__main__":
    todo = sys.argv[1:] or ["all"]
    if todo == ["all"]: todo = "astrom gain extract ident stack series spectra ring stars lsf aoa mc wind slow resolved aperture figures summary".split()
    for s in [t for t in todo if not t.startswith("fig_")]:
        t0 = time.time(); print("=====", s); STEPS[s](); print(f"      {s} took {time.time()-t0:.1f} s")
