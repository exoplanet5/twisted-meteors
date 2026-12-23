#!/usr/bin/env python
"""Adversarial check X2: the satellite frame (NGC4151_2024-03-14_300sec_0117.fit).

Independent recomputation of the decisive numbers of analysis/satellite (task M5). Nothing is imported from that script.
Inputs: raw frame, master bias, master flat; TLE sets, Gaia DR3 stars and two radiosonde ascents in the scratch folder.
Usage:  attack_satellite.py [a c d e f g h json]      (no argument = everything, about 1.5 min; each step runs alone in < 40 s)
Step results are cached in SCR; `json` writes attack_satellite.json from the cache.
The frame is linear FITS data, so no tone curve has to be undone.
"""
import csv, itertools, json, os, pickle, re, sys, time, warnings
import numpy as np
import erfa, sep
from astropy.io import fits
from astropy.wcs import WCS
from scipy.interpolate import make_lsq_spline
from scipy.linalg import cholesky, solve_triangular
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, uniform_filter1d
from scipy.optimize import brentq, curve_fit, minimize, minimize_scalar
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.signal.windows import dpss
from scipy.spatial import cKDTree
from scipy.special import erf, j1
from scipy.stats import chi2 as CHI2
from sgp4.api import Satrec, SatrecArray
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
FITSDIR = os.path.join(HERE, '..', 'satellite_trails_fits')
S = '/private/tmp/claude-502/s/779143648897/scratchpad/'
SCR = S + 'X2/final/'
os.makedirs(SCR, exist_ok=True)
AS = 206264.80624709636
JD0 = 2460382.5                       # 2024-03-13 00:00 UTC
TH = 21 * 3600 + 2 * 60 + 59.         # DATE-OBS, seconds of day
DUT1 = -0.008
LAT, LON, ALT = np.radians(39 + 50 / 60 + 13.08 / 3600), np.radians(115 + 34 / 60 + 19.22 / 3600), 1165.
PX = 1.2569                           # arcsec per pixel (own astrometry)
GAIN, SKY = 0.34, 3655.               # e/ADU (step f), sky above bias in ADU
CHORD = {'T1': ((4070.3, 6.0), (1396.0, 4173.3)), 'T2': ((1378.2, 875.4), (8.8, 2955.1))}
IDENT = {'T1': (56412, -103., 5.0), 'T2': (57788, -301.2, 3.0)}


def save(k, v): pickle.dump(v, open(SCR + k + '.pkl', 'wb'))
def load(k): return pickle.load(open(SCR + k + '.pkl', 'rb'))
def r3(x, n=3): return [round(float(v), n) for v in np.atleast_1d(x)]


# ------------------------------------------------------------------ image and astrometry
def frame():
    if not os.path.exists(SCR + 'sub.npy'):
        g = lambda f: fits.getdata(os.path.join(FITSDIR, f)).astype(np.float32)
        raw, bias, flat = g('NGC4151_2024-03-14_300sec_0117.fit'), g('MASTER_bias_-20C_bin1_20240306.fit'), g('MASTER_flat_-20C_bin1_20240308.fit')
        cal = np.ascontiguousarray((raw - bias) / (flat / np.median(flat)))
        b = sep.Background(cal, bw=128, bh=128); sub = cal - b.back()
        o = sep.extract(sub, 8, err=b.globalrms, minarea=8, deblend_cont=0.005)
        np.save(SCR + 'cal.npy', cal); np.save(SCR + 'sub.npy', sub.astype(np.float32)); np.save(SCR + 'objs.npy', o)
    return np.load(SCR + 'sub.npy', mmap_mode='r'), np.load(SCR + 'objs.npy')


def gaia():
    T = np.genfromtxt(S + 'M5/dl_gaia/gaia_esa.csv', delimiter=',', names=True, dtype=None, encoding='utf8'); dt = 8.2
    return T, T['ra'] + np.nan_to_num(T['pmra']) * dt / 3.6e6 / np.cos(np.radians(T['dec'])), T['dec'] + np.nan_to_num(T['pmdec']) * dt / 3.6e6


R0, D0 = np.radians([182.59, 39.62])
def _A(x, y, o=3):
    u = (np.asarray(x, float) - 3126) / 3126; v = (np.asarray(y, float) - 2088) / 3126
    return np.stack([u**a * v**b for a in range(o + 1) for b in range(o + 1 - a)], -1)


def solve_plate():
    """third-order tangent-plane solution from Gaia stars; returns coefficients and residuals"""
    if os.path.exists(SCR + 'plate.pkl'): return load('plate')
    _, o = frame(); T, ra, de = gaia(); w = WCS(fits.getheader(S + 'data/sat_sub.wcs')); gx, gy = w.all_world2pix(np.c_[ra, de], 0, quiet=True).T
    k = (T['phot_g_mean_mag'] < 18.5) & (gx > 0) & (gx < 6251) & (gy > 0) & (gy < 4175); ok = (o['peak'] < 45000) & (o['a'] < 4)
    X = np.c_[o['x'], o['y']][ok]; d, i = cKDTree(X).query(np.c_[gx, gy][k]); s = d < 3; X = X[i[s]]; R, D = np.radians(ra[k][s]), np.radians(de[k][s])
    c = np.sin(D0) * np.sin(D) + np.cos(D0) * np.cos(D) * np.cos(R - R0)
    t = np.c_[np.cos(D) * np.sin(R - R0) / c, (np.cos(D0) * np.sin(D) - np.sin(D0) * np.cos(D) * np.cos(R - R0)) / c] * AS; g = np.ones(len(X), bool)
    for _ in range(6):
        C, *_ = np.linalg.lstsq(_A(*X[g].T), t[g], rcond=None); e = t - _A(*X.T) @ C; g = (np.abs(e) < 4 * np.std(e[g], axis=0)).all(1)
    out = dict(C=C, n=int(g.sum()), rms=np.std(e[g], axis=0)); save('plate', out); return out


def pix2tan(x, y): return (_A(x, y) @ solve_plate_C()) / AS
def solve_plate_C():
    global _C
    try: return _C
    except NameError: _C = solve_plate()['C']; return _C


def tan2pix(t):
    t = np.asarray(t, float); s = PX / AS; x = 3126 - t[..., 0] / s; y = 2088 + t[..., 1] / s
    for _ in range(8):
        f = pix2tan(x, y) - t; J1 = (pix2tan(x + 1, y) - pix2tan(x - 1, y)) / 2; J2 = (pix2tan(x, y + 1) - pix2tan(x, y - 1)) / 2
        q = J1[..., 0] * J2[..., 1] - J2[..., 0] * J1[..., 1]; x = x - (f[..., 0] * J2[..., 1] - J2[..., 0] * f[..., 1]) / q; y = y - (J1[..., 0] * f[..., 1] - f[..., 0] * J1[..., 1]) / q
    return x, y


C0 = np.array([np.cos(D0) * np.cos(R0), np.cos(D0) * np.sin(R0), np.sin(D0)]); ER = np.array([-np.sin(R0), np.cos(R0), 0]); ED = np.array([-np.sin(D0) * np.cos(R0), -np.sin(D0) * np.sin(R0), np.cos(D0)])
def vec2tan(v): z = v @ C0; return np.stack([v @ ER / z, v @ ED / z], -1), z > 0.5
def chord(k):
    a, b = np.array(CHORD[k][0]), np.array(CHORD[k][1]); L = np.hypot(*(b - a)); u = (b - a) / L; return a, b, u, np.array([-u[1], u[0]]), L


def pa(k, axu, axn):
    """position angle on the sky (N through E, 0-180) of the direction axu*(along the trail) + axn*(across)"""
    a, b, u, n, L = chord(k); v = axu * u + axn * n; v = v / np.hypot(*v); m = a + u * L / 2; P = pix2tan(np.array([m[0], m[0] + v[0] * 50]), np.array([m[1], m[1] + v[1] * 50])); e, nn = P[1] - P[0]; return float(np.degrees(np.arctan2(e, nn)) % 180)


# ------------------------------------------------------------------ orbits (SGP4 -> star-catalogue direction)
def frames(sec):
    sec = np.atleast_1d(np.asarray(sec, float)); d = sec / 86400.; gm = erfa.gmst82(JD0, d + DUT1 / 86400); xyz = np.array(erfa.gd2gc(1, LON, LAT, ALT)) / 1000.
    co, si = np.cos(gm), np.sin(gm); ob = np.stack([co * xyz[0] - si * xyz[1], si * xyz[0] + co * xyz[1], np.full(len(sec), xyz[2])], -1); tm = float(np.mean(d)) + 69.184 / 86400; ut = tm - 69.184 / 86400
    q = erfa.gst06a(JD0, ut, JD0, tm) - erfa.gmst06(JD0, ut, JD0, tm); M = erfa.pnm06a(JD0, tm).T @ np.array([[np.cos(q), -np.sin(q), 0], [np.sin(q), np.cos(q), 0], [0, 0, 1]])
    ph, pb = erfa.epv00(JD0, tm); return ob, M, pb['v'] / 173.1446326846693, -np.array(ph['p']) * 149597870.7


def topo(sats, sec):
    """unit vectors comparable with catalogue star positions (light time and annual aberration removed), range in km, SGP4 error"""
    sec = np.atleast_1d(np.asarray(sec, float)); ob, M, vb, _ = frames(sec); e, r, v = SatrecArray(sats).sgp4(np.full(len(sec), JD0), sec / 86400.); d = r - ob[None]; g = np.linalg.norm(d, axis=-1); d = d - v * (g / 299792.458)[..., None]
    u = d / np.linalg.norm(d, axis=-1, keepdims=True) @ M.T; p = u - (vb - (u @ vb)[..., None] * u); return p / np.linalg.norm(p, axis=-1, keepdims=True), g, e


def elements():
    if os.path.exists(SCR + 'tle.pkl'): return load('tle')
    D = {}; num = lambda s: int(s) if s.strip().isdigit() else s
    for f in ('leo_3le.txt', 'sl_3le.txt'):
        L = [l.rstrip('\n') for l in open(S + 'data/' + f)]; i = 0
        while i < len(L) - 2:
            if L[i][:2] == '0 ' and L[i + 1][:2] == '1 ' and L[i + 2][:2] == '2 ': D[(num(L[i + 1][2:7]), L[i + 1][18:32], L[i + 2][8:63])] = (L[i][2:].strip(), L[i + 1], L[i + 2]); i += 3
            else: i += 1
    for q in json.load(open(S + 'data/heo_gp.json')): D[(num(q['TLE_LINE1'][2:7]), q['TLE_LINE1'][18:32], q['TLE_LINE2'][8:63])] = (q['TLE_LINE0'][2:], q['TLE_LINE1'], q['TLE_LINE2'])
    save('tle', D); return D


def age_s(l1): y = int(l1[18:20]); return TH - (float(l1[20:32]) - 73) * 86400 if y == 24 else 1e12
def nearest_sets():
    best = {}
    for (i, _, _), v in elements().items():
        q = abs(age_s(v[1]))
        if i not in best or q < best[i][0]: best[i] = (q,) + v
    return best


def skyline(k):
    a, b, *_ = chord(k); P0, P1 = pix2tan(*a) * AS, pix2tan(*b) * AS; L = np.hypot(*(P1 - P0)); u = (P1 - P0) / L; return P0, P1, u, np.array([-u[1], u[0]]), L


def crossing(sat, k, ref, tc, h=.25):
    P0, P1, u, n, L = skyline(k)
    for _ in range(6): w = vec2tan(topo([sat], TH + np.array([tc - h, tc, tc + h]))[0][0])[0] * AS; v = (w[2] - w[0]) / (2 * h); tc = tc - ((w[1] - ref) @ u) / (v @ u)
    return tc, float((w[1] - ref) @ n), float(np.hypot(*v)), float(np.degrees(np.arctan2(v @ n, v @ u))), float(topo([sat], TH + tc)[1][0, 0])


def step_a():
    R = {}; h = fits.getheader(os.path.join(FITSDIR, 'NGC4151_2024-03-14_300sec_0117.fit')); p = solve_plate(); R['plate'] = dict(stars=p['n'], rms_arcsec=r3(p['rms']))
    # header-only test: airmass averaged over the exposure
    def al(s): return 90 - np.degrees(erfa.atco13(np.radians(h['RA']), np.radians(h['DEC']), 0, 0, 0, 0, JD0, (TH + s) / 86400, DUT1, LON, LAT, ALT, 0, 0, 0, 5., .5, .55)[1])
    X = lambda s: 1 / np.sin(np.radians(al(s))); mean = lambda a: (X(a) + X(a + 300)) / 2
    R['header'] = dict(airmass_header=h['AIRMASS'], altitude_header=h['OBJCTALT'], airmass_if_exposure_before_DATEOBS=float(mean(-300)), airmass_if_after=float(mean(0)), window_start_from_airmass_s=float(brentq(lambda s: mean(s) - h['AIRMASS'], -3000, 3000)), altitude_matches_at_s=float(brentq(lambda s: al(s) - h['OBJCTALT'], -3000, 3000)))
    # blind search +-3 h over every object, nearest element set
    best = nearest_sets(); ids = list(best); sats = [Satrec.twoline2rv(best[i][2], best[i][3]) for i in ids]; tt = np.arange(-10800, 10801, 12.); near = {}
    for c in range(0, len(tt), 200):
        pv, _, e = topo(sats, TH + tt[c:c + 200]); I, J = np.nonzero((e == 0) & (pv @ C0 > np.cos(np.radians(8.))))
        for i, j in zip(I, J): near.setdefault(i, []).append(tt[c + j])
    rows = []; LN = {k: skyline(k) for k in ('T1', 'T2')}
    for i, l in near.items():
        l = np.sort(l); mm = sats[i].no_kozai * 1440 / 2 / np.pi
        for g in np.split(l, np.nonzero(np.diff(l) > 12.01)[0] + 1):
            t = np.arange(g[0] - 7, g[-1] + 7.1, 1. if mm > 8 else 10.); pv, _, e = topo([sats[i]], TH + t)
            if e.any(): continue
            q, ok = vec2tan(pv[0]); q = q * AS
            for k, (P0, P1, u, n, L) in LN.items():
                ref = (P0 + P1) / 2 if k == 'T1' else P0; a = (q - ref) @ u; a[~ok] = np.nan
                for j in np.nonzero(np.sign(a[1:]) * np.sign(a[:-1]) < 0)[0]:
                    f = a[j] / (a[j] - a[j + 1]); v = (q[j + 1] - q[j]) / (t[j + 1] - t[j]); s = np.sign(v @ u); rows.append((k, ids[i], best[ids[i]][1], t[j] + f * (t[j + 1] - t[j]), float(((q[j] * (1 - f) + q[j + 1] * f) - ref) @ n), float(np.degrees(np.arctan2(v @ n * s, v @ u * s)))))
    R['search'] = dict(objects=len(ids), element_sets=len(elements()), starlinks=sum(best[i][1].startswith('STARLINK') for i in ids), window_h=3)
    for k in ('T1', 'T2'):
        q = [r for r in rows if r[0] == k]; m = np.array([r[3:] for r in q], float); R['search'][k] = dict(crossings=len(q), within_700arcsec_2deg=[dict(id=r[1], name=r[2], t_s=round(r[3], 2), cross_arcsec=round(r[4], 1), direction_deg=round(r[5], 3)) for r in q if abs(r[4]) < 700 and abs(r[5]) < 2])
        n = int(((np.abs(m[:, 1]) < 14400) & (np.abs(m[:, 2]) < 2)).sum()); lam = n * (112 / 14400) * (.05 / 2) / 21600; R['search'][k].update(near_misses_4deg_2deg=n, accidental_matches_in_2100s=lam * 2100, accidental_matches_direction_1deg_2100s=lam * 20 * 2100)
    # scatter over the element sets
    for nid, k, tg in ((56412, 'T1', -100.7), (57788, 'T2', -300.7), (57778, 'T2', 0.)):
        o = []
        for key, v in elements().items():
            if key[0] != nid: continue
            s = Satrec.twoline2rv(v[1], v[2]); P0, P1, *_ = skyline(k); a = crossing(s, k, P0, tg); m = crossing(s, k, (P0 + P1) / 2, tg); b = crossing(s, k, P1, tg); o.append((age_s(v[1]) / 3600, a[0], b[0] - a[0], m[1], m[3], a[2], m[2], b[2], m[4]))
        o = np.array(o); w = np.abs(o[:, 0]) < 24; R['sets_%d' % nid] = dict(n=len(o), t_start_s_mean24h=float(o[w, 1].mean()), t_start_sd24h=float(o[w, 1].std()), t_start_range=r3([o[:, 1].min(), o[:, 1].max()], 2), duration_s=float(o[:, 2].mean()), cross_arcsec_range=r3([o[:, 3].min(), o[:, 3].max()], 1), direction_deg_range=r3([o[:, 4].min(), o[:, 4].max()]), speed_start_mid_end=r3(o[:, 5:8].mean(0), 1), speed_mid_range=r3([o[:, 6].min(), o[:, 6].max()], 1), range_km=float(o[:, 8].mean()))
    R['T1_entry_after_shutter_opening_s'] = R['sets_56412']['t_start_s_mean24h'] - R['sets_57788']['t_start_s_mean24h']
    # who should be in the frame, controls, STARLINK-30385 at the closing shutter
    sub, o = frame(); msk = np.zeros(sub.shape, bool); q = o[o['a'] < 60]; sep.mask_ellipse(msk, q['x'], q['y'], np.minimum(q['a'], 40), np.minimum(q['b'], 40), np.minimum(q['theta'], np.pi / 2), r=4.); im = np.where(msk | (sub > 800), np.nan, sub).astype(np.float32)
    def track(nid, a, b, dt=.05): t = np.arange(a, b, dt); s = Satrec.twoline2rv(best[nid][2], best[nid][3]); w, ok = vec2tan(topo([s], TH + t)[0][0]); ok &= np.hypot(*w.T) < np.radians(2.5); x, y = tan2pix(w[ok]); k = (x > 0) & (x < 6251) & (y > 0) & (y < 4175); return t[ok][k], x[k], y[k]
    def stack(nid, a, b, cr=300, dth=.6):
        t, x, y = track(nid, a, b); A, B = np.array([x[0], y[0]]), np.array([x[-1], y[-1]]); L = np.hypot(*(B - A)); u = (B - A) / L; n = np.array([-u[1], u[0]]); m = (A + B) / 2; ss = np.arange(-L / 2, L / 2); z = np.c_[x, y] - m; sag = np.interp(ss, z @ u, z @ n); cc = np.arange(-cr, cr + 1.); V = []
        for th in np.radians(np.arange(-dth, dth + .001, .1)):
            d = cc[:, None] + sag + ss * np.tan(th); X_, Y_ = np.rint(m[0] + ss * u[0] + d * n[0]).astype(int), np.rint(m[1] + ss * u[1] + d * n[1]).astype(int); ok = (X_ >= 0) & (X_ < 6252) & (Y_ >= 0) & (Y_ < 4176); v = np.where(ok, im[np.clip(Y_, 0, 4175), np.clip(X_, 0, 6251)], np.nan); e = np.convolve(np.nanmean(v, 1), np.ones(5), 'same'); V.append((e - np.median(e))[10:-10])
        V = np.array(V); sd = 1.4826 * np.median(np.abs(V)); return dict(length_px=round(float(L)), strongest_ADU_per_px=float(V.max()), noise_ADU_per_px=float(sd), sigma=float(V.max() / sd))
    R['controls'] = {'STARLINK-6268 (header window only)': stack(56415, 195, 202), 'NAVSTAR 29 (header window path)': stack(22275, 10, 135, 200, .4)}
    tn, xn, yn = track(22275, -300.5, -.5, 1.); s = Satrec.twoline2rv(best[22275][2], best[22275][3]); x, y = tan2pix(vec2tan(topo([s], TH - .5)[0][0])[0]); R['controls']['NAVSTAR 29 closest approach at the true end (x,y)'] = r3([x[0], y[0]], 0) + [bool(len(tn))]
    en = []
    for key, v in elements().items():
        if key[0] == 57778 and abs(age_s(v[1])) < 86400: s = Satrec.twoline2rv(v[1], v[2]); t = np.arange(-6, 3, .01); x, y = tan2pix(vec2tan(topo([s], TH + t)[0][0])[0]); en.append(t[np.argmin(np.abs(y))])
    R['STARLINK-30385 enters top edge at s'] = r3([np.min(en), np.mean(en), np.max(en)], 2)
    # shadow: is the sudden start of T2 an eclipse exit ?
    s = Satrec.twoline2rv(best[57788][2], best[57788][3]); f = []
    for t in np.arange(-400, -250, .5):
        _, r, _ = s.sgp4(JD0, (TH + t) / 86400); r = np.array(r); ob, M, vb, su = frames(TH + t); d = M.T @ su - r; f.append((t, np.degrees(np.arccos(-(r @ d) / np.linalg.norm(r) / np.linalg.norm(d))) - np.degrees(np.arcsin(6378.137 / np.linalg.norm(r)))))
    f = np.array(f); k = np.abs(f[:, 1]) < .267; R['T2_penumbra_exit'] = dict(from_s=float(f[k, 0].min()), to_s=float(f[k, 0].max()))
    save('a', R); return R


# ------------------------------------------------------------------ trail extraction
def path(k, sub=None):
    nid, tg, sp = IDENT[k]; b = nearest_sets()[nid]; t = np.arange(tg - 1, tg + sp + 1, .01); p, g, e = topo([Satrec.twoline2rv(b[2], b[3])], TH + t); return (t,) + tan2pix(vec2tan(p[0])[0])


def extract(k, im, obj, pth, hw=9):
    """offset of the trail from its chord in 1-px steps: likelihood fit of an empirical profile to unresampled pixels"""
    p0, p1, u, n, L = chord(k); Sg = np.arange(-12., int(L) + 14); P = []
    for y in range(max(0, int(min(p0[1], p1[1])) - 15), min(4176, int(max(p0[1], p1[1])) + 16)):
        xc = p0[0] + (y - p0[1]) * u[0] / u[1]; x = np.arange(max(0, int(xc) - 22), min(6252, int(xc) + 23))
        if len(x): r = np.c_[x - p0[0], np.full(len(x), y - p0[1])]; m = np.abs(r @ n) < hw + 4; P.append(np.c_[(r @ u)[m], (r @ n)[m], np.array(im[y, x[m]])])
    P = np.concatenate(P); P = P[(P[:, 0] >= Sg[0] - .5) & (P[:, 0] < Sg[-1] + .5)]; b = np.rint(P[:, 0] - Sg[0]).astype(int); o = np.argsort(b, kind='stable'); P, b = P[o], b[o]; cnt = np.bincount(b, minlength=len(Sg)); col = np.arange(len(b)) - np.concatenate([[0], np.cumsum(cnt)[:-1]])[b]
    N = np.full((len(Sg), cnt.max()), np.nan); V = N.copy(); N[b, col] = P[:, 1]; V[b, col] = P[:, 2]; ok = np.isfinite(V); c = np.zeros(len(Sg)); sg = 1.3 if k == 'T1' else 2.4
    for _ in range(25): d0 = np.where(ok, N - c[:, None], 0); w = np.where(ok & (np.abs(d0) < 4 * sg), np.exp(-d0**2 / (2 * (sg * 1.4)**2)), 0) * np.where(ok, V, 0); c = np.clip(c + np.clip((w * d0).sum(1) / np.maximum(w.sum(1), 1e-3) * 1.5, -1, 1), -8, 8)
    grid = np.arange(-12, 12.01, .25); good = np.ones(len(Sg), bool); A = np.nansum(np.where(np.abs(N - c[:, None]) < hw, V, 0), 1); kn = .8 if k == 'T1' else 1.; tk = np.r_[[-12] * 4, np.arange(-12 + kn, 12 - kn / 2, kn), [12] * 4]
    for _ in range(6):
        r = N - c[:, None]; use = ok & good[:, None] & (np.abs(r) < 12) & (A[:, None] > 0); f = (V / np.where(A > 0, A, 1)[:, None])[use]; ib = np.rint((r[use] + 12) / .25).astype(int); mv = np.zeros(len(grid)); wt = np.full(len(grid), 1e-3)
        for j in range(len(grid)):
            z = f[ib == j]
            if len(z) > 8: md = np.median(z); s = 1.4826 * np.median(np.abs(z - md)); mv[j] = np.clip(z, md - 3.5 * s, md + 3.5 * s).mean(); wt[j] = np.sqrt(len(z)) / max(s, 1e-9)
        e = np.abs(grid) > 10; mv -= np.average(mv[e], weights=wt[e]); s0 = make_lsq_spline(grid, mv, tk, 3, w=wt); sp = make_lsq_spline(grid, mv / s0.integrate(-9, 9), tk, 3, w=wt); ds = sp.derivative()
        for _ in range(8):
            r = N - c[:, None]; inn = ok & (np.abs(r) < hw); q = np.clip(np.where(ok, r, 0), -12, 12); t_ = np.where(inn, sp(q), 0); g2 = -A[:, None] * np.where(inn, ds(q), 0); mod = A[:, None] * t_; w = np.where(inn, 1 / ((np.maximum(mod, 0) + SKY) / GAIN + 30), 0); y = np.where(inn, V, 0) - mod
            a11, a12, a22, b1, b2 = [(w * z).sum(1) for z in (t_ * t_, t_ * g2, g2 * g2, t_ * y, g2 * y)]; det = a11 * a22 - a12**2; det = np.where(det <= 0, 1e30, det); A = A + (a22 * b1 - a12 * b2) / det; c = np.clip(c + np.clip((a11 * b2 - a12 * b1) / det, -.7, .7), -9, 9)
        x2 = (w * y * y).sum(1) / np.maximum(inn.sum(1) - 2, 1); ma = np.array([np.median(A[max(0, i - 40):i + 41]) for i in range(len(Sg))]); good = (x2 < 3) & (np.abs(A - ma) < .8 * ma) & (inn.sum(1) > 12)
    for x, y, a, bb in zip(obj['x'], obj['y'], obj['a'], obj['b']):
        z = np.array([x, y]) - p0
        if abs(z @ n) < hw + 4 and a < 30 and bb / a > .62: good[np.abs(Sg - z @ u) < max(5, 3.2 * a)] = False
    t, x, y = pth; z = np.c_[x - p0[0], y - p0[1]]; al = z @ u; i = np.argsort(al); T = np.interp(Sg, al[i], t[i]); T0 = np.interp(0, al[i], t[i]); pred = np.interp(Sg, al[i], (z @ n)[i]); e = c - pred; m = good & (Sg > 3) & (Sg < L - 3); q = np.polyfit(Sg[m], e[m], 1); off = (e - np.polyval(q, Sg)) * PX
    d = dict(S=Sg, t=T - T0, c=c, ec=np.sqrt(a11 / det), A=A, eA=np.sqrt(a22 / det), good=m, off=off, pred=pred, T=sp(grid), grid=grid, L=L, v=np.gradient(Sg * PX, T)); return d


def series():
    if not os.path.exists(SCR + 'series.pkl'): sub, o = frame(); save('series', {k: extract(k, sub, o, path(k)) for k in ('T1', 'T2')})
    return load('series')
def gd(k, a=None, b=None): d = series()[k]; g = d['good'].copy(); g &= True if a is None else (d['t'] >= a) & (d['t'] < b); return d['t'][g], d['off'][g], d['ec'][g] * PX, d['A'][g]
def fwhm(g, L): h = L.max() / 2; i = np.nonzero(L > h)[0]; return float(np.interp(-h, [-L[i[-1]], -L[i[-1] + 1]], [g[i[-1]], g[i[-1] + 1]]) - np.interp(h, [L[i[0] - 1], L[i[0]]], [g[i[0] - 1], g[i[0]]]))
def hp(x, y, w, kn): K = np.arange(x[0], x[-1], kn); return y - make_lsq_spline(x, y, np.r_[[x[0]] * 4, K[1:-1], [x[-1]] * 4], 3, w=w)(x)
def lsper(x, y, w, f):
    """least-squares sine at each frequency: amplitude and phase (blocks of 300 frequencies keep the memory small)"""
    f = np.atleast_1d(f); W = w**2; A, B = np.empty(len(f)), np.empty(len(f))
    for i in range(0, len(f), 300):
        p = 2 * np.pi * f[i:i + 300, None] * x; c, s = np.cos(p), np.sin(p); C, Q, cc, ss, cs = c @ (W * y), s @ (W * y), (c * c) @ W, (s * s) @ W, (c * s) @ W; D = cc * ss - cs**2; A[i:i + 300], B[i:i + 300] = (C * ss - Q * cs) / D, (Q * cc - C * cs) / D
    return np.hypot(A, B), np.arctan2(B, A)


# ------------------------------------------------------------------ turbulence model
LAM = 550e-9
def wind(which):
    if which in ('12Z', '00Z'):
        s = open(S + 'M5/dl_sounding/' + {'12Z': 'w_2024031320120000.html', '00Z': 'w_2024031420000000.html'}[which], errors='replace').read(); o = []
        for l in re.sub('<[^>]+>', '', s[max(s.find('<PRE'), s.find('<pre')):]).splitlines():
            if len(l) >= 57 and re.match(r'^ *\d+\.\d', l[:7]):
                try: h, d, f = float(l[7:14]), np.radians(float(l[42:49])), float(l[49:56]); o.append((h, -f * np.sin(d), -f * np.cos(d)))
                except ValueError: pass
    else: o = [(float(x['z_m']), float(x['u']), float(x['v'])) for x in csv.DictReader(open(os.path.join(HERE, 'weather', 'era5ml_baihuashan_20240313.csv'))) if x['time'].startswith('2024-03-13 21:00')]
    return np.array(sorted(o)).T


def layers(profile, n=36):
    e = np.r_[0, np.geomspace(20, 20000, n)]; h = np.sqrt(np.maximum(e[:-1], 8) * e[1:]); dh = np.diff(e); fa = (.00594 * (21 / 27)**2 * (1e-5 * (h + ALT))**10 * np.exp(-(h + ALT) / 1000) + 2.7e-16 * np.exp(-h / 1500)) * dh; gl = np.exp(-h / 100) * dh; w = {'HV': .55, 'ground': .85, 'high': .15}[profile]; return h, w * gl / gl.sum() + (1 - w) * fa / fa.sum()


def sky_motion(k):
    d = series()[k]; a, b, *_ = chord(k); r = []
    for s in (0, 1): t = pix2tan(*(a, b)[s]); rho = np.hypot(*t); c = np.arctan(rho); de = np.arcsin(np.cos(c) * np.sin(D0) + t[1] * np.sin(c) * np.cos(D0) / rho); ra = R0 + np.arctan2(t[0] * np.sin(c), rho * np.cos(D0) * np.cos(c) - t[1] * np.sin(D0) * np.sin(c)); z = erfa.atco13(ra, de, 0, 0, 0, 0, JD0, (TH + {'T1': -100.2, 'T2': -299.6}[k]) / 86400, DUT1, LON, LAT, ALT, 0, 0, 0, 5, .5, .55); r.append((z[0], np.pi / 2 - z[1]))
    v = np.array([(r[1][0] - r[0][0]) * np.cos(r[0][1]), r[1][1] - r[0][1]]); T = np.interp(d['L'], d['S'], d['t']); return dict(az=(r[0][0] + r[1][0]) / 2, el=(r[0][1] + r[1][1]) / 2, sweep=v / np.hypot(*v), om=np.hypot(*v) / T)


class Air:
    """frozen-flow layers, von Karman spectrum, annular aperture, sight line sweeping with the satellite; seeing = long exposure, 550 nm, along the sight line"""
    def __init__(s, m, D=.279, obs=.41, L0=25., wnd='00Z', profile='HV', wfloor=0., smear=0.):
        s.D, s.obs, s.L0, s.smear, s.va = D, obs, L0, smear, m['om'] * AS; s.h, s.fr = layers(profile); s.r = s.h / np.sin(m['el']); H, U, V = wind(wnd); u, v = np.interp(s.h + ALT, H, U), np.interp(s.h + ALT, H, V); sp = np.hypot(u, v); k = np.where((sp < wfloor) & (s.h < 600), wfloor / np.maximum(sp, 1e-3), 1); u, v = u * k, v * k
        a, e, sw = m['az'], m['el'], m['sweep']; vr = np.stack([m['om'] * s.r * sw[0] - (u * np.cos(a) - v * np.sin(a)), m['om'] * s.r * sw[1] + (u * np.sin(a) + v * np.cos(a)) * np.sin(e)], 1); s.V = np.maximum(np.hypot(*vr.T), .05); s.cg = vr @ np.array([-sw[1], sw[0]]) / s.V
    def _k(s, f, V, y): kx = f[:, None] / V; k2 = kx**2 + y**2; x = np.pi * s.D * np.sqrt(k2); xo = s.obs * x; return kx, k2, .0229 * (k2 + s.L0**-2)**(-11 / 6), (2 * j1(x) / x - s.obs**2 * 2 * j1(xo) / xo) / (1 - s.obs**2)
    def psd(s, f, seeing, axis='t'):
        r0m = (.976 * LAM / (seeing / AS))**(-5 / 3); y = np.r_[-np.geomspace(1e-3, 60, 130)[::-1], np.geomspace(1e-3, 60, 130)]; o = np.zeros(len(f))
        for V, c, fr in zip(s.V, s.cg, s.fr): kx, k2, W, G = s._k(f, V, y); q = np.sqrt(max(0, 1 - c * c)); kn = kx * c + y * q if axis == 't' else kx * q - y * c; o += 2 * np.trapezoid(LAM**2 * kn**2 * W * G**2, y, axis=1) * r0m * fr / V
        return o * AS**2 * np.exp(-4 * np.pi**2 * f**2 * s.smear**2)
    def scint(s, f, seeing, src=(0, 0, 0)):
        r0m = (.976 * LAM / (seeing / AS))**(-5 / 3); y = np.r_[-np.geomspace(1e-3, 80, 170)[::-1], np.geomspace(1e-3, 80, 170)]; o = np.zeros(len(f))
        for V, c, r, fr in zip(s.V, s.cg, s.r, s.fr): kx, k2, W, G = s._k(f, V, y); q = np.sqrt(max(0, 1 - c * c)); vs = (src[0] * np.sinc((kx * c + y * q) * r * src[1] / AS) + 1 - src[0]) * np.exp(-2 * np.pi**2 * ((kx * q - y * c) * r * src[2] / AS)**2); s2 = np.mean([np.sin(np.pi * l * r * k2)**2 * (LAM / l)**2 for l in (.45e-6, .55e-6, .65e-6)], 0); o += 2 * np.trapezoid(4 * W * s2 * G**2 * vs**2, y, axis=1) * r0m * fr / V
        return o


def air_link(a, f, lo, hi, seeing=3.):
    """slope of brightness against -(offset velocity)/(sweep speed) that turbulence alone produces when the wind crosses the sweep"""
    r0m = (.976 * LAM / (seeing / AS))**(-5 / 3); y = np.r_[-np.geomspace(1e-3, 80, 170)[::-1], np.geomspace(1e-3, 80, 170)]; C = np.zeros(len(f)); v = a.va / AS
    for V, c, r, fr in zip(a.V, a.cg, a.r, a.fr): kx, k2, W, G = a._k(f, V, y); C -= 2 * np.trapezoid(2 * np.sin(np.pi * LAM * r * k2) * 2 * np.pi * f[:, None] * LAM * (kx * c + y * np.sqrt(max(0, 1 - c * c))) / v * W * G**2, y, axis=1) * r0m * fr / V
    X = (2 * np.pi * f)**2 * a.psd(f, seeing) / a.va**2; m = (f >= lo) & (f < hi); return np.trapezoid(C[m], f[m]) / np.trapezoid(X[m], f[m])


def synth(air, seeing, n, dt, m, rng, N=16384):
    f = np.fft.rfftfreq(N, dt); fm = np.r_[1e-3, np.geomspace(.02, f[-1], 110)]; P = np.exp(np.interp(np.log(np.maximum(f, 1e-3)), np.log(fm), np.log(air.psd(fm, seeing)))); F = np.sqrt(P * N / dt / 4) * (rng.normal(size=(m, len(f))) + 1j * rng.normal(size=(m, len(f)))); F[:, 0] = 0; return np.fft.irfft(F, N, axis=1)[:, :n]


BANDS = [(.6, 5), (5, 8), (8, 11), (11, 15), (15, 70), (80, 200)]
def native(k, a=None, b=None, col='off'):
    """1-px samples without resampling; masked steps get the local mean plus formal noise"""
    d = series()[k]; m = (d['S'] >= 3) & (d['S'] <= d['L'] - 3); g = d['good'][m]; t = d['t'][m]; y = d[col][m].copy(); e = d['ec'][m] * PX if col == 'off' else d['eA'][m]; o = np.ones(9); w = np.convolve(g * 1., o, 'same'); q = np.convolve(np.where(g, y, 0), o, 'same')[w > 0] / w[w > 0]; y[~g] = np.interp(t, t[w > 0], q)[~g] + np.random.default_rng(1).normal(size=(~g).sum()) * np.median(e[g]); s = np.ones(len(t), bool) if a is None else (t >= a) & (t < b); return t[s], y[s], float(np.sqrt(np.mean(e[g]**2)))


_W = {}
def bandrms(y, dt):
    """multitaper band rms, straight line and 72 Hz sine removed, white floor (350-600 Hz) subtracted"""
    y = np.atleast_2d(y); n = y.shape[1]; x = np.arange(n) * dt; X = np.stack([np.ones(n), x, np.cos(2 * np.pi * 72 * x), np.sin(2 * np.pi * 72 * x)], 1); y = y - (y @ np.linalg.pinv(X).T) @ X.T; w = _W.setdefault(n, dpss(n, 2, 3)); N = int(2**np.ceil(np.log2(n)) * 2); P = (np.abs(np.fft.rfft(y[:, None] * w[None], N, axis=2))**2).mean(1) * dt * 2; f = np.fft.rfftfreq(N, dt); fl = P[:, (f > 350) & (f < 600)].mean(1); P = P - fl[:, None]
    return np.stack([np.sqrt(np.maximum(0, P[:, (f >= a) & (f < b)].sum(1) * f[1])) for a, b in BANDS], 1), fl


# ------------------------------------------------------------------ c: ringing
def step_c():
    R = {}; rng = np.random.default_rng(3); t, o, e, A = gd('T1'); T_ = series()['T1']; R['T1'] = dict(rms_arcsec=float(o.std()), pp_arcsec=float(np.ptp(o)), error_per_step=float(np.median(e)), local_fwhm_px=fwhm(T_['grid'], T_['T'])); d2 = series()['T2']; q = gd('T2'); R['T2'] = dict(rms_arcsec=float(q[1].std()), error_per_step=float(np.median(q[2])), rms_noise_subtracted=float(np.sqrt(q[1].var() - np.mean(q[2]**2))), local_fwhm_px=fwhm(d2['grid'], d2['T']))
    # damped sine + correlated noise, 3 ms bins, 0-3.5 s
    i = np.floor(t / .003).astype(int); k = (t < 3.5) & (t > 0); w = 1 / e[k]**2; W = np.bincount(i[k], w); g = W > 0; Tb = np.bincount(i[k], w * t[k])[g] / W[g]; Y = np.bincount(i[k], w * o[k])[g] / W[g]; E2 = 1 / W[g]; D = np.abs(Tb[:, None] - Tb)
    cov = lambda p: p[0]**2 * np.exp(-D / p[1]) + p[2]**2 * (1 + np.sqrt(3) * D / p[3]) * np.exp(-np.sqrt(3) * D / p[3]) + np.diag(E2); B = np.stack([np.ones_like(Tb), Tb, np.cos(2 * np.pi * 72.02 * Tb), np.sin(2 * np.pi * 72.02 * Tb)], 1)
    def sig(f, ta, ons): return np.concatenate([np.stack([np.where(Tb >= x, np.exp(-np.maximum(Tb - x, 0) / ta), 0) * h(2 * np.pi * f * (Tb - x)) for h in (np.cos, np.sin)], 1) for x in ons], 1)
    def ll(L, X):
        z = solve_triangular(L, np.c_[Y, X], lower=True); c, *_ = np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=None); r = z[:, 0] - z[:, 1:] @ c; return -.5 * r @ r - np.log(np.diag(L)).sum(), c
    def tot(q):
        try: return -ll(cholesky(cov(np.exp(q[:4])), lower=True), np.c_[B, sig(q[4], np.exp(q[5]), (1.52, 1.872))])[0]
        except np.linalg.LinAlgError: return 1e9
    r = minimize(tot, np.r_[np.log([2.9, 3.6, .43, .01]), 9.2, np.log(1.)], method='Nelder-Mead', options=dict(maxiter=120, fatol=.1)); L = cholesky(cov(np.exp(r.x[:4])), lower=True); base = ll(L, B)[0]; step = np.stack([(Tb >= x) * 1. for x in (1.52, 1.872)], 1); fs = np.arange(8.8, 9.71, .1); ts = np.array([.5, .7, .8, .9, 1., 1.2, 1.4, 1.7, 2., 2.5, 3.5, 5, 10])
    for nm, ons, X in (('one kick', (1.52,), B), ('two kicks', (1.52, 1.872), B), ('one kick + two steps', (1.52,), np.c_[B, step]), ('two kicks + two steps', (1.52, 1.872), np.c_[B, step])):
        G = np.array([[ll(L, np.c_[X, sig(f, ta, ons)])[0] for ta in ts] for f in fs]); a, b = np.unravel_index(np.argmax(G), G.shape); p = np.exp(G.max(1) - G.max()); m = (p * fs).sum() / p.sum(); tp = ts[G.max(0) > G.max() - 2]; c = ll(L, np.c_[X, sig(fs[a], ts[b], ons)])[1][X.shape[1]:]
        R.setdefault('ringing_fits', {})[nm] = dict(dlogL=float(G.max() - base), f_Hz=float(m), f_err=float(np.sqrt((p * (fs - m)**2).sum() / p.sum())), tau_s=float(ts[b]), tau_2sigma=r3([tp.min(), tp.max()], 1), amplitudes=r3([np.hypot(*c[2 * j:2 * j + 2]) for j in range(len(ons))], 2))
    # phase of the later ringing extrapolated back; observed crests
    dt = .0008; gr = np.arange(t[0], t[-1], dt); y = np.interp(gr, t, o); lp = np.convolve(y, np.hanning(45) / np.hanning(45).sum(), 'same'); m = (gr > 1.95) & (gr < 3.35); x = gr[m]; best = (1e9,)
    for f in np.arange(8.9, 9.6, .02):
        for ta in (.7, 1, 1.4, 2, 4):
            d = np.exp(-(x - 1.95) / ta); X = np.stack([d * np.cos(2 * np.pi * f * x), d * np.sin(2 * np.pi * f * x), np.ones_like(x), x, x**2, x**3] + [np.maximum(0, x - c)**3 for c in np.arange(2.15, 3.3, .2)], 1); c, *_ = np.linalg.lstsq(X, y[m], rcond=None); q = ((y[m] - X @ c)**2).sum()
            if q < best[0]: best = (q, f, ta, c)
    _, f, ta, c = best; cr = (np.arctan2(c[1], c[0]) / 2 / np.pi + np.arange(40)) / f; pk = gr[find_peaks(lp, prominence=.5)[0]]; R['phase'] = dict(fit_window_s=[1.95, 3.35], f_Hz=float(f), amplitude_at_1p95s=float(np.hypot(c[0], c[1])), crests_extrapolated_s=r3(cr[(cr > 1.35) & (cr < 1.8)]), crests_observed_s=r3(pk[(pk > 1.35) & (pk < 1.8)]), first_step_s=1.520, offset_1p447s=float(np.interp(1.447, gr, np.convolve(y, np.ones(5) / 5, 'same'))), offset_1p517s=float(np.interp(1.517, gr, np.convolve(y, np.ones(5) / 5, 'same'))))
    # spectrum before / during / after the event (excitation of other frequencies)
    X = np.stack([np.cos(2 * np.pi * 72.02 * gr), np.sin(2 * np.pi * 72.02 * gr)], 1); y72 = y - X @ np.linalg.lstsq(X, sosfiltfilt(butter(4, 60, 'high', fs=1250, output='sos'), y), rcond=None)[0]
    def bp(a, b, lo, hi): z = y72[(gr >= a) & (gr < b)]; z = z - np.polyval(np.polyfit(np.arange(len(z)), z, 1), np.arange(len(z))); P = (np.abs(np.fft.rfft(z * dpss(len(z), 2.5, 4), axis=1))**2).mean(0) * dt * 2; f = np.fft.rfftfreq(len(z), dt); return float(P[(f >= lo) & (f < hi)].mean())
    R['psd_arcsec2_per_Hz'] = {'%d-%d Hz' % b: {n: bp(*w, *b) for n, w in dict(before=(.05, 1.35), event=(1.45, 2.25), after=(2.3, 3.4)).items()} for b in ((42, 55), (90, 110))}
    # do the two jolts share a waveform ? surrogates carry the same spectrum plus two identical steps
    i1, i2 = [int((x - gr[0]) / dt) for x in (1.520, 1.872)]; N = 4096; stepf = lambda i: -2.7 * np.clip((np.arange(len(y)) - i) * dt / .007 + .5, 0, 1); ev = (gr > 1.3) & (gr < 2.35); q = (y72 - stepf(i1) - stepf(i2))[ev]; q = q - np.polyval(np.polyfit(np.arange(len(q)), q, 2), np.arange(len(q))); P = np.exp(np.convolve(np.log(np.abs(np.fft.rfft(q * np.hanning(len(q)), N))**2 + 1e-12), np.ones(9) / 9, 'same')); sos = butter(3, [15, 200], 'band', fs=1250, output='sos'); a0 = i1 - 700; NS = 4000
    F = np.sqrt(P) * (rng.normal(size=(NS, len(P))) + 1j * rng.normal(size=(NS, len(P)))); Z = np.fft.irfft(F, N, axis=1)[:, :1800]; Z *= q.std() / Z.std(1)[:, None]; Z = Z + (stepf(i1) + stepf(i2))[a0:a0 + 1800]
    def rep(z, i, a, Ln):
        z = np.atleast_2d(z); n = int(Ln / dt); s = i + int(a / dt); w = z[:, s:s + n] - z[:, s:s + n].mean(1)[:, None]; b = np.full(len(z), -1.)
        for l in range(-12, 13): v = z[:, s + i2 - i1 + l:s + i2 - i1 + l + n]; v = v - v.mean(1)[:, None]; b = np.maximum(b, (w * v).sum(1) / np.sqrt((w * w).sum(1) * (v * v).sum(1)))
        return b
    zf = sosfiltfilt(sos, y72); Zf = sosfiltfilt(sos, Z, axis=1); R['repeated_waveform'] = dict(separation_s=.351)
    for nm, a, Ln in (('-10..+90 ms', -.01, .10), ('+12..+112 ms (step excluded)', .012, .10)): r0 = float(rep(zf, i1, a, Ln)[0]); s = rep(Zf, 700, a, Ln); R['repeated_waveform'][nm] = dict(correlation=r0, surrogate_median=float(np.median(s)), surrogate_99pct=float(np.percentile(s, 99)), p=float(np.mean(s >= r0)), surrogates=NS)
    oth = []; n = int(.1 / dt); w = zf[i1 - 12:i1 - 12 + n]
    for s in range(0, len(zf) - n, 3):
        if not (i1 - 2 * n < s < i2 + 2 * n): oth.append(np.corrcoef(w, zf[s:s + n])[0, 1])
    R['repeated_waveform']['highest correlation elsewhere in T1'] = float(np.max(oth))
    # turbulence Monte Carlo with look-elsewhere: windowed narrow-band rms at any frequency, steps, swings
    tn, yn, _ = native('T1'); n = len(yn); dn = (tn[-1] - tn[0]) / (n - 1); N = 16384; f = np.fft.rfftfreq(N, dn); fc = np.arange(6, 40.1, 1.5); Wd = int(1.1 / dn); mot = sky_motion('T1')
    def stats(Y):
        Y = np.atleast_2d(Y); x = np.linspace(-1, 1, n); X = np.stack([np.ones(n), x], 1); Y = Y - (Y @ np.linalg.pinv(X).T) @ X.T; F = np.fft.rfft(Y, N, axis=1); a = np.zeros((len(Y), len(fc)))
        for i, q in enumerate(fc): z = np.cumsum(np.fft.irfft(F * ((f >= q - 1.5) & (f < q + 1.5)), N, axis=1)[:, :n]**2, 1); a[:, i] = np.sqrt((z[:, Wd:] - z[:, :-Wd]).max(1) / Wd)
        s = uniform_filter1d(Y, 5, axis=1); l = uniform_filter1d(Y, 9, axis=1); w2 = int(.2 / dn); return a, np.abs(s[:, 10:] - s[:, :-10]).max(1), (maximum_filter1d(l, w2, axis=1) - minimum_filter1d(l, w2, axis=1)).max(1)
    ob = stats(yn); res = {3.: [], 4.: []}; prof = {}
    for D, pr, wn, wf, s in itertools.product((.19, .279), ('HV', 'ground', 'high'), ('00Z', 'era5'), (0., 10.), (3., 4.)): q = stats(synth(Air(mot, D=D, wnd=wn, profile=pr, wfloor=wf, smear=dn), s, n, dn, 70, rng)); res[s].append(q); prof.setdefault('%s, seeing %.0f' % (pr, s), []).append(q[1])
    R['turbulence_MC'] = dict(observed=dict(rms_9Hz_window=float(ob[0][0, 2]), step_7p8ms=float(ob[1][0]), swing_0p2s=float(ob[2][0])))
    for s, v in res.items(): a = np.concatenate([x[0] for x in v]); b = np.concatenate([x[1] for x in v]); c = np.concatenate([x[2] for x in v]); R['turbulence_MC']['seeing %.0f' % s] = dict(trails=len(a), rms_9Hz_max=float(a[:, 2].max()), rms_any_band_above_6Hz_max=float(a.max()), fraction_ringing=float(np.mean((a >= ob[0][0, 2]).any(1))), step_max=float(b.max()), fraction_step=float(np.mean(b >= ob[1][0])), swing_max=float(c.max()), fraction_swing=float(np.mean(c >= ob[2][0])))
    R['turbulence_MC']['step by height profile'] = {k: dict(max=float(np.max(v)), fraction=float(np.mean(np.concatenate(v) >= ob[1][0]))) for k, v in prof.items()}
    # purity of the tone, independent of the strength of the turbulence
    H = 1 / (1 + np.exp(-(f - 5) / .25)) / (1 + np.exp(np.minimum((f - 15) / .4, 50))); Lw = int(1.9 / dn)
    def pure(Y, i0s):
        x = np.linspace(-1, 1, n); X = np.stack([np.ones(n), x], 1); Y = np.atleast_2d(Y); Y = Y - (Y @ np.linalg.pinv(X).T) @ X.T; Z = np.fft.irfft(np.fft.rfft(Y, N, axis=1) * H, N, axis=1)[:, :n]; b = np.zeros(len(Z)); x = np.arange(Lw) * dn
        for ta in (.4, .7, 1, 1.5, 2.5, 5):
            for q in np.arange(6, 14.01, .125):
                c = np.exp(-x / ta) * np.cos(2 * np.pi * q * x); s = np.exp(-x / ta) * np.sin(2 * np.pi * q * x); cc, ss, cs = c @ c, s @ s, c @ s
                for i0 in i0s: z = Z[:, i0:i0 + Lw]; C, Q = z @ c, z @ s; b = np.maximum(b, (C * C * ss - 2 * C * Q * cs + Q * Q * cc) / (cc * ss - cs * cs) / (z**2).sum(1))
        return b
    pt = np.concatenate([pure(synth(Air(mot, D=D, wnd=wn, profile=pr, wfloor=wf, smear=dn), 3., n, dn, 400, rng), (0, n // 4, n // 2, n - Lw - 1)) for D, pr, wn, wf in ((.279, 'HV', '00Z', 0.), (.279, 'ground', 'era5', 10.), (.19, 'high', '00Z', 10.), (.279, 'ground', '00Z', 0.), (.19, 'HV', 'era5', 10.))]); R['tone_purity'] = dict(observed=float(pure(yn, (int(np.argmin(np.abs(tn - 1.5))),))[0]), turbulence_median=float(np.median(pt)), turbulence_max=float(pt.max()), trails=len(pt))
    # atmospheric wave needed to imitate the ringing
    R['wave_temperature_amplitude_K'] = {}
    for h in (50., 1000., 5000., 10000.): Tm = 283 - 6.5e-3 * h; dn_ = 77.6e-6 * 880 * np.exp(-h / 8000) / Tm**2; V = np.hypot(mot['om'] * h * 1.41, 3.); th = 1.6 / AS; R['wave_temperature_amplitude_K']['%g m' % h] = dict(wavelength_m=float(V / 9.25), thin_billow=float(th * 7 / (2 * np.pi * dn_ * 1.41)), deep_wave=float(th * np.pi / (2 * np.pi * dn_ * 1.41)))
    # brightness scatter after the steps
    b = A / uniform_filter1d(A, 401); R['brightness_rms_after_steps'] = {'%.2f-%.2f s' % w: float(b[(t >= w[0]) & (t < w[1])].std()) for w in ((.1, 1.35), (1.52, 1.62), (1.87, 1.97), (2.6, 3.4))}
    sub, _ = frame(); d = series()['T1']; p0, _, u, n_, _ = chord('T1'); R['T1_local_fwhm_px'] = {}      # width of the re-centred trail around the jolts
    for a_, b_ in ((.1, 1.3), (1.48, 1.517), (1.528, 1.565), (1.83, 1.868), (1.88, 1.91), (2.6, 3.4)):
        m = d['good'] & (d['t'] >= a_) & (d['t'] < b_); P = p0 + np.outer([d['S'][m].min(), d['S'][m].max()], u); x0, x1, y0, y1 = int(P[:, 0].min()) - 12, int(P[:, 0].max()) + 13, max(0, int(P[:, 1].min()) - 12), int(P[:, 1].max()) + 13; Y_, X_ = np.mgrid[y0:y1, x0:x1]; r_ = np.stack([X_ - p0[0], Y_ - p0[1]], -1); s_, q_ = r_ @ u, r_ @ n_; k_ = np.isin(np.rint(s_), d['S'][m]) & (np.abs(q_) < 14); v = np.array(sub[y0:y1, x0:x1])[k_] / np.interp(s_[k_], d['S'], d['A']); dn_ = q_[k_] - np.interp(s_[k_], d['S'], d['c']); g_ = np.arange(-6, 6.01, .4); i_ = np.rint((dn_ + 6) / .4).astype(int); R['T1_local_fwhm_px']['%.2f-%.2f s' % (a_, b_)] = fwhm(g_, np.array([v[i_ == j].mean() for j in range(len(g_))]))
    save('c', R); return R


# ------------------------------------------------------------------ d: 72 Hz line
def render(k, wx, wy, flux, sg, rng):
    """trail along the SGP4 path with a wobble in arcsec toward east and north, constant light per second, pixel-integrated Gaussian, noise"""
    a, b, u, n, L = chord(k); t, x, y = path(k); tt = np.arange(t[0], t[-1], 2e-4); X, Y = np.interp(tt, t, x), np.interp(tt, t, y); z = np.c_[X, Y] - a; al = z @ u; T = tt - np.interp(0, al, tt); c = np.interp(L / 2, al, z @ n); X, Y = X - c * n[0], Y - c * n[1]; v = np.hypot(np.gradient(X), np.gradient(Y)); X, Y = X - wx(T) / PX, Y + wy(T) / PX; m = (X > -8) & (X < 6260) & (Y > -8) & (Y < 4184); X, Y, v = X[m], Y[m], v[m]; o = np.arange(-7, 8); E = lambda q: .5 * (erf((q + .5) / sg / 2**.5) - erf((q - .5) / sg / 2**.5)); ix, iy = np.rint(X).astype(int), np.rint(Y).astype(int); P = (flux * v)[:, None, None] * E(iy[:, None] + o - Y[:, None])[:, :, None] * E(ix[:, None] + o - X[:, None])[:, None, :]; yy = np.broadcast_to((iy[:, None] + o)[:, :, None], P.shape); xx = np.broadcast_to((ix[:, None] + o)[:, None, :], P.shape); g = (yy >= 0) & (yy < 4176) & (xx >= 0) & (xx < 6252); im = np.zeros((4176, 6252), np.float32); np.add.at(im, (yy[g], xx[g]), P[g].astype(np.float32)); return im + rng.normal(size=im.shape).astype(np.float32) * np.sqrt((im + SKY) / GAIN + 30).astype(np.float32)


def axis_of(k, d, f0, win=None, sp=1.):
    """offset and brightness amplitudes at f0, their phase difference and the direction of a straight-line motion that explains both"""
    g = d['good'] if win is None else d['good'] & (d['t'] >= win[0]) & (d['t'] < win[1]); t, y, A = d['t'][g], d['off'][g], d['A'][g]; w = np.ones(len(t)); kn = .025 if f0 > 30 else 9; z = hp(t, y, w, kn) if kn < 1 else y - np.polyval(np.polyfit(t, y, 3), t); b = A / make_lsq_spline(t, A, np.r_[[t[0]] * 4, np.arange(t[0], t[-1], .35)[1:-1], [t[-1]] * 4], 3)(t) - 1; a, p = lsper(t, z, w, f0); q, pb = lsper(t, b, w, f0); nb = f0 + np.r_[np.arange(-10, -3, .25), np.arange(3, 10.1, .25)] if f0 > 30 else np.r_[np.arange(5.5, 8, .25), np.arange(10.7, 14, .25)]; bg = np.sqrt(np.mean(lsper(t, b, w, nb)[0]**2) / 2); v = d['v'][g].mean(); r = q[0] * np.cos(pb[0] - p[0] - np.pi / 2) * v / (2 * np.pi * f0 * a[0]); e = bg * v / (2 * np.pi * f0 * a[0]); return dict(offset_amp=float(a[0]), brightness_amp=float(q[0]), brightness_noise=float(bg), phase_difference_deg=float(np.degrees(np.angle(np.exp(1j * (pb[0] - p[0]))))), along_over_cross=float(r), PA_deg=pa(k, r, 1), PA_range=sorted(r3([pa(k, r - e, 1), pa(k, r + e, 1)], 0)))


def step_d():
    R = {}; f72 = {}; rng = np.random.default_rng(8)
    for k in ('T1', 'T2'):
        d = series()[k]; g = d['good']; t, y = d['t'][g], d['off'][g]; w = 1 / np.sqrt((d['ec'][g] * PX)**2 + .08**2); a, b, u, n, L = chord(k); Sg = d['S'][g]; o = {}
        for nm, X in (('time', t), ('distance along trail', Sg), ('row number', a[1] + Sg * u[1] + d['c'][g] * n[1]), ('column number', -(a[0] + Sg * u[0] + d['c'][g] * n[0]))):
            i = np.argsort(X, kind='stable'); X = np.maximum.accumulate(X[i] - X[i][0]) + 1e-9 * np.arange(len(X)); sc = (X[-1] - X[0]) / (t[-1] - t[0]); z = hp(X, y[i], w[i], .025 * sc); f = np.arange(30, 600, .05) / sc; A, _ = lsper(X, z, w[i], f); j = np.argmax(A); fz = np.linspace(f[j] - .15 / sc, f[j] + .15 / sc, 301); B, _ = lsper(X, z, w[i], fz); m = np.abs(f * sc - fz[np.argmax(B)] * sc) > 3; o[nm] = dict(peak_equivalent_Hz=float(fz[np.argmax(B)] * sc), peak_cycles_per_unit=float(fz[np.argmax(B)]), amplitude_arcsec=float(B.max()), next_highest_arcsec=float(A[m].max()))
            if nm == 'time': f72[k] = float(fz[np.argmax(B)]); zt, wt = z, w
        # frequency error: the same line injected at neighbouring frequencies into the real residuals
        A, p = lsper(t, zt, wt, f72[k]); res = zt - A[0] * np.cos(2 * np.pi * f72[k] * t - p[0]); E = [np.argmax(lsper(t, res + A[0] * np.cos(2 * np.pi * (f72[k] + q) * t - p[0]), wt, f72[k] + q + np.arange(-.1, .1, .004))[0]) * .004 - .1 for q in np.r_[-9:-2.5:.5, 3:9.5:.5]]; o['frequency_error_Hz'] = float(np.std(E))
        ed = np.linspace(t[0], t[-1], 9 if k == 'T1' else 6); ph = [lsper(t[m], zt[m], wt[m], f72[k])[1][0] for m in [(t >= x) & (t < z) for x, z in zip(ed[:-1], ed[1:])]]; tc = np.interp(Sg, [Sg[0], Sg[-1]], [t[0], t[-1]]); o['phase_error_of_constant_speed_axis_deg'] = float(np.abs(t - tc).max() * f72[k] * 360); pc = [lsper(tc[m], zt[m], wt[m], f72[k])[1][0] for m in [(t >= x) & (t < z) for x, z in zip(ed[:-1], ed[1:])]]; o['phase_along_trail_deg'] = dict(SGP4_speed=r3(np.degrees(np.unwrap(ph) - ph[0]), 0), constant_speed=r3(np.degrees(np.unwrap(pc) - pc[0]), 0)); o['axis'] = axis_of(k, d, f72[k]); R[k] = o
        if k == 'T1': ks = np.arange(0, 2.01, .02); am = [lsper(tc + q * (t - tc), zt, wt, np.arange(71.6, 72.4, .02))[0].max() for q in ks]; vv = d['v'][g]; R['T1_speed_change'] = dict(SGP4_percent=float(100 * (vv[-1] / vv[0] - 1)), from_72Hz_line_percent=float(100 * (vv[-1] / vv[0] - 1) * ks[np.argmax(am)]))
    fr = np.arange(15, 400, .05); Q = {}      # lines above 3.3 x the local median in both trails (within 0.4 Hz)
    for k in ('T1', 'T2'): d = series()[k]; g = d['good']; w = 1 / np.sqrt((d['ec'][g] * PX)**2 + .08**2); A, _ = lsper(d['t'][g], hp(d['t'][g], d['off'][g], w, .05), w, fr); q = A / median_filter(A, 241); Q[k] = maximum_filter1d(q, 17)
    m = np.nonzero(np.minimum(Q['T1'], Q['T2']) > 3.3)[0]; R['lines_in_both_trails_Hz'] = [float(np.mean(fr[x])) for x in np.split(m, np.nonzero(np.diff(m) > 10)[0] + 1)] if len(m) else []
    f = np.geomspace(5, 300, 120); R['turbulence_only_along_over_cross'] = {wn: r3([air_link(Air(sky_motion('T1'), wnd=wn), f, lo, hi) for lo, hi in ((8, 11), (60, 85))], 2) for wn in ('00Z', '12Z', 'era5')}
    R['frequency_ratio_T1_T2'] = f72['T1'] / f72['T2']; R['frequency_ratio_error'] = float(np.hypot(R['T1']['frequency_error_Hz'], R['T2']['frequency_error_Hz']) / 72)
    R['ringing_axis'] = axis_of('T1', series()['T1'], 9.2, (1.5, 3.35))
    # injections: straight trail (any line made by the method ?), known wobble along two directions
    none = lambda T: 0 * T; e_ = np.zeros(0, dtype=[(c, float) for c in 'xyab']); inj = {}
    for k, fl, sg in (('T1', 8430., 1.), ('T2', 5480., 2.15)): d = extract(k, render(k, none, none, fl, sg, rng), e_, path(k)); g = d['good']; f = np.arange(20, 600, .1); A, _ = lsper(d['t'][g], d['off'][g], np.ones(g.sum()), f); inj[k + ' straight'] = dict(rms=float(d['off'][g].std()), largest_line_20_600Hz=float(A.max()), at_72Hz=float(A[np.abs(f - 72) < .3].max()))
    for q in (90., 150.):
        s, c = np.sin(np.radians(q)), np.cos(np.radians(q)); w = lambda T: 1.6 * np.sin(2 * np.pi * 9.2 * T) + .24 * np.sin(2 * np.pi * 72 * T); d = extract('T1', render('T1', lambda T: s * w(T), lambda T: c * w(T), 8430., 1., rng), e_, path('T1')); inj['wobble along PA %.0f' % q] = dict(recovered_PA_72Hz=axis_of('T1', d, 72.)['PA_deg'], recovered_PA_9Hz=axis_of('T1', d, 9.2)['PA_deg'])
    R['injections'] = inj
    # template-free repeat on the uncalibrated frame: Gaussian-window centroid of every row
    raw = fits.getdata(os.path.join(FITSDIR, 'NGC4151_2024-03-14_300sec_0117.fit')).astype(float)
    for k, sg in (('T1', 1.35), ('T2', 2.4)):
        d = series()[k]; a, b, u, n, L = chord(k); y = np.arange(int(max(8, a[1] + 4)), int(b[1]) - 6); xl = a[0] + (y - a[1]) * u[0] / u[1]; ix = np.rint(xl).astype(int); X = ix[:, None] + np.arange(-14, 15); ok = (X >= 0) & (X < 6252); V = np.where(ok, raw[y[:, None], np.clip(X, 0, 6251)], np.nan); V = np.nan_to_num(V - np.nanmedian(V[:, np.r_[0:5, 24:29]], 1)[:, None]); xc = xl.copy()
        for _ in range(40): W = V * np.exp(-(X - xc[:, None])**2 / (2 * (sg * 1.6)**2)); xc += np.clip(1.4 * (W * (X - xc[:, None])).sum(1) / np.maximum(W.sum(1), 1), -.6, .6)
        s = (y - a[1]) / u[1] + (xc - xl) * u[0]; off = -(xc - xl) * abs(n[0]) * PX - np.interp(s, d['S'], d['pred']) * PX; t = np.interp(s, d['S'], d['t']); r = off - np.convolve(off, np.ones(31) / 31, 'same'); g = (np.interp(s, d['S'], d['good'] * 1.) > .99) & (np.abs(r) < 6 * np.median(np.abs(r))); i = np.argsort(t[g]); t, off = t[g][i] + 1e-9 * np.arange(g.sum()), off[g][i]; w = np.ones(len(t)); z = hp(t, off, w, .025); f = np.arange(30, 500, .03); A, _ = lsper(t, z, w, f); R[k]['raw_frame_row_centroids'] = dict(strongest_line_Hz=float(f[np.argmax(A)]), amplitude_arcsec=float(A.max()))
    save('d', R); return R


# ------------------------------------------------------------------ e: T2 against turbulence
def edge_sigma():
    sub, _ = frame(); d = series()['T2']; a, b, u, n, L = chord('T2'); yy, xx = np.mgrid[840:930, 1320:1420]; r = np.stack([xx - a[0], yy - a[1]], -1); s, c = r @ u, r @ n; v = np.array(sub[840:930, 1320:1420]); ok = (np.abs(c) < 7) & ~((xx > 1364) & (xx < 1370) & (yy > 886) & (yy < 892)); e = np.arange(-25, 40, 1.); F = np.array([v[ok & (np.abs(s - x) < .5)].mean() * 14 for x in e]); p, C = curve_fit(lambda x, q, x0, sg: q * .5 * (1 + erf((x - x0) / sg / np.sqrt(2))), e, F, p0=(5000, -8, 2)); return float(abs(p[2])), float(np.sqrt(C[2, 2])), float(p[1])


def step_e():
    R = {}; rng = np.random.default_rng(11); es = edge_sigma(); R['T2_leading_edge'] = dict(sigma_px=es[0], err=es[1], start_px=es[2], sigma_ms=es[0] * PX / 1.6475); segs = {'T2 whole': ('T2', None, None, es[0]), 'T1 0.02-0.70 s': ('T1', .02, .7, 1.), 'T1 0.02-1.35 s': ('T1', .02, 1.35, 1.), 'T1 1.45-2.60 s': ('T1', 1.45, 2.6, 1.), 'T1 2.60-3.45 s': ('T1', 2.6, 3.45, 1.), 'T1 whole': ('T1', None, None, 1.)}; mot = {k: sky_motion(k) for k in ('T1', 'T2')}; see = np.array([1., 1.5, 2., 2.5, 3., 3.5, 4.]); D_ = {}; obs = {}
    for k, v in segs.items(): t, y, e = native(*v[:3]); dt = (t[-1] - t[0]) / (len(t) - 1); r, fl = bandrms(y, dt); D_[k] = (len(y), dt, fl[0]); obs[k] = r[0]; R.setdefault('band_rms_arcsec', {})[k] = r3(r[0]); R.setdefault('noise_floor', {})[k] = float(fl[0])
    grid = list(itertools.product((.19, .279), ('HV', 'ground', 'high'), ('00Z', '12Z', 'era5'), (10., 50.), (0., 5.))); out = {}
    for k, v in segs.items():
        n, dt, fl = D_[k]; use = grid if k == 'T2 whole' else [g for g in grid if g[3] == 50. and g[2] != '12Z']; m = 80 if k == 'T2 whole' else 60
        for g in use:
            Y = synth(Air(mot[v[0]], D=g[0], profile=g[1], wnd=g[2], L0=g[3], wfloor=g[4], smear=v[3] * dt), 2., n, dt, m, rng); W = rng.normal(size=Y.shape) * np.sqrt(fl / 2 / dt)
            for s in (see if n < 4000 else see[::2]):
                Lg = np.log(np.maximum(bandrms(Y * (s / 2)**(5 / 6) + W, dt)[0], .01)); d = np.log(np.maximum(obs[k], .01)) - Lg.mean(0); C = np.cov(Lg.T) + np.eye(6) * .05**2; i = [0, 1, 3, 4, 5]; out.setdefault(k, {})[g + (float(s),)] = (d @ np.linalg.solve(C, d), d[i] @ np.linalg.solve(C[np.ix_(i, i)], d[i]), np.exp(Lg.mean(0)), Lg.std(0))
    for k, v in out.items():
        c6 = np.array([x[0] for x in v.values()]); c5 = np.array([x[1] for x in v.values()]); s = np.array([g[5] for g in v]); ok = CHI2.sf(c6, 6) > .05; R.setdefault('grid', {})[k] = dict(models=len(v), acceptable_percent=float(100 * ok.mean()), acceptable_seeing=sorted({float(x) for x in s[ok]}), best_chi2_6bands=float(c6.min()), acceptable_percent_without_8_11Hz=float(100 * np.mean(CHI2.sf(c5, 5) > .05)), best_chi2_without_8_11Hz=float(c5.min()))
    v = out['T2 whole']; fa = {p: layers(p) for p in ('HV', 'ground', 'high')}; fa = {p: float(q[1][q[0] > 500].sum()) for p, q in fa.items()}; f5 = np.array([g[5] * fa[g[1]]**.6 for g in v]); ok = np.array([CHI2.sf(x[0], 6) > .05 for x in v.values()]); mu = np.array([x[2] for x in v.values()]); R['T2_free_atmosphere_seeing_above_500m'] = dict(median=float(np.median(f5[ok])), p5_p95=r3(np.percentile(f5[ok], [5, 95]), 2)); R['T2_scatter_of_one_trail_ln'] = r3(np.median([x[3] for x in v.values()], 0), 2)
    R['T2_predicted_range_5_95pct'] = {'seeing %.1f' % s: [r3(np.percentile(mu[[g[5] == s for g in v]][:, j], [5, 95]), 2) for j in range(6)] for s in (2., 3.)}
    for s in (2., 3.): x = v[(.279, 'HV', '00Z', 50., 0., s)]; R.setdefault('T2_untuned_HV_279mm', {})['seeing %.0f' % s] = dict(predicted=r3(x[2]), observed_over_predicted=r3(obs['T2 whole'] / x[2], 2), chi2=float(x[0]), p=float(CHI2.sf(x[0], 6)))
    # one atmosphere for T2 and the quiet start of T1; what it leaves for the rest of T1
    q = out['T1 0.02-0.70 s']; J = {g: v[g][0] + q[g][0] for g in q if g in v}; good = [g for g, c in J.items() if CHI2.sf(c, 12) > .05]; R['joint_T2_quiet_T1'] = dict(models=len(J), acceptable=len(good), best_chi2_12bands=float(min(J.values())))
    for k in ('T1 0.02-1.35 s', 'T1 1.45-2.60 s', 'T1 2.60-3.45 s', 'T1 whole'): g = [x for x in good if x in out[k]]; p = np.array([out[k][x][2] for x in g]); sh = 100 * (p**2).sum(1) / (obs[k]**2).sum(); R['joint_T2_quiet_T1'][k] = dict(observed_over_predicted=r3(obs[k] / np.exp(np.log(p).mean(0)), 1), variance_share_percent=r3([sh.min(), sh.max()], 0))
    # brightness: predicted without any new parameter, including the angular size of the satellite
    B = [(3, 8), (8, 20), (20, 50), (50, 68), (76, 150), (150, 300)]; f = np.geomspace(1, 400, 140)
    for k, seg, src in (('T2', (None, None), (.8, 8.7, 1.2)), ('T1', (.02, 1.35), (.5, 3., .5))):
        t, y, e = native(k, *seg, col='A'); y = y / make_lsq_spline(t, y, np.r_[[t[0]] * 4, np.arange(t[0], t[-1], .35)[1:-1], [t[-1]] * 4], 3)(t) - 1; dt = (t[-1] - t[0]) / (len(t) - 1); x = t - t[0]; X = np.stack([np.ones_like(x), np.cos(2 * np.pi * 72 * x), np.sin(2 * np.pi * 72 * x)], 1); y = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; N = 16384; P = (np.abs(np.fft.rfft(y * dpss(len(y), 2.5, 4), N, axis=1))**2).mean(0) * dt * 2; ff = np.fft.rfftfreq(N, dt); P -= P[(ff > 400) & (ff < 600)].mean(); o = np.array([np.sqrt(max(0, P[(ff >= a) & (ff < b)].sum() * ff[1])) for a, b in B]); sm = (es[0] if k == 'T2' else 1.) * dt; R.setdefault('brightness', {})[k] = dict(observed_percent=r3(100 * o, 2), total=float(100 * np.sqrt((o**2).sum())))
        for pr, s in (('HV', 2.), ('ground', 3.)): a = Air(mot[k], profile=pr); T = np.exp(-4 * np.pi**2 * f**2 * sm**2) * np.sinc(f * dt)**2; Q = (a.scint(f, s, src) + (2 * np.pi * f)**2 * a.psd(f, s, 'l') / a.va**2) * T; p = np.array([np.sqrt(np.trapezoid(Q[(f >= x) & (f < z)], f[(f >= x) & (f < z)])) for x, z in B]); R['brightness'][k]['%s, seeing %.0f' % (pr, s)] = dict(total=float(100 * np.sqrt((p**2).sum())), observed_over_predicted=r3(o / p, 2)); Q = (a.scint(f, s) + (2 * np.pi * f)**2 * a.psd(f, s, 'l') / a.va**2) * T; R['brightness'][k]['%s, seeing %.0f' % (pr, s)]['total_for_point_source'] = float(100 * np.sqrt(sum(np.trapezoid(Q[(f >= x) & (f < z)], f[(f >= x) & (f < z)]) for x, z in B)))
    save('e', R); return R


# ------------------------------------------------------------------ f: aperture
def step_f():
    R = {}; sub, o = frame(); cal = np.load(SCR + 'cal.npy', mmap_mode='r'); G = []
    for y in range(300, 3900, 400):
        for x in range(300, 5900, 500): b = np.array(cal[y:y + 200, x:x + 200], float); d = (b[:, 2:] - b[:, :-2]) / np.sqrt(2); d = d[(np.abs(sub[y:y + 200, x:x + 198]) < 300) & (np.abs(sub[y:y + 200, x + 2:x + 200]) < 300)]; G.append(np.median(b) / ((1.4826 * np.median(np.abs(d - np.median(d))))**2 - (np.median(b) / np.sqrt(25 * 28000 * .33))**2 - 25))
    g = float(np.median(G)); h = [str(x) for x in fits.getheader(os.path.join(FITSDIR, 'MASTER_flat_-20C_bin1_20240308.fit'))['HISTORY']]; val = lambda n: np.array([float(x.split(':')[1]) for x in h if re.search(n + r'_\d+:', x)]); lo, no = val('locationEstimates'), val('noiseEstimates'); R['gain_e_per_ADU'] = dict(sky=g, flats_header_noise=float(np.mean(lo * 65535 / (no * 65535)**2)))
    T, ra, de = gaia(); ra, de = np.radians(ra), np.radians(de); gx, gy = tan2pix(vec2tan(np.stack([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)], 1))[0]); c = T['phot_bp_mean_mag'] - T['phot_rp_mean_mag']; Gm = T['phot_g_mean_mag']; d, i = cKDTree(np.c_[gx, gy]).query(np.c_[o['x'], o['y']]); nn = cKDTree(np.c_[o['x'], o['y']]).query(np.c_[o['x'], o['y']], k=2)[0][:, 1]; yy, xx = np.mgrid[-16:17, -16:17]; r = np.hypot(xx, yy); L = []
    for j in np.nonzero((d < 1.5) & (nn > 35) & np.isfinite(c[i]) & (Gm[i] < 16.5) & (o['peak'] < 50000) & (o['a'] < 4) & (o['x'] > 30) & (o['x'] < 6220) & (o['y'] > 30) & (o['y'] < 4140))[0]:
        x, y = int(round(o['x'][j])), int(round(o['y'][j])); st = np.array(sub[y - 16:y + 17, x - 16:x + 17], float); f = (st[r < 11] - np.median(st[(r > 12) & (r < 16)])).sum(); C = c[i[j]]
        if f > 1e5 and .5 < C < 1.6: L.append((C, Gm[i[j]] + .02704 - .01424 * C + .2156 * C**2 - .01426 * C**3 + 2.5 * np.log10(f * g / 300)))
    L = np.array(L); k = np.ones(len(L), bool)
    for _ in range(4): q = np.polyfit(L[k, 0] - .82, L[k, 1], 1); e = L[:, 1] - np.polyval(q, L[:, 0] - .82); k = np.abs(e) < .1
    R['zero_point_V_1e_per_s'] = float(q[1]); R['colour_term'] = float(q[0]); R['stars'] = int(k.sum()); lam = np.arange(320, 1101, 2.) * 1e-9; bb = lambda T: lam**-4 / (np.exp(.0143878 / lam / T) - 1); n = lambda T: 1005e4 * bb(T) / np.interp(550e-9, lam, bb(T)); qe = np.interp(lam * 1e9, [320, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 1000, 1100], [.3, .5, .75, .87, .91, .89, .82, .73, .62, .50, .38, .29, .20, .07, 0.]); atm = lambda kv: 10**(-.4 * 1.417 * (kv * .55 * (.55e-6 / lam)**1.3 + .45 * kv * (.55e-6 / lam)**4))
    for nm, (a, b) in {'luminance 400-700 nm': (400, 700), 'no filter': (320, 1100)}.items():
        t = (lam * 1e9 >= a) & (lam * 1e9 <= b); u = {}
        for lb, tr in (('sensor and atmosphere kV 0.20', qe * atm(.2)), ('sensor and atmosphere kV 0.12', qe * atm(.12)), ('nothing lost at all', np.ones_like(lam))): ar = 1 / np.trapezoid(n(5800) * tr * t, lam * 1e10) * 10**(.4 * q[1]); u[lb] = dict(minimum_diameter_mm=float(1000 * np.sqrt(4 * ar / np.pi)), with_0p41_obstruction_mm=float(1000 * np.sqrt(4 * ar / np.pi / (1 - .41**2))), optics_throughput_needed_155mm=float(ar / (np.pi * .155**2 / 4)), optics_throughput_needed_279mm=float(ar / (np.pi * .279**2 / 4 * (1 - .41**2))))
        z = np.array([(p, 2.5 * np.log10(np.trapezoid(n(Te) * qe * atm(.2) * t, lam))) for Te, p in ((6500, .62), (5800, .82), (4500, 1.30), (4000, 1.65))]); u['expected_colour_term'] = float(np.polyfit(z[:, 0], z[:, 1], 1)[0]); R[nm] = u
    s = series(); R['V_of_trails'] = {k: float(q[1] - 2.5 * np.log10(np.median(s[k]['A'][s[k]['good']]) * g * v / PX)) for k, v in (('T1', 1617.5), ('T2', 1662.6))}; save('f', R); return R


# ------------------------------------------------------------------ g: stars, h: slow trails
def step_g():
    R = {}; sub, o = frame(); s = series(); T1 = s['T1']; x, y = o['x'], o['y']; nn = cKDTree(np.c_[x, y]).query(np.c_[x, y], k=2)[0][:, 1]; k = (nn > 30) & (o['peak'] > 2500) & (o['peak'] < 42000) & (o['a'] < 3.5) & (o['b'] / o['a'] > .6) & (x > 30) & (x < 6220) & (y > 30) & (y < 4146)
    for q in ('T1', 'T2'): a, b, u, n, L = chord(q); k &= np.abs((np.c_[x, y] - a) @ n) > 30
    Y, X = np.mgrid[-12:13, -12:13]; St = []; Mo = []
    for i in np.nonzero(k)[0]:
        ix, iy = int(round(x[i])), int(round(y[i])); st = np.array(sub[iy - 12:iy + 13, ix - 12:ix + 13], float); st -= np.median(st[np.hypot(X, Y) > 10]); cx, cy = x[i] - ix, y[i] - iy
        for _ in range(25): w = st * np.exp(-((X - cx)**2 + (Y - cy)**2) / 9.68); cx, cy = cx + 1.6 * (w * (X - cx)).sum() / w.sum(), cy + 1.6 * (w * (Y - cy)).sum() / w.sum()
        w = st * np.exp(-((X - cx)**2 + (Y - cy)**2) / 9.68); St.append((cx, cy, st[np.hypot(X - cx, Y - cy) < 9].sum(), st)); Mo.append([(w * q).sum() / w.sum() for q in ((X - cx)**2, (Y - cy)**2, (X - cx) * (Y - cy))])
    Mo = np.array(Mo); md = np.median(Mo, 0); ok = (np.abs(Mo - md) < 5 * 1.4826 * np.median(np.abs(Mo - md), 0)).all(1); St = [q for q, j in zip(St, ok) if j]     # drops hot pixels, blends and galaxies
    grid = np.arange(-9, 9.01, .2); tk = np.r_[[-9] * 4, np.arange(-8.2, 8.3, .8), [9] * 4]
    def line(n):
        n = np.array(n) / np.hypot(*n); Z = np.concatenate([np.c_[a[m], (st[m] / f) * 16] for cx, cy, f, st in St for a, b in [((X - cx) * n[0] + (Y - cy) * n[1], (Y - cy) * n[0] - (X - cx) * n[1])] for m in [(np.abs(b) < 8) & (np.abs(a) < 9.1)]]); ib = np.rint((Z[:, 0] + 9) / .2).astype(int); g = np.abs(Z[:, 0]) < 9.09; L = np.array([Z[g & (ib == j), 1].mean() for j in range(len(grid))]); L = make_lsq_spline(grid, L, tk, 3)(grid); return L / L.sum() / .2
    n1 = chord('T1')[3]; Lx = line(n1); R['stars'] = len(St); R['star_fwhm_across_T1_px'] = fwhm(grid, Lx); th = np.arange(0, 180, 30.); W = np.array([fwhm(grid, line((np.cos(np.radians(a)), np.sin(np.radians(a))))) for a in th]); c = np.linalg.lstsq(np.stack([np.ones(6), np.cos(2 * np.radians(th)), np.sin(2 * np.radians(th))], 1), W**2, rcond=None)[0]; am = np.hypot(c[1], c[2]); an = np.radians((np.degrees(np.arctan2(c[2], c[1])) / 2) % 180); P = pix2tan(np.array([3126., 3126 + 50 * np.cos(an)]), np.array([2088., 2088 + 50 * np.sin(an)])); e, nn_ = P[1] - P[0]; ha = erfa.atco13(np.radians(182.563), np.radians(39.6045), 0, 0, 0, 0, JD0, (TH - 150) / 86400, DUT1, LON, LAT, ALT, 0, 0, 0, 5, .5, .55)[2]; de = np.radians(39.6045)
    R['star_shape'] = dict(major_fwhm_px=float(np.sqrt(c[0] + am)), minor_fwhm_px=float(np.sqrt(c[0] - am)), long_axis_PA=float(np.degrees(np.arctan2(e, nn_)) % 180), zenith_PA=float(np.degrees(np.arctan2(np.sin(ha), np.tan(LAT) * np.cos(de) - np.sin(de) * np.cos(ha)))))
    L1 = np.interp(grid, T1['grid'], T1['T']); L1 /= L1.sum() * .2; gau = np.random.default_rng(0).normal(size=2500)
    def blur(L, q): z = np.mean([np.interp(grid - v, grid, L, left=0, right=0) for v in q], 0); return z / z.sum() / .2
    b = minimize_scalar(lambda v: ((blur(L1, gau * v) - Lx)**2).sum(), bounds=(.2, 2.5), method='bounded'); R['one_axis_motion_allowed_arcsec'] = float(b.x * PX); o1 = T1['off'][T1['good']] / PX; o2 = s['T2']['off'][s['T2']['good']] / PX; R['fwhm_if_T1_motion_throughout_px'] = fwhm(grid, blur(L1, o1[::3])); R['fwhm_if_T2_motion_throughout_px'] = fwhm(grid, blur(L1, o2[::2] * np.sqrt(max(0, 1 - np.mean((s['T2']['ec'][s['T2']['good']])**2) / o2.var()))))
    base = blur(L1, (o1 - o1.mean())[::4]); R['misfit_against_share_of_T1_like_motion'] = {}
    for sh in (0., .1, .25, .5, .75, 1.):
        q = (9,)
        for r in np.arange(0, 1.21, .1):
            z = blur(L1, gau[:400] * max(r, 1e-3))
            for dr in np.arange(.02, 1.21, .06): m = np.convolve((1 - sh) * z + sh * base, np.exp(-.5 * (grid / dr)**2), 'same'); m /= m.sum() * .2; v = np.sqrt(np.mean((m - Lx)**2)) / Lx.max(); q = min(q, (float(v), float(r), float(dr)))
        R['misfit_against_share_of_T1_like_motion']['%.0f%%' % (100 * sh)] = dict(misfit_fraction_of_peak=q[0], other_motion_px=q[1], slow_drift_px=q[2])
    np.savez(SCR + 'lines.npz', grid=grid, star=Lx, T1=L1); save('g', R); return R


def step_h():
    z = np.load(SCR + 'lines.npz') if os.path.exists(SCR + 'lines.npz') else (step_g(), np.load(SCR + 'lines.npz'))[1]; g = z['grid']; mtf = lambda L, f: float(abs((L * np.exp(-2j * np.pi * f * g)).sum() * .2)); R = {}; t, o, *_ = gd('T1'); tu = np.arange(.01, 3.84, .001); X = np.interp(tu, t, o); mot = sky_motion('T1'); f = np.r_[1e-4, np.geomspace(.001, 60, 220)]
    for nm, v in (('MEO 31.9 arcsec/s', 31.9), ('GEO 15.04 arcsec/s', 15.04)):
        fp = 9.25 / v * PX; d = dict(ringing_left_arcsec={'short-exposure profile': r3([1.45 * mtf(z['T1'], fp), 1.67 * mtf(z['T1'], fp)], 4), '300 s star profile': r3([1.45 * mtf(z['star'], fp), 1.67 * mtf(z['star'], fp)], 4)}); s = np.arange(0, tu[-1] * v, PX / 2); W = np.exp(-.5 * ((s[:, None] - v * tu) / (2.37 / 2.3548 * PX))**2); c = (W * X).sum(1) / W.sum(1); d['whole_T1_motion_in_such_a_trail'] = dict(rms=float(c.std()), pp=float(np.ptp(c)), over_arcsec=float(s[-1])); d['turbulence_rms_arcsec'] = {}
        for see in (2., 3., 4.): a = Air(dict(mot, om=v / AS), smear=2.37 / 2.3548 * PX / v); P = a.psd(f, see); w = f > v / 5200; d['turbulence_rms_arcsec']['seeing %.0f' % see] = float(np.sqrt(np.trapezoid(P[w], f[w])))
        R[nm] = d
    save('h', R); return R


# ------------------------------------------------------------------ verdicts
def write_json():
    a, c, d, e, f, g, h = [load(x) for x in 'acdefgh']; hd = a['header']; t1, t2, alt = a['sets_56412'], a['sets_57788'], a['sets_57778']; mc = c['turbulence_MC']; rf = c['ringing_fits']; rw = c['repeated_waveform']; ps = c['psd_arcsec2_per_Hz']; bestf = [x for x in rf.values() if x['dlogL'] > max(y['dlogL'] for y in rf.values()) - 10]; pv = lambda q: ('p = %.4f' % q['p']) if q['p'] > 0 else 'p < %.4f' % (1 / q['surrogates']); gr = e['grid']; jt = e['joint_T2_quiet_T1']; lum = f['luminance 400-700 nm']; meo, geo = h['MEO 31.9 arcsec/s'], h['GEO 15.04 arcsec/s']; open_ = t2['t_start_s_mean24h']; B = e['band_rms_arcsec']
    clock = lambda s: '%02d:%02d:%04.1f' % (int((TH + s) // 3600), int((TH + s) % 3600 // 60), (TH + s) % 60)
    items = [
        dict(id='a1', claim='DATE-OBS marks the end of the exposure; shutter opened 20:57:58.3 UTC', verdict='confirmed', right_value='opened %s UTC (scatter %.1f s, extreme element sets %.1f to %.1f s from DATE-OBS)' % (clock(open_), t2['t_start_sd24h'], *t2['t_start_range']),
             evidence='Two independent lines. (1) Header alone, no orbits: the average air mass %.5f agrees with the 300 s before DATE-OBS (%.4f), not with the 300 s after it (%.4f); solved for the window start it gives %.0f s. The target was setting, so any average over a later window would exceed the 1.428 of the header altitude. (2) Own SGP4 run. The control STARLINK-6268, due only in the header window, is absent (strongest %.0f ADU/px, T1 has about 8400). STARLINK-30385 would enter the top edge at %.1f to %.1f s (mean %.1f) and left no trail, so the shutter had closed by about then.' % (hd['airmass_header'], hd['airmass_if_exposure_before_DATEOBS'], hd['airmass_if_after'], hd['window_start_from_airmass_s'], a['controls']['STARLINK-6268 (header window only)']['strongest_ADU_per_px'], a['STARLINK-30385 enters top edge at s'][0], a['STARLINK-30385 enters top edge at s'][2], a['STARLINK-30385 enters top edge at s'][1])),
        dict(id='a2', claim='T1 = STARLINK-6278, T2 = STARLINK-30387', verdict='confirmed', right_value='same; offsets across the trail %.0f to %.0f arcsec (T1) and %.0f to %.0f arcsec (T2), direction within %.3f and %.3f deg' % (*t1['cross_arcsec_range'], *t2['cross_arcsec_range'], max(np.abs(t1['direction_deg_range'])), max(np.abs(t2['direction_deg_range']))),
             evidence='Blind search of %d objects over +-3 h, ten times wider than the original. Within 700 arcsec and 2 deg: T1 has 1 candidate, T2 has %d. The second one for T2, STARLINK-30385, starts at DATE-OBS (%.1f s) but misses by %.0f to %.0f arcsec and %.2f deg.' % (a['search']['objects'], len(a['search']['T2']['within_700arcsec_2deg']), alt['t_start_s_mean24h'], *np.sort(np.abs(alt['cross_arcsec_range'])), np.mean(alt['direction_deg_range'])),
             chance='Accidental match as good as the claimed one in the original 2100 s search: %.0e (T1), %.0e (T2); with a loose 1 deg direction limit %.3f and %.3f.' % (a['search']['T1']['accidental_matches_in_2100s'], a['search']['T2']['accidental_matches_in_2100s'], a['search']['T1']['accidental_matches_direction_1deg_2100s'], a['search']['T2']['accidental_matches_direction_1deg_2100s'])),
        dict(id='a3', claim='NAVSTAR 29 is not in the frame', verdict='confirmed', right_value='at the true end it is at about x %.0f, y %.0f px, above the top edge' % tuple(a['controls']['NAVSTAR 29 closest approach at the true end (x,y)'][:2]), evidence='own propagation; no trail along the path for the header window (%.1f sigma at best)' % a['controls']['NAVSTAR 29 (header window path)']['sigma']),
        dict(id='b1', claim='T1 1617 arcsec/s (1587 to 1648), 3.85 s; T2 1663 arcsec/s, 1.89 s', verdict='confirmed', right_value='T1 %.0f (%.0f to %.0f) arcsec/s, %.3f s, entering %.1f s after opening; T2 %.0f arcsec/s, %.3f s' % (t1['speed_start_mid_end'][1], t1['speed_start_mid_end'][0], t1['speed_start_mid_end'][2], t1['duration_s'], a['T1_entry_after_shutter_opening_s'], t2['speed_start_mid_end'][1], t2['duration_s']), evidence='own SGP4 run over %d and %d element sets; speed scatter below 0.2 %%' % (t1['n'], t2['n'])),
        dict(id='b2', claim='the shared 72 Hz line confirms the two speeds independently, to 0.1 %', verdict='corrected', right_value='it confirms the ratio of the speeds and the change of speed along T1, not the absolute speeds', evidence='Line at %.3f +- %.3f Hz (T1) and %.3f +- %.3f Hz (T2), ratio %.5f +- %.5f. The remaining 0.08 %% is within the scatter of the element sets. A common scale error of both speeds would leave the ratio unchanged. Speed change along T1: %.1f %% from the line, %.1f %% from SGP4.' % (d['T1']['time']['peak_equivalent_Hz'], d['T1']['frequency_error_Hz'], d['T2']['time']['peak_equivalent_Hz'], d['T2']['frequency_error_Hz'], d['frequency_ratio_T1_T2'], d['frequency_ratio_error'], d['T1_speed_change']['from_72Hz_line_percent'], d['T1_speed_change']['SGP4_percent'])),
        dict(id='c1', claim='T1 rings at 9.26 Hz, amplitude 1.67 arcsec, decay 1.3 s (0.7 to 2.4 s)', verdict='confirmed, amplitude at the upper end', right_value='%.2f to %.2f Hz; decay time %.1f to %.1f s (2 sigma, the signal shapes that fit best); amplitude 1.3 to 1.6 arcsec across the trail' % (min(x['f_Hz'] for x in rf.values()), max(x['f_Hz'] for x in rf.values()), min(x['tau_2sigma'][0] for x in bestf), max(x['tau_2sigma'][1] for x in bestf)), evidence='Damped sines with correlated noise fitted to my own offsets (rms %.2f arcsec, peak to peak %.1f). Log-likelihood gain %.0f to %.0f over no oscillation. The decay time depends on whether steps are fitted too.' % (c['T1']['rms_arcsec'], c['T1']['pp_arcsec'], min(x['dlogL'] for x in rf.values()), max(x['dlogL'] for x in rf.values()))),
        dict(id='c2', claim='the ringing starts after a sudden 2.4 arcsec step', verdict='corrected', right_value='the disturbance starts about 0.07 s before that step, with a %.1f arcsec movement the other way' % (c['phase']['offset_1p517s'] - c['phase']['offset_1p447s']), evidence='The image moves from %.1f to %.1f arcsec between 1.447 and 1.517 s; the step follows at 1.520 s. The phase of the ringing after 1.95 s, extrapolated back, puts a crest at %.3f s, and one is observed at %.3f s. That fits a push followed by a release (the step), or a swing already under way; the frame cannot tell which. Both steps are real on raw pixels (about 2.6 arcsec in 8 ms).' % (c['phase']['offset_1p447s'], c['phase']['offset_1p517s'], c['phase']['crests_extrapolated_s'][1], c['phase']['crests_observed_s'][1])),
        dict(id='c3', claim='turbulence cannot make the 9.26 Hz ringing', verdict='confirmed', right_value='0 of %d simulated trails, at any centre frequency from 6 to 40 Hz' % (mc['seeing 3']['trails'] + mc['seeing 4']['trails']), evidence='Own layered model, 190 and 279 mm, three height profiles, two winds, ground wind up to 10 m/s, seeing 3 and 4 arcsec. Observed 9 Hz rms over 1.1 s %.2f arcsec; simulated maximum %.2f, or %.2f at any other frequency. Independent of strength: one damped sine explains %.0f %% of the 5-15 Hz variance, turbulence at most %.0f %% (%d trails). A refractive wave would need a temperature amplitude of %.0f to %.0f K.' % (mc['observed']['rms_9Hz_window'], max(mc[k]['rms_9Hz_max'] for k in ('seeing 3', 'seeing 4')), max(mc[k]['rms_any_band_above_6Hz_max'] for k in ('seeing 3', 'seeing 4')), 100 * c['tone_purity']['observed'], 100 * c['tone_purity']['turbulence_max'], c['tone_purity']['trails'], min(x['deep_wave'] for x in c['wave_temperature_amplitude_K'].values()), max(x['thin_billow'] for x in c['wave_temperature_amplitude_K'].values()))),
        dict(id='c4', claim='(not in the report) the event is mechanical: new evidence', verdict='new', right_value='the two jolts, 0.351 s apart, repeat the same waveform, and other frequencies were excited too', evidence='Correlation of the 15-200 Hz motion around the two steps %.2f, highest elsewhere in T1 %.2f. Simulated trails with the same spectrum and two identical steps reach that with %s; with the step itself left out r = %.2f, %s. Power at 42-55 Hz rises %.0f times during the event, at 90-110 Hz %.0f times, and falls back afterwards. The waveform test was devised after seeing the data.' % (rw['-10..+90 ms']['correlation'], rw['highest correlation elsewhere in T1'], pv(rw['-10..+90 ms']), rw['+12..+112 ms (step excluded)']['correlation'], pv(rw['+12..+112 ms (step excluded)']), ps['42-55 Hz']['event'] / ps['42-55 Hz']['before'], ps['90-110 Hz']['event'] / ps['90-110 Hz']['before'])),
        dict(id='c5', claim='the random remainder of T1 is somewhat larger than turbulence; ground wind or wind shake would fit', verdict='corrected', right_value='turbulence that fits T2 and the first 0.7 s of T1 supplies %.0f to %.0f %% of the variance of T1 (report: 14 to 44 %%); ground wind up to 10 m/s does not supply the rest, which leaves movement of the mount' % tuple(jt['T1 whole']['variance_share_percent']), evidence='The largest movement in T1 is not the ringing but a %.1f arcsec swing within 0.2 s at 3.6 to 3.8 s, which the report does not discuss. Turbulence reached at most %.1f arcsec, also with 10 m/s ground wind (0 of %d). With the 8-11 Hz band left out, T1 still fails the test that T2 passes (best chi2 %.1f for 5 bands, p = %.2f).' % (mc['observed']['swing_0p2s'], max(mc[k]['swing_max'] for k in ('seeing 3', 'seeing 4')), mc['seeing 3']['trails'] + mc['seeing 4']['trails'], gr['T1 whole']['best_chi2_without_8_11Hz'], CHI2.sf(gr['T1 whole']['best_chi2_without_8_11Hz'], 5))),
        dict(id='c6', claim='no simulated trail reaches the sudden steps for apertures of 155 mm or more', verdict='confirmed for any atmosphere that T2 allows', right_value='0 of 1680 trails at 3 arcsec seeing; %.1f %% at 4 arcsec, nearly all with most of the turbulence at high altitude, which T2 excludes' % (100 * mc['seeing 4']['fraction_step']), evidence='Observed step %.1f arcsec in 8 ms. Largest simulated: %s.' % (mc['observed']['step_7p8ms'], '; '.join('%s arcsec %.1f' % (k, v['max']) for k, v in mc['step by height profile'].items()))),
        dict(id='d1', claim='both trails carry a real 72 Hz vibration of 0.19 and 0.21 arcsec', verdict='confirmed', right_value='%.2f Hz, %.3f arcsec (T1); %.2f Hz, %.3f arcsec (T2)' % (d['T1']['time']['peak_equivalent_Hz'], d['T1']['time']['amplitude_arcsec'], d['T2']['time']['peak_equivalent_Hz'], d['T2']['time']['amplitude_arcsec']), evidence='Not sampling: straight simulated trails give at most %.3f arcsec at any frequency (T1) and %.3f at 72 Hz (T2). Not pixels or readout: T1 loses the line when plotted against distance (%.2f arcsec) or row number (%.2f), and the two trails have different periods in rows (%.4f and %.4f cycles per row) and columns. On the SGP4 time axis the phase stays within %.0f deg along T1; a constant-speed axis is wrong by up to %.0f deg of phase. Row centroids on the uncalibrated frame give %.2f and %.2f Hz. It is the strongest line in both trails; lines above 3.3 times the background in both: %s Hz.' % (d['injections']['T1 straight']['largest_line_20_600Hz'], d['injections']['T2 straight']['at_72Hz'], d['T1']['distance along trail']['amplitude_arcsec'], d['T1']['row number']['amplitude_arcsec'], d['T1']['row number']['peak_cycles_per_unit'], d['T2']['row number']['peak_cycles_per_unit'], np.ptp(d['T1']['phase_along_trail_deg']['SGP4_speed']), d['T1']['phase_error_of_constant_speed_axis_deg'], d['T1']['raw_frame_row_centroids']['strongest_line_Hz'], d['T2']['raw_frame_row_centroids']['strongest_line_Hz'], ', '.join('%.1f' % x for x in d['lines_in_both_trails_Hz']))),
        dict(id='d2', claim='the 72 Hz motion has the same axis in both trails, 54 to 56 deg from the trail', verdict='confirmed, and it has a meaning', right_value='position angle %.0f deg (T1) and %.0f deg (T2) on the sky, that is east-west' % (d['T1']['axis']['PA_deg'], d['T2']['axis']['PA_deg']), evidence='Injected motions at 90 and 150 deg come back at %.0f and %.0f deg. East-west is the direction of the right-ascension drive, but also of the camera x axis (aligned to about 1 deg), so a drive motor and a fan both remain possible. The ringing gives %.0f deg (%.0f to %.0f), but turbulence with a cross wind links brightness and motion in the same sense (ratio %.1f to %.1f, observed %.1f), so that direction proves nothing about its cause.' % (d['injections']['wobble along PA 90']['recovered_PA_72Hz'], d['injections']['wobble along PA 150']['recovered_PA_72Hz'], d['ringing_axis']['PA_deg'], *d['ringing_axis']['PA_range'], min(x[0] for x in d['turbulence_only_along_over_cross'].values()), max(x[0] for x in d['turbulence_only_along_over_cross'].values()), d['ringing_axis']['along_over_cross'])),
        dict(id='e1', claim='turbulence explains the rest of T2, with 279 mm and 3.1 arcsec seeing', verdict='partly confirmed: a real test of the spectrum, not a measurement of the seeing', right_value='any seeing from %.1f to %.1f arcsec is accepted; what T2 fixes is the turbulence above 500 m, %.1f arcsec (%.1f to %.1f)' % (min(gr['T2 whole']['acceptable_seeing']), max(gr['T2 whole']['acceptable_seeing']), e['T2_free_atmosphere_seeing_above_500m']['median'], *e['T2_free_atmosphere_seeing_above_500m']['p5_p95']), evidence='The band rms of the report are reproduced (%s arcsec). %.0f %% of %d assumption sets pass. The test can fail: whole T1 passes in %.0f %% of sets, and in %.0f %% with 8-11 Hz left out. Untuned standard profile, 279 mm: seeing 2 arcsec p = %.2f, seeing 3 arcsec p = %.3f. One trail scatters by about 20 %% per band.' % (', '.join('%.2f' % x for x in B['T2 whole']), gr['T2 whole']['acceptable_percent'], gr['T2 whole']['models'], gr['T1 whole']['acceptable_percent'], gr['T1 whole']['acceptable_percent_without_8_11Hz'], e['T2_untuned_HV_279mm']['seeing 2']['p'], e['T2_untuned_HV_279mm']['seeing 3']['p']), bands_Hz=BANDS, T2_observed=B['T2 whole'], T2_untuned=e['T2_untuned_HV_279mm']),
        dict(id='e2', claim='the same model also reproduces the brightness fluctuations of T2', verdict='partly confirmed', right_value='total %.1f %% observed, %.1f to %.1f %% predicted; single bands off by factors of %.1f to %.1f' % (e['brightness']['T2']['total'], *sorted(e['brightness']['T2'][k]['total'] for k in ('HV, seeing 2', 'ground, seeing 3')), min(min(e['brightness']['T2'][k]['observed_over_predicted']) for k in ('HV, seeing 2', 'ground, seeing 3')), max(max(e['brightness']['T2'][k]['observed_over_predicted']) for k in ('HV, seeing 2', 'ground, seeing 3'))), evidence='Agreement needs the angular size of the satellite (8.7 arcsec bar). For a point source the prediction would be %.1f to %.1f %%. The observed fluctuation is weaker than predicted at 76-150 Hz and stronger below 20 Hz.' % tuple(sorted(e['brightness']['T2'][k]['total_for_point_source'] for k in ('HV, seeing 2', 'ground, seeing 3')))),
        dict(id='e3', claim='seeing during T1 2.5 to 3.0 arcsec, +-0.3', verdict='corrected', right_value='an upper limit of about 3 arcsec', evidence='The local width of T1 (%.2f px = %.1f arcsec) also contains the optics, focus and the satellite itself (11 m = 3.0 arcsec at 766 km). T2 with a standard profile prefers 2 arcsec.' % (c['T1']['local_fwhm_px'], c['T1']['local_fwhm_px'] * PX)),
        dict(id='f1', claim='aperture at least about 190 mm (210 mm with obstruction); 155 mm needs 150 % throughput', verdict='confirmed', right_value='at least %.0f to %.0f mm without, %.0f to %.0f mm with a 0.41 obstruction; 155 mm would need %.0f to %.0f %%' % (lum['sensor and atmosphere kV 0.12']['minimum_diameter_mm'], lum['sensor and atmosphere kV 0.20']['minimum_diameter_mm'], lum['sensor and atmosphere kV 0.12']['with_0p41_obstruction_mm'], lum['sensor and atmosphere kV 0.20']['with_0p41_obstruction_mm'], 100 * lum['sensor and atmosphere kV 0.12']['optics_throughput_needed_155mm'], 100 * lum['sensor and atmosphere kV 0.20']['optics_throughput_needed_155mm']), evidence='Own gain %.2f e/ADU from the sky (%.2f from the flats), zero point V = %.2f, colour term %.2f from %d stars. An unfiltered camera would relax the limit, but its colour term would be %.2f. 279 mm needs %.0f %% optics throughput, which is plausible; it stays an inference.' % (f['gain_e_per_ADU']['sky'], f['gain_e_per_ADU']['flats_header_noise'], f['zero_point_V_1e_per_s'], f['colour_term'], f['stars'], f['no filter']['expected_colour_term'], 100 * lum['sensor and atmosphere kV 0.20']['optics_throughput_needed_279mm'])),
        dict(id='g1', claim='the stars allow 1.2 to 1.4 arcsec rms image motion; FWHM 3.33 px, 3.22 px for T1-like and 2.67 px for T2-like motion', verdict='confirmed', right_value='%.2f arcsec rms; %.2f, %.2f and %.2f px' % (g['one_axis_motion_allowed_arcsec'], g['star_fwhm_across_T1_px'], g['fwhm_if_T1_motion_throughout_px'], g['fwhm_if_T2_motion_throughout_px']), evidence='line profiles of %d stars. The long axis (position angle %.0f deg) lies %.0f deg from the direction to the zenith (%.0f deg).' % (g['stars'], g['star_shape']['long_axis_PA'], abs(g['star_shape']['long_axis_PA'] - g['star_shape']['zenith_PA']), g['star_shape']['zenith_PA'])),
        dict(id='g2', claim='T1 is therefore typical in amplitude for this exposure, T2 quieter than average', verdict='cannot tell', right_value='an upper limit only', evidence='Slow drift, which a 4 s crossing cannot show, widens the stars in the same way. With drift allowed, any share of the exposure from 0 to 100 %% with T1-like motion fits the star profile (misfit %.4f to %.4f of the peak).' % (min(x['misfit_fraction_of_peak'] for x in g['misfit_against_share_of_T1_like_motion'].values()), max(x['misfit_fraction_of_peak'] for x in g['misfit_against_share_of_T1_like_motion'].values()))),
        dict(id='h1', claim='in MEO and GEO trails the 9.3 Hz ringing would shrink to below 0.005 arcsec', verdict='corrected', right_value='MEO %.2f to %.2f arcsec, GEO up to %.3f arcsec' % (*meo['ringing_left_arcsec']['short-exposure profile'], geo['ringing_left_arcsec']['short-exposure profile'][1]), evidence='Transfer of the measured short-exposure profile. The %.3f to %.3f arcsec that the 300 s star profile gives for MEO is not the right blur. Still invisible by eye in either case.' % tuple(meo['ringing_left_arcsec']['300 s star profile'])),
        dict(id='h2', claim='slow trails would show an irregular wander of 0.4 to 0.8 arcsec rms', verdict='confirmed for turbulence alone', right_value='%.2f / %.2f / %.2f arcsec (MEO) for seeing 2 / 3 / 4' % tuple(meo['turbulence_rms_arcsec'].values()), evidence='Mount motion like that in T1 would add to it: painted into a MEO trail it leaves %.2f arcsec rms and %.1f arcsec peak to peak within %.0f arcsec, because its slow part survives.' % (meo['whole_T1_motion_in_such_a_trail']['rms'], meo['whole_T1_motion_in_such_a_trail']['pp'], meo['whole_T1_motion_in_such_a_trail']['over_arcsec']))]
    alt_ = [
        dict(idea='T2 starts because the satellite leaves the Earth shadow, not because the shutter opens', status='excluded', why='It left the penumbra only %.0f s before the trail starts, so this had to be checked. The penumbra takes %.0f s; the trail starts within %.1f ms.' % (open_ - a['T2_penumbra_exit']['to_s'], a['T2_penumbra_exit']['to_s'] - a['T2_penumbra_exit']['from_s'], e['T2_leading_edge']['sigma_ms'])),
        dict(idea='glints moving across the satellite shift the light centre of T1', status='excluded', why='The satellite spans at most 3 arcsec; T1 moves by %.1f arcsec, and its width stays between %.1f and %.1f px through both jolts.' % (c['T1']['pp_arcsec'], min(c['T1_local_fwhm_px'].values()), max(c['T1_local_fwhm_px'].values()))),
        dict(idea='a coherent atmospheric wave or billow makes the 9 Hz oscillation', status='excluded', why='It would need %.0f to %.0f K amplitude at wavelengths of 0.3 to 12 m. The strongest inversion reported for that night (4 to 9 K over 30 to 50 m, task M6) gives about 0.01 K over such a wave before it breaks. It would also have to start suddenly.' % (min(x['deep_wave'] for x in c['wave_temperature_amplitude_K'].values()), max(x['thin_billow'] for x in c['wave_temperature_amplitude_K'].values()))),
        dict(idea='the 72 Hz line is a step rate of the right-ascension motor or a torsion of the polar axis instead of a fan', status='open', why='The motion is east-west. The camera x axis points the same way, so the frame cannot decide.'),
        dict(idea='part of the background of T2 is small wind shake of the mount', status='open', why='The turbulence test accepts T2 but does not exclude another source with a similar smooth spectrum.')]
    not_checked = ['the resolved shape of T2 (31.8 m bar): only its width and shoulders were seen, no body model was fitted', 'the radiosonde and ERA5 winds themselves (task M6)', 'the sensor efficiency curve and extinction, which are approximate here too', 'the source of the jolts: there is no mount, guider or wind log', 'the row-by-row start of a CMOS exposure, which could shift the absolute times by up to the frame read-out time (a few tenths of a second)', 'the 11 m span assumed for the T1 satellite, taken from memory']
    J = dict(task='X2 adversarial check of the satellite frame', script=os.path.abspath(__file__), data='linear FITS frame, no tone curve involved; own calibration, plate solution (%d Gaia stars, %.2f/%.2f arcsec rms), SGP4 geometry, extraction and turbulence model' % (a['plate']['stars'], *a['plate']['rms_arcsec']), items=items, alternatives=alt_, not_checked=not_checked, numbers=dict(a=a, c=c, d=d, e=e, f=f, g=g, h=h), element_sets={k: list(nearest_sets()[i][1:]) for k, i in (('T1', 56412), ('T2', 57788), ('T2 rejected', 57778))}, plate_coefficients=solve_plate()['C'].tolist())
    enc = lambda o: o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o); json.dump(J, open(os.path.join(HERE, 'attack_satellite.json'), 'w'), indent=1, default=enc)
    for x in items: print('[%s] %-60s %s\n      -> %s\n      %s%s' % (x['id'], x['claim'], x['verdict'].upper(), x['right_value'], x['evidence'], ' ' + x['chance'] if 'chance' in x else ''))
    for x in alt_: print('[alt] %s: %s. %s' % (x['idea'], x['status'].upper(), x['why']))


if __name__ == '__main__':
    todo = sys.argv[1:] or ['a', 'c', 'd', 'e', 'f', 'g', 'h', 'json']
    for s in todo:
        t0 = time.time(); (write_json if s == 'json' else globals()['step_' + s])(); print('# step %s: %.1f s' % (s, time.time() - t0), file=sys.stderr)
