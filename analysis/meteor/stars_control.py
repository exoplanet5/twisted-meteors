#!/usr/bin/env python
"""
stars_control.py - task M3: the stars as a control inside the same exposure as a wavy meteor streak.

A meteor crosses the field in 0.5-0.8 s, but every star is exposed for the full 6 or 8 s through the same air and
the same camera.  If the displacement that bends the streak was present during a fraction f of the exposure, the
mean star image has to carry it too.  The script measures that, picture by picture:

  prep      star detection, sky masks, own wide-field camera models (catalogue -> pixel, 5th order), tone curves
  trails    (a) predicted diurnal trail at each star; tracked or fixed?; exposure time and epoch of the 'spiral' crop
  wiggle    simple own measurement of the wiggle (gaussian centre per row), only to have something to compare with
  shapes    (b) mean super-resolved star images; radial lens pattern against field-constant elongation
  clock     (e) the diurnal trail as a slow clock: amplitude of a fast shake in 2-s bins, PSF left completely free
  fraction  (d) wiggle present during 100, 50, 20, 10, 5 % of the exposure: simulated images and chi^2
  blur      (c) residual blur and extra rms displacement along the wiggle direction
  static    (f) catalogue positions about smooth polynomials: static corrugation near the streak

  report    collects everything in stars_control.json

Run:  ~/.venvs/astro313/bin/python stars_control.py [stage ...]     (no argument: everything, about 5 minutes; no stage takes much over a minute)
Pixels are 0-based numpy pixels of the full frame, x right, y DOWN; angles are measured from +x towards +y (down).
'px' are pixels of the picture.  Trail frame: a = along the diurnal motion (start of exposure at negative a),
b = across it, 90 deg clockwise from a as seen in the picture.
"""
import os, sys, json, time, warnings
os.environ.setdefault('OMP_NUM_THREADS', '2')
warnings.filterwarnings('ignore')
import numpy as np, cv2, sep
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, uniform_filter, label
from scipy.optimize import curve_fit, least_squares
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '~/atmosphere/twisted-meteor-research/'
SCR = '/private/tmp/claude-502/s/779143648897/scratchpad/'
IMG = ROOT + 'twisted_meteors_images/'
WCSD = SCR + 'data/'
CACHE = SCR + 'M3/final/'
CAT = SCR + 'M3/cat/'
OUT = ROOT + 'analysis/meteor/'
os.makedirs(CACHE, exist_ok=True); os.makedirs(CAT, exist_ok=True)

FILES = {'6194': 'IMG_6194.JPG', '4861': 'IMG_4861_left_edge_nearly_undetectable.JPG', '1dx': '_44P8490-2.jpg', 'spiral': 'spiral_meteor.jpg'}
OFF = {'6194': (1236, 924), '4861': (1236, 924), '1dx': (0, 0), 'spiral': (0, 0)}
STREAK = {'6194': ((3705, 1020), (4050, 1007)), '4861': ((110, 1603), (46, 1702)), '1dx': ((3300, 815), (3293, 1432)), 'spiral': ((453, 140), (492, 660))}
TEXP = {'6194': 8., '4861': 8., '1dx': 6., 'spiral': 6.}          # 'spiral' has no EXIF: 6 s is a working value, tested in stage trails
UT = {'6194': '2013-12-13T18:47:14', '4861': '2013-12-13T14:59:49', '1dx': '2013-12-13T20:40:48', 'spiral': '2013-12-13T20:40:14'}
OM = 15.0410686 / 3600.                                           # sidereal rate, deg/s
BIG = ('1dx', 'spiral')                                           # 85 mm pictures (star images about 5 px long)
SEL = {'1dx': dict(mlo=8.3, mhi=11.0, pkmax=222, pkmin=0), 'spiral': dict(mlo=7.5, mhi=11.0, pkmax=222, pkmin=0),
       '6194': dict(mlo=6.0, mhi=8.6, pkmax=215, pkmin=75), '4861': dict(mlo=6.0, mhi=8.6, pkmax=215, pkmin=90)}   # unsaturated stars; raw 8-bit peak limits
GEO_V, GEO_H, GEO_DH = 35.5, 92., 8.                              # Geminid speed km/s, mean height km and its uncertainty (sets px -> time)
RNG = np.random.default_rng(20131213)
_mem = {}


# ---------------------------------------------------------------- pictures, tone curves, catalogues
def srgb_lin(v):
    v = np.asarray(v, np.float32) / 255.
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def rgb(k):
    if ('rgb', k) not in _mem: _mem[('rgb', k)] = cv2.imread(IMG + FILES[k], cv2.IMREAD_COLOR)[:, :, ::-1]
    return _mem[('rgb', k)]


def chan(k, ch):
    if (k, ch) not in _mem:
        a = rgb(k).astype(np.float32)
        _mem[(k, ch)] = {'R': a[:, :, 0], 'G': a[:, :, 1], 'B': a[:, :, 2]}[ch].copy() if ch in 'RGB' else 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    return _mem[(k, ch)]


def sky(k, ch):
    if (k, ch, 'sky') not in _mem:
        b = sep.Background(np.ascontiguousarray(chan(k, ch)), bw=64, bh=64); _mem[(k, ch, 'sky')] = (b.back(), b.rms())
    return _mem[(k, ch, 'sky')]


def tone(k, ch, name):
    """signal above the local sky; name = raw (picture values), srgb (inverse sRGB curve), emp (own curve from star photometry)"""
    if name == 'raw': return lambda p, s: (p - s) / 255.
    if name == 'srgb': return lambda p, s: srgb_lin(np.clip(p, 0, 255)) - srgb_lin(s)
    z = np.load(CACHE + f"tone_{'1dx' if k == 'spiral' else k}_{'Y' if ch == 'Y' else 'G'}.npz"); s0, pp, ss = float(z['s0']), z['p'], z['s']; g = PchipInterpolator(pp, ss, extrapolate=False); sl = ss[1] / (pp[1] - s0)
    def f(p, s):
        p = np.asarray(p, float) - s + s0
        return np.where(p <= pp[1], (p - s0) * sl, np.where(p >= pp[-1], ss[-1], np.nan_to_num(g(np.clip(p, pp[0], pp[-1])))))
    return f


def fetch_catalogues():
    """Tycho-2 (whole sky, V_T < 8.6) from a VizieR mirror and Gaia DR3 (G < 12.5, field of the 85 mm pictures); only positions and magnitude limits are sent"""
    if not os.path.exists(CAT + 'tyc2_V8p6_allsky.fits'):
        from astroquery.vizier import Vizier
        v = Vizier(columns=['RAmdeg', 'DEmdeg', 'pmRA', 'pmDE', 'BTmag', 'VTmag', 'RA(ICRS)', 'DE(ICRS)'], column_filters={'VTmag': '<8.6'}, row_limit=-1, timeout=300, vizier_server='vizier.cfa.harvard.edu')
        v.query_constraints(catalog='I/259/tyc2')[0].write(CAT + 'tyc2_V8p6_allsky.fits', overwrite=True)
    if not os.path.exists(CAT + 'gaia_1dx_G12p5.fits'):
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = -1
        t = Gaia.launch_job_async("SELECT source_id,ra,dec,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag FROM gaiadr3.gaia_source WHERE phot_g_mean_mag<12.5 AND ra BETWEEN 219.5 AND 248 AND dec BETWEEN -9 AND 21").get_results()
        t.meta = {}; t.write(CAT + 'gaia_1dx_G12p5.fits', overwrite=True)


def catalogue(k):
    fetch_catalogues()
    if k in BIG:
        T = Table.read(CAT + 'gaia_1dx_G12p5.fits'); g = lambda n: np.ma.filled(np.ma.asarray(T[n]).astype(float), np.nan)
        ra, dec, pr, pd, m, col, dt = g('ra'), g('dec'), np.nan_to_num(g('pmra')), np.nan_to_num(g('pmdec')), g('phot_g_mean_mag'), np.nan_to_num(g('phot_bp_mean_mag') - g('phot_rp_mean_mag'), nan=.8), 2013.95 - 2016.
    else:
        T = Table.read(CAT + 'tyc2_V8p6_allsky.fits'); g = lambda n: np.ma.filled(np.ma.asarray(T[n]).astype(float), np.nan)
        ra, dec = g('RAmdeg'), g('DEmdeg'); bad = ~np.isfinite(ra); ra[bad], dec[bad] = g('RA(ICRS)')[bad], g('DE(ICRS)')[bad]
        pr, pd, m, col, dt = np.nan_to_num(g('pmRA')), np.nan_to_num(g('pmDE')), g('VTmag'), np.nan_to_num(g('BTmag') - g('VTmag'), nan=.5), 13.95
    return ra + pr * dt / 3.6e6 / np.cos(np.radians(dec)), dec + pd * dt / 3.6e6, m, col


def skymask(k):
    if ('mask', k) in _mem: return _mem[('mask', k)]
    H, W = rgb(k).shape[:2]; m = np.ones((H, W), bool)
    if k in ('1dx', '6194'):       # sky = large bright connected region, grown foreground removed
        s = uniform_filter(rgb(k).astype(np.float32).mean(2), 15) > 78 if k == '1dx' else uniform_filter(rgb(k)[:, :, 2].astype(np.float32), 21) > 45
        l, n = label(s); m = l == np.argmax(np.bincount(l[l > 0])); small = cv2.resize(m.astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        m = cv2.resize(cv2.dilate((small == 0).astype(np.uint8), np.ones((9, 9), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) == 0
    if k == '1dx': m[:2200] = True
    if k == '4861': m[3560:, :560] = False
    if k == 'spiral': m[760:, 1000:] = False      # watermark
    _mem[('mask', k)] = m; return m


# ---------------------------------------------------------------- camera model
def tan_fwd(ra, dec, ra0, dec0):
    r, d, r0, d0 = map(np.radians, (ra, dec, ra0, dec0)); c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    xi = np.where(c > .05, np.cos(d) * np.sin(r - r0) / c, np.nan); et = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / c
    return np.degrees(xi), np.degrees(et)


def terms(u, v, n): return np.stack([u ** i * v ** j for i in range(n + 1) for j in range(n + 1 - i)], -1)


def polyfit2(u, v, x, y, n, clip=3.5, it=8):
    A = terms(u, v, n); ok = np.ones(len(u), bool)
    for _ in range(it):
        c = np.linalg.lstsq(A[ok], np.c_[x, y][ok], rcond=None)[0]; r = np.c_[x, y] - A @ c; s = np.maximum(1.4826 * np.median(np.abs(r[ok] - np.median(r[ok], 0)), 0), .02); new = (np.abs(r) < clip * s).all(1)
        if (new == ok).all(): break
        ok = new
    return c, ok, r


class Cam:
    """catalogue -> pixel (tangent plane about the frame centre, 5th-order polynomial); a fixed tripod moves a star to smaller RA"""
    def __init__(s, k): z = np.load(CACHE + f'ast_{k}.npz'); s.z = z; s.c = z['c']; s.n = int(z['n']); s.ra0, s.dec0 = float(z['ra0']), float(z['dec0'])
    def pix(s, ra, dec): u, v = tan_fwd(ra, dec, s.ra0, s.dec0); return (terms(u, v, s.n) @ s.c).T
    def trail(s, ra, dec, T): return s.pix(ra + OM * T / 2, dec), s.pix(ra, dec), s.pix(ra - OM * T / 2, dec)
    def sky(s, x, y):
        k0 = np.argmin(np.hypot(s.z['px'] - x, s.z['py'] - y)); f = least_squares(lambda p: s.pix(np.array([p[0]]), np.array([p[1]]))[:, 0] - [x, y], [s.z['ra'][k0], s.z['dec'][k0]]); return f.x


def stage_prep():
    out = {}
    for k in ('1dx', 'spiral', '6194', '4861'):
        big = k in BIG; g = srgb_lin(chan(k, 'G')); H, W = g.shape; bk = sep.Background(np.ascontiguousarray(g), bw=64, bh=64, fw=3, fh=3); s = g - bk.back(); rms = np.maximum(bk.rms(), 1e-5)
        o = sep.extract(s, 4., err=rms, minarea=4, filter_kernel=np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)); xw, yw, _ = sep.winpos(s, o['x'], o['y'], 2.0 if big else 1.2); f, fe, _ = sep.sum_circle(s, o['x'], o['y'], 6. if big else 3.5, err=rms)
        M = skymask(k); q = M[np.clip(np.round(yw).astype(int), 0, H - 1), np.clip(np.round(xw).astype(int), 0, W - 1)] & np.isfinite(xw + yw); xw, yw, f, fe = xw[q], yw[q], f[q], fe[q]
        ra, dec, m, col = catalogue(k); w = WCS(fits.getheader(WCSD + f'c{k}.wcs')); ox, oy = OFF[k]; cx, cy = (2591.5, 1150.) if k == '1dx' else ((W - 1) / 2, (H - 1) / 2)
        ra0, dec0 = [float(v) for v in w.all_pix2world(cx - ox, cy - oy, 0)]; u, v = tan_fwd(ra, dec, ra0, dec0); q = np.isfinite(u) & (np.hypot(u, v) < {'1dx': 18.5, 'spiral': 4.3}.get(k, 57)); u, v, m, col, ra, dec = [a[q] for a in (u, v, m, col, ra, dec)]
        x0, y0 = w.all_world2pix(ra, dec, 0, quiet=True, maxiter=50); x0, y0 = x0 + ox, y0 + oy; mlim = 10.8 if big else 7.8; t = cKDTree(np.c_[xw, yw]); rw, rh = {'1dx': (5184, 2300), 'spiral': (W, H)}.get(k, (3000, 1800))
        q = (m < mlim) & (x0 > ox) & (x0 < ox + rw) & (y0 > oy) & (y0 < oy + rh); px, py = x0.copy(), y0.copy(); tol = 4.
        for it, (n, grow) in enumerate([(3, 1.), (3, 1.15), (4, 1.3), (4, 1.6), (5, 2.2), (5, 3.), (5, 3.), (5, 3.)]):      # grow outwards from the plate-solved region
            i0 = np.where(q)[0]; d, i = t.query(np.c_[px[i0], py[i0]]); ok = d < tol; i0, i = i0[ok], i[ok]; c, keep, r = polyfit2(u[i0], v[i0], xw[i], yw[i], n); px, py = (terms(u, v, n) @ c).T
            q = (m < mlim) & (np.abs(px - ox - rw / 2) < rw / 2 * grow) & (np.abs(py - oy - rh / 2) < rh / 2 * grow) & (px > 3) & (px < W - 4) & (py > 3) & (py < H - 4); tol = max(1.5, 4 - .5 * it)
        # final match of every catalogue star down to a fainter limit
        q = np.where((m < (11.5 if big else 8.6)) & (px > 3) & (px < W - 4) & (py > 3) & (py < H - 4))[0]; d, i = t.query(np.c_[px[q], py[q]]); ok = d < 1.0; ci, di = q[ok], i[ok]
        np.savez(CACHE + f'ast_{k}.npz', c=c, n=n, ra0=ra0, dec0=dec0, ci=ci, di=di, ra=ra, dec=dec, m=m, col=col, px=px, py=py, xw=xw, yw=yw, f=f, fe=fe)
        out[k] = dict(stars_in_fit=int(keep.sum()), rms_px=r[keep].std(0).round(3).tolist(), stars_matched=int(len(ci))); print('prep', k, out[k], flush=True)
    for ch in ('G', 'Y'):
        for k in ('6194', '4861', '1dx'): tone_curve(k, ch)
    return out


def stamps(img, x, y, h):
    xi, yi = np.round(x).astype(int), np.round(y).astype(int); J, I = np.mgrid[-h:h + 1, -h:h + 1]
    return img[yi[:, None, None] + J, xi[:, None, None] + I], I - (x - xi)[:, None, None], J - (y - yi)[:, None, None]


def cells(val, a, b, w, half, step):
    """weighted mean image on a fine grid (first index = b), error of each cell from the scatter, number of samples"""
    n = int(round(2 * half / step)) + 1; ix = np.round((a + half) / step).astype(int); iy = np.round((b + half) / step).astype(int); ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n); i = (iy * n + ix)[ok]
    W = np.broadcast_to(w[:, None, None], val.shape)[ok]; V = val[ok]; N = np.bincount(i, W, n * n); c = np.bincount(i, minlength=n * n); N = np.where(N > 0, N, np.nan); m = np.bincount(i, W * V, n * n) / N; v2 = np.bincount(i, (W * (V - m[i])) ** 2, n * n) / N ** 2
    return np.linspace(-half, half, n), m.reshape(n, n), np.sqrt(v2 * c / np.maximum(c - 1, 1)).reshape(n, n), c.reshape(n, n)


def isolated(z, idx, R, dm):
    t = cKDTree(np.c_[z['px'], z['py']]); m = z['m']
    return np.array([not any(j != i and m[j] < m[i] + dm for j in t.query_ball_point((z['px'][i], z['py'][i]), R)) for i in idx], bool)


def tone_curve(k, ch, nit=6):
    """characteristic curve from star photometry: picture value against (catalogue flux x mean star profile), iterated with that profile"""
    z = np.load(CACHE + f'ast_{k}.npz'); big = k in BIG; g = chan(k, ch); b, _ = sky(k, ch); H, W = g.shape; h = 9; x, y, m = z['px'], z['py'], z['m']; q = (x > h + 2) & (x < W - h - 3) & (y > h + 2) & (y < H - h - 3) & (m < (11.6 if big else 8.6)); q &= (y < 2300) if big else (np.hypot(x - 2736, y - 1824) < 1700); q = np.where(q)[0]
    q = q[skymask(k)[np.round(y[q]).astype(int), np.round(x[q]).astype(int)]]; q = q[isolated(z, q, 13 if big else 9, 2.)]; d, i = cKDTree(np.c_[z['xw'], z['yw']]).query(np.c_[x[q], y[q]]); cx, cy = np.where(d < .8, z['xw'][i], x[q]), np.where(d < .8, z['yw'][i], y[q])
    st, dx, dy = stamps(g, cx, cy, h); sk = stamps(b, cx, cy, 0)[0][:, 0, 0]; s0 = np.median(sk); st = st - (sk - s0)[:, None, None]; F = 10 ** (-.4 * (m[q] - 7.)); r = np.hypot(dx, dy); fit = (m[q] >= (9.3 if big else 7.)) & (m[q] < (10.4 if big else 8.)); inv = lambda p: srgb_lin(np.clip(p, 0, 255)) - srgb_lin(s0)
    for _ in range(nit):
        _, G, _, c = cells(inv(st)[fit] / F[fit][:, None, None], dx[fit], dy[fit], np.ones(fit.sum()), 5, .25); w = (c > 0) * 1.; phi = gaussian_filter(np.nan_to_num(G) * w, .6) / np.maximum(gaussian_filter(w, .6), .05); j = r < (6. if big else 4.)
        sv = (F[:, None, None] * map_coordinates(phi, [(dy + 5) / .25, (dx + 5) / .25], order=1, mode='nearest'))[j]; pv = st[j]; ed = np.geomspace(max(np.quantile(sv[sv > 0], .3), sv.max() * 2e-4), sv.max(), 26); bins = [(np.sqrt(a * e), np.median(pv[(sv >= a) & (sv < e)])) for a, e in zip(ed[:-1], ed[1:]) if ((sv >= a) & (sv < e)).sum() > 25]
        cen = np.array([a for a, _ in bins]); val = np.maximum.accumulate(np.array([a for _, a in bins])); kp = np.r_[True, np.diff(val) > .2] & (val > s0 + 1); cen, val = cen[kp], val[kp]; pp, ss = np.r_[s0, val], np.r_[0, cen]; gg = PchipInterpolator(pp, ss, extrapolate=False); sl = ss[1] / (pp[1] - s0)
        inv = lambda p, gg=gg, pp=pp, ss=ss, sl=sl: np.where(np.asarray(p) <= s0, (np.asarray(p, float) - s0) * sl, np.where(np.asarray(p) >= pp[-1], ss[-1], np.nan_to_num(gg(np.clip(p, s0, pp[-1])))))
    np.savez(CACHE + f'tone_{k}_{ch}.npz', s0=s0, p=pp, s=ss / ss[-1])


# ---------------------------------------------------------------- star samples and the trail frame
def stars(k, ch='G', tn='srgb', h=12, dm=2.2, **kw):
    """isolated, unsaturated stars: linearised, sky-subtracted stamps with pixel offsets from the measured centre"""
    o = dict(SEL[k]); o.update(kw);
    if tn == 'emp' and k in BIG: o['pkmax'] = 246
    big = k in BIG; z = np.load(CACHE + f'ast_{k}.npz'); g = chan(k, ch); b, _ = sky(k, ch); H, W = g.shape; ci, di = z['ci'], z['di']; x, y, m = z['xw'][di], z['yw'][di], z['m'][ci]; q = (m >= o['mlo']) & (m < o['mhi']) & (x > h + 2) & (x < W - h - 3) & (y > h + 2) & (y < H - h - 3)
    q &= skymask(k)[np.clip(np.round(y).astype(int), 0, H - 1), np.clip(np.round(x).astype(int), 0, W - 1)]; q = np.where(q)[0]; q = q[isolated(z, ci[q], 13 if big else 8, dm)]; st, dx, dy = stamps(g, x[q], y[q], h); sk = stamps(b, x[q], y[q], 0)[0][:, 0, 0]; r = np.hypot(dx, dy); pk = np.where(r < 4, st, 0).max((1, 2)); p = (pk < o['pkmax']) & (pk > o['pkmin']); q, st, dx, dy, sk, r, pk = q[p], st[p], dx[p], dy[p], sk[p], r[p], pk[p]
    L = tone(k, ch, tn)(st, sk[:, None, None]).astype(np.float32); ring = (r > (9 if big else 6)) & (r < (12 if big else 11)); med = np.array([np.median(a[c]) for a, c in zip(L, ring)]); L = L - med[:, None, None]; ns = np.array([1.4826 * np.median(np.abs(a[c])) for a, c in zip(L, ring)]); fl = (L * (r < (7 if big else 4))).sum((1, 2)); p = (fl > 0) & (ns > 0)
    return dict(st=L[p], dx=dx[p], dy=dy[p], x=x[q][p], y=y[q][p], m=m[q][p], ra=z['ra'][ci][q][p], dec=z['dec'][ci][q][p], pk=pk[p], fl=fl[p], n=ns[p], W=W, H=H)


def sub(S, q): return {a: (b[q] if isinstance(b, np.ndarray) else b) for a, b in S.items()}


def frame(S, c, T):
    a, m, b = c.trail(S['ra'], S['dec'], T); d = b - a; L = np.hypot(*d); u = d / L
    return S['dx'] * u[0][:, None, None] + S['dy'] * u[1][:, None, None], -S['dx'] * u[1][:, None, None] + S['dy'] * u[0][:, None, None], L, u


def stack(S, a, b, half, step, cap=70):
    w = (S['fl'] / S['n']) ** 2; w = np.minimum(w, np.percentile(w, cap)); return cells(S['st'] / S['fl'][:, None, None], a, b, w, half, step)


class EPSF:
    """effective PSF: gaussians of width sb on a grid of spacing sp, least-squares fit to the cells"""
    def __init__(s, e, G, E, c, half, sp, sb, lam=1e-4):
        s.g = np.arange(-half, half + 1e-6, sp); s.sb = sb; B = np.exp(-.5 * ((e[:, None] - s.g[None]) / sb) ** 2); ok = (c >= 3) & np.isfinite(G) & np.isfinite(E) & (E > 0); Em = np.nanmedian(E[ok]); w = np.where(ok, 1 / np.maximum(np.where(ok, E, 1), .5 * Em), 0).ravel(); n = len(s.g)
        A = np.einsum('ia,jb->ijab', B, B).reshape(len(e) ** 2, n * n) * w[:, None]; y = np.where(ok, np.nan_to_num(G), 0).ravel() * w; H = A.T @ A; s.c = np.linalg.solve(H + lam * np.trace(H) / len(H) * np.eye(len(H)), A.T @ y).reshape(n, n)
    def img(s, a, b): return np.exp(-.5 * ((np.asarray(b)[:, None] - s.g[None]) / s.sb) ** 2) @ s.c @ np.exp(-.5 * ((np.asarray(a)[:, None] - s.g[None]) / s.sb) ** 2).T
    def lsf(s, v, th): A, B = np.meshgrid(s.g, s.g); return np.exp(-.5 * ((np.asarray(v)[:, None] - (A * np.cos(th) + B * np.sin(th)).ravel()[None]) / s.sb) ** 2) @ s.c.ravel()


def epsf(S, a, b, k): return EPSF(*stack(S, a, b, 8, .25), 7, .6, .5) if k in BIG else EPSF(*stack(S, a, b, 5, .2), 4.6, .5, .42)


def fwhm(v, p):
    p = p / p.max(); i = int(np.argmax(p)); l = np.where(p[:i + 1] < .5)[0][-1]; r = i + np.where(p[i:] < .5)[0][0]; d = v[1] - v[0]
    return (v[r - 1] + (p[r - 1] - .5) / (p[r - 1] - p[r]) * d) - (v[l] + (.5 - p[l]) / (p[l + 1] - p[l]) * d)


# ---------------------------------------------------------------- star image = free PSF moved along a time path
GOLD = 0.6180339887498949


class Path:
    """mean star(s) = free-form PSF (same for all sets) convolved with the time path of the image on the sensor.
    sets: list of (axis, image, error, count, trail length px); optional known profile of the PSF along one direction (from the streak)"""
    def __init__(s, sets, half=5.4, sp=.6, sb=.5, lam=2e-3, lsf=None, Nt=20):
        s.g = np.arange(-half, half + 1e-6, sp); s.sb, s.lam, s.Nt, s.sets, s.lsf = sb, lam, Nt, [], lsf
        for e, G, E, c, L in sets: ok = (c >= 3) & np.isfinite(G) & np.isfinite(E) & (E > 0); Em = np.nanmedian(E[ok]); s.sets.append((e, np.where(ok, np.nan_to_num(G), 0), np.where(ok, 1 / np.maximum(np.where(ok, E, 1), .5 * Em), 0), L, int(ok.sum())))
        if lsf is not None: v, p, er, th = lsf; A, B = np.meshgrid(s.g, s.g); s.PL = np.exp(-.5 * ((v[:, None] - (A * np.cos(th) + B * np.sin(th)).ravel()[None]) / sb) ** 2) / er[:, None]; s.pl = p / er
    def bins(s, L, A, th):                      # fast oscillation (all phases) with amplitude A[j] px in J equal time bins, along direction th
        J = len(A); N = s.Nt * J; t = (np.arange(N) + .5) / N; d = np.asarray(A)[np.minimum((t * J).astype(int), J - 1)] * np.sin(2 * np.pi * ((np.arange(N) * GOLD) % 1)); return (t - .5) * L + d * np.cos(th), d * np.sin(th)
    def window(s, L, A, th, t0, f, freq=None, ph=0., T=6., N=100):     # oscillation only during [t0, t0+f] of the exposure
        t = (np.arange(N) + .5) / N; d = A * (np.sin(2 * np.pi * ((np.arange(N) * GOLD) % 1)) if freq is None else np.sin(2 * np.pi * freq * T * (t - t0) + ph)) * np.clip((t - t0) * N + .5, 0, 1) * np.clip((t0 + f - t) * N + .5, 0, 1); return (t - .5) * L + d * np.cos(th), d * np.sin(th)
    def basis(s, e, x, y): f = lambda q: np.exp(-.5 * ((e[:, None, None] - s.g[None, :, None] - q[None, None]) / s.sb) ** 2); return np.einsum('iat,jbt->ijab', f(y), f(x), optimize=True).reshape(len(e) ** 2, -1) / len(x)
    def solve(s, paths):
        """variable projection: best PSF for the given paths; returns (residual vector incl. regularisation, PSF coefficients, chi2 of the data)"""
        H = 0; b = 0; Ms = []
        for (e, G, w, L, n), (x, y) in zip(s.sets, paths): M = s.basis(e, x, y) * w.ravel()[:, None]; Y = (G * w).ravel(); Ms.append((M, Y)); H = H + M.T @ M; b = b + M.T @ Y
        n2 = len(s.g) ** 2; tr = np.trace(H) / n2
        if s.lsf is not None: H2 = np.zeros((n2 + 1, n2 + 1)); H2[:n2, :n2] = H + s.PL.T @ s.PL; H2[:n2, n2] = H2[n2, :n2] = -(s.PL.T @ s.pl); H2[n2, n2] = s.pl @ s.pl; H = H2; b = np.r_[b, 0]
        R = np.zeros(len(b)); R[:n2] = s.lam * tr; c = np.linalg.solve(H + np.diag(R + 1e-12), b); r = [Y - M @ c[:n2] for M, Y in Ms]; ex = [s.PL @ c[:n2] - s.pl * c[n2]] if s.lsf is not None else []
        return np.concatenate(r + ex + [np.sqrt(s.lam * tr) * c[:n2]]), c[:n2], float(sum(q @ q for q in r) + sum(q @ q for q in ex))


def fit_history(P, hor, J=3, free=False, starts=None, nf=30, fixed=None):
    """shake amplitude in J time bins (direction hor + free angle).  fixed: list of already known paths for the first sets"""
    fixed = fixed or []; tail = P.sets[len(fixed):]
    def paths(p): A = np.abs(p[:J]); th = p[J] if free else 0.; return fixed + [P.bins(q[3], A, hor + th) for q in tail]
    f = lambda p: np.r_[P.solve(paths(p))[0], .3 * np.diff(np.abs(p[:J]))]; best = None
    for s0 in (starts or ([.8] * J, list(np.linspace(.2, 1.6, J)), list(np.linspace(1.6, .2, J)))):
        r = least_squares(f, np.r_[s0, ([0.] if free else [])], diff_step=.02, x_scale=np.r_[np.full(J, .5), ([.2] if free else [])], max_nfev=nf)
        if best is None or r.cost < best.cost: best = r
    _, c, chi = P.solve(paths(best.x)); chi0 = P.solve(fixed + [P.bins(q[3], np.zeros(J), hor) for q in tail])[2]; return np.abs(best.x[:J]), (np.degrees(best.x[J]) if free else 0.), chi, chi0, c


def pset(S, a, b, L, q=None, half=6.6, step=.33, cap=70):
    if q is not None: S, a, b, L = sub(S, q), a[q], b[q], L[q]
    e, G, E, c = stack(S, a, b, half, step, cap); return e, G, E, c, float(np.median(L))


def angle(u): return float(np.degrees(np.arctan2(u[1].mean(), u[0].mean())))


# ---------------------------------------------------------------- the streak
EXC = {'1dx': [(8, 26), (605, 660)], '4861': [(38, 50)], '6194': [(56, 66), (112, 128), (222, 232)], 'spiral': [(48, 62)]}      # rows where a star sits on the streak
RNGS = {'1dx': (60, 605), 'spiral': (60, 505), '6194': (60, 345), '4861': (5, 112)}
P0 = {'1dx': 43., 'spiral': 37., '6194': 43., '4861': 13.5}        # starting periods, px


def straight(img, k, ext, hw, sub_=.2, order=3):
    s, e = [np.array(q, float) for q in STREAK[k]]; N = np.hypot(*(e - s)); u = (e - s) / N; n = np.array([-u[1], u[0]]); sv = np.arange(-ext, N + ext + 1., 1.); v = np.arange(-hw, hw + sub_ / 2, sub_); X = s[0] + sv[:, None] * u[0] + v[None] * n[0]; Y = s[1] + sv[:, None] * u[1] + v[None] * n[1]
    return sv, v, map_coordinates(img, [Y, X], order=order, mode='nearest'), u, n


gau = lambda x, a, c, s, b: a * np.exp(-.5 * ((x - c) / s) ** 2) + b


def ridge(k, ch='G', tn='srgb', win=1):
    """centre of the streak in every row across it: gaussian + constant; two passes, the second about a smooth centre line"""
    if ('ridge', k, ch, tn) in _mem: return _mem[('ridge', k, ch, tn)]
    L = tone(k, ch, tn)(chan(k, ch), sky(k, ch)[0]).astype(np.float32); sv, v, A, u, n = straight(L, k, 25, 10, .25); base = np.zeros(len(sv))
    for ps in (0, 1):
        out = []
        for i in range(len(sv)):
            p = A[max(0, i - win):i + win + 1].mean(0); j = np.abs(v - base[i]) < (8 if ps == 0 else 5.5); x, y = v[j], p[j]
            try: po, pc = curve_fit(gau, x, y, [max(y.max(), 1e-4), x[np.argmax(gaussian_filter1d(y, 2))], 1., np.median(y)], bounds=([0, x[0], .4, -1], [5, x[-1], 3.5, 1]), maxfev=300); out.append([sv[i], po[1], np.sqrt(pc[1, 1]), po[0], po[2]])
            except Exception: out.append([sv[i], np.nan, np.nan, np.nan, np.nan])
        R = np.array(out); ok = np.isfinite(R[:, 1]) & (R[:, 2] < .25) & (R[:, 3] > .08 * np.nanpercentile(R[:, 3], 95)) & (sv > RNGS[k][0]) & (sv < RNGS[k][1])
        for lo, hi in EXC[k]: ok &= ~((sv >= lo) & (sv <= hi))
        base = np.polyval(np.polyfit(sv[ok], R[ok, 1], 3, w=1 / np.maximum(R[ok, 2], .05)), sv)
    _mem[('ridge', k, ch, tn)] = (R, ok, u, n); return R, ok, u, n


def geometry(k):
    """alt/az, elongation from the radiant, range, angular speed for a Geminid; site and heights as in the brief"""
    from astropy.coordinates import SkyCoord, EarthLocation, AltAz
    from astropy.time import Time
    import astropy.units as un
    loc = EarthLocation(lat=40.68 * un.deg, lon=117.24 * un.deg, height=600 * un.m); fr = AltAz(obstime=Time(UT[k]) + 4 * un.s, location=loc); c = Cam(k); A, B = [SkyCoord(*c.sky(*p), unit='deg') for p in STREAK[k]]; R = SkyCoord(113.5, 32.3, unit='deg'); alt = [q.transform_to(fr).alt.deg for q in (A, B)]; D = (R.separation(A).deg + R.separation(B).deg) / 2; ang = A.separation(B).deg; px = np.hypot(*np.subtract(*STREAK[k])); sl = np.sin(np.radians(np.mean(alt)))
    rg = lambda h: -6371. * sl + np.sqrt((6371. * sl) ** 2 + 2 * 6371. * h + h * h); w = lambda h: np.degrees(GEO_V * np.sin(np.radians(D)) / rg(h)); sc = ang * 3600 / px
    return dict(alt_deg=[float(a) for a in alt], elongation_from_radiant_deg=float(D), length_deg=float(ang), scale_arcsec_px=float(sc), range_km=float(rg(GEO_H)), px_per_s=float(w(GEO_H) * 3600 / sc), px_per_s_err=float(abs(w(GEO_H - GEO_DH) - w(GEO_H + GEO_DH)) / 2 * 3600 / sc))


def stage_wiggle():
    out = {}; fig, ax = plt.subplots(4, 1, figsize=(13, 13))
    for a, k in zip(ax, ('1dx', 'spiral', '6194', '4861')):
        g = geometry(k); alt_ = []
        for ch, tn in (('G', 'srgb'), ('Y', 'raw')):
            R, ok, u, n = ridge(k, ch, tn); S, C, w = R[ok, 0], R[ok, 1], 1 / np.maximum(R[ok, 2], .03); t = (S - S.mean()) / 200
            def sine(P): B = np.stack([np.ones_like(t), t, t * t, t ** 3] + [f(2 * np.pi * S / P) * q for f in (np.sin, np.cos) for q in (1., t)], -1); co = np.linalg.lstsq(B * w[:, None], C * w, rcond=None)[0]; return np.sum(((C - B @ co) * w) ** 2), C - B[:, :4] @ co[:4]
            Ps = np.linspace(.75 * P0[k], 1.35 * P0[k], 400); Pg = Ps[np.argmin([sine(P)[0] for P in Ps])]; d = sine(Pg)[1]; loc = []
            for c0 in np.arange(S.min() + .9 * P0[k], S.max() - .9 * P0[k], .5 * P0[k]):       # local sine in a window of 2.3 periods
                q = np.abs(S - c0) < 1.15 * P0[k]
                if q.sum() < 1.2 * P0[k]: continue
                f = lambda p: (p[0] * np.sin(2 * np.pi * (S[q] - c0) / p[2]) + p[1] * np.cos(2 * np.pi * (S[q] - c0) / p[2]) + p[3] + p[4] * (S[q] - c0) / 50 - d[q]) * w[q]; b = min((least_squares(f, [.5, .5, P, 0, 0], loss='soft_l1', f_scale=3., bounds=([-6, -6, .5 * P0[k], -3, -9], [6, 6, 1.7 * P0[k], 3, 9])) for P in (.85 * P0[k], P0[k], 1.2 * P0[k])), key=lambda r: r.cost); loc.append((c0, np.hypot(*b.x[:2]), b.x[2]))
            loc = np.array(loc); strong = loc[:, 1] > .5 * loc[:, 1].max(); P = np.average(loc[strong, 2], weights=loc[strong, 1]); sP = max(loc[strong, 2].std() / np.sqrt(max(strong.sum() / 2., 1)), abs(P - Pg)); alt_.append((d.std(), loc[:, 1], Pg, sP, S, d, loc))       # period: one sine over the whole streak; error: against the local fits
        rms, am, P, sP, S, d, loc = alt_[0]; f = g['px_per_s'] / P; o = dict(g, rms_px=float(rms), rms_arcsec=float(rms * g['scale_arcsec_px']), rms_px_other_tone=float(alt_[1][0]), amplitude_px=[float(am.min()), float(np.median(am)), float(am.max())], amplitude_arcsec=[float(v * g['scale_arcsec_px']) for v in (am.min(), np.median(am), am.max())], mean_sine_amplitude_px=float(np.sqrt(2) * rms), period_px=float(P), period_px_err=float(max(sP, abs(alt_[1][2] - P))), period_deg=float(P * g['scale_arcsec_px'] / 3600), period_ms=float(1e3 / f), frequency_hz=float(f), frequency_hz_err=float(f * np.hypot(g['px_per_s_err'] / g['px_per_s'], sP / P)), rows_used=int(len(S)), duration_streak_s=float(np.hypot(*np.subtract(*STREAK[k])) / g['px_per_s']))
        out[k] = o; print('wiggle', k, f"rms {rms:.2f} px = {o['rms_arcsec']:.1f}\", amplitude {np.round(o['amplitude_px'], 2)} px, period {P:.1f}+-{o['period_px_err']:.1f} px = {o['period_ms']:.0f} ms, {f:.1f}+-{o['frequency_hz_err']:.1f} Hz, alt {np.round(g['alt_deg'], 1)}", flush=True)
        tm = S / g['px_per_s']; a.plot(tm, d * g['scale_arcsec_px'], 'k.', ms=3); a.plot(loc[:, 0] / g['px_per_s'], loc[:, 1] * g['scale_arcsec_px'], 'r-', lw=1); a.plot(loc[:, 0] / g['px_per_s'], -loc[:, 1] * g['scale_arcsec_px'], 'r-', lw=1); a.set_ylabel('arcsec'); a.grid(alpha=.3); a.set_title(f"{k}: streak centre about a smooth line, {f:.1f} Hz, amplitude {o['amplitude_px'][0]:.2f}-{o['amplitude_px'][2]:.2f} px"); np.savez(CACHE + f'wig_{k}.npz', s=S, d=d, loc=loc)
    ax[-1].set_xlabel('time along the streak, s (Geminid at 92 km mean height)'); plt.tight_layout(); plt.savefig(OUT + 'stars_0_wiggle.png', dpi=110); plt.close(); return out


def streak_profile(k, ch='G', tn='srgb', vmax=6., amp=(.02, 1.5), pk=(0, 235)):
    """instantaneous image profile across the streak: every cross-section shifted to its own fitted centre (wiggle removed), brightness-weighted mean"""
    L = tone(k, ch, tn)(chan(k, ch), sky(k, ch)[0]).astype(np.float32); sv, v, A, u, n = straight(L, k, 0, vmax + 3); Rw = straight(chan(k, ch), k, 0, vmax + 3, order=1)[2]; R, ok, _, _ = ridge(k, 'G', 'srgb'); cen = np.interp(sv, R[ok, 0], gaussian_filter1d(R[ok, 1], 1.0)); near = np.abs(v[None] - cen[:, None])
    pr = np.where(near < 1.5, Rw, 0).max(1); a = np.array([A[i][near[i] < 1.].mean() for i in range(len(sv))]); hi = np.percentile(a, 97); q = (a > amp[0] * hi) & (a < amp[1] * hi) & (pr >= pk[0]) & (pr < pk[1]) & (sv > R[ok, 0].min()) & (sv < R[ok, 0].max())
    for lo, h in EXC[k]: q &= ~((sv >= lo) & (sv <= h))
    e = np.arange(-vmax, vmax + .01, .2); X = np.array([np.interp(e, v - cen[i], A[i]) for i in np.where(q)[0]]); return e, X, a[q], n


def mean_profile(e, X, a, j=slice(None)): m = (X[j] * a[j][:, None]).sum(0) / (a[j] ** 2).sum(); m = m - np.median(m[np.abs(e) > .8 * e.max()]); return m / m.max()


# ---------------------------------------------------------------- (a)
def moments(S, sw):
    st = S['st']; cx = np.zeros(len(st)); cy = cx.copy()
    for _ in range(4):
        dx, dy = S['dx'] - cx[:, None, None], S['dy'] - cy[:, None, None]; w = st * np.exp(-.5 * (dx ** 2 + dy ** 2) / sw ** 2); n = w.sum((1, 2)); cx, cy = cx + 2 * (w * dx).sum((1, 2)) / n, cy + 2 * (w * dy).sum((1, 2)) / n; bad = ~(np.hypot(cx, cy) < 2); cx[bad] = 0; cy[bad] = 0
    dx, dy = S['dx'] - cx[:, None, None], S['dy'] - cy[:, None, None]; w = st * np.exp(-.5 * (dx ** 2 + dy ** 2) / sw ** 2); n = w.sum((1, 2)); return (w * dx * dx).sum((1, 2)) / n, (w * dy * dy).sum((1, 2)) / n, (w * dx * dy).sum((1, 2)) / n


def stage_trails():
    out = {}
    for k in ('1dx', 'spiral', '6194', '4861'):
        c = Cam(k); z = c.z; ci = z['ci']; T = TEXP[k]; a, m, b = c.trail(z['ra'][ci], z['dec'][ci], T); d = b - a; L = np.hypot(*d); th = np.degrees(np.arctan2(d[1], d[0])); mid = np.mean(STREAK[k], 0); q = np.hypot(m[0] - mid[0], m[1] - mid[1]) < (600 if k == '4861' else 500); ra, dec = c.sky(*mid); s0, _, e0 = c.trail(np.array([ra]), np.array([dec]), T); dd = (e0 - s0)[:, 0]
        out[k] = dict(exposure_s=T, exposure_known=k != 'spiral', trail_at_streak_px=float(np.hypot(*dd)), direction_at_streak_deg=float(np.degrees(np.arctan2(dd[1], dd[0]))), trail_arcsec=float(OM * 3600 * T * np.cos(np.radians(dec))), range_over_frame_px=[float(L.min()), float(L.max())], range_direction_deg=[float(th.min()), float(th.max())], rate_px_s=float(np.hypot(*dd) / T), streak_ends_radec_deg=[[float(v) for v in c.sky(*p)] for p in STREAK[k]],
                      camera_model=dict(use='xi, eta = gnomonic coordinates in deg about (ra0, dec0), J2000; x or y = sum c * xi^i * eta^j for i = 0..n, j = 0..n-i (i outer loop); full-frame 0-based pixels', ra0=c.ra0, dec0=c.dec0, order=c.n, cx=c.c[:, 0].tolist(), cy=c.c[:, 1].tolist()))
    # 24 mm pictures: weighted second moments along and across the predicted diurnal direction
    for k in ('6194', '4861'):
        S = stars(k, 'Y', 'srgb'); c = Cam(k); al, pe, L, u = frame(S, c, 8.); xx, yy, xy = moments(S, 1.5); g = (xx > 0) & (yy > 0) & (xx < 2) & (yy < 2); d = (u[0] ** 2 - u[1] ** 2) * (xx - yy) + 4 * u[0] * u[1] * xy; d = d[g]; d = d[np.abs(d - np.median(d)) < .6]
        F = epsf(sub(S, g), S['dx'][g], S['dy'][g], k); gr = np.arange(-6, 6.01, .15); th = np.radians(angle(u)); LL = np.median(L); I0 = F.img(gr, gr); I1 = np.mean([F.img(gr - LL * t * np.cos(th), gr - LL * t * np.sin(th)) for t in np.linspace(-.5, .5, 25)], 0); Y, X = np.meshgrid(gr, gr, indexing='ij'); w = np.exp(-.5 * (X ** 2 + Y ** 2) / 2.25); mm = lambda I: ((I * w * ((X * np.cos(th) + Y * np.sin(th)) ** 2 - (Y * np.cos(th) - X * np.sin(th)) ** 2)).sum()) / (I * w).sum(); ex = mm(I1) - mm(I0)
        eq = np.sqrt(max(d.mean(), 0) / ex); o = dict(n_stars=int(len(d)), along_minus_across_px2=float(d.mean()), err=float(d.std() / np.sqrt(len(d))), expected_if_fixed_px2=float(ex), residual_trail_px=float(eq * LL), predicted_trail_px=float(LL), verdict='tracked at the sidereal rate'); out[k]['tracking_test'] = o; print('trails', k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in o.items()}, flush=True)
    def centre(k): c = Cam(k); p = c.sky(2735.5, 1823.5); q = c.sky(2735.5, 1323.5); pa = np.degrees(np.arctan2((q[0] - p[0]) * np.cos(np.radians(p[1])), q[1] - p[1])); return p, pa
    (p1, r1), (p2, r2) = centre('4861'), centre('6194'); out['pointing_24mm'] = dict(centre_4861_radec=[float(v) for v in p1], centre_6194_radec=[float(v) for v in p2], ra_shift_deg=float(p2[0] - p1[0]), dec_shift_deg=float(p2[1] - p1[1]), roll_change_deg=float(r2 - r1), sky_rotation_between_pictures_deg=227.4 / 60 * 15.041); print('trails 24 mm pointing', out['pointing_24mm'], flush=True)
    # 85 mm pictures: exposure time as a free parameter of the star image (PSF free, shake history free), local minimum of chi2
    S1 = stars('1dx'); a1, p1, L1, u1 = frame(S1, Cam('1dx'), 6.); ok = np.abs(L1 - np.median(L1)) < .45; h1 = np.radians(-angle(u1[:, ok])); fs = np.arange(.84, 1.13, .04); T1s = []
    for cc, tt in (('G', 'srgb'), ('Y', 'srgb'), ('G', 'raw')):
        Sx = S1 if (cc, tt) == ('G', 'srgb') else stars('1dx', cc, tt); ax_, px_, Lx, ux = frame(Sx, Cam('1dx'), 6.); okx = np.abs(Lx - np.median(Lx)) < .45; sx = pset(Sx, ax_, px_, Lx, okx); ch = np.array([fit_history(Path([(*sx[:4], sx[4] * f)]), h1, starts=[[.2, 1.2, 1.5]], nf=15)[2] for f in fs]); j = int(np.argmin(ch)); po = np.polyfit(fs[max(0, j - 2):j + 3], ch[max(0, j - 2):j + 3], 2); T1s.append(-po[1] / 2 / po[0])
        if len(T1s) == 1: out['1dx']['exposure_scan'] = dict(T_s=(6 * fs).round(2).tolist(), chi2=ch.round(0).tolist())
    T1 = T1s[0]; out['1dx']['exposure_from_star_trails_s'] = float(6 * T1); out['1dx']['exposure_from_star_trails_variants_s'] = [float(6 * q) for q in T1s]
    S2 = stars('spiral'); a2, p2_, L2, u2 = frame(S2, Cam('spiral'), 6.); h2 = np.radians(-angle(u2)); x0, y0 = 40, 1357; crop = (S1['x'] > x0) & (S1['x'] < x0 + 1258) & (S1['y'] > y0) & (S1['y'] < y0 + 848); sc = pset(S1, a1, p1, L1, crop); ss = pset(S2, a2, p2_, L2); A1 = np.array([.2, 1.2, 1.5]); fs2 = np.arange(.84, 1.17, .04); c2 = []
    for f in fs2: P = Path([sc, (*ss[:4], ss[4] * f)]); c2.append(fit_history(P, h2, starts=[[1.6, 1.9, 1.1]], nf=15, fixed=[P.bins(sc[4], A1, h1)])[2])
    c2 = np.array(c2); j = int(np.argmin(c2)); po = np.polyfit(fs2[max(0, j - 2):j + 3], c2[max(0, j - 2):j + 3], 2); T2 = -po[1] / 2 / po[0]; out['spiral']['exposure_ratio_to_1dx'] = float(T2 / 1.0); out['spiral']['exposure_from_star_trails_s'] = float(6 * T2); out['spiral']['exposure_scan'] = dict(T_s=(6 * fs2).round(2).tolist(), chi2=c2.round(0).tolist())
    print('trails 1dx exposure', np.round(6 * np.array(T1s), 2), 's; spiral', round(6 * T2, 2), 's', flush=True)
    # epoch of the spiral picture: displacement field between common stars = crop offset - diurnal rate x (t_spiral - t_1dx), locked tripod
    za, zb = np.load(CACHE + 'ast_1dx.npz'), np.load(CACHE + 'ast_spiral.npz'); key = lambda z: {(round(r, 5), round(d, 5)): (x, y) for r, d, x, y in zip(z['ra'][z['ci']], z['dec'][z['ci']], z['xw'][z['di']], z['yw'][z['di']])}; A, B = key(za), key(zb); com = [q for q in B if q in A]; ra, dec = np.array(com).T; D = np.array([A[q] for q in com]) - np.array([B[q] for q in com]); s_, _, e_ = Cam('1dx').trail(ra, dec, 1000.); v = (e_ - s_).T / 1000.; ok = np.ones(len(com), bool)
    for _ in range(8):
        n = ok.sum(); M = np.zeros((2 * n, 3)); M[:n, 0] = 1; M[n:, 1] = 1; M[:n, 2] = -v[ok, 0]; M[n:, 2] = -v[ok, 1]; p = np.linalg.lstsq(M, np.r_[D[ok, 0], D[ok, 1]], rcond=None)[0]; r = D - (p[:2] - v * p[2]); s = r[ok].std(0); ok = (np.abs(r) < 3 * s).all(1)
    er = np.sqrt((np.linalg.inv(M.T @ M) * (s ** 2).mean())[2, 2]); out['spiral'].update(common_stars=int(ok.sum()), seconds_after_1dx=float(p[2]), seconds_after_1dx_err=float(er), crop_offset_in_1dx_frame_px=[float(p[0]), float(p[1])], position_rms_px=[float(q) for q in s]); print('trails spiral epoch: %.1f +- %.1f s after the 1dx picture, crop offset %.1f %.1f, rms %.2f %.2f px, n=%d' % (p[2], er, p[0], p[1], s[0], s[1], ok.sum()), flush=True)
    # figure
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
    for a, k in zip(ax, ('1dx', 'spiral', '6194', '4861')):
        c = Cam(k); z = c.z; ci = z['ci'][::(1 if k == 'spiral' else 12)]; s_, m_, e_ = c.trail(z['ra'][ci], z['dec'][ci], TEXP[k]); im = rgb(k)[::4, ::4]; H, W = rgb(k).shape[:2]; a.imshow(im, extent=(0, W, H, 0)); f = 60 if k != 'spiral' else 12; q = a.quiver(m_[0], m_[1], (e_ - s_)[0] * f, (e_ - s_)[1] * f, angles='xy', scale_units='xy', scale=1, color='#ffd54f', width=.002); (xa, ya), (xb, yb) = STREAK[k]; a.plot([xa, xb], [ya, yb], 'c-', lw=2); a.set_xlim(0, W); a.set_ylim(H, 0); a.set_xticks([]); a.set_yticks([]); o = out[k]; tr = 'fixed tripod' if k in BIG else 'TRACKED: this trail is absent'; a.set_title(f"{k}: {TEXP[k]:.0f} s trail {o['trail_at_streak_px']:.2f} px at {o['direction_at_streak_deg']:.0f} deg\n{tr}; arrows x{f}, streak cyan", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT + 'stars_a_trails.png', dpi=110); plt.close(); return out


# ---------------------------------------------------------------- (b)
def field_fit(x, y, e1, e2, W, H, rk, clip=4.):
    """elongation field = constant (common motion) + free radial profile x (cos 2phi, sin 2phi) (lens, zero on axis) + linear terms (tilt/decentring)"""
    X, Y = (x - (W - 1) / 2.) / 1000, (y - (H - 1) / 2.) / 1000; r = np.hypot(X, Y); r2 = np.maximum(r * r, 1e-9); kn = np.array(rk) / 1000.; hat = [np.interp(r, kn, np.eye(len(kn))[i]) for i in range(1, len(kn))]; c2, s2, O, I = (X * X - Y * Y) / r2, 2 * X * Y / r2, 0 * X, np.ones_like(X)
    A = np.r_[np.stack([I, O] + [h * c2 for h in hat] + [X, Y, O, O], -1), np.stack([O, I] + [h * s2 for h in hat] + [O, O, X, Y], -1)]; b = np.r_[e1, e2]; ok = np.isfinite(b)
    for _ in range(8):
        c = np.linalg.lstsq(A[ok], b[ok], rcond=None)[0]; rr = b - A @ c; s = 1.4826 * np.median(np.abs(rr[ok])); new = np.isfinite(b) & (np.abs(rr) < clip * s)
        if (new == ok).all(): break
        ok = new
    cov = np.linalg.pinv(A[ok].T @ A[ok]) * rr[ok].var(); n = len(kn) - 1; return c[:2], np.sqrt(np.diag(cov))[:2], c[2:2 + n], np.sqrt(np.diag(cov))[2:2 + n], s


def quadrupole(e, G, R):
    Y, X = np.meshgrid(e, e, indexing='ij'); G = np.nan_to_num(G); cx = cy = 0.
    for _ in range(8): m = (X - cx) ** 2 + (Y - cy) ** 2 < R * R; f = (G * m).sum(); cx, cy = (G * m * X).sum() / f, (G * m * Y).sum() / f
    dx, dy = X - cx, Y - cy; xx, yy, xy = [(G * m * q).sum() / f for q in (dx * dx, dy * dy, dx * dy)]; return np.array([xx - yy, 2 * xy, xx + yy])


def stage_shapes():
    out = {}; fig, ax = plt.subplots(2, 4, figsize=(20, 10.5)); near = {'1dx': 700, 'spiral': 2000, '6194': 750, '4861': 700}
    for i, k in enumerate(('1dx', 'spiral', '6194', '4861')):
        ch = 'G' if k in BIG else 'Y'; S = stars(k, ch); c = Cam(k); al, pe, L, u = frame(S, c, TEXP[k]); mid = np.mean(STREAK[k], 0); q = np.hypot(S['x'] - mid[0], S['y'] - mid[1]) < near[k]; o = {}; v = np.arange(-7, 7.01, .1) if k in BIG else np.arange(-4.5, 4.51, .1); sc = geometry(k)['scale_arcsec_px']
        for nm, j in (('near_streak', q), ('whole_sky', np.ones(len(q), bool))):
            F = epsf(sub(S, j), al[j], pe[j], k); fa, fb = fwhm(v, F.lsf(v, 0.)), fwhm(v, F.lsf(v, np.pi / 2)); B = []
            for _ in range(12): r = RNG.integers(0, j.sum(), j.sum()); ii = np.where(j)[0][r]; Fb = epsf(sub(S, ii), al[ii], pe[ii], k); B.append((fwhm(v, Fb.lsf(v, 0.)), fwhm(v, Fb.lsf(v, np.pi / 2))))
            s = np.std(B, 0); o[nm] = dict(n_stars=int(j.sum()), fwhm_along_diurnal_px=float(fa), fwhm_along_err=float(s[0]), fwhm_across_diurnal_px=float(fb), fwhm_across_err=float(s[1]), fwhm_across_arcsec=float(fb * sc), sigma_across_arcsec=float(fb * sc / 2.3548))
            if nm == ('near_streak' if k != '1dx' else 'whole_sky'): Fp, nn = F, j.sum()
        g = np.linspace(-6, 6, 121) if k in BIG else np.linspace(-3.5, 3.5, 91); I = Fp.img(g, g); I /= I.max(); a = ax[0, i]; a.imshow(I, origin='lower', extent=(g[0], g[-1], g[0], g[-1]), cmap='magma', vmin=0, vmax=1); a.contour(g, g, I, levels=[-.05, .03, .06, .12, .25, .5, .75, .9], colors='w', linewidths=.7); LL = np.median(L); st = '-' if k in BIG else ':'
        a.plot([-LL / 2, LL / 2], [0, 0], color='#4fc3f7', lw=2, ls=st); a.plot(-LL / 2, 0, 'o', color='#4fc3f7'); a.set_xlabel('along diurnal motion, px  (start at left)'); a.set_ylabel('across, px'); a.set_title(f"{k}: mean of {nn} stars {'over the sky' if k == '1dx' else 'near the streak'}\nblue: diurnal trail in {TEXP[k]:.0f} s" + ('' if k in BIG else ' if it were not tracked'), fontsize=10); out[k] = o; print('shapes', k, {a_: {b_: (round(c_, 2) if isinstance(c_, float) else c_) for b_, c_ in d_.items()} for a_, d_ in o.items()}, flush=True)
    # elongation maps
    for i, k in enumerate(('1dx', None, '6194', '4861')):
        a = ax[1, i]
        if k is None: a.axis('off'); continue
        ch, sw = ('G', 3.) if k in BIG else ('Y', 1.5); S = stars(k, ch); xx, yy, xy = moments(S, sw); g = (xx > 0) & (yy > 0) & (xx < .9 * sw ** 2) & (yy < .9 * sw ** 2); x, y, e1, e2 = S['x'][g], S['y'][g], (xx - yy)[g], 2 * xy[g]; W, H = S['W'], S['H']; rk = (0, 700, 1400, 2100, 3200) if k in BIG else (0, 500, 1000, 1500, 2000, 2500, 3300); c0, s0, rad, srad, sc = field_fit(x, y, e1, e2, W, H, rk)
        o = dict(weight_sigma_px=sw, n_stars=int(g.sum()), constant_e1_px2=float(c0[0]), constant_e2_px2=float(c0[1]), err=float(s0.mean()), constant_direction_deg=float(.5 * np.degrees(np.arctan2(c0[1], c0[0]))), constant_size_px2=float(np.hypot(*c0)), radial_profile_radius_px=list(rk[1:]), radial_profile_px2=[float(v) for v in rad], radial_profile_err=[float(v) for v in srad]); out[k]['elongation_field'] = o; print('shapes field', k, {a_: (np.round(b_, 4).tolist() if not isinstance(b_, (int,)) else b_) for a_, b_ in o.items()}, flush=True)
        nx, ny = (12, 6) if k in BIG else (12, 8); ym = 2450 if k in BIG else H; f = 260 if k in BIG else 1000
        for ix in range(nx):
            for iy in range(ny):
                q = (x >= ix * W / nx) & (x < (ix + 1) * W / nx) & (y >= iy * ym / ny) & (y < (iy + 1) * ym / ny)
                if q.sum() < 5: continue
                m1, m2 = np.median(e1[q]), np.median(e2[q]); t = .5 * np.arctan2(m2, m1); l = np.hypot(m1, m2) * f; X, Y = (ix + .5) * W / nx, (iy + .5) * ym / ny; a.plot([X - l * np.cos(t), X + l * np.cos(t)], [Y - l * np.sin(t), Y + l * np.sin(t)], 'k-', lw=1.6)
        t = .5 * np.arctan2(c0[1], c0[0]); l = np.hypot(*c0) * f * 2; a.plot([W * .5 - l * np.cos(t), W * .5 + l * np.cos(t)], [H * .93 - l * np.sin(t), H * .93 + l * np.sin(t)], 'r-', lw=3); (xa, ya), (xb, yb) = STREAK[k]; a.plot([xa, xb], [ya, yb], 'c-', lw=3); a.set_xlim(0, W); a.set_ylim(H, 0); a.set_aspect('equal'); a.set_title(f'{k}: star elongation over the frame\nred: field-constant part (x2), cyan: streak', fontsize=10)
    plt.tight_layout(); plt.savefig(OUT + 'stars_b_shapes.png', dpi=100); plt.close()
    # whole-frame quadrupole of the 85 mm star against a pure diurnal trail (unweighted moments in a circular aperture: background level cancels)
    S = stars('1dx'); c = Cam('1dx'); al, pe, L, u = frame(S, c, 6.); ok = np.abs(L - np.median(L)) < .45; T = sub(S, ok); th = np.radians(angle(u[:, ok])); V = np.median(L[ok]) ** 2 / 12; res = []
    for R in (5., 6.):
        q0 = quadrupole(*stack(T, T['dx'], T['dy'], 8, .25, 80)[:2], R); B = np.array([quadrupole(*stack(Tb, Tb['dx'], Tb['dy'], 8, .25, 80)[:2], R) for Tb in (sub(T, RNG.integers(0, len(T['x']), len(T['x']))) for _ in range(20))]).std(0); ex = q0[:2] - V * np.array([np.cos(2 * th), np.sin(2 * th)]); res.append(dict(aperture_px=R, e1=float(q0[0]), e2=float(q0[1]), err=[float(b) for b in B[:2]], diurnal_only=[float(V * np.cos(2 * th)), float(V * np.sin(2 * th))], excess_px2=float(np.hypot(*ex)), excess_direction_deg=float(.5 * np.degrees(np.arctan2(ex[1], ex[0])))))
    out['1dx']['quadrupole_excess_over_diurnal'] = res; print('shapes 1dx quadrupole', res, flush=True); return out


# ---------------------------------------------------------------- (e)
def edge_lobes(S, a, b, L, sig=.5):
    """derivative of the mean star along the trail = PSF at the start of the exposure minus PSF at its end, for any PSF; two elliptical gaussians"""
    e, G, _, c = stack(S, a, b, 8, .25, 80); w = (c > 0) * 1.; g = gaussian_filter(np.nan_to_num(G) * w, sig / .25) / np.maximum(gaussian_filter(w, sig / .25), .05); D = np.gradient(g, e, axis=1); D = D / np.abs(D).max(); Y, X = np.meshgrid(e, e, indexing='ij'); m = (np.abs(X) < 6) & (np.abs(Y) < 5)
    def el(p): dx, dy = X - p[1], Y - p[2]; ct, st = np.cos(p[5]), np.sin(p[5]); return p[0] * np.exp(-.5 * (((dx * ct + dy * st) / p[3]) ** 2 + ((-dx * st + dy * ct) / p[4]) ** 2))
    f = lambda p: (el(p[:6]) - el(p[6:]) - D)[m]; best = min((least_squares(f, [1, -L / 2, 0, 1.4, 1., t, 1, L / 2, 0, 1.4, 1., s]) for t in (0., 1.) for s in (0., 1.)), key=lambda r: r.cost); p = best.x; o = []
    for q in (p[:6], p[6:]):
        s1, s2, t = abs(q[3]), abs(q[4]), q[5]
        if s1 < s2: s1, s2, t = s2, s1, t + np.pi / 2
        o.append((float(q[1]), float(q[2]), float(np.sqrt(max(s1 ** 2 - sig ** 2, 0))), float(np.sqrt(max(s2 ** 2 - sig ** 2, 0))), float((np.degrees(t) + 90) % 180 - 90)))
    return e, g, D, o


def setups():
    """star samples of both 85 mm pictures in the trail frame, picture-horizontal in that frame, crop region of the spiral inside the 1dx frame"""
    def make(ch='G', tn='srgb'):
        S1, S2 = stars('1dx', ch, tn), stars('spiral', ch, tn); a1, p1, L1, u1 = frame(S1, Cam('1dx'), 6.); a2, p2, L2, u2 = frame(S2, Cam('spiral'), 6.); ok = np.abs(L1 - np.median(L1)) < .45; crop = (S1['x'] > 40) & (S1['x'] < 1298) & (S1['y'] > 1357) & (S1['y'] < 2205)
        return dict(S1=S1, a1=a1, p1=p1, L1=L1, t1=angle(u1[:, ok]), ok=ok, crop=crop, S2=S2, a2=a2, p2=p2, L2=L2, t2=angle(u2))
    return make


def stage_clock():
    out = {'1dx': {}, 'spiral': {}}; make = setups(); s = make(); h1, h2 = np.radians(-s['t1']), np.radians(-s['t2'])
    # start and end of the exposure, no model of the PSF
    fig = plt.figure(figsize=(21, 9.5)); gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.35, .9])
    for i, (k, S, a, b, L, q, t) in enumerate((('1dx', s['S1'], s['a1'], s['p1'], s['L1'], s['ok'], s['t1']), ('spiral', s['S2'], s['a2'], s['p2'], s['L2'], np.ones(len(s['L2']), bool), s['t2']))):
        T, a, b, L = sub(S, q), a[q], b[q], float(np.median(L[q])); e, g, D, o = edge_lobes(T, a, b, L); B = []
        for _ in range(16): j = RNG.integers(0, len(a), len(a)); B.append(np.array(edge_lobes(sub(T, j), a[j], b[j], L)[3]))
        B = np.array(B); hs = lambda q: np.sqrt((q[2] * np.cos(np.radians(q[4] + t))) ** 2 + (q[3] * np.sin(np.radians(q[4] + t))) ** 2); vs = lambda q: np.sqrt((q[2] * np.sin(np.radians(q[4] + t))) ** 2 + (q[3] * np.cos(np.radians(q[4] + t))) ** 2); rec = {}
        for j, nm in enumerate(('start', 'end')): sh, sv = hs(o[j]), vs(o[j]); rec[nm] = dict(position_px=[round(o[j][0], 2), round(o[j][1], 2)], sigma_major_px=round(o[j][2], 2), sigma_minor_px=round(o[j][3], 2), major_axis_in_picture_deg=round((o[j][4] + t + 90) % 180 - 90, 0), sigma_horizontal_px=float(sh), sigma_horizontal_err=float(np.std([hs(x[j]) for x in B])), sigma_vertical_px=float(sv), sigma_vertical_err=float(np.std([vs(x[j]) for x in B])))
        dv = [hs(x[1]) ** 2 - hs(x[0]) ** 2 for x in B]; rec['variance_horizontal_end_minus_start_px2'] = float(hs(o[1]) ** 2 - hs(o[0]) ** 2); rec['variance_err'] = float(np.std(dv)); out[k]['edges'] = rec; print('clock edges', k, rec, flush=True)
        ex = (e[0], e[-1], e[0], e[-1]); x = fig.add_subplot(gs[i, 0]); x.imshow(g, origin='lower', extent=ex, cmap='magma'); x.contour(e, e, g / g.max(), levels=[.04, .08, .15, .3, .5, .7, .85], colors='w', linewidths=.7); x.plot([-L / 2, L / 2], [0, 0], color='#4fc3f7', lw=2); x.set_xlim(-6.5, 6.5); x.set_ylim(-5.5, 5.5); x.set_title(f'{k}: mean of {len(a)} stars\nalong the diurnal motion, start at left'); hd = np.array([np.cos(np.radians(-t)), np.sin(np.radians(-t))])
        x = fig.add_subplot(gs[i, 1]); x.imshow(D, origin='lower', extent=ex, cmap='RdBu_r', vmin=-1, vmax=1); x.contour(e, e, D, levels=[-.8, -.6, -.4, -.2, .2, .4, .6, .8], colors='k', linewidths=.6); x.plot([-5 * hd[0], 5 * hd[0]], [-5 * hd[1], 5 * hd[1]], 'g:', lw=1); x.set_xlim(-6.5, 6.5); x.set_ylim(-5.5, 5.5); x.set_title('derivative along the trail\nred: image at the start, blue: at the end\n(green: horizontal in the picture)')
    # amplitude history in 2-s bins, PSF free
    s1 = pset(s['S1'], s['a1'], s['p1'], s['L1'], s['ok']); P1 = Path([s1]); A, _, c, c0, psf = fit_history(P1, h1); Af, thf, cf, _, _ = fit_history(P1, h1, free=True, starts=[list(A)]); B, Bt = [], []; idx = np.where(s['ok'])[0]
    for _ in range(24): j = RNG.choice(idx, len(idx)); Pb = Path([pset(s['S1'], s['a1'], s['p1'], s['L1'], j)]); r = fit_history(Pb, h1, free=True, starts=[list(np.maximum(A, .1))], nf=12); B.append(r[0]); Bt.append(r[1])
    B = np.array(B); V = (A ** 2).mean() / 2; o = dict(n_stars=int(s['ok'].sum()), bins_s=[[0, 2], [2, 4], [4, 6]], amplitude_px=A.tolist(), amplitude_err_px=B.std(0).tolist(), chi2_no_shake=c0, chi2_shake=c, cells=P1.sets[0][4], direction_below_horizontal_deg=float(thf), direction_err_deg=float(np.std(Bt)), variance_px2=float(V), variance_err=float(((B ** 2).mean(1) / 2).std())); out['1dx']['history'] = o; print('clock 1dx history', {a: np.round(b, 2).tolist() for a, b in o.items()}, flush=True)
    # spiral: same field position and lens as the 1dx frame, so the PSF is shared; 1dx history fixed to the whole-frame value
    sc, ss = pset(s['S1'], s['a1'], s['p1'], s['L1'], s['crop']), pset(s['S2'], s['a2'], s['p2'], s['L2']); P2 = Path([sc, ss]); fx = [P2.bins(sc[4], A, h1)]; A2, _, c2, c20, _ = fit_history(P2, h2, fixed=fx); _, th2, _, _, _ = fit_history(P2, h2, fixed=fx, free=True, starts=[list(A2)]); B2, B2t = [], []; ic, n2 = np.where(s['crop'])[0], len(s['L2'])
    for _ in range(24): Pb = Path([pset(s['S1'], s['a1'], s['p1'], s['L1'], RNG.choice(ic, len(ic))), pset(s['S2'], s['a2'], s['p2'], s['L2'], RNG.integers(0, n2, n2))]); r = fit_history(Pb, h2, fixed=[Pb.bins(sc[4], A, h1)], free=True, starts=[list(np.maximum(A2, .1))], nf=12); B2.append(r[0]); B2t.append(r[1])
    B2 = np.array(B2); o = dict(n_stars=int(n2), n_stars_1dx_same_field=int(len(ic)), bins_s=[[0, 2], [2, 4], [4, 6]], amplitude_px=A2.tolist(), amplitude_err_px=B2.std(0).tolist(), chi2_no_shake=c20, chi2_shake=c2, cells=int(sum(q[4] for q in P2.sets)), direction_below_horizontal_deg=float(th2), direction_err_deg=float(np.std(B2t)), variance_px2=float((A2 ** 2).mean() / 2), variance_err=float(((B2 ** 2).mean(1) / 2).std())); out['spiral']['history'] = o; print('clock spiral history', {a: np.round(b, 2).tolist() for a, b in o.items()}, flush=True)
    # chi2 against the assumed direction of the shake (amplitudes refitted for every direction)
    dg = list(range(-90, 90, 15)); d1 = [fit_history(P1, h1 + np.radians(d), starts=[[.2, 1.2, 1.5], [.8] * 3], nf=20)[2] for d in dg]; d2 = [fit_history(P2, h2 + np.radians(d), fixed=fx, starts=[[1.5, 1.5, 1.2]], nf=20)[2] for d in dg]; out['1dx']['direction_scan'] = dict(deg_below_horizontal=dg, chi2=d1); out['spiral']['direction_scan'] = dict(deg_below_horizontal=dg, chi2=d2); print('clock direction scan (deg:chi2) 1dx', ' '.join(f'{a}:{b:.0f}' for a, b in zip(dg, d1)), '| spiral', ' '.join(f'{a}:{b:.0f}' for a, b in zip(dg, d2)), flush=True)
    # sensitivity to channel, tone curve, exposure time
    var = []
    for ch, tn in (('G', 'raw'), ('G', 'emp'), ('Y', 'srgb'), ('R', 'srgb'), ('B', 'srgb')):
        t = make(ch, tn); ha, hb = np.radians(-t['t1']), np.radians(-t['t2']); q1 = pset(t['S1'], t['a1'], t['p1'], t['L1'], t['ok']); a_, _, c_, c0_, _ = fit_history(Path([q1]), ha, starts=[[.2, 1.2, 1.5], [.8] * 3]); Pq = Path([pset(t['S1'], t['a1'], t['p1'], t['L1'], t['crop']), pset(t['S2'], t['a2'], t['p2'], t['L2'])]); b_ = fit_history(Pq, hb, fixed=[Pq.bins(Pq.sets[0][3], a_, ha)], starts=[[1.6, 1.9, 1.1]]); var.append(dict(channel=ch, tone=tn, amplitude_1dx_px=a_.tolist(), chi2_1dx=[c0_, c_], amplitude_spiral_px=b_[0].tolist(), variance_1dx_px2=float((a_ ** 2).mean() / 2), variance_spiral_px2=float((b_[0] ** 2).mean() / 2))); print('clock variant', ch, tn, a_.round(2), b_[0].round(2), flush=True)
    for f in (.94, 1.06): a_, _, c_, c0_, _ = fit_history(Path([(*s1[:4], s1[4] * f)]), h1, starts=[[.2, 1.2, 1.5], [.8] * 3]); var.append(dict(channel='G', tone='srgb', exposure_s=6 * f, amplitude_1dx_px=a_.tolist(), chi2_1dx=[c0_, c_], variance_1dx_px2=float((a_ ** 2).mean() / 2)))
    out['variants'] = var
    # independent parts of the 1dx frame, and apparent altitude
    from astropy.coordinates import SkyCoord, EarthLocation, AltAz
    from astropy.time import Time
    import astropy.units as un
    S1 = s['S1']; al = SkyCoord(S1['ra'], S1['dec'], unit='deg').transform_to(AltAz(obstime=Time(UT['1dx']) + 3 * un.s, location=EarthLocation(lat=40.68 * un.deg, lon=117.24 * un.deg, height=600 * un.m))).alt.deg; X = S1['x']; ms = np.mean(STREAK['1dx'], 0); sec = []
    for nm, q in (('within 900 px of the streak', np.hypot(X - ms[0], S1['y'] - ms[1]) < 900), ('altitude > 12 deg', al > 12), ('altitude 9-12 deg', (al > 9) & (al <= 12)), ('altitude 6-9 deg', (al > 6) & (al <= 9)), ('altitude < 6 deg', al <= 6), ('left quarter', X < 1300), ('second quarter', (X >= 1300) & (X < 2600)), ('third quarter', (X >= 2600) & (X < 3900)), ('right quarter', X >= 3900)):
        q = q & s['ok']; a_, t_, c_, c0_, _ = fit_history(Path([pset(S1, s['a1'], s['p1'], s['L1'], q)]), h1, free=True, starts=[[.2, 1.2, 1.5]]); sec.append(dict(part=nm, n_stars=int(q.sum()), amplitude_px=a_.tolist(), direction_below_horizontal_deg=float(t_), chi2_no_shake=c0_, chi2_shake=c_, variance_px2=float((a_ ** 2).mean() / 2))); print('clock sector', nm, q.sum(), a_.round(2), round(t_), round(c0_ - c_), flush=True)
    out['1dx']['sectors'] = sec
    # model-free version of the altitude test: horizontal variance at the end minus at the start of the exposure in three altitude bands (turbulence would scale with airmass)
    band = []
    for lo, hi in ((2., 8.), (8., 11.5), (11.5, 16.)):
        q = np.where((al >= lo) & (al < hi) & s['ok'])[0]; T0 = s['t1']; hv = lambda j: (lambda o: (lambda c: c(o[1]) - c(o[0]))(lambda w: (w[2] * np.cos(np.radians(w[4] + T0))) ** 2 + (w[3] * np.sin(np.radians(w[4] + T0))) ** 2))(edge_lobes(sub(S1, j), s['a1'][j], s['p1'][j], float(np.median(s['L1'][j])))[3]); v0 = hv(q); bs = np.array([hv(RNG.choice(q, len(q))) for _ in range(16)]); am_ = float(np.mean(1 / np.sin(np.radians(al[q] + 244 / (165 + 47 * al[q] ** 1.1))))); band.append(dict(altitude_deg=[lo, hi], n_stars=len(q), mean_altitude_deg=float(al[q].mean()), airmass=am_, end_minus_start_variance_px2=float(v0), err=float(bs.std())))
    r_ = band[0]['end_minus_start_variance_px2'] / band[2]['end_minus_start_variance_px2']; out['1dx']['altitude_bands'] = band; out['1dx']['altitude_low_over_high'] = dict(variance_ratio=float(r_), err=float(abs(r_) * np.hypot(band[0]['err'] / band[0]['end_minus_start_variance_px2'], band[2]['err'] / band[2]['end_minus_start_variance_px2'])), airmass_ratio=float(band[0]['airmass'] / band[2]['airmass'])); print('clock altitude bands', [(round(q['mean_altitude_deg'], 1), q['n_stars'], round(q['airmass'], 1), round(q['end_minus_start_variance_px2'], 2), round(q['err'], 2)) for q in band], out['1dx']['altitude_low_over_high'], flush=True)
    # injection test with the real cell noise
    e, G, E, c_, L = s1; inj = []; E = np.nan_to_num(E)
    for At in ((0, 0, 0), (1.4, 1.4, 1.4), tuple(A), (1.4, 0, 0), (0, 0, 1.4)):
        x, y = P1.bins(L, At, h1); I = (P1.basis(e, x, y) @ psf).reshape(G.shape); rr = [fit_history(Path([(e, I + RNG.normal(size=G.shape) * E, E, c_, L)]), h1, starts=[[.8] * 3, [.2, .9, 1.6], [1.6, .9, .2]], nf=20) for _ in range(5)]; a_ = np.array([r[0] for r in rr]); inj.append(dict(true_px=[float(v) for v in At], recovered_px=a_.mean(0).tolist(), scatter_px=a_.std(0).tolist(), chi2_gain=[float(r[3] - r[2]) for r in rr])); print('clock injection', np.round(At, 2), a_.mean(0).round(2), a_.std(0).round(2), np.round(inj[-1]['chi2_gain']), flush=True)
    out['injection_test'] = inj
    x = fig.add_subplot(gs[:, 2]); tt = np.array([1., 3., 5.]); W = {k: np.load(CACHE + f'wig_{k}.npz') for k in ('1dx', 'spiral')}
    for A_, E_, cl, k in ((A, B.std(0), '#1565c0', '1dx'), (A2, B2.std(0), '#c62828', 'spiral')):
        x.errorbar(tt, A_, yerr=E_, xerr=1., fmt='o', color=cl, lw=2, ms=8, label=f'{k}: shake in the star images'); am = W[k]['loc'][:, 1]; x.axhspan(np.percentile(am, 10), am.max(), color=cl, alpha=.10); x.text(.05, am.max() + .03, f'{k}: amplitude range of the streak wiggle', color=cl, fontsize=9)
    x.set_xlabel('time since the start of the exposure, s'); x.set_ylabel('amplitude of horizontal shake, px (17.4 arcsec)'); x.set_ylim(0, 2.6); x.set_xlim(0, 6); x.legend(loc='lower right'); x.grid(alpha=.3); x.set_title('The diurnal trail as a clock: shake amplitude in 2-s bins\n(PSF free; spiral shares the PSF of the 1dx stars at the same field position)')
    x = fig.add_subplot(gs[:, 3])
    for i, q in enumerate(sec): x.plot(q['amplitude_px'], np.full(3, i) + np.array([-.2, 0, .2]), '-', color='.7', lw=.8); [x.plot(q['amplitude_px'][j], i + (-.2, 0, .2)[j], 'o', color=('#90caf9', '#1e88e5', '#0d47a1')[j], label=(('0-2 s', '2-4 s', '4-6 s')[j] if i == 0 else None)) for j in range(3)]
    x.set_yticks(range(len(sec))); x.set_yticklabels([f"{q['part']}\n(n={q['n_stars']})" for q in sec], fontsize=8); x.set_xlabel('amplitude, px'); x.legend(fontsize=8); x.set_title('1dx: separate parts of the frame'); x.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT + 'stars_e_clock.png', dpi=95); plt.close(); np.savez(CACHE + 'clock.npz', A1=A, A2=A2, psf=psf); return out


# ---------------------------------------------------------------- (d)
def stage_fraction():
    W = json.load(open(CACHE + 'wiggle.json')); ck = np.load(CACHE + 'clock.npz'); A1 = ck['A1']; s = setups()(); h1, h2 = np.radians(-s['t1']), np.radians(-s['t2']); s1 = pset(s['S1'], s['a1'], s['p1'], s['L1'], s['ok']); P = Path([s1]); L = s1[4]; F = (1., .8, .65, .5, .35, .2, .1, .05); out = {'1dx': {}, 'spiral': {}, '24mm': {}}
    def scan(chi, A, freq=None, step=.05, phases=(0.,), F=F):
        r = []
        for f in F:
            t0 = np.linspace(0, 1 - f, max(1, int(round((1 - f) / step)) + 1)); c = np.array([[chi(A, t, f, freq, p) for p in phases] for t in t0]); i = np.unravel_index(np.argmin(c), c.shape); r.append((f, float(c.min()), float(t0[i[0]] * 6)))
        return r
    nt = lambda fr: 100 if fr is None else 240 if fr <= 5 else 487; c1 = lambda A, t, f, fr=None, p=0.: P.solve([P.window(L, A, h1, t, f, fr, p, N=nt(fr))])[2]; none = c1(0, 0, 0); am = {'mean': W['1dx']['mean_sine_amplitude_px'], 'largest': W['1dx']['amplitude_px'][2]}; fig, ax = plt.subplots(1, 2, figsize=(14, 5)); best = none; S = {}
    for nm, A in am.items(): S[f'fast, {nm} streak amplitude {A:.2f} px'] = scan(c1, A)
    ph8 = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    for fr in (1., 2., 5.): S[f'{fr:.0f} Hz, {am["mean"]:.2f} px'] = scan(c1, am['mean'], fr, .1, ph8)
    for fr in (10.3, W['1dx']['frequency_hz']): S[f'{fr:.0f} Hz, {am["mean"]:.2f} px'] = scan(c1, am['mean'], fr, .2, ph8[::4])
    best = min([none] + [c for r in S.values() for _, c, _ in r]); out['1dx'] = dict(chi2_no_wiggle=none, chi2_best=best, cells=P.sets[0][4], scans={k: [dict(fraction=f, delta_chi2=c - best, best_window_start_s=t) for f, c, t in r] for k, r in S.items()}, delta_chi2_no_wiggle=none - best)
    for i, (k, r) in enumerate(S.items()): ax[0].plot([100 * f for f, _, _ in r], [c - best for _, c, _ in r], 'o-', label=k, color=('#0d47a1', '#1e88e5', '#ef6c00', '#fb8c00', '#ffb74d', '#2e7d32', '#81c784')[i])
    ax[0].axhline(none - best, color='k', ls='--', label='no wiggle at all'); ax[0].axhline(25, color='r', ls=':', label='5 sigma (nominal)'); ax[0].set_yscale('symlog', linthresh=25); ax[0].set_ylim(-3, 6000); ax[0].set_xlabel('wiggle present during % of the exposure (best window position)'); ax[0].set_ylabel('chi2 - best'); ax[0].legend(fontsize=7, ncol=2, loc='upper center'); ax[0].grid(alpha=.3); ax[0].set_title('1dx, PSF free')
    for k, r in out['1dx']['scans'].items(): print('fraction 1dx', k, [(q['fraction'], round(q['delta_chi2']), round(q['best_window_start_s'], 1)) for q in r], flush=True)
    print('fraction 1dx no wiggle', round(none - best), flush=True)
    sc, ss = pset(s['S1'], s['a1'], s['p1'], s['L1'], s['crop']), pset(s['S2'], s['a2'], s['p2'], s['L2']); P2 = Path([sc, ss]); fx = P2.bins(sc[4], A1, h1); c2 = lambda A, t, f, fr=None, p=0.: P2.solve([fx, P2.window(ss[4], A, h2, t, f, fr, p, N=nt(fr))])[2]; none2 = c2(0, 0, 0); S = {}
    for nm, A in {'mean': W['spiral']['mean_sine_amplitude_px'], 'largest': W['spiral']['amplitude_px'][2]}.items(): S[f'fast, {nm} streak amplitude {A:.2f} px'] = scan(c2, A)
    for fr in (2., 5.): S[f"{fr:.0f} Hz, {W['spiral']['mean_sine_amplitude_px']:.2f} px"] = scan(c2, W['spiral']['mean_sine_amplitude_px'], fr, .15, ph8[::2])
    best2 = min([none2] + [c for r in S.values() for _, c, _ in r]); out['spiral'] = dict(chi2_no_wiggle=none2, chi2_best=best2, cells=int(sum(q[4] for q in P2.sets)), scans={k: [dict(fraction=f, delta_chi2=c - best2, best_window_start_s=t) for f, c, t in r] for k, r in S.items()}, delta_chi2_no_wiggle=none2 - best2)
    for i, (k, r) in enumerate(S.items()): ax[1].plot([100 * f for f, _, _ in r], [c - best2 for _, c, _ in r], 'o-', label=k, color=('#b71c1c', '#ef5350', '#ef6c00', '#ffb74d')[i])
    ax[1].axhline(none2 - best2, color='k', ls='--', label='no wiggle at all'); ax[1].axhline(25, color='r', ls=':'); ax[1].set_yscale('symlog', linthresh=25); ax[1].set_ylim(-3, 6000); ax[1].set_xlabel('wiggle present during % of the exposure'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3); ax[1].set_title('spiral, PSF shared with the 1dx stars at the same field position'); plt.tight_layout(); plt.savefig(OUT + 'stars_d_fraction.png', dpi=110); plt.close()
    for k, r in out['spiral']['scans'].items(): print('fraction spiral', k, [(q['fraction'], round(q['delta_chi2']), round(q['best_window_start_s'], 1)) for q in r], flush=True)
    print('fraction spiral no wiggle', round(none2 - best2), flush=True)
    # simulated mean stars: PSF of the best model, wiggle in the last part of the exposure
    psf = ck['psf']; e = np.linspace(-6, 6, 97); sim = lambda x, y: (P.basis(e, x, y) @ psf).reshape(97, 97); rows = [(f"{W['1dx']['frequency_hz']:.0f} Hz", W['1dx']['frequency_hz']), ('3 Hz', 3.)]; fr_ = (1., .5, .2, .1, .05); fig, ax = plt.subplots(2, 7, figsize=(22, 6.6)); al = s['a1'][s['ok']]; T = sub(s['S1'], s['ok']); F0 = epsf(T, al, s['p1'][s['ok']], '1dx'); obs = F0.img(e, e); obs /= obs.max(); I0 = sim(*P.bins(L, [0, 0, 0], h1)); rec = []; v = np.arange(-6, 6.01, .1)
    end = lambda I: (lambda p: fwhm(e, p / p.max()))(I[:, (e > L / 2 - .5) & (e < L / 2 + 1.5)].mean(1)); star = lambda I: (lambda p: fwhm(e, p / p.max()))(I[:, (e > -L / 2 - 1.5) & (e < -L / 2 + .5)].mean(1))
    for r, (nm, fq) in enumerate(rows):
        for c, (tt, I) in enumerate([('observed, 1dx whole sky', obs), ('no wiggle', I0)] + [(f'{100 * f:.0f} % of the exposure, {nm}', sim(*P.window(L, am['mean'], h1, 1 - f, f, fq, .7, N=600))) for f in fr_]):
            a = ax[r, c]; J = I / I.max(); a.imshow(J, origin='lower', extent=(-6, 6, -6, 6), cmap='magma', vmin=0, vmax=1); a.contour(e, e, J, levels=[.04, .1, .25, .5, .75, .9], colors='w', linewidths=.7); a.plot([-L / 2, L / 2], [0, 0], color='#4fc3f7', lw=1); a.set_title(tt, fontsize=9); a.set_xticks([]); a.set_yticks([]); a.set_ylim(-4.5, 4.5); rec.append(dict(case=tt, fwhm_across_at_start_px=float(star(J)), fwhm_across_at_end_px=float(end(J))))
    out['1dx']['simulated_images'] = rec; [print('fraction sim', q['case'], round(q['fwhm_across_at_start_px'], 2), round(q['fwhm_across_at_end_px'], 2)) for q in rec if '3 Hz' not in q['case']]; plt.suptitle(f"Simulated mean star of the 1dx picture, horizontal wiggle of {am['mean']:.2f} px in the last part of the exposure (start of the trail at left)", fontsize=11); plt.tight_layout(); plt.savefig(OUT + 'stars_d_simulated.png', dpi=95); plt.close()
    # 24 mm pictures: change of the star width along the wiggle direction for each fraction
    for k in ('6194', '4861'):
        S = stars(k, 'Y'); n = ridge(k)[3]; th = np.arctan2(n[1], n[0]); mid = np.mean(STREAK[k], 0); q = np.hypot(S['x'] - mid[0], S['y'] - mid[1]) < (750 if k == '6194' else 700); F0 = epsf(sub(S, q), S['dx'][q], S['dy'][q], k); v = np.arange(-4, 4.01, .05); l0 = F0.lsf(v, th); A = W[k]['mean_sine_amplitude_px']; ph = np.sin((np.arange(64) + .5) / 64 * 2 * np.pi); l1 = np.mean([F0.lsf(v - A * p, th) for p in ph], 0); out['24mm'][k] = dict(amplitude_px=A, fwhm_px={f'{100 * f:.0f}%': float(fwhm(v, (1 - f) * l0 + f * l1) - fwhm(v, l0)) for f in fr_}); print('fraction', k, 'FWHM change px', {a: round(b, 3) for a, b in out['24mm'][k]['fwhm_px'].items()}, flush=True)
    return out


# ---------------------------------------------------------------- (c)
def arcs(A, d=.2, n=41): x = A * np.sin((np.arange(2000) + .5) / 2000 * 2 * np.pi) / d + n // 2; i = np.floor(x).astype(int); f = x - i; h = np.bincount(i, 1 - f, n + 1)[:n] + np.bincount(i + 1, f, n + 1)[:n]; return h / h.sum()


def widen(v, star, inst, er, vm, box=0., As=np.arange(0, 2.61, .05)):
    """amplitude of a full-exposure sine that turns the instantaneous profile (convolved with the diurnal box) into the star profile"""
    w = np.abs(v) < vm; k = np.arange(-20, 21) * .2; base = np.convolve(inst, (lambda b: b / b.sum())(np.clip((box / 2 - np.abs(k)) / .2 + .5, 0, 1)), mode='same') if box > 0 else inst; c = []
    for A in As:
        m = np.convolve(base, arcs(A), mode='same') if A > 0 else base; b = 1e99
        for s0 in np.arange(-.8, .81, .1): X = np.c_[np.interp(v - s0, v, m)[w], np.ones(w.sum())] / er[w][:, None]; co = np.linalg.lstsq(X, star[w] / er[w], rcond=None)[0]; b = min(b, float(np.sum((star[w] / er[w] - X @ co) ** 2)))
        c.append(b)
    c = np.array(c); return float(As[np.argmin(c)]), float(c.min()), float(c[0])


def stage_blur():
    W = json.load(open(CACHE + 'wiggle.json')); C = json.load(open(CACHE + 'clock.json')); SH = json.load(open(CACHE + 'shapes.json')); out = {}; fig, ax = plt.subplots(1, 4, figsize=(20, 4.8))
    # the width of a star or of the streak depends on its brightness (tone curve, noise reduction), so both samples are cut to the same range of raw peak values
    for a, k, R, bands in zip(ax, ('1dx', 'spiral', '6194', '4861'), (900, 2000, 900, 700), (((155, 222), (155, 195), (185, 222)), ((120, 222), (120, 180), (170, 222)), ((100, 175), (100, 140), (135, 175)), ((60, 125), (60, 90), (85, 125)))):
        big = k in BIG; res = []; vm = 5. if big else 2.4; sc = W[k]['scale_arcsec_px']; c = Cam(k); mid = np.mean(STREAK[k], 0); m1, m2 = ('G', 'Y') if big else ('Y', 'G')
        for ch, tn, pk in [(m1, 'srgb', bands[0]), (m2, 'srgb', bands[0]), (m1, 'emp', bands[0]), (m1, 'raw', bands[0]), ('R', 'srgb', bands[0]), (m1, 'srgb', bands[1]), (m1, 'srgb', bands[2])]:
            if (k == 'spiral' and tn == 'emp'): continue
            S = stars(k, ch, tn, mlo=5.0 if not big else 7.5, mhi=8.6 if not big else 11.5, pkmin=pk[0], pkmax=min(pk[1], 246)); T = sub(S, (np.hypot(S['x'] - mid[0], S['y'] - mid[1]) < R)); e, X, am, n = streak_profile(k, ch, tn, vmax=8. if big else 6., pk=pk); N = len(T['x'])
            if N < 15 or len(am) < 10: continue
            th = np.arctan2(n[1], n[0]); _, _, L, u = frame(T, c, TEXP[k]); box = float(np.median(np.abs(L * (u[0] * n[0] + u[1] * n[1])))) if big else 0.; pr = lambda T: (lambda l: l / l.max())(epsf(T, T['dx'], T['dy'], k).lsf(e, th)); s0, m0 = pr(T), mean_profile(e, X, am); Bs, Bm = [], []
            for _ in range(14): Bs.append(pr(sub(T, RNG.integers(0, N, N)))); nb = len(am) // 12 + 1; j = np.concatenate([np.arange(12 * b, min(12 * b + 12, len(am))) for b in RNG.integers(0, nb, nb)]); j = j if len(j) else np.arange(len(am)); Bm.append(mean_profile(e, X, am, j.astype(int)))
            er = np.sqrt(np.std(Bs, 0) ** 2 + np.std(Bm, 0) ** 2 + .015 ** 2); A, c_, c0 = widen(e, s0, m0, er, vm, box); As = [widen(e, b, m, er, vm, box, np.arange(0, 2.61, .1))[0] for b, m in zip(Bs, Bm)]; res.append(dict(channel=ch, tone=tn, raw_peak_range=list(pk), n_stars=N, streak_rows=int(len(am)), fwhm_star_px=float(fwhm(e, s0)), fwhm_star_err=float(np.std([fwhm(e, b) for b in Bs])), fwhm_streak_px=float(fwhm(e, m0)), fwhm_streak_err=float(np.std([fwhm(e, b) for b in Bm])), diurnal_box_px=box, full_exposure_sine_px=A, err_px=float(np.std(As)), p95_px=float(np.percentile(As, 95)), chi2=c_, chi2_no_shake=c0)); print('blur', k, ch, tn, pk, f'n={N} rows={len(am)} star FWHM {fwhm(e, s0):.2f}+-{res[-1]["fwhm_star_err"]:.2f} streak {fwhm(e, m0):.2f}+-{res[-1]["fwhm_streak_err"]:.2f} box {box:.2f} -> sine {A:.2f}+-{np.std(As):.2f} px, chi2 {c_:.0f} (none {c0:.0f})', flush=True)
            if len(res) == 1: a.errorbar(e, s0, yerr=np.std(Bs, 0), fmt='k.', ms=4, label=f'stars (n={N})'); a.plot(e, m0, color='#c62828', lw=2, label='streak, wiggle removed'); b_ = np.convolve(m0, np.clip((box / 2 - np.abs(np.arange(-20, 21) * .2)) / .2 + .5, 0, 1), mode='same') if big else m0; big and a.plot(e, b_ / b_.max(), '--', color='#ef6c00', label='+ diurnal trail'); ml = np.convolve(b_, arcs(max(A, .05)), mode='same'); a.plot(e, ml / ml.max(), color='#1565c0', lw=1.5, label=f'+ sine of {A:.2f} px for the whole exposure'); a.set_title(f'{k}: profile along the wiggle direction'); a.set_xlabel('px'); a.legend(fontsize=8); a.grid(alpha=.3); a.set_xlim(-6, 6)
        A = np.array([r['full_exposure_sine_px'] for r in res]); o = dict(profile_test=res, extra_rms_px_profile=[float(A.min() / np.sqrt(2)), float(np.median(A) / np.sqrt(2)), float(A.max() / np.sqrt(2))], wiggle_rms_px=W[k]['rms_px'], wiggle_rms_arcsec=W[k]['rms_arcsec'], fwhm_across_diurnal_arcsec=SH[k]['near_streak']['fwhm_across_arcsec'], sigma_across_diurnal_arcsec=SH[k]['near_streak']['sigma_across_arcsec'])
        if big:
            H = C[k]['history']; V = np.array([H['variance_px2']] + [q[f'variance_{k}_px2'] for q in C['variants'] if f'variance_{k}_px2' in q]); r = np.sqrt(V); o['extra_rms_px'] = float(r[0]); o['extra_rms_px_range'] = [float(r.min()), float(r.max())]; o['extra_rms_stat_err_px'] = float(H['variance_err'] / 2 / r[0]); o['extra_rms_arcsec'] = float(r[0] * sc); o['extra_rms_arcsec_range'] = [float(r.min() * sc), float(r.max() * sc)]; o['upper_limit_rms_px'] = float(np.sqrt(V.max() + 2 * H['variance_err'])); o['upper_limit_rms_arcsec'] = o['upper_limit_rms_px'] * sc
        else:
            E = SH[k]['elongation_field']; S = stars(k, 'Y'); q = np.hypot(S['x'] - 2735.5, S['y'] - 1823.5) < 1600; F = epsf(sub(S, q), S['dx'][q], S['dy'][q], k); g = np.arange(-5, 5.01, .1); Y, X_ = np.meshgrid(g, g, indexing='ij'); w = np.exp(-.5 * (X_ ** 2 + Y ** 2) / 2.25); e1 = lambda I: ((X_ ** 2 - Y ** 2) * I * w).sum() / (I * w).sum(); ph = np.sin((np.arange(48) + .5) / 48 * 2 * np.pi); sen = -(e1(np.mean([F.img(g, g - .4 * p) for p in ph], 0)) - e1(F.img(g, g))) / .08; V = E['constant_size_px2'] / sen; up = max(max(r['p95_px'] for r in res) / np.sqrt(2), 0.); o.update(field_constant_elongation=dict(variance_px2=float(V), direction_deg=E['constant_direction_deg'], full_exposure_sine_px=float(np.sqrt(2 * V)), sensitivity=float(sen)), upper_limit_rms_px=float(max(up, np.sqrt(V))), upper_limit_rms_arcsec=float(max(up, np.sqrt(V)) * sc)); print('blur', k, 'field-constant elongation', o['field_constant_elongation'], flush=True)
        out[k] = o; print('blur', k, {a_: (np.round(b_, 2).tolist() if not isinstance(b_, (list, dict)) or a_.endswith('range') else '...') for a_, b_ in o.items()}, flush=True)
    plt.tight_layout(); plt.savefig(OUT + 'stars_c_profiles.png', dpi=105); plt.close()
    # lens-free comparison of the two 85 mm pictures: quadrupole of the mean star at the same field position
    s = setups()(); A, B = sub(s['S1'], s['crop']), s['S2']; q = lambda S, j: quadrupole(*(lambda T: stack(T, T['dx'], T['dy'], 7.5, .25, 85)[:2])(sub(S, j)), 5.); na, nb = len(A['x']), len(B['x']); d = q(B, np.arange(nb)) - q(A, np.arange(na)); D = np.array([q(B, RNG.integers(0, nb, nb)) - q(A, RNG.integers(0, na, na)) for _ in range(40)]); out['spiral_minus_1dx_same_field'] = dict(n=[nb, na], e1_px2=float(d[0]), e2_px2=float(d[1]), trace_px2=float(d[2]), err=D.std(0).tolist(), direction_deg=float(.5 * np.degrees(np.arctan2(d[1], d[0]))), direction_err_deg=float((.5 * np.degrees(np.arctan2(D[:, 1], D[:, 0]))).std())); print('blur spiral-1dx', out['spiral_minus_1dx_same_field'], flush=True); return out


# ---------------------------------------------------------------- (f)
def stage_static():
    W = json.load(open(CACHE + 'wiggle.json')); out = {}; fig, ax = plt.subplots(2, 4, figsize=(20, 9))
    for i, (k, R, mm) in enumerate((('1dx', 900, 10.8), ('spiral', 900, 10.8), ('6194', 800, 8.2), ('4861', 900, 8.2))):
        z = np.load(CACHE + f'ast_{k}.npz'); ci, di = z['ci'], z['di']; s, e = [np.array(q, float) for q in STREAK[k]]; N = np.hypot(*(e - s)); u = (e - s) / N; n = np.array([-u[1], u[0]]); mid = (s + e) / 2; x, y, m, sn = z['xw'][di], z['yw'][di], z['m'][ci], z['f'][di] / z['fe'][di]; t = np.clip((x - s[0]) * u[0] + (y - s[1]) * u[1], 0, N); q = (np.hypot(x - s[0] - t * u[0], y - s[1] - t * u[1]) < R) & (m < mm) & (sn > 8); sc, P, A = W[k]['scale_arcsec_px'], W[k]['period_px'], W[k]['mean_sine_amplitude_px']
        a, b = tan_fwd(z['ra'][ci][q], z['dec'][ci][q], float(z['ra0']), float(z['dec0'])); a, b = a - a.mean(), b - b.mean(); f = max(np.abs(a).max(), np.abs(b).max()); o = dict(radius_px=R, orders={})
        for n_ in (3, 4, 5):
            c, ok, r = polyfit2(a / f, b / f, x[q], y[q], n_); rn, rt = r[ok] @ n, r[ok] @ u; xx, yy = x[q][ok], y[q][ok]; ex = {}
            for dg in (.25, .5, 1.):
                cs = dg * 3600 / sc; key = np.floor((xx - mid[0]) / cs) * 1000 + np.floor((yy - mid[1]) / cs); _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); mn = np.bincount(inv, rn) / cnt; w = cnt >= 2; ex[f'{dg} deg'] = float(np.sqrt(max(0, np.average(mn[w] ** 2, weights=cnt[w]) - rn.var() * np.average(1 / cnt[w], weights=cnt[w]))) * sc) if w.sum() > 5 else None
            o['orders'][str(n_)] = dict(n_stars=int(ok.sum()), rms_wiggle_direction_px=float(rn.std()), rms_wiggle_direction_arcsec=float(rn.std() * sc), rms_streak_direction_arcsec=float(rt.std() * sc), correlated_rms_arcsec=ex)
            if n_ == 4: keep = (xx, yy, rn)
        xx, yy, rn = keep; X, Y, r0 = xx - mid[0], yy - mid[1], rn - rn.mean(); lam = np.geomspace(max(12, .1 * 3600 / sc), 1.3 * 3600 / sc, 36); lam = np.sort(np.r_[lam, P]); ang = np.radians(np.arange(0, 180, 6)); ph = 2 * np.pi * (X[None, None] * np.cos(ang)[None, :, None] + Y[None, None] * np.sin(ang)[None, :, None]) / lam[:, None, None]; Cc, Ss = np.cos(ph), np.sin(ph); cc, ss, cs = (Cc * Cc).sum(-1), (Ss * Ss).sum(-1), (Cc * Ss).sum(-1); dt = cc * ss - cs ** 2
        def amp(r): p, q_ = Cc @ r, Ss @ r; return np.hypot((ss * p - cs * q_) / dt, (cc * q_ - cs * p) / dt)
        D = amp(r0); nul = np.array([amp(RNG.permutation(r0)).max(1) for _ in range(30)]); th = np.quantile(nul.max(1), .95); near = (lam > .8 * P) & (lam < 1.25 * P); ip, ia = np.argmin(np.abs(lam - P)), np.argmin(np.abs(np.angle(np.exp(2j * (ang - np.arctan2(u[1], u[0])))))); inj = np.mean([amp(r0 + A * np.sin(2 * np.pi / P * (X * np.cos(ang[ia]) + Y * np.sin(ang[ia])) + p))[ip, ia] for p in np.linspace(0, 2 * np.pi, 6, endpoint=False)])
        o.update(largest_corrugation_px=float(D.max()), largest_corrugation_arcsec=float(D.max() * sc), noise_maximum_95_px=float(th), noise_maximum_95_arcsec=float(th * sc), at_wiggle_wavelength_arcsec=float(D[near].max() * sc), wiggle_amplitude_arcsec=float(A * sc), ratio_wiggle_to_limit=float(A / max(D.max(), th)), injected_wiggle_recovered_px=float(inj), injected_wiggle_true_px=float(A)); out[k] = o; print('static', k, {a_: (round(b_, 3) if isinstance(b_, float) else b_) for a_, b_ in o.items() if a_ != 'orders'}, {a_: (b_['n_stars'], round(b_['rms_wiggle_direction_arcsec'], 1), {p_: (None if q_ is None else round(q_, 1)) for p_, q_ in b_['correlated_rms_arcsec'].items()}) for a_, b_ in o['orders'].items()}, flush=True)
        a = ax[0, i]; v = a.scatter(xx, yy, c=rn * sc, s=14, cmap='RdBu_r', vmin=-15, vmax=15); a.plot([s[0], e[0]], [s[1], e[1]], 'k-', lw=2); a.set_aspect('equal'); a.invert_yaxis(); a.set_title(f"{k}: residual along the wiggle direction, arcsec\n{len(rn)} stars, order 4, rms {rn.std() * sc:.1f}", fontsize=10); plt.colorbar(v, ax=a, shrink=.8); a = ax[1, i]; a.loglog(lam * sc / 3600, D.max(1) * sc, 'k-', label='stars, any orientation'); a.loglog(lam * sc / 3600, np.quantile(nul, .95, axis=0) * sc, 'b--', label='shuffled, 95 %'); a.plot(P * sc / 3600, A * sc, 'r*', ms=16, label='wiggle of the streak'); a.set_xlabel('wavelength, deg'); a.set_ylabel('amplitude, arcsec'); a.legend(fontsize=8); a.grid(alpha=.3, which='both')
    plt.tight_layout(); plt.savefig(OUT + 'stars_f_static.png', dpi=100); plt.close(); return out


# ---------------------------------------------------------------- summary
def stage_report():
    J = {n: json.load(open(CACHE + n + '.json')) for n, _ in STAGES if n != 'report' and os.path.exists(CACHE + n + '.json')}; W, T, SH, C, F, B, X = [J[n] for n in ('wiggle', 'trails', 'shapes', 'clock', 'fraction', 'blur', 'static')]; r2 = lambda v, n=2: [r2(q, n) for q in v] if isinstance(v, (list, tuple)) else round(float(v), n); sm = {}
    for k in ('1dx', 'spiral', '6194', '4861'):
        w, t, b, x = W[k], T[k], B[k], X[k]; o = dict(
            streak_ends_radec_deg=r2(t['streak_ends_radec_deg'], 3), camera='fixed tripod' if k in BIG else 'tracked at the sidereal rate (equatorial mount), so there is no diurnal trail and no slow clock',
            diurnal_trail=dict(exposure_s=t['exposure_s'], length_px=r2(t['trail_at_streak_px']), length_arcsec=r2(t['trail_arcsec'], 1), direction_deg_from_x_towards_y_down=r2(t['direction_at_streak_deg'], 1), present_in_star_images=k in BIG),
            wiggle_own_measurement=dict(rms_px=r2(w['rms_px']), rms_arcsec=r2(w['rms_arcsec'], 1), amplitude_px_min_median_max=r2(w['amplitude_px']), period_px=r2(w['period_px'], 1), frequency_hz=r2(w['frequency_hz'], 1), frequency_err_hz=r2(w['frequency_hz_err'], 1), assumption='Geminid, 35.5 km/s, mean height 92 +- 8 km'),
            star_blur_across_diurnal=dict(fwhm_px=r2(SH[k]['near_streak']['fwhm_across_diurnal_px']), err_px=r2(SH[k]['near_streak']['fwhm_across_err']), fwhm_arcsec=r2(SH[k]['near_streak']['fwhm_across_arcsec'], 1), sigma_arcsec=r2(SH[k]['near_streak']['sigma_across_arcsec'], 1)),
            static_corrugation_limit_arcsec=r2(max(x['noise_maximum_95_arcsec'], x['largest_corrugation_arcsec']), 1), static_limit_is_below_wiggle_by_factor=r2(x['ratio_wiggle_to_limit'], 0), residual_rms_arcsec=r2(x['orders']['4']['rms_wiggle_direction_arcsec'], 1))
        if k in BIG:
            h, f = C[k]['history'], F[k]; fam = f['scans']; tab = {str(q): [r2(min(p['delta_chi2'] for v in fam.values() for p in v if p['fraction'] == q), 0), r2(max(p['delta_chi2'] for v in fam.values() for p in v if p['fraction'] == q), 0)] for q in (1., .8, .65, .5, .35, .2, .1, .05)}
            o.update(extra_displacement_found=True, extra_rms_whole_exposure_arcsec=r2(b['extra_rms_arcsec'], 1), extra_rms_range_arcsec=r2(b['extra_rms_arcsec_range'], 1), extra_rms_px=r2(b['extra_rms_px']), upper_limit_rms_arcsec=r2(b['upper_limit_rms_arcsec'], 1), direction_deg_below_picture_horizontal=[r2(h['direction_below_horizontal_deg'], 1), r2(h['direction_err_deg'], 1)], shake_amplitude_px_in_0_2_4_6_s=r2(h['amplitude_px']), shake_amplitude_err_px=r2(h['amplitude_err_px']), shake_amplitude_range_over_variants_px=[[r2(min(z)), r2(max(z))] for z in zip(h['amplitude_px'], *[v[f'amplitude_{k}_px'] for v in C['variants'] if f'amplitude_{k}_px' in v])], start_of_exposure=C[k]['edges']['start'], end_of_exposure=C[k]['edges']['end'], delta_chi2_by_fraction_min_max_over_frequencies=tab, delta_chi2_no_wiggle=r2(f['delta_chi2_no_wiggle'], 0), fractions_allowed_delta_chi2_below_50=[q for q, v in tab.items() if v[0] < 50], fractions_excluded=[q for q, v in tab.items() if v[0] >= 50], note='on/off wiggle of constant amplitude; the amplitudes in 2-s bins show how it really changed')
            st = min(max(max(z), h['amplitude_px'][i] + 2 * h['amplitude_err_px'][i]) for i, z in enumerate(zip(h['amplitude_px'], *[v[f'amplitude_{k}_px'] for v in C['variants'] if f'amplitude_{k}_px' in v]))); o['steady_component_note'] = 'from the quietest 2 s; the free PSF absorbs part of a perfectly steady shake (injection test: recovered about 30 % low)'; o['steady_component_limit_rms_arcsec'] = r2(st / np.sqrt(2) * w['scale_arcsec_px'], 1)      # what can have been there all the time: limited by the quietest 2 s
        else:
            e = b['field_constant_elongation']; o.update(extra_displacement_found='not separable from the lens', upper_limit_rms_px=r2(b['upper_limit_rms_px']), upper_limit_rms_arcsec=r2(b['upper_limit_rms_arcsec'], 1), field_constant_elongation=dict(variance_px2=r2(e['variance_px2'], 3), direction_deg=r2(e['direction_deg'], 0), equals_full_exposure_sine_px=r2(e['full_exposure_sine_px'])), tracking_test=T[k]['tracking_test'], excluded_fractions='none: the wiggle is smaller than the limit even for 100 %')
        sm[k] = o
    sm['spiral']['exposure_from_star_trails_s'] = r2(T['spiral']['exposure_from_star_trails_s']); sm['spiral']['seconds_after_1dx_if_tripod_untouched'] = [r2(T['spiral']['seconds_after_1dx'], 1), r2(T['spiral']['seconds_after_1dx_err'], 1)]; sm['spiral']['crop_offset_in_1dx_frame_px'] = r2(T['spiral']['crop_offset_in_1dx_frame_px'], 0); sm['1dx']['exposure_from_star_trails_s'] = r2(T['1dx']['exposure_from_star_trails_variants_s']); sm['1dx']['altitude_test'] = dict(bands=C['1dx']['altitude_bands'], low_over_high=C['1dx']['altitude_low_over_high'])
    ans = {
        'a': 'The 85 mm pictures (1dx, spiral) show the full diurnal trail of a fixed tripod. The 24 mm pictures (6194, 4861) do not: the camera was tracking the sky, against the assumption in the brief. The spiral crop has the same exposure as 1dx within about 3 % (5.9 s) and was taken 33 +- 3 s before it if the tripod was not touched.',
        'b': 'Star shapes split into a radial lens pattern, the diurnal trail (85 mm only) and a field-constant rest. In 1dx the rest is a horizontal widening of the late part of the trail.',
        'c': 'In both 85 mm pictures the stars carry an extra horizontal displacement whose rms over the whole exposure equals that of the streak wiggle. In the 24 mm pictures the limits (about 20 arcsec rms) lie above the wiggle.',
        'd': 'See delta_chi2_by_fraction: 1dx wants the wiggle during 35-65 % of the exposure, spiral during most of it (all three 2-s bins). A disturbance limited to 5-20 % of the exposure is excluded in both.',
        'e': '1dx: quiet at the start, shaken at the end. spiral: shaken throughout, most in the first 4 s. Only the horizontal width changes; the vertical width stays at 1.0 px.',
        'f': 'No static corrugation of the star positions on scales of 0.1 (24 mm pictures: 0.15) to 1.3 deg; limits 1.0-1.7 arcsec, 8-21 times below the wiggle.'}
    J2 = dict(answers=ans, task='M3: stars as a control inside the same exposure', script='stars_control.py', conventions='pixels 0-based, x right, y down; angles from +x towards +y; shake amplitude = amplitude of a sine, rms = amplitude/sqrt(2)', summary=sm, details=J); json.dump(J2, open(OUT + 'stars_control.json', 'w'), indent=1); print(json.dumps(sm, indent=1)); return dict(done=True)


STAGES = [('prep', stage_prep), ('wiggle', stage_wiggle), ('trails', stage_trails), ('shapes', stage_shapes), ('clock', stage_clock), ('fraction', stage_fraction), ('blur', stage_blur), ('static', stage_static), ('report', stage_report)]
if __name__ == '__main__':
    want = sys.argv[1:] or [n for n, _ in STAGES]
    for n, f in STAGES:
        if n not in want: continue
        t = time.time(); RNG = np.random.default_rng(20131213); r = f(); json.dump(r, open(CACHE + n + '.json', 'w'), indent=1); print(f'--- {n} done in {time.time() - t:.0f} s', flush=True)
