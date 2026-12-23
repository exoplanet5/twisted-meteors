#!/usr/bin/env python
"""
attack_stars.py - task X1: independent attempt to break the claim that the STARS of the two 85 mm pictures (1dx, spiral)
carry the same horizontal shake as the wavy meteor streaks.  Written from scratch; no code of the analysts is used.

  widths   width of the mean star image along picture-horizontal and -vertical at the start and at the end of the
           exposure (gradient of the image along the diurnal trail), split by position, brightness, colour channel, altitude
  null     test that needs no lens model: ANY static image, trailed at a constant rate v for T seconds, has zero amplitude
           at the spatial frequencies k with k.v T = 2 pi.  A non-zero value means that the image changed during the exposure
  pair     spiral against 1dx: same lens, same pixels, 33 s apart.  The static image is free at every spatial frequency and
           cancels; only the two shake histories remain.  Duration, sine or random, direction, slow drift
  streak   own wiggle measurement; star image divided by (trail x instantaneous profile of the streak)
  mimic    synthetic 1dx pictures (real star positions, sky, noise) with static lens faults, wrong tone curve, clarity,
           sharpening, JPEG: does the measurement invent a shake?   arguments: numbers of the cases (default all)
  process  the real 1dx picture processed once more (tone, clarity, sharpening, 4:2:0 JPEG): does it turn into 'spiral'?
  ground   blur of the skyline (towers, ridges) in 1dx against edge direction, with synthetic controls
           arguments: random seeds of the controls (default 0 1); results of earlier seeds are kept
  wide     24 mm pictures: did the camera follow the sky; can their stars decide
  sat      width of the satellite trail against stars of equal brightness
  air      what turbulence, layers or a warm plume at the lens would have to do
  report   verdicts

Run:  OMP_NUM_THREADS=2 ~/.venvs/astro313/bin/python analysis/attack_stars.py [stage ...]      results go to attack_stars.json
      each stage takes 5-70 s; 'mimic' takes about 3 minutes for all cases: run it in parts, e.g. mimic 0 1 2 3 / 4 5 6 / 7 8 9 10
Pixels are 0-based, x right, y DOWN.  A = amplitude of a sine, rms = A / sqrt 2.  'late' = upper right end of the star trail.
"""
import json, os, sys, time, warnings
os.environ.setdefault('OMP_NUM_THREADS', '2'); warnings.filterwarnings('ignore')
import cv2, numpy as np, sep
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.ndimage import binary_fill_holes, convolve1d, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import curve_fit, least_squares
from scipy.spatial import cKDTree
from scipy.special import erf, j0

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); IMG = ROOT + '/twisted_meteors_images/'; OUT = HERE + '/attack_stars.json'
CAT = '/private/tmp/claude-502/s/779143648897/scratchpad/M3/cat/'          # raw catalogue extracts (Gaia DR3, Tycho-2); fetched again if missing
FILES = {'1dx': '_44P8490-2.jpg', 'spiral': 'spiral_meteor.jpg', '6194': 'IMG_6194.JPG', '4861': 'IMG_4861_left_edge_nearly_undetectable.JPG'}
OFF = {'1dx': (0, 0), 'spiral': (0, 0), '6194': (1236, 924), '4861': (1236, 924)}
OM = 15.0410686                                                           # arcsec of right ascension per second
CROP = (41, 1357, 1258, 848)                                              # place of the spiral crop in the 1dx frame
SCALE = {'1dx': 17.2, 'spiral': 16.9}                                     # arcsec per px across the streak
sep.set_sub_object_limit(8192)
_mem = {}


# ------------------------------------------------------------------ pictures, catalogue, star stamps
def lin(v): v = np.asarray(v, np.float32) / 255.; return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32)


def rgb(k):
    if k not in _mem: _mem[k] = cv2.imread(IMG + FILES[k])[:, :, ::-1].copy()
    return _mem[k]


def plane(k, ch='G', tone='srgb'):
    a = rgb(k); f = lin if tone == 'srgb' else (lambda v: np.asarray(v, np.float32) / 255.)
    return np.ascontiguousarray(f(a[:, :, 'RGB'.index(ch)])) if ch in 'RGB' else np.ascontiguousarray(.2126 * f(a[:, :, 0]) + .7152 * f(a[:, :, 1]) + .0722 * f(a[:, :, 2]))


def wcs(k): return WCS(fits.getheader(f'{HERE}/wcs/c{k}.wcs'))


def gaia():
    if 'gaia' not in _mem:
        f = CAT + 'gaia_1dx_G12p5.fits'
        if not os.path.exists(f):                                         # only sky coordinates are sent
            from astroquery.gaia import Gaia
            Gaia.ROW_LIMIT = -1; os.makedirs(CAT, exist_ok=True); t = Gaia.launch_job_async("SELECT source_id,ra,dec,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag FROM gaiadr3.gaia_source WHERE phot_g_mean_mag<12.5 AND ra BETWEEN 219.5 AND 248 AND dec BETWEEN -9 AND 21").get_results(); t.meta = {}; t.write(f)
        t = Table.read(f); g = lambda n: np.ma.filled(np.ma.asarray(t[n]).astype(float), np.nan); dt = 2013.95 - 2016.; ra, de = g('ra'), g('dec')
        _mem['gaia'] = (ra + np.nan_to_num(g('pmra')) * dt / 3.6e6 / np.cos(np.radians(de)), de + np.nan_to_num(g('pmdec')) * dt / 3.6e6, g('phot_g_mean_mag'))
    return _mem['gaia']


def sample(k, ch='G', tone='srgb', mlo=8.2, mhi=11.2, pkmax=228, iso=13., h=12, dm=2.0):
    """isolated, unsaturated stars: linearised, sky-free, normalised stamps about their own windowed centre, and the 6 s diurnal vector of each star"""
    key = ('s', k, ch, tone, mlo, mhi, pkmax)
    if key in _mem: return _mem[key]
    ra, de, m = gaia(); H0 = 2230 if k == '1dx' else None; g = plane(k)[:H0]; b = sep.Background(np.ascontiguousarray(g), bw=48, bh=48); o = sep.extract(g - b.back(), 5., err=b.rms(), minarea=5); H, W = g.shape
    w = wcs(k); x, y = w.all_world2pix(ra, de, 0, quiet=True); idx = np.where(np.isfinite(x) & (x > -20) & (x < W + 20) & (y > -20) & (y < H + 20))[0]; near = cKDTree(np.c_[x[idx], y[idx]])
    g = np.ascontiguousarray(plane(k, ch, tone)[:H]); s = g - sep.Background(g, bw=48, bh=48).back(); raw = rgb(k)[:H].max(2) if ch == 'Y' else rgb(k)[:H][:, :, 'RGB'.index(ch)]
    q = np.where(np.isfinite(x) & (m > mlo) & (m < mhi) & (x > h + 3) & (x < W - h - 4) & (y > h + 3) & (y < H - h - 4))[0]
    if k == 'spiral': q = q[~((x[q] > 990) & (y[q] > 750))]               # watermark
    d, i = cKDTree(np.c_[o['x'], o['y']]).query(np.c_[x[q], y[q]]); q, i = q[d < 4], i[d < 4]
    ok = np.array([not any((c != a) and m[c] < m[a] + dm for c in (idx[j] for j in near.query_ball_point((x[a], y[a]), iso))) for a in q], bool); q, i = q[ok], i[ok]
    xw, yw, _ = sep.winpos(s, o['x'][i], o['y'][i], 2.2); bad = ~np.isfinite(xw + yw) | (np.hypot(xw - o['x'][i], yw - o['y'][i]) > 1.5); xw[bad], yw[bad] = o['x'][i][bad], o['y'][i][bad]
    xi, yi = np.round(xw).astype(int), np.round(yw).astype(int); ok = (xi > h) & (xi < W - h - 1) & (yi > h) & (yi < H - h - 1); q, xi, yi, xw, yw = q[ok], xi[ok], yi[ok], xw[ok], yw[ok]; J, I = np.mgrid[-h:h + 1, -h:h + 1]
    st = s[yi[:, None, None] + J, xi[:, None, None] + I]; dx, dy = I - (xw - xi)[:, None, None], J - (yw - yi)[:, None, None]; r = np.hypot(dx, dy); ring = (r > 8.5) & (r < 12); pk = np.where(r < 4.5, raw[yi[:, None, None] + J, xi[:, None, None] + I], 0).max((1, 2))
    st = st - np.array([np.median(a[c]) for a, c in zip(st, ring)])[:, None, None]; ns = np.array([1.48 * np.median(abs(a[c])) for a, c in zip(st, ring)]); F = (st * (r < 7)).sum((1, 2)); ok = (pk < pkmax) & (F > 25 * ns); x1, y1 = w.all_world2pix(ra[q] - OM * 6 / 3600, de[q], 0, quiet=True)
    _mem[key] = dict(st=st[ok] / F[ok][:, None, None], dx=dx[ok], dy=dy[ok], x=xw[ok], y=yw[ok], m=m[q][ok], id=q[ok], sn=(F / ns)[ok], vx=(x1 - x[q])[ok], vy=(y1 - y[q])[ok], pk=pk[ok].astype(float)); return _mem[key]


def pick(S, q): return {a: b[q] for a, b in S.items()}


def in_crop(S, m=0): return (S['x'] > CROP[0] - m) & (S['x'] < CROP[0] + CROP[2] + m) & (S['y'] > CROP[1] - m) & (S['y'] < CROP[1] + CROP[3] + m)


def altitude(S):
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    import astropy.units as u
    ra, de, _ = gaia(); loc = EarthLocation(lat=40.6942 * u.deg, lon=117.1790 * u.deg, height=377 * u.m); return SkyCoord(ra[S['id']] * u.deg, de[S['id']] * u.deg).transform_to(AltAz(obstime=Time('2013-12-13T20:40:02'), location=loc, pressure=970 * u.hPa, temperature=-11 * u.deg_C, obswl=.55 * u.um)).alt.deg


def weights(S, cap=60): w = np.minimum(S['sn'], np.percentile(S['sn'], cap)) ** 2; return w / w.sum()


def taper(r, a=6.5, b=9.): return np.where(r < a, 1., np.where(r > b, 0., .5 * (1 + np.cos(np.pi * (r - a) / (b - a)))))


def SF(S, kx, ky, a=6.5, b=9.):
    """Fourier amplitude of every star at its own k, normalised to k = 0"""
    n = len(S['x']); kx, ky = np.broadcast_to(kx, n), np.broadcast_to(ky, n); w = S['st'] * taper(np.hypot(S['dx'], S['dy']), a, b); return (w * np.exp(-1j * (kx[:, None, None] * S['dx'] + ky[:, None, None] * S['dy']))).sum((1, 2)) / w.sum((1, 2))


# ------------------------------------------------------------------ widths at the start and end of the exposure
def lobes(S, step=.25, sm=.5, half=8.):
    """gradient of the mean star along the trail = star image at the start of the exposure minus image at its end; returns sigma x, y (start), sigma x, y (end), distance"""
    n = int(round(2 * half / step)) + 1; w = np.minimum(S['sn'], np.percentile(S['sn'], 70)) ** 2; ix, iy = np.round((S['dx'] + half) / step).astype(int), np.round((S['dy'] + half) / step).astype(int); ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n); j = (iy * n + ix)[ok]; W = np.broadcast_to(w[:, None, None], S['st'].shape)[ok]; N = np.bincount(j, W, n * n).reshape(n, n); G = np.bincount(j, W * S['st'][ok], n * n).reshape(n, n) / np.where(N > 0, N, 1); m = (N > 0) * 1.
    g = gaussian_filter(G * m, sm / step) / np.maximum(gaussian_filter(m, sm / step), .05); vx, vy = np.median(S['vx']), np.median(S['vy']); gy, gx = np.gradient(g, step); D = gx * vx + gy * vy; D /= abs(D).max(); e = np.linspace(-half, half, n); Y, X = np.meshgrid(e, e, indexing='ij'); q = np.hypot(X, Y) < 6; el = lambda p: p[0] * np.exp(-.5 * (((X - p[1]) / p[3]) ** 2 + ((Y - p[2]) / p[4]) ** 2)); best = None
    for a, b in ((1., 1.5), (1.8, 1.4)):
        r = least_squares(lambda p: (el(p[:5]) - el(p[5:]) - D)[q], [1, -vx / 2, -vy / 2, a, 1., 1, vx / 2, vy / 2, b, 1.], x_scale=.5); best = r if best is None or r.cost < best.cost else best
    p = best.x; c = lambda s: np.sqrt(max(s * s - sm ** 2 - step ** 2 / 12, 0)); return np.array([c(p[3]), c(p[4]), c(p[8]), c(p[9]), np.hypot(p[6] - p[1], p[7] - p[2])])


def lobes_err(S, nb=12, seed=0): r = np.random.default_rng(seed); n = len(S['x']); return lobes(S), np.array([lobes(pick(S, r.integers(0, n, n))) for _ in range(nb)]).std(0)


def stage_widths():
    out = {}
    def put(n, S, nb=10): v, e = lobes_err(S, nb); out[n] = dict(n_stars=int(len(S['x'])), start_h=v[0], start_v=v[1], end_h=v[2], end_v=v[3], err=e[:4]); print('%-30s n=%4d  start h %.2f v %.2f | end h %.2f v %.2f | err %s' % (n, len(S['x']), *v[:4], np.round(e[:4], 2)), flush=True)
    for ch in 'GRB': put(f'1dx {ch}', sample('1dx', ch)); put(f'spiral {ch}', sample('spiral', ch, mlo=7.5))
    put('1dx G, values not linearised', sample('1dx', 'G', 'raw')); put('spiral G, values not linearised', sample('spiral', 'G', 'raw', mlo=7.5))
    S = sample('1dx'); x, y = S['x'] - 2591.5, S['y'] - 1727.5; r = np.hypot(x, y); alt = altitude(S); put('1dx, area of the spiral crop', pick(S, in_crop(S)))
    for n, q in {'1dx x < 1300': x < -1291, '1dx x 1300-2600': (x >= -1291) & (x < 9), '1dx x 2600-3900': (x >= 9) & (x < 1309), '1dx x > 3900': x >= 1309, '1dx within 1000 px of the axis': r < 1000, '1dx more than 1900 px from the axis': r > 1900}.items(): put(n, pick(S, q))
    for lo, hi in ((3.9, 7), (7, 9.5), (9.5, 12), (12, 15.5)): q = (alt >= lo) & (alt < hi); put('1dx altitude %.1f deg' % alt[q].mean(), pick(S, q))
    for lo, hi in ((0, 150), (150, 180), (180, 205), (205, 228)): put(f'1dx peak value {lo}-{hi}', pick(S, (S['pk'] >= lo) & (S['pk'] < hi)))
    B = sample('spiral', mlo=7.5)
    for n, q in {'spiral left half': B['x'] < 629, 'spiral right half': B['x'] >= 629}.items(): put(n, pick(B, q))
    return out


# ------------------------------------------------------------------ null test
def Z(S, th, T=6.):
    n = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))]); nv = (n[0] * S['vx'] + n[1] * S['vy']) * T / 6; f = SF(S, 2 * np.pi * n[0] / nv, 2 * np.pi * n[1] / nv); w = weights(S); z = (w * f).sum(); return z, np.sqrt((w ** 2 * abs(f - z) ** 2).sum() / 2)


def zero_T(S): t = np.arange(5.4, 6.9, .15); v = [Z(S, 90, a)[0].real for a in t]; p = np.polyfit(v, t, 2); return float(np.polyval(p, 0.))


def stage_null():
    out = {}
    def put(n, S): o = {th: Z(S, th) for th in (90, 150, 165)}; out[n] = {'n_stars': int(len(S['x'])), **{f'angle_{th}': dict(re=1e3 * z.real, im=1e3 * z.imag, err=1e3 * e) for th, (z, e) in o.items()}}; print('%-34s n=%4d ' % (n, len(S['x'])) + '  '.join('%d deg: im %+5.1f re %+5.1f +-%.1f' % (th, 1e3 * z.imag, 1e3 * z.real, 1e3 * e) for th, (z, e) in o.items()), flush=True)
    for ch in 'GRB': put(f'1dx {ch}', sample('1dx', ch)); put(f'spiral {ch}', sample('spiral', ch, mlo=7.5))
    S = sample('1dx'); x, y = S['x'] - 2591.5, S['y'] - 1727.5; alt = altitude(S)
    for n, q in {'1dx left low': (x < -1300) & (y > -600), '1dx left high': (x < -1300) & (y <= -600), '1dx middle low': (abs(x) < 1300) & (y > -600), '1dx middle high': (abs(x) < 1300) & (y <= -600), '1dx right low': (x > 1300) & (y > -600), '1dx right high': (x > 1300) & (y <= -600), '1dx within 800 px of the axis': np.hypot(x, y) < 800, '1dx altitude below 7': alt < 7, '1dx altitude above 12': alt > 12, '1dx peak below 160': S['pk'] < 160, '1dx peak 205-228': S['pk'] >= 205}.items(): put(n, pick(S, q))
    out['exposure_s_from_the_vertical_projection'] = {'1dx G': zero_T(S), '1dx R': zero_T(sample('1dx', 'R')), '1dx G not linearised': zero_T(sample('1dx', 'G', 'raw')), 'spiral G': zero_T(sample('spiral', mlo=7.5))}; print(out['exposure_s_from_the_vertical_projection']); h = out['1dx G']['angle_165']['im']; v = out['1dx G']['angle_90']; out['vertical_over_horizontal_change_of_variance_1dx'] = dict(value=v['im'] / h, err=v['err'] / h, note='equal motion in both directions gives about 1.0 in the synthetic pictures (stage mimic)'); return out


# ------------------------------------------------------------------ pair test
TT = (np.arange(72) + .5) / 72 - .5


def kgrid(kmax=2.4, st=.33): a = np.arange(-8, 9) * st; return np.array([(x, y) for x in a for y in a if (x > 1e-9 or (abs(x) < 1e-9 and y > 0)) and np.hypot(x, y) <= kmax])


KK = kgrid()


def fourier(S): F = np.array([SF(S, k[0], k[1]) for k in KK]); w = weights(S); z = F @ w; return z, np.maximum(np.sqrt((w[None] ** 2 * abs(F - z[:, None]) ** 2).sum(1) / 2), .0015), F, w


def vmed(S): return np.array([np.median(S['vx']), np.median(S['vy'])])


def bins(a): a = np.abs(np.asarray(a, float)); return a[np.minimum(((TT + .5) * len(a)).astype(int), len(a) - 1)]


class Pair:
    def __init__(s, d1, d2, v1, v2, T=1.): (s.z1, s.e1), (s.z2, s.e2) = d1, d2; s.ph1, s.ph2 = [np.exp(-1j * np.outer(KK @ v, TT) * T) for v in (v1, v2)]; s.k2 = (KK ** 2).sum(1)
    def H(s, ph, amp, ang=0., kind='sine', drift=None):
        kp = KK[:, 0] * np.cos(ang) + KK[:, 1] * np.sin(ang); q = np.outer(kp, amp); M = j0(q) if kind == 'sine' else np.exp(-q ** 2 / 4); return (M * (ph if drift is None else ph * np.exp(-1j * np.outer(kp, drift)))).mean(1)
    def solve(s, f1, f2, p0):
        """f1, f2: parameters -> transfer functions; last three parameters: shift x, y and isotropic processing difference (px^2)"""
        def res(p): h1, h2 = f1(p), f2(p) * np.exp(-1j * (KK[:, 0] * p[-3] + KK[:, 1] * p[-2]) - .5 * p[-1] * s.k2); r = (s.z1 * h2 - s.z2 * h1) / np.sqrt(abs(h2) ** 2 * s.e1 ** 2 + abs(h1) ** 2 * s.e2 ** 2); return np.r_[r.real, r.imag, p[-3], p[-2], p[-1] / .3]
        r = least_squares(res, np.r_[p0, 0, 0, 0], max_nfev=60, x_scale=np.r_[np.full(len(p0), .4), .3, .3, .2]); return 2 * r.cost, r.x
    def bins33(s, kind='sine', p0=(.6, 1.1, 1.6, 1.7, 1.9, 1.2), n=3): return s.solve(lambda p: s.H(s.ph1, bins(p[:n]), kind=kind), lambda p: s.H(s.ph2, bins(p[n:2 * n]), kind=kind), np.array(p0))


def pairdata(ch='G', tone='srgb'): A = sample('1dx', ch, tone, mlo=8., mhi=11.4); A = pick(A, in_crop(A, 60)); return A, sample('spiral', ch, tone, mlo=7.5, pkmax=230)


def stage_pair():
    out = {'numbers_fitted': 2 * len(KK)}; r_ = lambda a: float(np.sqrt(np.mean(np.square(a)) / 2))
    for ch, tn in (('G', 'srgb'), ('R', 'srgb'), ('B', 'srgb'), ('G', 'raw')):
        A, B = pairdata(ch, tn); a, b = fourier(A), fourier(B); P = Pair(a[:2], b[:2], vmed(A), vmed(B)); c, p = P.bins33(); cr, q = P.solve(lambda p: P.H(P.ph1, bins(p[:3]), p[6]), lambda p: P.H(P.ph2, bins(p[3:6]), p[6]), np.r_[abs(p[:6]), .05]); c36, p36 = Pair(a[:2], b[:2], vmed(A), vmed(B), 6.36 / 6).bins33()
        out[f'{ch} {tn}'] = dict(n_stars=[len(A['x']), len(B['x'])], chi2=c, A_1dx_px=abs(p[:3]), A_spiral_px=abs(p[3:6]), rms_1dx_px=r_(p[:3]), rms_spiral_px=r_(p[3:6]), rms_1dx_arcsec=r_(p[:3]) * SCALE['1dx'], rms_spiral_arcsec=r_(p[3:6]) * SCALE['spiral'], common_direction_deg_below_picture_horizontal=np.degrees(q[6]), chi2_free_direction=cr, with_6p36_s=dict(A_1dx_px=abs(p36[:3]), A_spiral_px=abs(p36[3:6]), chi2=c36)); print(ch, tn, 'chi2 %.0f' % c, np.round(abs(p[:6]), 2), 'rms %.2f %.2f px' % (r_(p[:3]), r_(p[3:6])), 'direction %.1f' % np.degrees(q[6]), flush=True)
    A, B = pairdata(); a, b = fourier(A), fourier(B); v1, v2 = vmed(A), vmed(B); P = Pair(a[:2], b[:2], v1, v2); c0, p0 = P.bins33(); rng = np.random.default_rng(1); R = []; E = []
    two = lambda P, p: P.solve(lambda p: P.H(P.ph1, bins(p[:3]), p[6]), lambda p: P.H(P.ph2, bins(p[3:6]), p[7]), np.r_[abs(p[:6]), .05, .05]); c2, p2 = two(P, p0)
    for _ in range(20): i, j = rng.integers(0, len(a[3]), len(a[3])), rng.integers(0, len(b[3]), len(b[3])); Q = Pair(((a[2][:, i] @ a[3][i]) / a[3][i].sum(), a[1]), ((b[2][:, j] @ b[3][j]) / b[3][j].sum(), b[1]), v1, v2); R.append(abs(Q.bins33(p0=abs(p0[:6]))[1][:6])); E.append(np.degrees(two(Q, p0)[1][6:8]))
    out['direction_deg_below_picture_horizontal'] = {'1dx': np.degrees(p2[6]), 'spiral': np.degrees(p2[7]), 'err': np.std(E, 0), 'chi2': c2}; print('direction', out['direction_deg_below_picture_horizontal']); ra, de, _ = gaia(); S, U = sample('1dx', mlo=7.5, mhi=11.4), sample('spiral', mlo=7.5); at = {i: n for n, i in enumerate(S['id'])}; j = np.array([n for n, i in enumerate(U['id']) if i in at]); i = np.array([at[U['id'][n]] for n in j]); D = np.c_[S['x'][i] - U['x'][j] - CROP[0], S['y'][i] - U['y'][j] - CROP[1]]; V = np.c_[S['vx'][i], S['vy'][i]] / 6; dt = np.median((D * V).sum(1) / (V ** 2).sum(1)); out['seconds_from_spiral_to_1dx'] = dict(value=dt, err=float((D * V).sum(1).__truediv__((V ** 2).sum(1)).std() / len(j) ** .5), common_stars=len(j), residual_px=(D - V * dt).std(0)); print(out['seconds_from_spiral_to_1dx'])
    R = np.array(R); out['bootstrap_err_A_px'] = R.std(0); out['bootstrap_err_rms_px'] = [np.sqrt((R[:, k:k + 3] ** 2).mean(1) / 2).std() for k in (0, 3)]
    out['chi2_static_image_in_both'] = P.solve(lambda p: P.H(P.ph1, 0 * TT), lambda p: P.H(P.ph2, 0 * TT), np.zeros(0))[0]; out['chi2_sine_3_bins'], out['chi2_random_gaussian_3_bins'] = c0, min(P.bins33('gauss', s)[0] for s in ((.6, 1.1, 1.6, 1.7, 1.9, 1.2), (1.2, 1.6, 2., 2., 2.2, 1.6)))
    nd = np.linspace(-.5, .5, 6); g = lambda q: np.interp(TT, nd, q) - np.interp(TT, nd, q).mean(); D = [P.solve(lambda p: P.H(P.ph1, 0 * TT, drift=g(p[:6])), lambda p: P.H(P.ph2, 0 * TT, drift=g(p[6:12])), np.random.default_rng(s).normal(0, 1.2, 12)) for s in range(8)]; D = min(D, key=lambda q: q[0]); S6 = P.solve(lambda p: P.H(P.ph1, abs(np.interp(TT, nd, p[:6]))), lambda p: P.H(P.ph2, abs(np.interp(TT, nd, p[6:12]))), np.r_[np.linspace(.4, 1.6, 6), np.linspace(1.8, 1.2, 6)]); g4 = np.linspace(-.5, .5, 4); h4 = lambda q: np.interp(TT, g4, q) - np.interp(TT, g4, q).mean(); D4 = min(P.solve(lambda p: P.H(P.ph1, 0 * TT, drift=h4(p[:4])), lambda p: P.H(P.ph2, 0 * TT, drift=h4(p[4:8])), np.random.default_rng(s).normal(0, 1.2, 8))[0] for s in range(8)); S4 = P.solve(lambda p: P.H(P.ph1, abs(np.interp(TT, g4, p[:4]))), lambda p: P.H(P.ph2, abs(np.interp(TT, g4, p[4:8]))), np.r_[np.linspace(.4, 1.6, 4), np.linspace(1.8, 1.2, 4)])[0]
    out['slow_drift_instead_of_shake'] = dict(nodes_4=dict(chi2_drift=D4, chi2_shake=S4), nodes_6=dict(chi2_drift=D[0], chi2_shake=S6[0], drift_1dx_px=g(D[1][:6])[[0, 14, 29, 43, 57, 71]], drift_spiral_px=g(D[1][6:12])[[0, 14, 29, 43, 57, 71]], rms_px=[g(D[1][:6]).std(), g(D[1][6:12]).std()])); print('drift', out['slow_drift_instead_of_shake'])
    for w, amp in (('1dx', 1.24), ('spiral', 1.7)):
        for free in (False, True):
            o = {}
            for f in (.1, .2, .35, .5, .65, .8, .9, 1.):
                best = (1e9, 0, 0)
                for t0 in np.arange(-.5, .5 - f + 1e-6, .1 if f < .5 else .05):
                    on = ((TT >= t0 - 1e-9) & (TT <= t0 + f + 1e-9)) * 1.; A_ = (lambda p: on * abs(p[3])) if free else (lambda p: on * amp)
                    if w == '1dx': c, p = P.solve(lambda p: P.H(P.ph1, A_(p)), lambda p: P.H(P.ph2, bins(p[:3])), np.r_[1.7, 1.8, 1.2, [amp] if free else []])
                    else: c, p = P.solve(lambda p: P.H(P.ph1, bins(p[:3])), lambda p: P.H(P.ph2, A_(p)), np.r_[.5, 1., 1.5, [amp] if free else []])
                    if c < best[0]: best = (c, (t0 + .5) * 6, abs(p[3]) if free else amp)
                o['%d%%' % (100 * f)] = dict(chi2=best[0], from_s=best[1], amplitude_px=best[2])
            out[f'on_off_{w}_' + ('amplitude_free' if free else 'streak_amplitude')] = o; print(w, 'free' if free else amp, {k: round(v['chi2']) for k, v in o.items()}, flush=True)
    return out


# ------------------------------------------------------------------ the streak and its instantaneous profile
def streak(k, ch='G', hw=11):
    (xa, ya), (xb, yb) = {'1dx': ((3300, 815), (3293, 1432)), 'spiral': ((453, 140), (492, 660))}[k]; H0 = 2230 if k == '1dx' else None; g = np.ascontiguousarray(plane(k, ch)[:H0]); s = g - sep.Background(g, bw=48, bh=48).back(); ys = np.arange(ya + 20, yb - 5); xi = np.round(xa + (ys - ya) * (xb - xa) / (yb - ya)).astype(int); X = np.arange(-hw, hw + 1); A = s[ys[:, None], xi[:, None] + X]; raw = rgb(k)[ys[:, None], xi[:, None] + X][:, :, 'RGB'.index(ch)]; base = np.zeros(len(ys)); gs = lambda x, a, c, w, b: a * np.exp(-.5 * ((x - c) / w) ** 2) + b
    for it in range(2):
        o = []
        for i in range(len(ys)):
            p = A[max(0, i - 1):i + 2].mean(0); j = abs(X - base[i]) < (8 if it == 0 else 5)
            try: q, c = curve_fit(gs, X[j] * 1., p[j], [max(p[j].max(), 1e-4), X[j][np.argmax(p[j])], 1.2, 0], bounds=([0, -9, .4, -1], [9, 9, 4, 1]), maxfev=300); o.append([*q, np.sqrt(c[1, 1])])
            except Exception: o.append([np.nan] * 5)
        o = np.array(o); ok = np.isfinite(o[:, 1]) & (o[:, 4] < .2) & (o[:, 0] > .12 * np.nanpercentile(o[:, 0], 95)); base = np.polyval(np.polyfit(ys[ok] - ys.mean(), o[ok, 1], 3), ys - ys.mean()); ok &= abs(o[:, 1] - base) < 4
    return X, A, raw, o, ok, (o[:, 1] - base)


def stage_streak():
    out = {}; ks = np.arange(.3, 1.51, .15)
    for k, mid, rad in (('1dx', (3297, 1120), 800), ('spiral', (475, 420), 650)):
        X, A, raw, o, ok, d = streak(k); r = X[None] - o[:, 1][:, None]; pk = np.where(abs(r) < 2.5, raw, 0).max(1); q = ok & (pk >= 120) & (pk < 235); a = A - np.array([np.median(b[abs(c) > 7]) if (abs(c) > 7).any() else 0. for b, c in zip(A, r)])[:, None]; t = taper(abs(r)); L = abs(np.array([(a * t * np.exp(-1j * kk * r)).sum(1)[q].sum() for kk in ks])) / (a * t).sum(1)[q].sum()
        S = sample(k, mlo=8.2 if k == '1dx' else 7.5); S = pick(S, np.hypot(S['x'] - mid[0], S['y'] - mid[1]) < rad); v = vmed(S); w = weights(S); Fx, Fy = np.array([SF(S, kk, 0.) for kk in ks]), np.array([SF(S, 0., kk) for kk in ks]); sx, sy = np.sinc(ks * v[0] / 2 / np.pi), np.sinc(ks * v[1] / 2 / np.pi); var = lambda F, s, w: np.sum(4 * (1 - np.clip(np.real(F @ w) / s / L, .05, 2))[ks < 1] * ks[ks < 1] ** 2) / np.sum(ks[ks < 1] ** 4) / 2; rng = np.random.default_rng(0); B = np.array([(var(Fx[:, i], sx, w[i] / w[i].sum()), var(Fy[:, i], sy, w[i] / w[i].sum())) for i in (rng.integers(0, len(w), len(w)) for _ in range(200))]).std(0)
        out[k] = dict(wiggle_rms_px=d[ok].std(), wiggle_rms_arcsec=d[ok].std() * SCALE[k], rows=int(ok.sum()), n_stars=len(w), k_rad_per_px=ks, star_over_trail_and_streak_profile_horizontal=np.real(Fx @ w) / sx / L, vertical=np.real(Fy @ w) / sy / L, extra_variance_horizontal_px2=[var(Fx, sx, w), B[0]], extra_variance_vertical_px2=[var(Fy, sy, w), B[1]], extra_rms_horizontal_arcsec=np.sqrt(max(var(Fx, sx, w), 0)) * SCALE[k], transfer_horizontal_at_k_1p2_1p4_1p6_1p8=[float(np.real((w * SF(S, kk, 0.)).sum())) for kk in (1.2, 1.4, 1.6, 1.8)]); print(k, {a_: (np.round(b_, 2) if not isinstance(b_, int) else b_) for a_, b_ in out[k].items()}, flush=True)
    S = sample('1dx'); S = pick(S, in_crop(S)); B = sample('spiral', mlo=7.5); out['transfer_at_k_1p2_1p4_1p6_1p8'] = {n: dict(horizontal=[float(np.real((weights(Q) * SF(Q, kk, 0.)).sum())) for kk in (1.2, 1.4, 1.6, 1.8)], vertical=[float(np.real((weights(Q) * SF(Q, 0., kk)).sum())) for kk in (.4, .8, 1.2, 1.6)], err=float(np.sqrt((weights(Q) ** 2 * abs(SF(Q, 1.6, 0.)) ** 2).sum() / 2))) for n, Q in (('1dx same area', S), ('spiral', B))}; print(out['transfer_at_k_1p2_1p4_1p6_1p8']); return out


# ------------------------------------------------------------------ synthetic pictures
def real_sky():
    if 'sky' not in _mem: g = np.ascontiguousarray(plane('1dx')[:2300]); b = sep.Background(g, bw=64, bh=64); _mem['sky'] = (b.back(), np.median(b.rms()))
    return _mem['sky']


def render(psf, Ax=(0, 0, 0), Ay=(0, 0, 0), rand=False, seed=0, maglim=11.3):
    """linear scene: Gaia stars x static image (list of gaussians: weight, dx, dy, sigma a, sigma b, angle) x 6 s trail x shake in three 2 s parts"""
    rng = np.random.default_rng(seed); s, _ = real_sky(); H, W = s.shape; ra, de, m = gaia(); w = wcs('1dx'); x, y = w.all_world2pix(ra, de, 0, quiet=True); q = np.isfinite(x) & (m < maglim) & (x > 16) & (x < W - 17) & (y > 16) & (y < H - 17); x, y, m, ra, de = x[q], y[q], m[q], ra[q], de[q]; x1, y1 = w.all_world2pix(ra - OM * 6 / 3600, de, 0, quiet=True); vx, vy = x1 - x, y1 - y; h = 11; J, I = np.mgrid[-h:h + 1, -h:h + 1]; img = np.zeros((H, W), np.float32); nt = 18; t = (np.arange(nt) + .5) / nt - .5; b = np.minimum(((t + .5) * 3).astype(int), 2); cs = np.cos((np.arange(6) + .5) / 6 * np.pi); F = 17. * 10 ** (-.4 * (m - 8.3)); ax, ay = np.asarray(Ax, float)[b][:, None], np.asarray(Ay, float)[b][:, None]
    for i in range(len(x)):
        xi, yi = int(round(x[i])), int(round(y[i])); X0, Y0 = I - (x[i] - xi), J - (y[i] - yi); ox, oy = (ax / 2 ** .5 * rng.normal(size=(nt, 6)), ay / 2 ** .5 * rng.normal(size=(nt, 6))) if rand else (ax * cs[None], ay * np.roll(cs, 2)[None]); X_, Y_ = (vx[i] * t[:, None] + ox).ravel(), (vy[i] * t[:, None] + oy).ravel(); st = 0.
        for wt, dx, dy, sa, sb, an in psf(x[i] - 2591.5, y[i] - 1727.5): c, s_ = np.cos(an), np.sin(an); u, v = X0[..., None] - dx - X_, Y0[..., None] - dy - Y_; st = st + wt / (2 * np.pi * sa * sb) * np.exp(-.5 * (((u * c + v * s_) / sa) ** 2 + ((-u * s_ + v * c) / sb) ** 2)).mean(-1)
        img[yi - h:yi + h + 1, xi - h:xi + h + 1] += F[i] * st
    return img


def develop(img, tone='s-curve', seed=0, q=92):
    """scene -> 8 bit with a tone curve that is NOT sRGB, clarity (35 px), sharpening (1 px), JPEG"""
    rng = np.random.default_rng(seed); s, rn = real_sky(); n = gaussian_filter(rng.normal(size=img.shape), .5); n /= n.std(); L = np.clip(img + s + .4 * n * rn * np.sqrt(np.clip((img + s) / s, 1, 6)), 0, None); d = np.clip(np.where(L <= .0031308, 12.92 * L, 1.055 * np.clip(L, 1e-9, None) ** (1 / 2.4) - .055), 0, 1.6); m0 = np.median(d)
    if tone == 's-curve': d = m0 + (d - m0) * 1.35; d = np.where(d > .75, .75 + .25 * np.tanh((d - .75) / .25), d)
    else: d = np.where(d > m0, m0 + (1 - m0) * np.tanh((d - m0) / (1 - m0) * 1.2) / np.tanh(1.2), d)
    d = d + .5 * (d - gaussian_filter(d, 35.)) * np.exp(-((d - .5) / .35) ** 2); d = d + .5 * (d - gaussian_filter(d, 1.)); u = np.clip(np.round(d * 255), 0, 255).astype(np.uint8); return cv2.imdecode(cv2.imencode('.jpg', cv2.merge([u, u, u]), [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def swap(u, k='1dx'):
    """put another picture in place of 1dx and forget its star samples"""
    real_sky(); full = np.zeros((3456, 5184, 3), np.uint8); full[:len(u)] = u; _mem[k] = full
    for key in [q for q in _mem if isinstance(q, tuple) and q[1] == k]: del _mem[key]


def _R(x, y): return np.hypot(x, y) / 2500., np.arctan2(y, x)
def round_(x, y): return [(.8, 0, 0, .95, .95, 0), (.2, 0, 0, 1.8, 1.8, 0)]
def radial_coma(x, y): r, a = _R(x, y); return [(.55, 0, 0, .85, .85, 0), (.27, 1.3 * r * np.cos(a), 1.3 * r * np.sin(a), 1 + .3 * r, .9, a), (.18, 3 * r * np.cos(a), 3 * r * np.sin(a), 1.4 + .5 * r, 1.1 + .9 * r, a)]
def fixed_coma(deg): a = np.radians(deg); c, s = np.cos(a), np.sin(a); return lambda x, y: [(.5, 0, 0, .85, .85, 0), (.28, 1.3 * c, 1.3 * s, 1., 1.2, a), (.22, 2.8 * c, 2.8 * s, 1.3, 2., a)]
def defocus(x, y): return [(1 / 7., 1.3 * np.cos(j * np.pi / 3) * (j < 6), 1.3 * np.sin(j * np.pi / 3) * (j < 6), .75, .75, 0) for j in range(7)]
def astigmatism(x, y): r, a = _R(x, y); return [(.8, 0, 0, .9 + r, .9, a), (.2, 0, 0, 1.9, 1.9, 0)]


CASES = [('static, round image', round_, {}), ('static, coma growing to the edge', radial_coma, {}), ('static, coma of a decentred lens, tail up', fixed_coma(-90), {}), ('static, coma of a decentred lens, tail along the trail', fixed_coma(-51), {}), ('static, coma of a decentred lens, tail to the right', fixed_coma(0), {}), ('static, defocus disc', defocus, {}), ('static, astigmatism growing to the edge', astigmatism, {}), ('horizontal sine 0.5/1.1/1.5 px', round_, dict(Ax=(.5, 1.1, 1.5))), ('horizontal sine 1.7/1.9/1.2 px', round_, dict(Ax=(1.7, 1.9, 1.2))), ('random motion, equal in x and y, rms as 0.5/1.1/1.5 px sine', round_, dict(Ax=(.5, 1.1, 1.5), Ay=(.5, 1.1, 1.5), rand=True)), ('random horizontal motion, rms as 1.7/1.9/1.2 px sine', round_, dict(Ax=(1.7, 1.9, 1.2), rand=True))]


def stage_mimic(sel=()):
    out = json.load(open(OUT)).get('measurements', {}).get('mimic', {}) if os.path.exists(OUT) else {}
    for i, (n, psf, kw) in enumerate(CASES):
        if sel and i not in sel: continue
        im = render(psf, **kw)
        for tone in ('s-curve', 'compress'):
            swap(develop(im, tone)); S = sample('1dx'); w = lobes(S); _mem[('synthetic', i, tone)] = (fourier(S)[:2], vmed(S)) if i in (7, 8) else None; z = {th: Z(S, th) for th in (90, 165)}; out[f'{n} | {tone}'] = dict(n_stars=len(S['x']), start_h=w[0], start_v=w[1], end_h=w[2], end_v=w[3], null_im_90=1e3 * z[90][0].imag, null_im_165=1e3 * z[165][0].imag, null_err=1e3 * z[165][1], exposure_from_vertical_projection_s=zero_T(S), transfer_horizontal_k_1p6=float(np.real((weights(S) * SF(S, 1.6, 0.)).sum()))); print('%-60s %-8s start %.2f x %.2f end %.2f x %.2f | null im 90: %+.1f 165: %+.1f +-%.1f | T %.2f | S(1.6,0) %+.3f' % (n, tone, *w[:4], 1e3 * z[90][0].imag, 1e3 * z[165][0].imag, 1e3 * z[165][1], out[f'{n} | {tone}']['exposure_from_vertical_projection_s'], out[f'{n} | {tone}']['transfer_horizontal_k_1p6']), flush=True)
    if _mem.get(('synthetic', 7, 's-curve')) and _mem.get(('synthetic', 8, 's-curve')):       # the pair test on two synthetic pictures of known shake
        for a, b in (('s-curve', 's-curve'), ('s-curve', 'compress')): (d1, v1), (d2, v2) = _mem[('synthetic', 7, a)], _mem[('synthetic', 8, b)]; q = Pair(d1, d2, v1, v2).bins33()[1]; out[f'pair test, tone curves {a} and {b}'] = dict(true_px=[.5, 1.1, 1.5, 1.7, 1.9, 1.2], found_px=abs(q[:6])); print('pair test on synthetic pictures', a, b, np.round(abs(q[:6]), 2))
    del _mem['1dx']; [_mem.pop(q) for q in [q for q in _mem if isinstance(q, tuple) and q[1] == '1dx']]; return out


def stage_process():
    """can further processing turn the star images of 1dx into those of spiral?"""
    out = {}; a = rgb('1dx')[:2300].copy(); put = lambda n: out.__setitem__(n, dict(zip(('start_h', 'start_v', 'end_h', 'end_v'), lobes(pick(sample('1dx'), in_crop(sample('1dx'))))[:4])))
    f = a.astype(np.float32) / 255; usm = lambda s, k: np.clip(f + k * (f - cv2.GaussianBlur(f, (0, 0), s)), 0, 1); jpg = lambda u, q: cv2.imdecode(cv2.imencode('.jpg', u[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])[1], 1)[:, :, ::-1]; u8 = lambda v: np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)
    V = {'as published': a, 'JPEG 4:2:0 quality 85': jpg(a, 85), 'JPEG 4:2:0 quality 50': jpg(a, 50), 'more clarity (40 px, +1)': u8(usm(40., 1.)), 'sharpening (1 px, +1.5)': u8(usm(1., 1.5)), 'blur 0.7 px': u8(cv2.GaussianBlur(f, (0, 0), .7)), 'gamma 0.7': u8(f ** .7), 'gamma 1.5': u8(f ** 1.5)}
    for n, u in V.items(): swap(u); put(n); print('%-28s' % n, {k: round(float(v), 2) for k, v in out[n].items()}, flush=True)
    del _mem['1dx']; [_mem.pop(q) for q in [q for q in _mem if isinstance(q, tuple) and q[1] == '1dx']]; w = lobes(sample('spiral', mlo=7.5)); out['target: spiral'] = dict(zip(('start_h', 'start_v', 'end_h', 'end_v'), w[:4])); return out


# ------------------------------------------------------------------ the ground in the 1dx picture
Y0, Y1 = 2250, 2840


def edge(img, p0, p1, side, hw=7.):
    """gaussian blur of a straight 8 px piece of an edge: error function between two levels, own position and tilt"""
    p0, p1 = np.array(p0, float), np.array(p1, float); L = np.hypot(*(p1 - p0)); u = (p1 - p0) / L; n = np.array([-u[1], u[0]]) * side; g = hw + 2; x0, x1, y0, y1 = int(min(p0[0], p1[0]) - g - 2), int(max(p0[0], p1[0]) + g + 3), int(min(p0[1], p1[1]) - g - 2), int(max(p0[1], p1[1]) + g + 3); yy, xx = np.mgrid[y0:y1, x0:x1]; s, d = (xx - p0[0]) * u[0] + (yy - p0[1]) * u[1], (xx - p0[0]) * n[0] + (yy - p0[1]) * n[1]; q = (s >= 0) & (s <= L) & (abs(d) < g); t, d, v = 2 * s[q] / L - 1, d[q], img[y0:y1, x0:x1][q].astype(float); mod = lambda p, d, t: p[2] + (p[3] - p[2]) * .5 * (1 + erf((d - p[0] - p[4] * t) / abs(p[1]) / 2 ** .5)); lo, hi = np.median(v[d < -3]), np.median(v[d > 3])
    if not hi > lo: return np.nan
    r = min((least_squares(lambda p: np.r_[(mod(p, d, t) - v) / (hi - lo), .7 * p[4]], [o, 1.2, lo, hi, 0.], loss='soft_l1', f_scale=.2) for o in (-1.5, 0, 1.5)), key=lambda r: r.cost); c = r.x[0]; w = abs(d - c) < hw; a, b = v[w & (d - c < -3.5)], v[w & (d - c > 3.5)]
    if len(a) < 5 or len(b) < 5 or not np.median(b) > np.median(a): return np.nan
    lo, hi = np.median(a), np.median(b); return abs(least_squares(lambda p: np.r_[(mod(p, d[w], t[w]) - v[w]) / (hi - lo), .7 * p[4]], [c, 1., lo, hi, 0.], loss='soft_l1', f_scale=.2).x[1])


def skyline(img, lev=.5):
    from skimage import measure
    s = gaussian_filter(img[Y0 - 40:Y1 + 40], 1.)[40:-40]; r = s / gaussian_filter1d(np.median(img[2235:2330], 0), 60)[None]; lab = measure.label(~(r > lev)); gr = binary_fill_holes(np.isin(lab, [k for k in np.unique(lab[-3]) if k > 0 and (lab == k).sum() > 3000])); return [c[:, ::-1] + [0, Y0] for c in measure.find_contours(np.clip(np.where(gr, np.minimum(r, .99 * lev + .01), np.maximum(r, lev * 1.0001)), 0, 1), lev) if len(c) > 300], gr


def skyline_blur(img, ln=8.):
    R = []
    for c in skyline(img)[0]:
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]; n = int(d[-1] // ln); s = np.linspace(0, n * ln, n + 1); x, y = np.interp(s, d, c[:, 0]), np.interp(s, d, c[:, 1])
        for i in range(n):
            p0, p1 = np.array([x[i], y[i]]), np.array([x[i + 1], y[i + 1]]); L = np.hypot(*(p1 - p0)); m = (p0 + p1) / 2
            if L < 6.5 or min(p0[0], p1[0]) < 14 or max(p0[0], p1[0]) > 5169 or max(p0[1], p1[1]) > Y1 - 15: continue
            u = (p1 - p0) / L; f = lambda sd: sum(img[int(round(m[1] + k * sd * u[0])), int(round(m[0] - k * sd * u[1]))] for k in (3, 4, 5)); sd = 1 if f(1) > f(-1) else -1; R.append((m[0], u[1] ** 2, edge(img, p0, p1, sd), (f(sd) - f(-sd)) / 3))
    R = np.array(R); return R[(R[:, 2] > .25) & (R[:, 2] < 3.9) & (R[:, 3] > .08)]


def slope(R, nb=100):
    """blur variance = a + b cos^2(angle between edge normal and picture-horizontal); b = horizontal minus vertical variance"""
    f = lambda p, j: p[0] + p[1] * R[j, 1] - R[j, 2] ** 2; go = lambda j, p: least_squares(f, p, args=(j,), loss='soft_l1', f_scale=.4).x; r = go(np.arange(len(R)), [1, .5]); k = np.minimum(np.arange(len(R)) // 4, len(R) // 4 - 1); rng = np.random.default_rng(0); B = [go(np.concatenate([np.where(k == q)[0] for q in rng.integers(0, k.max() + 1, k.max() + 1)]), r)[1] for _ in range(nb)]; return dict(pieces=len(R), vertical_blur_variance_px2=r[0], horizontal_minus_vertical_px2=r[1], err=float(np.std(B)))


def fake_ground(img, gr, sig, A=None, seed=0):
    H, W = gr.shape; full = img[Y0:Y1]; fill = lambda m: gaussian_filter(np.where(m, full, 0), 8) / np.maximum(gaussian_filter(m * 1., 8), .02); gl, sl = fill(gr), fill(~gr); b = gaussian_filter((~gr).astype(np.float32), sig)
    if A is not None: ph = (np.arange(600) + .5) / 600 * np.pi; ker = np.zeros(33); [np.add.at(ker, np.clip(np.round(a * np.cos(ph) * 4 + 16).astype(int), 0, 32), 1 / 600. / len(A)) for a in A]; b = convolve1d(np.repeat(b, 4, axis=1), ker, axis=1).reshape(H, W, 4).mean(2)
    n = gaussian_filter(np.random.default_rng(seed).normal(size=(H, W)), .5); n /= n.std(); lev = sl * b + gl * (1 - b); out = img.copy(); out[Y0:Y1] = lev + n * (.022 + .10 * lev); return out


WALLS = [((3620.8, 2414), (3620.2, 2429), 1), ((3682.6, 2414), (3685.4, 2444), -1), ((4675.6, 2460), (4674.8, 2484), 1), ((4697.4, 2460), (4698.8, 2484), -1), ((4593.8, 2482.5), (4593.8, 2489), 1), ((4615.4, 2481), (4616., 2489.5), -1)]
TOPS = [((4678, 2457.3), (4695.5, 2457.3), -1), ((4768, 2481.3), (4850, 2485.8), -1), ((4718, 2481), (4751, 2480), -1), ((4853, 2485.8), (4906, 2485.8), -1), ((4643, 2487.), (4672, 2486.), -1), ((4596, 2482), (4608, 2482), -1), ((3634.5, 2411), (3643, 2411), -1), ((3662, 2411), (3670.5, 2411), -1)]


TOWER3 = [((4368.5, 2512), (4368.5, 2540), 1), ((4439.5, 2506), (4439.5, 2518), -1)], [((4400, 2503.5), (4438, 2504.), -1)]           # ruined top, seen against a mountain: blue channel only


def stage_ground(seeds=(0, 1)):
    old = json.load(open(OUT)).get('measurements', {}).get('ground', {}) if os.path.exists(OUT) else {}; out = {'synthetic': old.get('synthetic', {})}; I = {'mean of RGB': (plane('1dx', 'R') + plane('1dx', 'G') + plane('1dx', 'B')) / 3, 'G': plane('1dx', 'G'), 'R': plane('1dx', 'R')}
    for n, im in I.items():
        def cut_(E): return np.array([edge(im, np.array(a) + (np.array(b) - a) * i / m, np.array(a) + (np.array(b) - a) * (i + 1) / m, s) for a, b, s in E for m in [max(int(round(np.hypot(*np.subtract(b, a)) / 8)), 1)] for i in range(m)])
        w, t = [q[(q > .2) & (q < 4)] for q in (cut_(WALLS), cut_(TOPS))]; out[f'towers, {n}'] = dict(walls_median_sigma_px=np.median(w), tops_median_sigma_px=np.median(t), pieces=[len(w), len(t)], variance_difference_px2=np.mean(w ** 2) - np.mean(t ** 2), err=float(np.hypot(np.std(w ** 2) / len(w) ** .5, np.std(t ** 2) / len(t) ** .5))); K = skyline_blur(im); out[f'skyline, {n}'] = slope(K); out[f'skyline, wall and towers only (x 4540-4995), {n}'] = slope(K[(K[:, 0] > 4540) & (K[:, 0] < 4995)]); out[f'skyline, distant mountains only (x 3690-4530), {n}'] = slope(K[(K[:, 0] > 3690) & (K[:, 0] < 4530)]); print(n, out[f'towers, {n}'], out[f'skyline, {n}'], flush=True)
    im = plane('1dx', 'B'); out['third tower with a ruined top, B'] = dict(zip(('walls_sigma_px', 'top_sigma_px'), [[edge(im, np.array(a) + (np.array(b) - a) * i / m, np.array(a) + (np.array(b) - a) * (i + 1) / m, s) for a, b, s in E for m in [int(round(np.hypot(*np.subtract(b, a)) / 8))] for i in range(m)] for E in TOWER3])); im = I['mean of RGB']; gr = skyline(im)[1]
    for sd in seeds:
        for n, A in (('equal blur in x and y', None), ('with the shake of the stars (0.6/1.08/1.63 px)', (.6, 1.08, 1.63))): r = slope(skyline_blur(fake_ground(im, gr, .9, A, sd)), 40); out['synthetic'].setdefault(n, {})[str(sd)] = r['horizontal_minus_vertical_px2']; print('synthetic', sd, n, r, flush=True)
    return out


# ------------------------------------------------------------------ 24 mm pictures
def tycho():
    f = CAT + 'tyc2_V8p6_allsky.fits'
    if not os.path.exists(f):
        from astroquery.vizier import Vizier
        os.makedirs(CAT, exist_ok=True); Vizier(columns=['RAmdeg', 'DEmdeg', 'pmRA', 'pmDE', 'BTmag', 'VTmag', 'RA(ICRS)', 'DE(ICRS)'], column_filters={'VTmag': '<8.6'}, row_limit=-1, timeout=300, vizier_server='vizier.cfa.harvard.edu').query_constraints(catalog='I/259/tyc2')[0].write(f)
    t = Table.read(f); g = lambda n: np.ma.filled(np.ma.asarray(t[n]).astype(float), np.nan); ra, de = g('RAmdeg'), g('DEmdeg'); b = ~np.isfinite(ra); ra[b], de[b] = g('RA(ICRS)')[b], g('DE(ICRS)')[b]; return ra + np.nan_to_num(g('pmRA')) * 13.95 / 3.6e6 / np.cos(np.radians(de)), de + np.nan_to_num(g('pmDE')) * 13.95 / 3.6e6, g('VTmag')


def stars24(k, ch='G', catalogue=False, h=9, lo=60, hi=225, snmin=25):
    g = plane(k, ch); b = sep.Background(g, bw=48, bh=48); s = g - b.back(); H, W = g.shape; o = sep.extract(s, 5., err=b.rms(), minarea=4); T = cKDTree(np.c_[o['x'], o['y']]); q = np.where((o['x'] > h + 3) & (o['x'] < (4650 if k == '6194' else W - h - 4)) & (o['y'] > h + 3) & (o['y'] < H - h - 4) & (o['npix'] < 120))[0]; V = None
    if catalogue:                                                         # only inside the plate-solved centre of the frame
        ra, de, m = tycho(); w = wcs(k); c = w.wcs.crval; near = np.sin(np.radians(de)) * np.sin(np.radians(c[1])) + np.cos(np.radians(de)) * np.cos(np.radians(c[1])) * np.cos(np.radians(ra - c[0])) > np.cos(np.radians(32)); ra, de, m = ra[near], de[near], m[near]; x, y = w.all_world2pix(ra, de, 0, quiet=True); x1, y1 = w.all_world2pix(ra - OM * 8 / 3600, de, 0, quiet=True); ins = (x > 15) & (x < 2985) & (y > 15) & (y < 1785) & (m < 8.6); d, i = T.query(np.c_[x[ins] + OFF[k][0], y[ins] + OFF[k][1]]); q = i[d < 2.5]; V = np.c_[x1 - x, y1 - y][ins][d < 2.5]
    dd, ii = T.query(np.c_[o['x'][q], o['y'][q]], k=2); ok = (dd[:, 1] > 9.) | (o['flux'][ii[:, 1]] < .05 * o['flux'][q]); q = q[ok]; V = V[ok] if V is not None else np.zeros((len(q), 2)); xw, yw, _ = sep.winpos(s, o['x'][q], o['y'][q], 1.2); bad = ~np.isfinite(xw + yw) | (np.hypot(xw - o['x'][q], yw - o['y'][q]) > 1); xw[bad], yw[bad] = o['x'][q][bad], o['y'][q][bad]; xi, yi = np.round(xw).astype(int), np.round(yw).astype(int); ok = (xi > h) & (xi < W - h - 1) & (yi > h) & (yi < H - h - 1); xw, yw, xi, yi, V = xw[ok], yw[ok], xi[ok], yi[ok], V[ok]; J, I = np.mgrid[-h:h + 1, -h:h + 1]
    st = s[yi[:, None, None] + J, xi[:, None, None] + I]; dx, dy = I - (xw - xi)[:, None, None], J - (yw - yi)[:, None, None]; r = np.hypot(dx, dy); pk = np.where(r < 3, rgb(k)[:, :, 'RGB'.index(ch)][yi[:, None, None] + J, xi[:, None, None] + I], 0).max((1, 2)); ring = (r > 6) & (r < 9); st = st - np.array([np.median(a[c]) for a, c in zip(st, ring)])[:, None, None]; ns = np.array([1.48 * np.median(abs(a[c])) for a, c in zip(st, ring)]); F = (st * (r < 5)).sum((1, 2)); ok = (pk < hi) & (pk >= lo) & (F > snmin * ns); return dict(st=(st / F[:, None, None])[ok], dx=dx[ok], dy=dy[ok], x=xw[ok], y=yw[ok], vx=V[ok, 0], vy=V[ok, 1], sn=(F / ns)[ok], pk=pk[ok].astype(float))


def elongation_field(S, kk=1.4):
    """constant part of (var_x - var_y, 2 cov) over the frame, next to a free radial lens pattern and gradients"""
    ang = np.radians(np.arange(0, 180, 22.5)); L = -2 * np.log(np.clip([SF(S, kk * np.cos(a), kk * np.sin(a), 4.5, 7.).real for a in ang], .03, 1.5)) / kk ** 2; e1, e2 = 4 * (L * np.cos(2 * ang)[:, None]).mean(0), 4 * (L * np.sin(2 * ang)[:, None]).mean(0); X, Y = (S['x'] - 2735.5) / 1000, (S['y'] - 1823.5) / 1000; r = np.hypot(X, Y); r2 = np.maximum(r * r, 1e-9); kn = np.array([0, .6, 1.2, 1.8, 2.4, 3.4]); h = [np.interp(r, kn, np.eye(6)[i]) for i in range(1, 6)]; c2, s2, I, O = (X * X - Y * Y) / r2, 2 * X * Y / r2, np.ones_like(X), 0 * X; A = np.r_[np.stack([I, O] + [q * c2 for q in h] + [X, Y, O, O], -1), np.stack([O, I] + [q * s2 for q in h] + [O, O, X, Y], -1)]; b = np.r_[e1, e2]; ok = np.isfinite(b)
    for _ in range(8): p = np.linalg.lstsq(A[ok], b[ok], rcond=None)[0]; rr = b - A @ p; ok = abs(rr) < 4 * 1.48 * np.median(abs(rr[ok]))
    return p[:2], np.sqrt(np.diag(np.linalg.pinv(A[ok].T @ A[ok])) * rr[ok].var())[:2], L.mean(0)


def stage_wide():
    out = {}; c = {k: wcs(k).all_pix2world([[2736 - 1236, 1824 - 924]], 0)[0] for k in ('6194', '4861')}; out['pointing'] = dict(centre_6194=c['6194'], centre_4861=c['4861'], shift_ra_dec_deg=c['6194'] - c['4861'], sky_turned_deg=(3 * 3600 + 47 * 60 + 25) * OM / 3600)
    for k in ('6194', '4861'):
        S = stars24(k, catalogue=True); L = np.hypot(S['vx'], S['vy']); u, v = S['vx'] / L, S['vy'] / L; o = {}
        for kk in (.8, 1.2, 1.6): a, b = SF(S, kk * u, kk * v, 4.5, 7.).real, SF(S, -kk * v, kk * u, 4.5, 7.).real; B = [np.median(a[i]) / np.median(b[i]) for i in np.random.default_rng(0).integers(0, len(a), (200, len(a)))]; o[str(kk)] = dict(measured=np.median(a) / np.median(b), err=float(np.std(B)), fixed_camera=np.sinc(kk * np.median(L) / 2 / np.pi))
        out[f'{k} transfer along over across the diurnal direction'] = dict(n_stars=len(L), trail_if_not_tracked_px=np.median(L), direction_deg=np.degrees(np.arctan2(np.median(S['vy']), np.median(S['vx']))), at_k=o); print(k, len(L), {a: {b: round(float(c_), 3) for b, c_ in d.items()} for a, d in o.items()}, flush=True)
        for ch in 'GRB': S = stars24(k, ch, lo=70); p, e, m = elongation_field(S); out[f'{k} {ch} elongation common to the frame'] = dict(var_x_minus_var_y_px2=p[0], two_cov_px2=p[1], err=e[0], size_px2=np.hypot(*p), direction_deg=np.degrees(np.arctan2(p[1], p[0])) / 2 % 180, mean_variance_px2=np.median(m), mean_variance_by_peak_value={f'{lo}-{hi}': np.median(m[(S['pk'] >= lo) & (S['pk'] < hi)]) for lo, hi in ((70, 120), (120, 170), (170, 225))}); print('  ', ch, 'elongation %.3f +- %.3f px^2 along %.0f deg, mean variance %.2f' % (np.hypot(*p), e[0], np.degrees(np.arctan2(p[1], p[0])) / 2 % 180, np.median(m)), flush=True)
    out['expected_from_the_wiggle_over_the_whole_exposure'] = {'6194': '0.084 px^2 along 88 deg', '4861': '0.036 px^2 along 33 deg'}; return out


# ------------------------------------------------------------------ satellite trail; air
def stage_sat():
    out = {}; g = np.ascontiguousarray(plane('1dx', 'Y')[:2230]); s = g - sep.Background(g, bw=48, bh=48).back(); f = lambda x, a, c, w, b: a * np.exp(-.5 * ((x - c) / w) ** 2) + b; rng = np.random.default_rng(0)
    for n, p0, p1 in (('COSMOS 676', (730.4, 536.), (986.2, 504.4)), ('SL-14 R/B', (148.1, 689.4), (332.5, 691.6))):
        p0, p1 = np.array(p0), np.array(p1); L = np.hypot(*(p1 - p0)); t = (p1 - p0) / L; m = np.array([-t[1], t[0]]); a, q = np.arange(6, L - 6), np.arange(-11, 11.01, .5); I = map_coordinates(s, [p0[1] + a[:, None] * t[1] + q * m[1], p0[0] + a[:, None] * t[0] + q * m[0]], order=1); I = I - np.median(I[:, abs(q) > 6], 1)[:, None]; I = np.where(cv2.dilate((abs(I) > 4 * 1.48 * np.median(abs(I))).astype(np.uint8), np.ones((5, 5))) > 0, np.nan, I); r = curve_fit(f, q, np.nanmean(I, 0), [.02, 0, 1.3, 0])[0]; B = []
        for _ in range(100):
            try: B.append(abs(curve_fit(f, q, np.nanmean(np.concatenate([I[k * 10:k * 10 + 10] for k in rng.integers(0, len(I) // 10, len(I) // 10)]), 0), r)[0][2]))
            except Exception: pass
        out[n] = dict(sigma_across_px=abs(r[2]), err=float(np.std(B)), peak_over_pixel_noise=r[0] / (1.48 * np.median(abs(s[400:800, 300:1000])))); print(n, out[n])
    S = sample('1dx', 'Y', mhi=12.3, pkmax=235); S = pick(S, (S['x'] < 2200) & (S['y'] < 1500)); vy = np.median(S['vy'])
    for lo, hi in ((115, 160), (160, 180), (180, 205), (205, 235)):
        Q = pick(S, (S['pk'] >= lo) & (S['pk'] < hi)); w = weights(Q); F = SF(Q, 0., .9); r = np.real((w * F).sum()) / np.sinc(.9 * vy / 2 / np.pi); v = np.sqrt(-2 * np.log(r)) / .9; out[f'stars, peak value {lo}-{hi}'] = dict(n_stars=len(w), sigma_y_without_trail_px=v, err=np.sqrt((w ** 2 * abs(F - (w * F).sum()) ** 2).sum() / 2) / np.sinc(.9 * vy / 2 / np.pi) / r / .81 / v); print(lo, hi, out[f'stars, peak value {lo}-{hi}'])
    return out


def stage_air():
    P, T = 970., 261.; n1 = 2.926e-4 * P / 1013.25 * 273.15 / T; dn = n1 / T; D = .085 / 1.2; lam = .55e-6; fw, fs = 5184 * 17.2 / 206265, 1258 * 17.1 / 206265; out = dict(aperture_mm=D * 1e3, dn_dT_per_K=-dn, common_path_m={'1dx, 24.8 deg wide': D / fw, 'spiral crop, 6 deg wide': D / fs})
    out['plume_at_the_lens'] = {f'{a} arcsec': dict(path_times_horizontal_gradient_K=a / 206265 / dn, difference_across_the_aperture_K={f'{L} m path': a / 206265 / dn * D / L for L in (.05, .16, .3, .68)}) for a in (21, 28)}
    def fwhm_short(r0): f = np.linspace(0, D / lam, 5000); x = f * lam / D; M = 2 / np.pi * (np.arccos(x) - x * np.sqrt(1 - x * x)) * np.exp(-3.44 * (lam * f / r0) ** (5 / 3) * (1 - x ** (1 / 3))); th = np.linspace(0, 120, 1200) / 206265; I = np.array([np.trapezoid(M * f * j0(2 * np.pi * f * t), f) for t in th]); I /= I[0]; i = np.where(I < .5)[0][0]; return 2 * np.interp(.5, [I[i], I[i - 1]], [th[i], th[i - 1]]) * 206265
    out['turbulence'] = {}
    for k, s in (('1dx', 14.), ('spiral', 20.)): r0 = D / ((s / 206265) ** 2 / (.17 * (lam / D) ** 2)) ** .6; out['turbulence'][f'{k}: rms {s:.0f} arcsec'] = dict(r0_on_the_line_of_sight_mm=r0 * 1e3, seeing_fwhm_arcsec=.976 * lam / r0 * 206265, zenith_seeing_arcsec_at_airmass_7=.976 * lam / (r0 * 7 ** .6) * 206265, instantaneous_image_fwhm_arcsec=fwhm_short(r0), streak_profile_fwhm_arcsec={'1dx': 1.9 * 17.2, 'spiral': 2.6 * 16.9}[k])
    out['one_axis_motion_arcsec_rms_for_zenith_seeing_1_2_4_arcsec_at_airmass_7'] = [float(np.sqrt(.17 * (lam / D) ** 2 * (D / (.976 * lam / (q / 206265) * 7 ** -.6)) ** (5 / 3)) * 206265) for q in (1., 2., 4.)]; print(json.dumps(clean(out), indent=1)); return out


# ------------------------------------------------------------------ bookkeeping
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float('%.4g' % o)
    return o


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}; d.setdefault('task', 'X1: adversarial check of the claim that the stars of 1dx and spiral carry the shake of the meteor streaks'); d['script'] = 'attack_stars.py'; d['conventions'] = 'pixels 0-based, x right, y down; h, v = picture-horizontal, -vertical; widths are gaussian sigma in px; A = sine amplitude, rms = A/sqrt(2); start/end = first/last moment of the exposure; chi2 values are nominal'
    if key == 'report': d.update(val)
    else: d.setdefault('measurements', {})[key] = clean(val)
    json.dump(d, open(OUT, 'w'), indent=1)


def stage_report():
    """verdicts; every number is taken from the measurements stored by the other stages"""
    m = json.load(open(OUT))['measurements']; w, n, p, k, c, g, W, A = [m[q] for q in ('widths', 'null', 'pair', 'streak', 'mimic', 'ground', 'wide', 'air')]; G = p['G srgb']; V = ('G srgb', 'R srgb', 'B srgb', 'G raw'); rng = lambda q: '%.0f-%.0f' % (min(q), max(q)); wd = lambda q: '%.2f x %.2f -> %.2f x %.2f' % tuple(w[q][a] for a in ('start_h', 'start_v', 'end_h', 'end_v'))
    grow = lambda q, a='h': (w[q]['end_' + a] ** 2 - w[q]['start_' + a] ** 2, 2 * float(np.hypot(w[q]['end_' + a] * w[q]['err'][2 + (a == 'v')], w[q]['start_' + a] * w[q]['err'][a == 'v']))); parts = [q for q in w if q.startswith('1dx x') or 'axis' in q]; lo, hi = [grow(q) for q in w if 'altitude 5' in q or 'altitude 13' in q]; ratio = lo[0] / hi[0]; eratio = ratio * float(np.hypot(lo[1] / lo[0], hi[1] / hi[0])); bright = [grow(q)[0] for q in w if 'peak' in q]
    st = {q: v for q, v in c.items() if q.startswith('static')}; sg = lambda q: '%.2f+-%.2f' % (g[q]['horizontal_minus_vertical_px2'], g[q]['err']); s0, s1 = [np.array(list(g['synthetic'][q].values())) for q in ('equal blur in x and y', 'with the shake of the stars (0.6/1.08/1.63 px)')]; T0 = [v['exposure_from_vertical_projection_s'] for v in st.values()]; on = p['on_off_1dx_streak_amplitude']; os_ = p['on_off_spiral_streak_amplitude']; dr = p['slow_drift_instead_of_shake']; vh = n['vertical_over_horizontal_change_of_variance_1dx']; tk = k['transfer_at_k_1p2_1p4_1p6_1p8']; q6, q4 = [W[f'{a} transfer along over across the diurnal direction']['at_k']['1.6'] for a in ('6194', '4861')]
    D = lambda claim, verdict, value, evidence: dict(claim=claim, verdict=verdict, right_value=value, evidence=evidence)
    verdicts = [
        D('stars of 1dx and spiral show an extra horizontal displacement of about the size of the streak wiggle', 'confirmed', f"1dx {G['rms_1dx_arcsec']:.1f} arcsec rms (variants {rng([k['1dx']['extra_rms_horizontal_arcsec']] + [p[v]['rms_1dx_arcsec'] for v in V])}) against {k['1dx']['wiggle_rms_arcsec']:.1f} for my own wiggle; spiral {G['rms_spiral_arcsec']:.1f} ({rng([k['spiral']['extra_rms_horizontal_arcsec']] + [p[v]['rms_spiral_arcsec'] for v in V])}) against {k['spiral']['wiggle_rms_arcsec']:.1f}", f"pair test with the lens image completely free: chi2 {p['chi2_static_image_in_both']:.0f} without shake, {p['chi2_sine_3_bins']:.0f} with it, for {p['numbers_fitted']} numbers. Star image / (trail x streak profile): horizontal extra variance {k['1dx']['extra_variance_horizontal_px2'][0]:.2f}+-{k['1dx']['extra_variance_horizontal_px2'][1]:.2f} and {k['spiral']['extra_variance_horizontal_px2'][0]:.2f}+-{k['spiral']['extra_variance_horizontal_px2'][1]:.2f} px^2"),
        D('1dx star image 0.96 x 0.98 px at the start, 1.44 x 0.97 px at the end (horizontal x vertical sigma)', 'confirmed', wd('1dx G') + ' px', f"own gradient method, {w['1dx G']['n_stars']} stars; red {wd('1dx R')}, blue {wd('1dx B')}, values not linearised {wd('1dx G, values not linearised')}"),
        D('spiral star image 1.85 x 1.00 px at the start, 1.49 x 1.05 px at the end', 'confirmed', wd('spiral G') + ' px', f"{w['spiral G']['n_stars']} stars; red {wd('spiral R')}, blue {wd('spiral B')}"),
        D('no lens fault can do this', 'confirmed', f"null test (any static image gives 0): horizontal 1dx {n['1dx G']['angle_165']['im']:+.1f}+-{n['1dx G']['angle_165']['err']:.1f}, spiral {n['spiral G']['angle_165']['im']:+.1f}+-{n['spiral G']['angle_165']['err']:.1f}; vertical 1dx {n['1dx G']['angle_90']['im']:+.1f}+-{n['1dx G']['angle_90']['err']:.1f} (all x 0.001)", f"opposite sign on the same pixels of the same lens 33 s apart. {len(st)} synthetic pictures with static faults (round, coma growing outwards, coma of a decentred lens in 3 directions, defocus, astigmatism; 2 wrong tone curves, clarity, sharpening, JPEG) give at most {max(abs(v['null_im_165']) for v in st.values()):.1f} and an end-minus-start width of at most {max(abs(v['end_h'] - v['start_h']) for v in st.values()):.2f} px"),
        D('slow clock: 1dx 0.4, 1.1, 1.4 px; spiral 1.7, 1.9, 1.2 px at 0-2, 2-4, 4-6 s', 'confirmed (last 1dx value 0.2 px higher)', f"1dx {', '.join('%.1f+-%.1f' % q for q in zip(G['A_1dx_px'], p['bootstrap_err_A_px'][:3]))} px; spiral {', '.join('%.2f+-%.2f' % q for q in zip(G['A_spiral_px'], p['bootstrap_err_A_px'][3:]))} px", 'pair test, errors from a bootstrap over the stars; on two synthetic pictures the method returns the true amplitudes within %.2f px' % max(max(abs(a - b) for a, b in zip(v['true_px'], v['found_px'])) for q, v in c.items() if q.startswith('pair'))),
        D('duration: 1dx 35-65 %, spiral 80 % of the exposure at the streak amplitude', 'confirmed for 1dx; spiral 80-90 %', '1dx 35-65 % (later part); spiral 80-90 % (from the start)', 'chi2 1dx ' + ', '.join(f"{q} {v['chi2']:.0f}" for q, v in on.items()) + '; spiral ' + ', '.join(f"{q} {v['chi2']:.0f}" for q, v in os_.items()) + '. If the amplitude is free, 20 % with 2.3 px is only just excluded for 1dx'),
        D('common to the whole field', 'confirmed for strength and time history; phase: cannot tell', f"growth of the horizontal variance during the 1dx exposure {min(grow(q)[0] for q in parts):.2f}-{max(grow(q)[0] for q in parts):.2f} px^2 in {len(parts)} parts of the field (typical error 0.15)", 'a star image is a time average: it cannot show whether two stars moved in step. The D / field-angle argument (0.16 m) therefore does not follow from the star images'),
        D('equally strong at 5.5 and 13 deg altitude (ratio 0.89+-0.14)', 'confirmed', f"ratio {ratio:.2f}+-{eratio:.2f}; proportionality to airmass would give 2.2", 'own widths in altitude bands, altitudes from the plate solution, site and corrected time'),
        D('independent of brightness, tone curve and colour channel', 'confirmed', f"growth of the variance {min(bright):.2f}-{max(bright):.2f} px^2 in four brightness classes; R, G, B {grow('1dx R')[0]:.2f}, {grow('1dx G')[0]:.2f}, {grow('1dx B')[0]:.2f} px^2", 'further tone, clarity, sharpening, blur or 4:2:0 JPEG steps on the real 1dx picture change both widths alike and never give the spiral shape (stage process)'),
        D('direction of the shake: 1dx +5+-3, spiral 0+-4 deg below picture-horizontal', '1dx confirmed, spiral corrected', '1dx %+.0f+-%.0f, spiral %+.0f+-%.0f deg' % (p['direction_deg_below_picture_horizontal']['1dx'], p['direction_deg_below_picture_horizontal']['err'][0], p['direction_deg_below_picture_horizontal']['spiral'], p['direction_deg_below_picture_horizontal']['err'][1]), 'pair test with a free direction for each picture; channels give a common 5-12 deg. The true horizontal lies 1-3 deg on the other side of the picture axis'),
        D('the stars show the same oscillation (19-20 Hz) as the streak', 'cannot tell', 'the frequency is not measured by the star images', f"a slow drift with 4 nodes fails (chi2 {dr['nodes_4']['chi2_drift']:.0f} against {dr['nodes_4']['chi2_shake']:.0f}), but a zigzag of +-2-3 px within the exposure (6 nodes, about 0.4 Hz) fits as well as a fast shake ({dr['nodes_6']['chi2_drift']:.0f} against {dr['nodes_6']['chi2_shake']:.0f})"),
        D('new: kind of motion in spiral', 'new result', 'two-peaked: fits a steady sine, not gaussian random jitter (a zigzag drift could also do it)', f"transfer at 1.6 rad/px {tk['spiral']['horizontal'][2]:+.3f}+-{tk['spiral']['err']:.3f} against {c['random horizontal motion, rms as 1.7/1.9/1.2 px sine | s-curve']['transfer_horizontal_k_1p6']:+.3f} for random and {c['horizontal sine 1.7/1.9/1.2 px | s-curve']['transfer_horizontal_k_1p6']:+.3f} for sinusoidal synthetic motion; pair test chi2 {p['chi2_random_gaussian_3_bins']:.0f} random, {p['chi2_sine_3_bins']:.0f} sine"),
        D('blur of foreground edges is inconclusive', 'corrected: the ground shares the horizontal blur', f"skyline of 1dx: horizontal minus vertical blur variance {sg('skyline, mean of RGB')} (RGB), {sg('skyline, G')} (G), {sg('skyline, R')} (R) px^2; controls {s0.mean():.2f}+-{s0.std():.2f} with equal blur, {s1.mean():.2f}+-{s1.std():.2f} with the shake of the stars", f"{g['skyline, mean of RGB']['pieces']} pieces of the whole skyline without selection; tower walls sigma {g['towers, mean of RGB']['walls_median_sigma_px']:.2f} px, flat tops {g['towers, mean of RGB']['tops_median_sigma_px']:.2f} px. Weak points: distant mountains alone {sg('skyline, distant mountains only (x 3690-4530), mean of RGB')}, and a third tower with a ruined top shows no difference. Causes beyond the towers are excluded at about 3 sigma"),
        D('turbulence at any height', 'refuted as the cause', f"vertical over horizontal change of variance {vh['value']:.2f}+-{vh['err']:.2f}; turbulence gives about 1", f"the motion would need r0 = {A['turbulence']['1dx: rms 14 arcsec']['r0_on_the_line_of_sight_mm']:.1f} and {A['turbulence']['spiral: rms 20 arcsec']['r0_on_the_line_of_sight_mm']:.1f} mm (zenith seeing {A['turbulence']['1dx: rms 14 arcsec']['zenith_seeing_arcsec_at_airmass_7']:.0f} and {A['turbulence']['spiral: rms 20 arcsec']['zenith_seeing_arcsec_at_airmass_7']:.0f} arcsec) and would smear the instantaneous image to {A['turbulence']['1dx: rms 14 arcsec']['instantaneous_image_fwhm_arcsec']:.0f} and {A['turbulence']['spiral: rms 20 arcsec']['instantaneous_image_fwhm_arcsec']:.0f} arcsec; the streaks are {A['turbulence']['1dx: rms 14 arcsec']['streak_profile_fwhm_arcsec']:.0f} and {A['turbulence']['spiral: rms 20 arcsec']['streak_profile_fwhm_arcsec']:.0f} arcsec wide. Horizontal layers bend light vertically, which is not seen"),
        D('warm plume or heater at the lens', 'not excluded by the star images alone, but needs implausible air', f"path x horizontal temperature gradient of {A['plume_at_the_lens']['21 arcsec']['path_times_horizontal_gradient_K']:.0f} K (1dx) and {A['plume_at_the_lens']['28 arcsec']['path_times_horizontal_gradient_K']:.0f} K (spiral): {A['plume_at_the_lens']['21 arcsec']['difference_across_the_aperture_K']['0.16 m path']:.0f} K across the 71 mm aperture for 0.16 m of path, {A['plume_at_the_lens']['28 arcsec']['difference_across_the_aperture_K']['0.68 m path']:.0f} K for 0.68 m (spiral crop)", 'the difference would have to change sign every 26 ms and be even over the aperture, or the streak would be blurred. A plume is the only air effect that bends light mainly sideways'),
        D('the 24 mm camera followed the sky', 'confirmed', f"star transfer along / across the diurnal direction {q6['measured']:.3f}+-{q6['err']:.3f} (6194) and {q4['measured']:.3f}+-{q4['err']:.3f} (4861); a fixed camera gives {q6['fixed_camera']:.2f} and {q4['fixed_camera']:.2f}", f"the frame centres differ by {W['pointing']['shift_ra_dec_deg'][0]:.1f} deg in right ascension while the sky turned {W['pointing']['sky_turned_deg']:.0f} deg"),
        D('the 24 mm stars cannot decide', 'confirmed', f"elongation along picture-vertical 6194 {W['6194 G elongation common to the frame']['size_px2']:.2f}, 4861 {W['4861 G elongation common to the frame']['size_px2']:.2f} px^2 (G); the wiggle would add 0.084 and 0.036 px^2", f"it depends on colour (B {W['6194 B elongation common to the frame']['size_px2']:.2f}, R {W['6194 R elongation common to the frame']['size_px2']:.2f} in 6194), so a lens or sensor part exists; the image size (variance, G) changes from {W['4861 G elongation common to the frame']['mean_variance_by_peak_value']['70-120']:.1f} to {W['4861 G elongation common to the frame']['mean_variance_by_peak_value']['170-225']:.1f} px^2 with brightness in 4861 alone, far more than the signal"),
        D('exposure 5.85-6.10 s from the star trails (against 6.40+-0.09 s from the satellites)', 'corrected: the star value is biased low', f"readings {n['exposure_s_from_the_vertical_projection']['1dx G']:.2f} (1dx G), {n['exposure_s_from_the_vertical_projection']['1dx R']:.2f} (R), {n['exposure_s_from_the_vertical_projection']['1dx G not linearised']:.2f} s (G not linearised); true value about 6.0-6.3 s", f"synthetic pictures with exactly 6.0 s are read as {min(T0):.2f}-{max(T0):.2f} s because of the tone curve. The nominal 6 s step of the 1/3-stop series is 2^(8/3) = 6.35 s (my inference, not checked for this camera)"),
        D('spiral taken 33 s before 1dx', 'confirmed', f"{p['seconds_from_spiral_to_1dx']['value']:.1f}+-{p['seconds_from_spiral_to_1dx']['err']:.1f} s for the crop position (41, 1357)", f"shift of {p['seconds_from_spiral_to_1dx']['common_stars']} common stars divided by the diurnal rate"),
        D('COSMOS 676 trail 2.6 sigma wider than the stars (possible vertical motion)', 'explained, no vertical motion needed', f"trail {m['sat']['COSMOS 676']['sigma_across_px']:.2f}+-{m['sat']['COSMOS 676']['err']:.2f} px; stars {m['sat']['stars, peak value 205-235']['sigma_y_without_trail_px']:.2f} px when bright, {m['sat']['stars, peak value 115-160']['sigma_y_without_trail_px']:.2f} px when faint", 'faint images are broader in this picture (noise reduction). The same factor turns the 0.99 px of the bright stars in the earlier report into 1.27 px, the width of the trail, whose peak is only as high as the pixel noise')]
    other = ['slow zigzag motion of the camera by 2-3 px within the exposure instead of a fast shake: not excluded by the star images (but still a common horizontal motion of stars and ground)', 'coma of a decentred lens element, the same all over the field: passes the whole-field check, excluded only by the opposite behaviour of the two pictures and by the null test', 'mirror or shutter shock of the same exposure as the driver: disfavoured, because the shake grows during 1dx and does not decay during the first 4 s of spiral; the driver (wind, steps, engine) is unknown', 'plants moving in the wind could blur parts of the skyline sideways; the masonry towers show the same blur', '24 mm pictures: anti-alias filter of the sensor or a tilted lens as the source of the constant vertical elongation', 'tone curve as the source of the disagreement about the exposure time']
    todo = ['the real Lightroom and camera tone curves (only two assumed curves and the inverse sRGB curve were tested)', 'distances of the towers and mountains', 'phase of the motion at different places of the field', 'the crop position of spiral (taken from the earlier round)', 'the static corrugation limits and the frequencies of the streaks']
    for v in verdicts: print('-', v['claim'], '\n    ', v['verdict'], '|', v['right_value'], '\n    ', v['evidence'])
    return dict(verdicts=verdicts, alternatives_not_considered=other, not_checked=todo)


if __name__ == '__main__':
    STAGES = dict(widths=stage_widths, null=stage_null, pair=stage_pair, streak=stage_streak, mimic=stage_mimic, process=stage_process, ground=stage_ground, wide=stage_wide, sat=stage_sat, air=stage_air, report=stage_report); args = sys.argv[1:] or list(STAGES); i = 0
    while i < len(args):
        n = args[i]; i += 1; num = []
        while i < len(args) and args[i].isdigit(): num.append(int(args[i])); i += 1
        t0 = time.time(); r = STAGES[n](tuple(num)) if num else STAGES[n](); save(n, r); print(f'--- {n}: {time.time() - t0:.0f} s', flush=True)
