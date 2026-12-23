#!/usr/bin/env python
"""Ridge extraction, method A: local profile fits, for the four wavy meteor streaks.

Run:  OMP_NUM_THREADS=2 ~/.venvs/astro313/bin/python ridge_A.py            (all images, about 1 min)
      ... ridge_A.py 6194 spiral                                            (only some; the JSON is updated)
Writes ridge_A_<key>.csv, ridge_A_<key>.png and ridge_A_summary.json next to this file. The originals are only read.

Method in short
 1. JPEG values are taken back through the sRGB curve (approximate linear light) and combined to luminance
    (Rec.709 weights); R, G, B are also fitted on their own.
 2. Catalogue stars (Tycho-2, projected with a plate solution) are masked with a capsule of the length of
    the diurnal trail.
 3. A dynamic-programming track of the smoothed strip gives a first ridge. Then, for every 1 px step along
    the axis, only the pixels of that step (independent sets) are fitted with Gaussian + linear background.
 4. Statistical errors come from the fit covariance, scaled with a Monte Carlo test in which the measured
    streak is put on real blank sky of the same image. A floor for demosaicing / sharpening errors, from
    a straight line sent through a mock camera, is added in quadrature.
 5. Pixels are turned into arcsec with the local plate scale. The axis is the weighted straight-line fit
    in pixel coordinates; a quadratic is then removed (coefficients are in the JSON file).
Sign: n = (-u_y, u_x), u = direction of flight, x right, y down.
"""
import sys, os, io, json, time, warnings
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter1d, gaussian_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = "~/atmosphere/twisted-meteor-research/twisted_meteors_images/"
KEYS = ("6194", "4861", "1dx", "spiral")
FILES = {"6194": "IMG_6194.JPG", "4861": "IMG_4861_left_edge_nearly_undetectable.JPG",
         "1dx": "_44P8490-2.jpg", "spiral": "spiral_meteor.jpg"}
LUM = np.array([.2126, .7152, .0722])
# first guess of the axis: point nearer the Geminid radiant, then the far point (full-frame px, 0-based)
ENDS = {"6194": ((3705, 1020.5), (4050, 1007.5)), "4861": ((110, 1603), (46, 1702)),
        "1dx": ((3304, 815), (3297, 1432)), "spiral": ((452.5, 140), (491.5, 660))}
W = {"6194": 5.0, "4861": 6.0, "1dx": 6.5, "spiral": 6.5}            # half window of the profile fit, px
SIG0 = {"6194": .75, "4861": 1.1, "1dx": 1.4, "spiral": 1.4}         # start value of the profile sigma, px
# Noise on the streak exceeds the (noise-reduced) sky noise: var = sky^2 + E m/(m+m0) for a model signal m, tuned so that the
# step-to-step scatter of the ridge equals the quoted error in all brightness bins
EXTRA = {"6194": (1.6e-5, .010), "4861": (8e-6, .004), "1dx": (3.5e-3, .03), "spiral": (9e-4, .02)}
SYS = {"6194": .04, "4861": .12, "1dx": .03, "spiral": .03}          # floor for demosaicing / sharpening residuals, px
def exvar(m, k): return EXTRA[k][0]*m/(m+EXTRA[k][1])
# d ln(measured flux) / d ln(true flux) at the brightness of the streak, from isolated Tycho-2 stars with similar peak values in the same
# image (same sRGB inverse); 4861 has too few stars, the value of the same camera is used
PHOT = {"6194": (1.54, .15), "4861": (1.54, .5), "1dx": (.89, .03), "spiral": (.82, .06)}
TRAIL = {"6194": (1.75, -1.70), "4861": (2.52, -1.10), "1dx": (3.19, -4.11), "spiral": (3.27, -3.96)}  # star trail, px

# ---------------------------------------------------------------- plate solutions
# Own fits to Hipparcos positions: 6194 2188 stars, rms 0.20 px; 4861 2232 stars, 0.30 px (whole 24 mm frame);
# 1dx 416 stars, 0.37/0.55 px, in refracted alt-az; spiral 56 stars, 0.19 px (robust), same lens constants as 1dx.
# rotvec(3), f, cx, cy, k1, k2, (k3, p1, p2). The 24 mm frames map to ICRS, the 85 mm frames to (north, east, up).
CAM = {"6194": [1.4143199097139827, -0.4480796696276408, -0.7154778343092891, 3740.4037032777096, 2703.3479404611376,
                1808.1621950858048, -0.06184397132521211, 0.0774997023283939, -0.024042159822017514,
                -0.00022763826782257676, -0.0004971187677225938],
       "4861": [1.4322380288566572, -0.44757617294300706, -0.5582435983197835, 3741.4689057965948, 2706.923801021901,
                1808.4228922602508, -0.06301131562821757, 0.08475473957242682, -0.03242121956436319,
                -0.00039697650850049047, -0.00018248486999928112],
       "1dx": [-0.04378674641462129, -2.057682560012267, 2.3214688375219112, 11942.19639797756, 2608.695586573706,
               1680.2633505924082, -0.09336275424082109, -0.0803644789812155],
       "spiral": [-0.03859713151592858, -2.0683844752614196, 2.307767102949368, 11942.19639797756, 2571.4127639485646,
                  386.14389296264943, -0.09336275424082109, -0.0803644789812155]}
def _rd(ra, de): r, d = np.radians(ra), np.radians(de); return np.array([np.cos(d)*np.cos(r), np.cos(d)*np.sin(r), np.sin(d)])
def _aa(alt, az): a, z = np.radians(alt), np.radians(az); return np.array([np.cos(a)*np.cos(z), np.cos(a)*np.sin(z), np.sin(a)])
RADIANT = {"6194": _rd(113.5, 32.3), "4861": _rd(113.5, 32.3), "1dx": _aa(59.77, 265.59), "spiral": _aa(60.21, 265.15)}
ZENITH = {"6194": _rd(121.436, 40.725), "4861": _rd(64.420, 40.647), "1dx": np.array([0, 0, 1.]), "spiral": np.array([0, 0, 1.])}
# Tycho-2 stars near the streaks: x, y (px), VT
STARS = {
"6194": [[3675.9,1028.4,9.7],[3684.6,1025.5,10.3],[3695.0,1001.3,10.4],[3698.6,1033.1,8.9],[3698.6,1011.5,9.9],[3710.4,996.9,10.1],
 [3713.3,1038.4,5.7],[3717.7,1011.0,10.4],[3719.7,1034.3,10.1],[3719.2,1016.6,9.2],[3720.5,1027.1,10.5],[3722.7,1017.1,10.6],[3732.7,1008.5,9.3],
 [3743.7,1038.8,8.7],[3757.7,1030.8,8.9],[3759.9,1033.7,10.4],[3767.0,1011.5,8.8],[3771.2,1031.6,10.2],[3774.0,1014.4,9.9],[3782.5,1039.3,10.1],
 [3787.8,1037.8,7.1],[3802.1,1021.9,10.1],[3811.0,998.5,9.4],[3815.8,999.7,10.5],[3826.1,1019.1,9.8],[3831.0,998.1,10.2],[3842.4,1016.7,10.3],
 [3843.6,1035.9,9.2],[3845.2,1001.7,10.5],[3850.4,1035.4,9.8],[3851.8,1023.4,10.1],[3860.5,1027.9,9.2],[3863.8,1026.0,10.6],[3867.6,1023.4,7.3],
 [3875.1,1025.3,10.0],[3877.7,1025.0,10.4],[3879.5,1027.5,10.0],[3890.1,1013.6,10.0],[3892.0,995.8,7.5],[3907.2,1007.1,10.3],[3913.9,1006.8,9.9],
 [3923.7,1012.6,10.3],[3930.6,1010.5,8.6],[3931.7,999.6,10.5],[3942.1,1030.8,10.1],[3944.2,991.1,9.7],[3959.2,992.4,10.5],[3960.1,1010.7,8.9],
 [3974.4,1019.3,9.3],[3974.8,1001.1,10.2],[3984.7,1006.5,10.5],[3985.6,1024.8,8.7],[3991.1,992.2,10.2],[3996.3,996.1,10.2],[4004.3,999.4,9.4],
 [4009.0,1025.3,10.0],[4013.4,1005.3,9.8],[4027.2,1034.5,8.0],[4032.7,1027.7,9.4],[4037.6,1013.8,8.9],[4037.9,1017.8,9.9],[4049.1,1008.8,10.1],
 [4050.3,1009.5,10.4],[4076.1,1034.9,10.0],[4079.2,1010.7,10.3]],
"4861": [[154.4,1572.3,9.6],[123.2,1554.9,9.0],[124.2,1555.8,9.9],[148.5,1586.2,9.1],[116.4,1575.4,8.5],[103.4,1587.5,6.7],[114.3,1616.4,10.1],
 [90.7,1602.5,9.3],[88.3,1640.9,7.8],[86.7,1643.9,9.6],[62.4,1650.6,8.8],[64.6,1661.2,10.2],[65.2,1664.2,9.6],[69.5,1670.7,10.2],[64.8,1705.4,9.6],
 [58.4,1707.8,9.7],[23.3,1694.0,9.6],[31.7,1737.0,8.3],[3.2,1733.1,10.2]],
"1dx": [[3287.6,804.7,12.1],[3327.6,825.7,10.1],[3296.7,834.7,8.8],[3320.9,852.7,11.5],[3285.3,925.6,10.8],[3318.6,1038.5,10.9],[3272.3,1102.5,12.0],
 [3304.1,1107.8,10.9],[3302.2,1118.6,11.6],[3321.1,1122.2,9.1],[3313.3,1154.6,10.1],[3308.3,1168.9,11.0],[3292.9,1239.0,11.7],[3316.7,1260.9,8.8],
 [3294.0,1268.2,11.6],[3311.0,1284.5,11.8],[3317.1,1290.9,10.8],[3307.1,1337.5,11.1],[3323.6,1342.0,10.0],[3273.7,1359.4,9.2],[3309.8,1378.5,10.1],
 [3276.4,1401.2,11.0],[3275.4,1415.7,10.3],[3301.5,1420.0,10.8],[3283.0,1427.6,8.1]],
"spiral": [[461.5,82.9,7.5],[455.7,195.6,9.4],[486.1,266.0,11.2],[478.4,269.9,10.4],[464.3,346.4,10.7],[491.3,361.0,10.9],[496.3,400.2,11.3],
 [503.1,435.1,9.7],[463.1,516.1,9.6],[469.4,521.7,10.9],[471.3,536.7,10.7],[485.5,536.2,11.3],[488.5,624.9,11.3],[464.8,641.0,7.5],[476.3,649.8,11.0],
 [504.6,674.5,9.4],[504.2,698.1,9.8],[497.4,711.7,9.3]]}
def star_radius(k, V):
    if k in ("6194", "4861"): return 1.6 if V > 9.9 else 2.2 if V > 8.9 else 3.0 if V > 7.9 else 4.5
    return 2.2 if V > 11.2 else 3.0 if V > 10.3 else 4.0 if V > 9 else 6.0
def unproject(k, xy):
    P = np.array(CAM[k]); xy = np.atleast_2d(xy).astype(float); xd = (xy-P[4:6])/P[3]; x = xd.copy()
    k3, p1, p2 = (P[8], P[9], P[10]) if len(P) > 8 else (0, 0, 0)
    for _ in range(40):
        r2 = (x**2).sum(1); g = 1+P[6]*r2+P[7]*r2**2+k3*r2**3
        t = np.c_[2*p1*x[:, 0]*x[:, 1]+p2*(r2+2*x[:, 0]**2), p1*(r2+2*x[:, 1]**2)+2*p2*x[:, 0]*x[:, 1]]; x = (xd-t)/g[:, None]
    v = np.c_[x, np.ones(len(x))]; v /= np.linalg.norm(v, axis=1)[:, None]; v = Ro.from_rotvec(P[:3]).inv().apply(v)
    return v if len(P) > 8 else v*[1, -1, 1]
def project(k, v):
    P = np.array(CAM[k]); v = np.atleast_2d(v); v = v if len(P) > 8 else v*[1, -1, 1]
    c = Ro.from_rotvec(P[:3]).apply(v); x, y = c[:, 0]/c[:, 2], c[:, 1]/c[:, 2]; r2 = x*x+y*y
    k3, p1, p2 = (P[8], P[9], P[10]) if len(P) > 8 else (0, 0, 0); g = 1+P[6]*r2+P[7]*r2**2+k3*r2**3
    return np.c_[P[4]+P[3]*(x*g+2*p1*x*y+p2*(r2+2*x*x)), P[5]+P[3]*(y*g+p1*(r2+2*y*y)+2*p2*x*y)]

# ---------------------------------------------------------------- image access and profile fits
_raw = {}
def rawimg(k):
    if k not in _raw: _raw[k] = np.asarray(Image.open(IMG+FILES[k]).convert("RGB"))
    return _raw[k]
def curve(raw, mode):
    a = raw.astype(float)/255.; lin = np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)
    if mode == "lin": return lin
    if mode == "gamma": return a                                   # no correction at all
    if mode == "shoulder": return -np.log(1-.95*lin)/.95           # sRGB inverse plus an undone highlight roll-off
    raise ValueError(mode)
def planes(raw, mode="lin"):
    v = curve(raw, mode); return dict(L=v@(LUM if mode != "gamma" else np.array([.299, .587, .114])), R=v[..., 0], G=v[..., 1], B=v[..., 2])
class Frame:
    """pixels around the streak with coordinates s (along) and t (across) in px"""
    def __init__(f, k, p0, p1, raw=None, ext=130, T=60):
        f.k = k; raw = rawimg(k) if raw is None else raw; f.H, f.Wd = raw.shape[:2]; a, b = np.array(p0, float), np.array(p1, float)
        f.p0 = a; f.L = np.hypot(*(b-a)); f.u = (b-a)/f.L; f.n = np.array([-f.u[1], f.u[0]])
        lo = np.maximum(np.floor(np.minimum(a, b)-ext-T).astype(int), 0); hi = np.minimum(np.ceil(np.maximum(a, b)+ext+T).astype(int), [f.Wd-1, f.H-1])
        f.lo = lo; f.raw = raw[lo[1]:hi[1]+1, lo[0]:hi[0]+1]; f.Y, f.X = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
        f.S = (f.X-a[0])*f.u[0]+(f.Y-a[1])*f.u[1]; f.T = (f.X-a[0])*f.n[0]+(f.Y-a[1])*f.n[1]
    def pix(f, s, t): s, t = np.asarray(s, float), np.asarray(t, float); return f.p0[0]+s*f.u[0]+t*f.n[0], f.p0[1]+s*f.u[1]+t*f.n[1]
def starmask(f):
    m = np.zeros(f.S.shape, bool); tv = np.array(TRAIL[f.k]); L = np.hypot(*tv); e = tv/L
    for x, y, V in STARS[f.k]:
        r = star_radius(f.k, V); g = (abs(f.X-x) < r+8) & (abs(f.Y-y) < r+8)
        if g.any():
            dx, dy = f.X[g]-x, f.Y[g]-y; al = np.clip(dx*e[0]+dy*e[1], -L/2, L/2); m[g] |= np.hypot(dx-al*e[0], dy-al*e[1]) < r
    return m
def stepsets(f, Sg, tmax=16.):
    m = (abs(f.T) < tmax) & (f.S > Sg[0]-.5) & (f.S <= Sg[-1]+.5); iy, ix = np.where(m); i = np.round(f.S[m]-Sg[0]).astype(int)
    g = (i >= 0) & (i < len(Sg)); iy, ix, i = iy[g], ix[g], i[g]; o = np.argsort(i, kind="stable"); iy, ix, i = iy[o], ix[o], i[o]
    cnt = np.bincount(i, minlength=len(Sg)); st = np.r_[0, np.cumsum(cnt)[:-1]]; col = np.arange(len(i))-st[i]
    IY = np.zeros((len(Sg), cnt.max()), int); IX = IY.copy(); OK = np.zeros(IY.shape, bool); IY[i, col] = iy; IX[i, col] = ix; OK[i, col] = True
    return IY, IX, OK
def gnfit(t, ds, y, ok, c0, m0, sig0, sbg, k, Wd, sprior=.12, cmax=2.5):
    """vectorised weighted Gauss-Newton fit of A exp(-(t-c-m ds)^2/2 sig^2) + B0 + B1 (t-c0) at every step; weak prior on sig and B1"""
    N = len(t); d0 = t-c0[:, None]-m0[:, None]*ds; w0 = ok & (abs(d0) < Wd) & np.isfinite(y); yy = np.where(w0, y, 0.)
    c = np.zeros(N); sg = sig0.copy(); far = w0 & (abs(d0) > 2.6*sig0[:, None])
    B0 = np.array([np.median(yy[i][far[i]]) if far[i].sum() > 2 else np.median(yy[i][w0[i]]) if w0[i].any() else 0. for i in range(N)]); B1 = np.zeros(N)
    G = np.exp(-.5*(d0/sg[:, None])**2); A = np.sum(w0*G*(yy-B0[:, None]), 1)/np.maximum(np.sum(w0*G*G, 1), 1e-9); s1 = .3*np.median(sbg); idx = np.arange(5)
    for it in range(25):
        z = (d0-c[:, None])/sg[:, None]; G = np.exp(-.5*z*z); mod = np.maximum(A, 0)[:, None]*G; wt = w0/(sbg[:, None]**2+exvar(mod, k))
        r = yy-(A[:, None]*G+B0[:, None]+B1[:, None]*d0)
        J = np.stack([G, A[:, None]*G*z/sg[:, None], A[:, None]*G*z*z/sg[:, None], np.ones_like(G), d0], -1); JT = J*wt[..., None]
        M = np.einsum("nki,nkj->nij", JT, J); g = np.einsum("nki,nk->ni", JT, r); ps = 1/(sprior*sig0)**2; M[:, 2, 2] += ps; g[:, 2] += ps*(sig0-sg)
        M[:, 4, 4] += 1/s1**2; g[:, 4] -= B1/s1**2; Md = M.copy(); Md[:, idx, idx] *= 1+(.3 if it < 4 else .01); Md[:, idx, idx] += 1e-12
        dp = np.linalg.solve(Md, g[..., None])[..., 0]
        A = A+dp[:, 0]; c = np.clip(c+np.clip(dp[:, 1], -.6, .6), -cmax, cmax); sg = np.clip(sg+np.clip(dp[:, 2], -.3, .3), .35, 4.); B0 = B0+dp[:, 3]; B1 = B1+dp[:, 4]
    Mi = np.linalg.pinv(M); err = np.sqrt(np.maximum(np.einsum("nii->ni", Mi), 0)); q = np.sqrt(2*np.pi); gF = q*np.stack([sg, A], -1)
    C = Mi[:, [[0, 0], [2, 2]], [[0, 2], [0, 2]]]; core = abs(t-c0[:, None]) < 1.5*sig0[:, None]
    return dict(c=c0+c, dc=c, ec=err[:, 1], A=A, eA=err[:, 0], sig=sg, esig=err[:, 2], B0=B0, F=q*A*sg,
                eF=np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", gF, C, gF), 0)), res=np.where(w0, r, np.nan), mod=mod)
def track(f, Y, Sg, mask, sig, hs=3.0, tw=4.5, lam=6.0, dt=.25):
    """coarse ridge: dynamic programming on the rectified, matched-filtered strip"""
    tt = np.arange(-tw-6, tw+6+dt/2, dt); SS, TT = np.meshgrid(Sg, tt, indexing="ij"); x, y = f.pix(SS, TT)
    M = map_coordinates(np.where(mask, np.nan, Y), [y-f.lo[1], x-f.lo[0]], order=1, cval=np.nan); bad = ~np.isfinite(M)
    med = np.nanmedian(M, axis=1); med = np.where(np.isfinite(med), med, np.nanmedian(M)); M = np.where(bad, 0, M-med[:, None])
    q = gaussian_filter(M, [hs, sig/dt], mode="nearest")/np.maximum(gaussian_filter((~bad).astype(float), [hs, sig/dt], mode="nearest"), .15)
    q -= np.median(q); q /= 1.4826*np.median(abs(q)); keep = abs(tt) <= tw; q = np.minimum(q[:, keep], 12.); tk = tt[keep]; n, m = q.shape
    cost = np.full((n, m), -1e9); bk = np.zeros((n, m), int); cost[0] = q[0]
    for i in range(1, n):
        best = np.full(m, -1e9); arg = np.zeros(m, int)
        for j in range(-3, 4):
            c = np.full(m, -1e9)
            if j >= 0: c[j:] = cost[i-1][:m-j]
            else: c[:j] = cost[i-1][-j:]
            c = c-lam*(j*dt)**2; g = c > best; best[g] = c[g]; arg[g] = np.arange(m)[g]-j
        cost[i] = best+q[i]; bk[i] = arg
    p = np.zeros(n, int); p[-1] = cost[-1].argmax()
    for i in range(n-1, 0, -1): p[i-1] = bk[i][p[i]]
    return tk[p]
def ksmooth(x, v, w, sg):
    ok = np.isfinite(v) & (w > 0); K = np.exp(-.5*((x[:, None]-x[ok][None])/sg)**2)*w[ok][None]; n = K.sum(1)
    return np.where(n > 1e-6*w[ok].max(), (K@v[ok])/np.maximum(n, 1e-30), np.nan)
def local_noise(f, Y, mask, Sg, c0, Wd, win=12):
    m = (~mask) & (f.S > Sg[0]-win) & (f.S < Sg[-1]+win); s, t, y = f.S[m], f.T[m], Y[m]; d = t-np.interp(s, Sg, c0); g = (abs(d) > Wd+.5) & (abs(d) < Wd+14)
    s, y = s[g], y[g]; o = np.argsort(s); s, y = s[o], y[o]; out = np.zeros(len(Sg))
    for i in range(len(Sg)): v = y[slice(*np.searchsorted(s, [Sg[i]-win, Sg[i]+win]))]; out[i] = 1.4826*np.median(abs(v-np.median(v)))
    return np.maximum(gaussian_filter1d(out, 6), 1e-6)
def extract(f, pl, mask, Sg, c0, chans="LRGB", sig0=None, sets=None, sbg=None, Wd=None):
    k = f.k; Wd = W[k] if Wd is None else Wd; IY, IX, OK = stepsets(f, Sg) if sets is None else sets; t = f.T[IY, IX]; ds = f.S[IY, IX]-Sg[:, None]; ok = OK & ~mask[IY, IX]; m0 = np.gradient(c0); out = {}
    for ch in chans:
        s0 = np.full(len(Sg), SIG0[k]) if sig0 is None else sig0[ch]; sb = local_noise(f, pl[ch], mask, Sg, c0, Wd) if sbg is None else sbg[ch]
        r = gnfit(t, ds, pl[ch][IY, IX], ok, c0, m0, s0, sb, k, Wd); near = OK & (abs(t-c0[:, None]) < 1.5*s0[:, None]); r["sbg"] = sb
        r["frac"] = (ok & near).sum(1)/np.maximum(near.sum(1), 1); out[ch] = r
    return out
def good(r, sn=3.): return np.isfinite(r["c"]) & (r["A"] > sn*np.maximum(r["eA"], 1e-12)) & (abs(r["dc"]) < 2.3) & (r["frac"] > .7) & (r["ec"] < 1.5)
def fit_streak(k, mode="lin", raw=None, mask_stars=True, ext=100):
    """iterate track -> local fits -> straight axis; returns frame, planes, mask, step grid, smooth ridge prior"""
    a, b = ENDS[k]
    for it in range(4):
        f = Frame(k, a, b, raw=raw); pl = planes(f.raw, mode); mask = starmask(f) if mask_stars else np.zeros(f.S.shape, bool)
        Sg = np.arange(-ext, np.ceil(f.L)+ext+1.); x, y = f.pix(Sg, 0*Sg); Sg = Sg[(x > 8) & (y > 8) & (x < f.Wd-9) & (y < f.H-9)]
        c0 = gaussian_filter1d(track(f, pl["L"], Sg, mask, SIG0[k]), 2.0); inn = (Sg > 0) & (Sg < f.L)
        for j in range(2):
            r = extract(f, pl, mask, Sg, c0, "L")["L"]; v = np.where(good(r) & inn, r["c"], np.nan)
            med = np.array([np.nanmedian(v[max(0, i-3):i+4]) if np.isfinite(v[max(0, i-3):i+4]).sum() > 2 else np.nan for i in range(len(v))]); v = np.where(abs(v-med) < 1.2, v, np.nan)
            cs = ksmooth(Sg, v, np.where(np.isfinite(v), 1/(r["ec"]**2+.1**2), 0), 1.8); near = np.array([np.isfinite(v[max(0, i-5):i+6]).sum() for i in range(len(v))]) >= 3
            c0 = gaussian_filter1d(np.where(near & np.isfinite(cs), cs, c0), 1.0)
        g = np.isfinite(v); p = np.polyfit(Sg[g], v[g], 1, w=1/np.sqrt(r["ec"][g]**2+.3**2)); d0, d1 = np.polyval(p, 0), np.polyval(p, f.L)
        if it > 0 and max(abs(d0), abs(d1)) < .01: break
        a, b = np.array(f.pix(0, d0)), np.array(f.pix(f.L, d1))
    return f, pl, mask, Sg, c0

# ---------------------------------------------------------------- error calibration
def smooth_model(f, r, Sg, g):
    out = {}
    for ch in r:
        q = r[ch]; w = np.where(g, 1/(q["eA"]**2+(.05*abs(q["A"])+1e-4)**2), 0); A = ksmooth(Sg, np.where(g, q["A"], np.nan), w, 4)
        s = ksmooth(Sg, np.where(g, q["sig"], np.nan), np.where(g, 1/(q["esig"]**2+.05**2), 0), 8); out[ch] = (np.maximum(np.nan_to_num(A), 0), np.where(np.isfinite(s), s, SIG0[f.k]))
    return out
def mc_errors(f, pl, mask, Sg, c0, r, vis, ntr=14, seed=3):
    """measured streak model put on blank sky of the same image: returns k_err (true scatter / formal error) and error autocorrelation"""
    rng = np.random.default_rng(seed); g = good(r["L"]) & vis; sm = smooth_model(f, r, Sg, g); ci = np.interp(f.S, Sg, c0); sets = stepsets(f, Sg)
    offs = np.r_[-46:-15, 16:47]; roll = lambda a, x, y: np.roll(a, (-y, -x), axis=(0, 1)); Z = {c: [] for c in r}; sims_c = []
    for d0 in rng.choice(offs, ntr, replace=False):
        al = int(rng.integers(-6, 7)); dx, dy = (int(round(v)) for v in d0*f.n+al*f.u); d1 = rng.choice(offs); ex, ey = (int(round(v)) for v in d1*f.n)
        m2 = roll(mask, dx, dy) | (abs(roll(f.T-ci, dx, dy)) < W[f.k]+1.5) & (f.S > Sg[vis][0]-20) & (f.S < Sg[vis][-1]+20); sims = {}
        for ch in r:
            A, s = sm[ch]; mod = np.interp(f.S, Sg, A)*np.exp(-.5*((f.T-ci)/np.interp(f.S, Sg, s))**2); nz = roll(pl[ch], ex, ey); nz = nz-np.median(nz)
            sims[ch] = roll(pl[ch], dx, dy)+mod+np.sqrt(exvar(mod, f.k))*np.clip(nz/(1.4826*np.median(abs(nz))), -4, 4)
        q = extract(f, sims, m2, Sg, c0, "".join(r), sig0={c: sm[c][1] for c in r}, sets=sets)
        for ch in r: Z[ch].append(np.where(good(q[ch]) & vis, (q[ch]["c"]-c0)/q[ch]["ec"], np.nan))
        sims_c.append(np.where(good(q["L"]) & vis, q["L"]["c"]-c0, np.nan))
    kerr = {c: float(1.4826*np.nanmedian(abs(np.array(Z[c])))) for c in r}; z = np.clip(np.array(Z["L"]), -5, 5)
    acf = [float(np.nanmean(z[:, :-l]*z[:, l:])/np.nanmean(z*z)) for l in (1, 2, 3, 4)]
    return kerr, acf, np.array(sims_c), sm
def mock_camera(f, sm, bg, sopt, demosaic, sharpen, ridge=lambda s: 0*s, sub=5, phase=(0, 0)):
    """straight (or given) line -> optics -> RGGB mosaic -> demosaic -> unsharp mask -> sRGB -> JPEG"""
    import cv2
    Sg = f.Sg; h, w = f.S.shape; off = (np.arange(sub)+.5)/sub-.5; base = np.zeros((h, w))
    for ox in off:
        for oy in off: S_ = f.S+ox*f.u[0]+oy*f.u[1]; base += np.exp(-.5*((f.T+ox*f.n[0]+oy*f.n[1]-ridge(S_))/sopt)**2)
    lin = np.stack([bg[c]+np.interp(f.S, Sg, sm[c][0])*base/sub**2 for c in "RGB"], -1); oy, ox = int((f.lo[1]+phase[1]) % 2), int((f.lo[0]+phase[0]) % 2)
    m = np.pad(lin, ((oy, 0), (ox, 0), (0, 0)), mode="symmetric"); yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
    cfa = np.where((yy % 2 == 0) & (xx % 2 == 0), m[..., 0], np.where((yy % 2 == 1) & (xx % 2 == 1), m[..., 2], m[..., 1]))
    if demosaic == "EA": rgb = (cv2.cvtColor((np.sqrt(np.clip(cfa, 0, 1.5)/1.5)*65535).astype(np.uint16), cv2.COLOR_BayerBG2RGB_EA)/65535.)**2*1.5
    elif demosaic == "VNG": mx = 1.05*cfa.max(); rgb = (cv2.cvtColor((np.sqrt(np.clip(cfa/mx, 0, 1))*255).astype(np.uint8), cv2.COLOR_BayerBG2RGB_VNG)/255.)**2*mx
    else: rgb = cv2.cvtColor((np.clip(cfa/1.5, 0, 1)*65535).astype(np.uint16), cv2.COLOR_BayerBG2RGB)/65535.*1.5
    rgb = np.clip(rgb[oy:, ox:], 0, 1); g = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055); lum = g@np.array([.299, .587, .114])
    g = g+(sharpen*(lum-cv2.GaussianBlur(lum, (0, 0), 1.0)))[..., None]; b = io.BytesIO(); Image.fromarray((np.clip(g, 0, 1)*255+.5).astype(np.uint8)).save(b, "JPEG", quality=97, subsampling=1)
    return np.asarray(Image.open(b).convert("RGB"))

def injection(k, f, sm, vis, Sg, s, Pp, st, seed=5):
    """end-to-end test: a wave of constant amplitude with the measured flux and width run is added to the 8-bit image at a parallel
    offset and goes through the whole extraction; returns recovered / true amplitude in the three thirds of the streak"""
    rng = np.random.default_rng(seed); At = s["A"]/st; keep = ENDS[k]; ed = np.linspace(*Sg[vis][[0, -1]], 4); tab = []; lin0 = curve(f.raw, "lin"); h, w = f.S.shape; p1 = f.p0+f.u*f.L
    for off in (-30., 30.):
        ph = rng.uniform(0, 6.28); lin = lin0.copy(); nz = np.roll(lin0, (31, 23), axis=(0, 1)); rd = At*np.cos(2*np.pi*f.S/Pp+ph)
        for i, c in enumerate("RGB"):
            m = np.interp(f.S, Sg, gaussian_filter1d(sm[c][0], 6)*vis)*np.exp(-.5*((f.T-off-rd)/np.interp(f.S, Sg, sm[c][1]))**2); z = nz[..., i]-np.median(nz[..., i]); lin[..., i] += m+np.sqrt(exvar(m, k))*np.clip(z/(1.4826*np.median(abs(z))), -4, 4)
        lin = np.clip(lin, 0, 1); raw = rawimg(k).copy(); raw[f.lo[1]:f.lo[1]+h, f.lo[0]:f.lo[0]+w] = (np.where(lin <= .0031308, 12.92*lin, 1.055*lin**(1/2.4)-.055)*255+.5).astype(np.uint8); row = []
        try:
            ENDS[k] = (tuple(f.p0+off*f.n), tuple(p1+off*f.n)); g, pl, mk, S2, c0 = fit_streak(k, raw=raw); r = extract(g, pl, mk, S2, c0, "L")["L"]; ok = good(r) & (S2 >= ed[0]) & (S2 <= ed[-1])
            for lo, hi in zip(ed[:-1], ed[1:]):
                m = ok & (S2 >= lo) & (S2 < hi); x = S2[m]; B = np.c_[np.ones(m.sum()), (x-x.mean())/50, np.cos(2*np.pi*x/Pp), np.sin(2*np.pi*x/Pp)]; q = 1/np.sqrt(r["ec"][m]**2+.1**2); c = np.linalg.lstsq(B*q[:, None], r["c"][m]*q, rcond=None)[0]; row.append(float(np.hypot(c[2], c[3])/At) if m.sum() > 12 else np.nan)
        finally: ENDS[k] = keep
        tab.append(row)
    return dict(true_amplitude_px=float(At), recovered_over_true_start_middle_end=tab)

# ---------------------------------------------------------------- sky geometry
ARC = 206264.806
def geometry(f, Sg):
    """local scales ("/px) along and across the axis, distance from the radiant, altitude, tilt from the vertical"""
    k = f.k; xy = np.c_[f.p0[0]+Sg*f.u[0], f.p0[1]+Sg*f.u[1]]; v = unproject(k, xy); v = v/np.linalg.norm(v, axis=1)[:, None]
    vu = (unproject(k, xy+.5*f.u)-unproject(k, xy-.5*f.u))*ARC; vn = (unproject(k, xy+.5*f.n)-unproject(k, xy-.5*f.n))*ARC
    ss = np.linalg.norm(vu, axis=1); es = vu/ss[:, None]; vt = vn-(vn*es).sum(1)[:, None]*es; st = np.linalg.norm(vt, axis=1); et = vt/st[:, None]
    z = ZENITH[k]; up = z-(v@z)[:, None]*v; up /= np.linalg.norm(up, axis=1)[:, None]
    cosang = -(es*up).sum(1); tilt = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    arc = np.r_[0, np.cumsum(.5*(ss[1:]+ss[:-1]))]
    if len(CAM[k]) > 8: pole = np.array([0, 0, 1.]); N = pole-(pole@z)*z; N /= np.linalg.norm(N); E = np.cross(N, z)
    else: N, E = np.array([1., 0, 0]), np.array([0, 1., 0])
    azv = np.outer(v@N, E)-np.outer(v@E, N); azv /= np.linalg.norm(azv, axis=1)[:, None]              # direction of growing azimuth
    return dict(naz=(et*azv).sum(1), az=np.degrees(np.arctan2(v@E, v@N)) % 360, ss=ss, st=st, v=v, D=np.degrees(np.arccos(np.clip(v@RADIANT[k], -1, 1))), alt=np.degrees(np.arcsin(np.clip(v@z, -1, 1))), tilt=tilt, nup=(et*up).sum(1), arc=arc)
def great_circle_offset(f, Sg, gm, i0, i1):
    """offset (px) from the straight pixel axis of the great circle through two axis points: shows the lens curvature"""
    a, b = gm["v"][i0], gm["v"][i1]; w = np.arccos(np.clip(a@b, -1, 1)); lam = np.linspace(0, 1, 60)
    p = np.array([(np.sin((1-l)*w)*a+np.sin(l*w)*b)/np.sin(w) for l in lam]); xy = project(f.k, p); d = xy-f.p0
    return d@f.u, d@f.n

# ---------------------------------------------------------------- visible range
def visible_range(f, pl, mask, Sg, c0, win=15, thr=4.):
    """contiguous range in which the 15 px running mean of the on-axis signal exceeds 4 sigma of parallel blank strips"""
    Y = pl["L"]; wid = 2.6*SIG0[f.k]; inn = (Sg > .1*f.L) & (Sg < .93*f.L); cen = np.where(inn, c0, 0.); ci = np.interp(f.S, Sg, cen); idx = np.round(f.S-Sg[0]).astype(int)
    base = (idx >= 0) & (idx < len(Sg)) & ~mask; K = np.ones(win); n = len(Sg)
    def prof(t0):
        d = f.T-t0-ci; a = base & (abs(d) < wid); b = base & (abs(d) > wid+1.5) & (abs(d) < wid+8); na = np.convolve(np.bincount(idx[a], minlength=n), K, "same"); sa = np.convolve(np.bincount(idx[a], Y[a], minlength=n), K, "same")
        sb, yb = f.S[b], Y[b]; bg = [np.median(yb[abs(sb-s) < 8]) if (abs(sb-s) < 8).sum() > 20 else np.nan for s in Sg[::4]]
        return sa/np.maximum(na, 1)-np.interp(Sg, Sg[::4], bg), na
    F, na = prof(0.); blank = np.array([prof(t)[0] for t in np.r_[-44:-14:5, 15:45:5]]); off = np.nanmedian(blank); sd = 1.4826*np.nanmedian(abs(blank-off)); sn = (F-off)/sd
    ok = np.isfinite(sn) & (sn > thr); a = b = int(np.argmin(abs(Sg-.6*f.L)))
    while a > 0 and ok[max(0, a-8):a].any(): a -= 1
    while b < n-1 and ok[b+1:b+9].any(): b += 1
    while not ok[a]: a += 1
    while not ok[b]: b -= 1
    return a, b, sn

# ---------------------------------------------------------------- periodicity tools (all with a floating polynomial trend)
def spectrum(x, y, w, fr, deg=2):
    """weighted least-squares sinusoid spectrum: amplitude and fraction of variance explained"""
    X = (x-x.mean())/np.ptp(x)*2; sw = np.sqrt(w); Q = np.linalg.qr(np.vander(X, deg+1)*sw[:, None])[0]; yw = y*sw; yw = yw-Q@(Q.T@yw); arg = 2*np.pi*np.outer(fr, x)
    C, S = np.cos(arg)*sw, np.sin(arg)*sw; C = C-(C@Q)@Q.T; S = S-(S@Q)@Q.T; cc, ss, cs = (C*C).sum(1), (S*S).sum(1), (C*S).sum(1); yc, ys = C@yw, S@yw
    det = np.maximum(cc*ss-cs**2, 1e-12*cc*ss); a, b = (yc*ss-ys*cs)/det, (ys*cc-yc*cs)/det; return np.hypot(a, b), (a*yc+b*ys)/np.sum(yw**2)
def sinfit(x, y, w, f0, span=.2, deg=2, nf=241):
    """best constant-period sinusoid near f0: period, amplitude, phase (cos), trend coefficients in (x-x0)/h, model"""
    for sp in (span, span/nf*4): fr = np.linspace(f0*(1-sp), f0*(1+sp), nf); a, p = spectrum(x, y, w, fr, deg); f0 = fr[p.argmax()]
    X = (x-x.mean())/np.ptp(x)*2; B = np.c_[np.vander(X, deg+1), np.cos(2*np.pi*f0*x), np.sin(2*np.pi*f0*x)]; q = np.sqrt(w); c = np.linalg.lstsq(B*q[:, None], y*q, rcond=None)[0]
    return dict(f=f0, P=1/f0, A=np.hypot(c[-2], c[-1]), ph=np.arctan2(-c[-1], c[-2]), trend=c[:deg+1], x0=x.mean(), h=np.ptp(x)/2, model=B@c, wave=B[:, -2:]@c[-2:], R2=p.max())
def block_resample(z, bl, rng):
    n = len(z); st = rng.integers(0, n, int(np.ceil(n/bl))); return z[(st[:, None]+np.arange(bl)).ravel()[:n] % n]
def jitter_weights(x, y, e, f0, st, deg=2):
    """weights 1/(err^2 + j^2); j = rms misfit of the sinusoid beyond the measuring errors, so that bright steps do not dominate"""
    j2 = (.12*st)**2
    for _ in range(4): w = 1/(e**2+j2); s = sinfit(x, y, w, f0, .2, deg); j2 = max((.05*st)**2, np.sum(w*((y-s["model"])**2-e**2))/w.sum())
    return 1/(e**2+j2), np.sqrt(j2)
def sinfit_boot(x, y, w, f0, nb=150, seed=0, span=.2, deg=2):
    """interval from a circular block bootstrap (blocks of one period) of the standardised residuals"""
    s = sinfit(x, y, w, f0, span, deg); sw = np.sqrt(w); z = (y-s["model"])*sw; bl = max(4, int(round(1.0*s["P"]/np.median(np.diff(x))))); rng = np.random.default_rng(seed); o = []
    for _ in range(nb): b = sinfit(x, s["model"]+block_resample(z, bl, rng)/sw, w, s["f"], span, deg, nf=81); o.append((b["P"], b["A"]))
    o = np.array(o); s["P_lo"], s["P_hi"] = np.percentile(o[:, 0], [16, 84]); s["P_sd"], s["A_sd"] = o.std(0); s["P95"] = np.percentile(o[:, 0], [2.5, 97.5]).tolist(); return s
def demod(x, y, w, P, sw=.6, grid=None):
    """local amplitude and phase: linear trend + cos/sin at the mean period in a Gaussian window (sigma = 0.6 P)"""
    grid = x if grid is None else grid; o = []
    for g0 in grid:
        q = np.sqrt(w*np.exp(-.5*((x-g0)/(sw*P))**2)); M = np.c_[(x-g0)/P, np.ones_like(x), np.cos(2*np.pi*x/P), np.sin(2*np.pi*x/P)]*q[:, None]; c = np.linalg.lstsq(M, y*q, rcond=None)[0]; r = y*q-M@c
        C = np.linalg.pinv(M.T@M); o.append((c[1], c[2], c[3], np.sqrt(.5*(C[2, 2]+C[3, 3]))))
    o = np.array(o); return np.hypot(o[:, 1], o[:, 2]), 2*np.pi*grid/P+np.unwrap(np.arctan2(-o[:, 2], o[:, 1])), o[:, 0], o[:, 3]
def chirpfit(x, y, w, s):
    """sinusoid with linear amplitude envelope (kept positive) and linear change of the wave number"""
    X = (x-s["x0"])/s["h"]; q = np.sqrt(w); nu = s["f"]*s["h"]; best = None
    def mod(p): return p[0]*(1+p[1]*X)*np.cos(p[2]+2*np.pi*(p[3]*X+.5*p[4]*X*X))+p[5]+p[6]*X+p[7]*X*X
    lo, hi = [0, -1, -20, .7*nu, -.35*nu, -99, -99, -99], [9*s["A"], 1, 20, 1.3*nu, .35*nu, 99, 99, 99]
    for n1 in (-.1*nu, 0., .1*nu):
        for ph in (0, 1.57, 3.14, 4.71):
            r = least_squares(lambda p: (mod(p)-y)*q, [s["A"], 0, ph, nu, n1, 0, 0, 0], x_scale=[5, .3, 1, .3, .5, 5, 5, 5], bounds=(lo, hi), max_nfev=200)
            if best is None or r.cost < best.cost: best = r
    p = best.x; res = y-mod(p); z = res*q; ac = [np.mean(z[:-l]*z[l:])/np.mean(z*z) for l in range(1, 12)]; infl = np.sqrt(max(1., 1+2*np.sum(np.maximum(ac, 0))))
    C = np.linalg.pinv(best.jac.T@best.jac)*2*best.cost/(len(x)-8); se = np.sqrt(np.diag(C))*infl; per = lambda u: s["h"]/(p[3]+p[4]*u)/60
    return dict(period_start_arcmin=per(-1), period_mid_arcmin=per(0), period_end_arcmin=per(1), rel_period_change=-2*p[4]/p[3], rel_period_change_err=2*se[4]/abs(p[3]), amplitude_start_arcsec=p[0]*(1-p[1]), amplitude_mid_arcsec=p[0], amplitude_end_arcsec=p[0]*(1+p[1]), amplitude_ratio_slope=p[1], amplitude_ratio_slope_err=se[1], rms_residual_arcsec=res.std())
def extrema(x, y, w, P):
    """alternating crests and troughs of the kernel-smoothed ridge (sigma = P/18; the 6 % loss of amplitude of a sinusoid is corrected)"""
    g = np.arange(x.min(), x.max(), P/60); v = ksmooth(g, np.interp(g, x, y), np.interp(g, x, w)*(np.min(abs(g[:, None]-x[None]), 1) < P/6), P/18)/np.exp(-.5*(2*np.pi/18)**2); out = []
    for i in range(1, len(g)-1):
        if not np.all(np.isfinite(v[i-1:i+2])): continue
        t = 1 if v[i] > v[i-1] and v[i] >= v[i+1] else -1 if v[i] < v[i-1] and v[i] <= v[i+1] else 0
        if t == 0: continue
        if out and out[-1][2] == t:
            if t*v[i] > t*out[-1][1]: out[-1] = [g[i], v[i], t]
        elif out and abs(v[i]-out[-1][1]) < .35*2*np.sqrt(2)*np.std(y): continue
        else: out.append([g[i], v[i], t])
    return out
def warp_R2(x, y, w, sD2, sa, gam, f0):
    """variance explained if the local period follows (sin^2 D)^gam: gam=0 constant angle, gam=1 constant temporal frequency at constant speed"""
    P_ = (sD2/np.interp(np.median(x), sa, sD2))**gam; tau = np.interp(x, sa, np.r_[0, np.cumsum(.5*(1/P_[1:]+1/P_[:-1])*np.diff(sa))]); X = (x-x.mean())/np.ptp(x)*2; q = np.sqrt(w); y0 = y*q
    V = np.vander(X, 3); c = np.linalg.lstsq(V*q[:, None], y0, rcond=None)[0]; s0 = np.sum((y0-(V*q[:, None])@c)**2); best = 0
    for f_ in np.linspace(.85*f0, 1.18*f0, 160):
        c_, s_ = np.cos(2*np.pi*f_*tau), np.sin(2*np.pi*f_*tau); M = np.c_[V, c_, s_, X*c_, X*s_]*q[:, None]; c = np.linalg.lstsq(M, y0, rcond=None)[0]; best = max(best, 1-np.sum((y0-M@c)**2)/s0)
    return best
def rednoise_p(x, y, w, fr, R2, seed=1, n=400):
    """chance that AR(1) noise with the same lag-1 correlation gives an equally strong peak anywhere in the searched band"""
    X = (x-x.mean())/np.ptp(x)*2; z = y-np.polyval(np.polyfit(X, y, 2), X); dt = np.diff(x); step = np.median(dt); ok = dt < 1.5*step; r1 = np.clip(np.mean(z[:-1][ok]*z[1:][ok])/np.var(z), 0, .98)
    rng = np.random.default_rng(seed); fr = fr[::max(1, len(fr)//400)]; c = 0
    for _ in range(n):
        e = np.empty(len(x)); e[0] = rng.normal()
        for i in range(1, len(x)): a = r1**(dt[i-1]/step); e[i] = a*e[i-1]+np.sqrt(1-a*a)*rng.normal()
        c += spectrum(x, e, w, fr)[1].max() >= R2
    return (c+1)/(n+1), float(r1)
def prewhiten(x, y, w, fr, n=4):
    """strongest further components after successive removal"""
    out = []; r = y.copy()
    for _ in range(n): a, p = spectrum(x, r, w, fr); j = p.argmax(); s = sinfit(x, r, w, fr[j], .04); out.append(dict(period_arcmin=round(s["P"]/60, 2), amplitude_arcsec=round(float(s["A"]), 2))); r = r-s["wave"]
    return out

# ---------------------------------------------------------------- brightness against phase, colours
def detrend_flux(x, F, eF, P):
    ok = np.isfinite(F) & (F > 4*eF); lf = np.where(ok, np.log(np.maximum(F, 1e-9)), np.nan); w = np.where(ok, 1/((eF/np.maximum(F, 1e-9))**2+.05**2), 0); t = np.full(len(x), np.nan)
    for i in range(len(x)):
        ww = w*np.exp(-.5*((x-x[i])/P)**2); g = ww > 1e-4*w.max()
        if g.sum() > 8: q = np.sqrt(ww[g]); t[i] = np.linalg.lstsq(np.vander((x[g]-x[i])/P, 4)*q[:, None], lf[g]*q, rcond=None)[0][-1]
    return lf-t, t, w
def flux_harmonics(phi, z, w, nb=200, bl=15, seed=0):
    """dlnF = c + sum a_h cos(h phi - psi_h), h = 1 (P), 2 (P/2), 1/2 (2P); block-bootstrap errors"""
    def fit(p, z, w): B = np.stack([np.ones_like(p)]+[g(h*p) for h in (1, 2, .5) for g in (np.cos, np.sin)], 1)*np.sqrt(w)[:, None]; return np.linalg.lstsq(B, z*np.sqrt(w), rcond=None)[0]
    c = fit(phi, z, w); rng = np.random.default_rng(seed); n = len(z); bs = np.array([fit(phi[j], z[j], w[j]) for j in (block_resample(np.arange(n), bl, rng) for _ in range(nb))]); sd = bs.std(0); out = {}
    for i, nm in ((1, "P"), (3, "P/2"), (5, "2P")):
        a = np.hypot(c[i], c[i+1]); s = np.sqrt((sd[i]**2+sd[i+1]**2)/2); out[nm] = dict(rel_amplitude=float(a), err=float(s), phase_deg=float(np.degrees(np.arctan2(c[i+1], c[i]))), phase_err_deg=float(min(180, np.degrees(s/max(a, 1e-9)))))
    return out
def colour_compare(x, Y, E, C, S, P, seed=2, nb=250):
    """difference of two channels = shift + slope*x + g*(wave) + q*(wave shifted by 90 deg)"""
    ok = np.all([np.isfinite(Y[c]) for c in "RGB"], axis=0); idx = np.where(ok)[0]; out = dict(n_steps=int(ok.sum())); rng = np.random.default_rng(seed); bl = max(4, int(round(.5*P/np.median(np.diff(x))))); X = (x-x.mean())/np.ptp(x)
    def reg(d, w, j): B = np.c_[C[j], S[j], np.ones(len(j)), X[j]]*np.sqrt(w[j])[:, None]; return np.linalg.lstsq(B, d[j]*np.sqrt(w[j]), rcond=None)[0]
    for a, b in ("RG", "BG", "BR"):
        d = Y[a]-Y[b]; w = 1/(E[a]**2+E[b]**2); c = reg(d, w, idx); sd = np.std([reg(d, w, idx[block_resample(np.arange(len(idx)), bl, rng)]) for _ in range(nb)], 0)
        out[a+"-"+b] = dict(shift_arcsec=float(c[2]), shift_err=float(sd[2]), rel_amplitude_diff=float(c[0]), rel_amplitude_diff_err=float(sd[0]), quadrature=float(c[1]), quadrature_err=float(sd[1]), rms_diff_arcsec=float(np.std(d[idx]-c[2]-c[3]*X[idx])), expected_noise_arcsec=float(np.sqrt(np.median(1/w[idx]))))
    return out

# ---------------------------------------------------------------- one image
SOPT = {"6194": .60, "4861": .80, "1dx": 1.1, "spiral": 1.1}        # optical sigma used in the mock camera, px
def rnd(o, n=4):
    if isinstance(o, dict): return {a: rnd(b, 8 if a in ("start_px", "end_px", "u", "n", "start", "end", "c0", "c1", "c2") and not isinstance(b, dict) else n) for a, b in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [rnd(a, n) for a in o]
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float("%.*g" % (n, o))
    return int(o) if isinstance(o, np.integer) else bool(o) if isinstance(o, np.bool_) else o
def measure(k, mode="lin", ref=None):
    """extraction in one tone curve; ref = (frame axis, visible range) of the main run, to keep the same coordinates"""
    f, pl, mask, Sg, c0 = fit_streak(k, mode)
    if ref is not None:                                               # same axis and range as the main run
        g = Frame(k, *ref[0]); Sg2 = ref[1]; x, y = g.pix(Sg2, 0*Sg2); c2 = (x-f.p0[0])*f.n[0]+(y-f.p0[1])*f.n[1]; s2 = (x-f.p0[0])*f.u[0]+(y-f.p0[1])*f.u[1]; c0 = np.interp(s2, Sg, c0)-c2; f, Sg = g, Sg2; mask = starmask(f); pl = planes(f.raw, mode)
    r0 = extract(f, pl, mask, Sg, c0); gg = good(r0["L"]) & (Sg > 0) & (Sg < f.L); sm = smooth_model(f, r0, Sg, gg)
    return f, pl, mask, Sg, c0, extract(f, pl, mask, Sg, c0, sig0={c: sm[c][1] for c in r0})      # second pass: local width as prior
def analyse(k, verbose=True):
    t0 = time.time(); f, pl, mask, Sg, c0, r = measure(k); f.Sg = Sg; i0, i1, sn = visible_range(f, pl, mask, Sg, c0); vis = np.zeros(len(Sg), bool); vis[i0:i1+1] = True
    gm = geometry(f, Sg); arc = gm["arc"]-gm["arc"][i0]; L = r["L"]; kerr, acf, sims, sm = mc_errors(f, pl, mask, Sg, c0, r, vis)
    ok = good(L) & vis; med = np.array([np.nanmedian(np.where(ok, L["c"], np.nan)[max(0, i-3):i+4]) if ok[max(0, i-3):i+4].sum() > 2 else np.nan for i in range(len(Sg))])
    ok &= (abs(L["c"]-med) < 1.2) & (np.array([ok[max(0, i-5):i+6].sum() for i in range(len(Sg))]) >= 3)     # isolated points are not a ridge
    off = {c: L["c"]*gm["st"] if c == "L" else np.where(good(r[c]) & ok, r[c]["c"], np.nan)*gm["st"] for c in "LRGB"}; err = {c: np.hypot(kerr[c]*r[c]["ec"], SYS[k])*gm["st"] for c in "LRGB"}
    x, y, e = arc[ok], off["L"][ok], err["L"][ok]; st, ss = np.median(gm["st"][ok]), np.median(gm["ss"][ok]); w = 1/(e**2+(.12*st)**2)
    fr = np.linspace(1.2/np.ptp(x), 1/(4.5*ss), 3500); amp, p = spectrum(x, y, w, fr); band = fr > 2.5/np.ptp(x); f0 = fr[band][p[band].argmax()]; w, jit = jitter_weights(x, y, e, f0, st); amp, p = spectrum(x, y, w, fr); f0 = fr[band][p[band].argmax()]; s = sinfit_boot(x, y, w, f0); P = s["P"]
    # trend of the joint fit, as a function of s_arcsec: c0 + c1 s + c2 s^2
    a2, a1, a0 = s["trend"]; tr = np.array([a2/s["h"]**2, a1/s["h"]-2*a2*s["x0"]/s["h"]**2, a0-a1*s["x0"]/s["h"]+a2*(s["x0"]/s["h"])**2]); trend = lambda v: np.polyval(tr, v)
    yd = y-trend(x); rms_w = np.sqrt(np.sum(w*yd**2)/w.sum())
    gs, gt = great_circle_offset(f, Sg, gm, i0, i1); gcp = np.polyfit(np.interp(gs, Sg, arc), gt*st, 2)
    # local amplitude and phase, thirds, chirp, tests
    aL, phL, trL, eaL = demod(x, yd, w, P); grid = np.arange(0, x.max(), P/12); aG, phG, _, eG = demod(x, yd, w, P, grid=grid); PG = 2*np.pi/np.gradient(phG, grid); red = np.sqrt(np.sum(w*(yd-trL-aL*np.cos(phL))**2)/max(1, len(x)-3*np.ptp(x)/P)); wave_ok = aG > 3*eG*max(red, 1)*1.5
    cyc_all = np.ptp(x)/P; g_ = np.where(wave_ok)[0]; cyc_sig = float(phG[g_[-1]]-phG[g_[0]])/(2*np.pi) if len(g_) > 1 else 0.
    ed = np.linspace(x.min(), x.max(), 4); thirds = {}
    for nm, lo, hi in zip(("start", "middle", "end"), ed[:-1], ed[1:]):
        m = (x >= lo) & (x <= hi); t = sinfit_boot(x[m], y[m], w[m], s["f"], nb=100, span=.35, deg=1); thirds[nm] = dict(s_range_arcmin=[lo/60, hi/60], n=int(m.sum()), amplitude_arcsec=t["A"], amplitude_err=t["A_sd"], amplitude_px=t["A"]/np.median(gm["st"][ok][m]), period_arcmin=t["P"]/60, period_err=t["P_sd"]/60, period_px=t["P"]/np.median(gm["ss"][ok][m]), rms_offset_arcsec=float(np.std(yd[m])))
    ch = chirpfit(x, y, w, s); sD2 = np.sin(np.radians(gm["D"]))**2; pred = sD2[ok][-1]/sD2[ok][0]-1; law = {nm: warp_R2(x, y, w, sD2, arc, ga, s["f"]) for nm, ga in (("constant_angular_period", 0.), ("constant_temporal_frequency", 1.))}
    pval, r1 = rednoise_p(x, y, w, fr[band], s["R2"]); comps = prewhiten(x, y, w, fr[fr > 1.5/np.ptp(x)]); harm2 = np.linalg.lstsq(np.c_[np.ones_like(x), aL*np.cos(phL), np.cos(2*phL), np.sin(2*phL)], yd-trL, rcond=None)[0]
    # brightness
    flux = {}; z0 = None
    for c in "LRGB":
        F, eF = np.where(good(r[c]) & ok, r[c]["F"], np.nan)[ok], r[c]["eF"][ok]; z, t, wf = detrend_flux(x, F, eF, P); m = np.isfinite(z) & (t > np.nanmax(t)-2.5) & (abs(z) < 1); flux[c] = dict(n=int(m.sum()), rms_dlnF=float(np.std(z[m])), **flux_harmonics(phL[m], z[m], np.minimum(wf[m], 1/.05**2), bl=max(5, int(.5*P/ss))))
        if c == "L": z0, zm = z, m; m2 = m & (x < x.min()+.8*np.ptp(x)); flux["L_without_last_20pct"] = flux_harmonics(phL[m2], z[m2], np.minimum(wf[m2], 1/.05**2), bl=max(5, int(.5*P/ss)))
    # colours
    Yc = {c: off[c][ok] for c in "LRGB"}; Ec = {c: err[c][ok] for c in "LRGB"}; col = colour_compare(x, Yc, Ec, aL*np.cos(phL), aL*np.sin(phL), P)
    ct = {}
    for c in "RGB":
        m = np.isfinite(Yc[c]); q = sinfit(x[m], Yc[c][m], 1/(Ec[c][m]**2+(.12*st)**2), s["f"], .06); ct[c] = dict(amplitude_arcsec=q["A"], period_arcmin=q["P"]/60, median_err_arcsec=float(np.median(Ec[c][m])))
    # mock camera: straight line (artefact level) and the measured local sinusoid (bias), smooth flux run
    ctrl = {}; kern = max(3., 1.2*P/ss); smc = {c: (ksmooth(Sg, np.where(ok, r[c]["A"], np.nan), ok.astype(float), kern)*(vis | (np.convolve(vis, np.ones(9), "same") > 0)), None) for c in "RGB"}; smc = {c: (np.nan_to_num(smc[c][0]), None) for c in smc}; bg = {c: float(np.median(r[c]["B0"][ok])) for c in "RGB"}
    wv = np.interp(Sg, Sg[ok], aL*np.cos(phL)/gm["st"][ok]); br = ok & (smc["G"][0] > .1*smc["G"][0].max())
    for dm, sh in (("EA", 1.), ("BIL", 1.5)):
        for nm, rf in (("straight", 0*Sg), ("wave", wv)):
            im = mock_camera(f, smc, bg, SOPT[k], dm, sh, lambda s_: np.interp(s_, Sg, rf)); q = extract(f, planes(im), np.zeros(f.S.shape, bool), Sg, rf, sbg={c: np.full(len(Sg), 1e-3) for c in "LRGB"}); xx = arc[br]; sf = {c: sinfit(xx, q[c]["c"][br], np.ones(br.sum()), s["f"], .001, nf=3) for c in "LRGB"}
            res = q["L"]["c"][br]-sf["L"]["model"] if nm == "straight" else q["L"]["c"][br]-rf[br]; a_, p_ = spectrum(xx, q["L"]["c"][br]-rf[br], np.ones(br.sum()), fr); zz, tt, ww = detrend_flux(xx, q["L"]["F"][br], .01*q["L"]["F"][br], P); mm = np.isfinite(zz); fh = flux_harmonics(np.interp(xx, x, phL)[mm], zz[mm], np.ones(mm.sum()), nb=3)
            tru = sinfit(xx, rf[br]+0., np.ones(br.sum()), s["f"], .001, nf=3)["A"] if nm == "wave" else 0.
            ctrl[dm+"_"+nm] = dict(residual_rms_px=float(np.std(res)), amplitude_at_wave_period_px={c: float(sf[c]["A"]) for c in "LRGB"}, true_amplitude_px=float(tru), strongest_artefact_px=float(a_.max()), strongest_artefact_period_px=float(1/fr[a_.argmax()]/ss), spurious_flux_modulation_at_P=fh["P"]["rel_amplitude"], spurious_flux_modulation_at_half_P=fh["P/2"]["rel_amplitude"])
    if k in ("6194", "4861"):                                         # undersampled 24 mm frames: all mosaic phases, three demosaic types
        v = []
        for phs in ((0, 0), (1, 0), (0, 1), (1, 1)):
            for dm, so in (("EA", .6), ("BIL", .8), ("VNG", .5)): q = extract(f, planes(mock_camera(f, smc, bg, so, dm, 1.5, phase=phs)), np.zeros(f.S.shape, bool), Sg, 0*Sg, "L", sbg=dict(L=np.full(len(Sg), 1e-3))); yy = q["L"]["c"][br]; v.append((sinfit(arc[br], yy, np.ones(br.sum()), s["f"], .03)["A"], np.std(yy)))
        ctrl["mosaic_phase_scan_straight"] = dict(variants=len(v), largest_amplitude_near_P_px=float(np.max(v, 0)[0]), median_rms_px=float(np.median(v, 0)[1]), largest_rms_px=float(np.max(v, 0)[1]))
    bt = [(abs(a_)+b_, "(%d,%d)/2" % (a_, b_), 2/abs(a_*f.u[0]+b_*f.u[1])) for a_ in range(-9, 10) for b_ in range(0, 10) if (b_ > 0 or a_ > 0) and .005 < abs(a_*f.u[0]+b_*f.u[1]) < .4]
    ctrl["mosaic_beat_periods_px"] = {nm: per for _, nm, per in sorted(bt)[:8]}      # (m,n)/2 = harmonic of the 2x2 px mosaic along x, y
    # tone curve
    sens = {}
    for md in ("gamma", "shoulder"):
        f2, _, _, S2, _, r2 = measure(k, md, ref=((f.p0, f.p0+f.u*f.L), Sg)); q = r2["L"]; m = good(q) & ok; yy = q["c"]*gm["st"]; t = sinfit(arc[m], yy[m], (1/(err["L"]**2+(.12*st)**2))[m], s["f"], .06); d = (yy-off["L"])[m]; F2 = np.where(m, q["F"], np.nan)[ok]; z, tt, wf = detrend_flux(x, F2, q["eF"][ok], P); mm = np.isfinite(z) & zm & (abs(z) < 1)
        sens[md] = dict(amplitude_arcsec=t["A"], period_arcmin=t["P"]/60, mean_shift_arcsec=float(np.mean(d)), rms_change_arcsec=float(np.std(d)), flux_modulation_P=flux_harmonics(phL[mm], z[mm], np.ones(mm.sum()), nb=50)["P"], median_sigma_px=float(np.nanmedian(q["sig"][m])))
    # other centre estimators on the same pixels: iterated first moments and a Moffat (beta 2.5) profile
    IY, IX, OK = stepsets(f, Sg); us = OK & ~mask[IY, IX]; yv = pl["L"][IY, IX]; tt = f.T[IY, IX]-np.gradient(c0)[:, None]*(f.S[IY, IX]-Sg[:, None]); est = {"gauss": L["c"]}
    for wd in (2., 3.):
        c = L["c"].copy()
        for it in range(6):
            dd = tt-c[:, None]; ap = np.clip(wd+.5-abs(dd), 0, 1)*us; bw = us & (abs(dd) > wd+1) & (abs(dd) < wd+7); bgv = np.array([np.median(yv[i][bw[i]]) if bw[i].sum() > 3 else np.nan for i in range(len(Sg))]); zz = ap*(yv-bgv[:, None]); c = c+np.clip(np.sum(zz*dd, 1)/np.sum(zz, 1), -.5, .5)
        est["first_moment_%.0fpx" % wd] = c
    mf = np.full(len(Sg), np.nan)
    for i in np.where(ok)[0]:
        g = us[i] & (abs(tt[i]-c0[i]) < W[k]); q = least_squares(lambda v: v[0]*(1+((tt[i][g]-v[1])/v[2])**2)**-2.5+v[3]+v[4]*(tt[i][g]-c0[i])-yv[i][g], [L["A"][i], L["c"][i], 1.8*L["sig"][i], L["B0"][i], 0], x_scale=[.1, .3, .5, .05, .01], max_nfev=40); mf[i] = q.x[1]
    est["moffat"] = mf; mm = ok & (L["A"] > .12*np.nanmax(L["A"][ok])) & np.all([np.isfinite(v) & (abs(v-L["c"]) < 1.5) for v in est.values()], axis=0)
    estA = {n_: float(sinfit(arc[mm], (v*gm["st"])[mm], np.ones(mm.sum()), s["f"], .001, nf=3)["A"]) for n_, v in est.items()}
    inj = injection(k, f, sm, vis, Sg, s, P/ss, st); ex = extrema(x, yd, w, P)
    j0, j1, _ = visible_range(f, pl, mask, Sg, c0, win=45)
    # derived under assumptions
    aa = np.radians(np.median(gm["alt"][ok])); Re = 6371.; H = np.array([82., 90., 98.]); Rg = -Re*np.sin(aa)+np.sqrt((Re*np.sin(aa))**2+2*Re*H+H**2); om = np.degrees(35.*np.sin(np.radians(np.median(gm["D"][ok])))/Rg)
    b = lambda q: float(np.median(gm[q][ok])); v0, v1 = gm["v"][i0], gm["v"][i1]; ang = lambda i, j: float(np.degrees(np.arccos(np.clip(gm["v"][i]@gm["v"][j], -1, 1)))); length = ang(i0, i1); sky = (lambda v: [float(np.degrees(np.arctan2(v[1], v[0])) % 360), float(np.degrees(np.arcsin(v[2])))])
    hf = np.diff(np.where(ok, L["c"], np.nan), 2)/np.sqrt(6); hfr = 1.4826*np.nanmedian(abs(hf-np.nanmedian(hf)))
    out = dict(file=FILES[k], axis=dict(start_px=f.p0+f.u*Sg[i0], end_px=f.p0+f.u*Sg[i1], u=f.u, n=f.n), geometry=dict(scale_along_arcsec_per_px=[gm["ss"][i0], gm["ss"][i1]], scale_across_arcsec_per_px=[gm["st"][i0], gm["st"][i1]], radiant_distance_deg=[gm["D"][i0], gm["D"][i1]], altitude_deg=[gm["alt"][i0], gm["alt"][i1]], azimuth_deg=[gm["az"][i0], gm["az"][i1]], streak_tilt_from_vertical_deg=b("tilt"), plus_n_component_up=b("nup"), plus_n_component_to_growing_azimuth=b("naz"), sky_start_end={"frame": "ICRS RA, Dec (deg)" if len(CAM[k]) > 8 else "apparent azimuth, altitude (deg)", "start": sky(v0), "end": sky(v1)}, note="the streak runs almost vertically down, so the offsets are almost purely horizontal (azimuthal)"),
        visible=dict(length_deg=length, length_deg_45px_mean=ang(j0, j1), start_45px_mean_s_arcmin=float(arc[j0]/60), length_px=float(Sg[i1]-Sg[i0]), criterion="15 px running mean > 4 sigma of parallel blank strips", steps=int(vis.sum()), steps_with_ridge=int(ok.sum()), ridge_range_arcmin=[x.min()/60, x.max()/60]),
        errors=dict(mc_factor=kerr, error_autocorrelation_lag1_4=acf, systematic_floor_px=SYS[k], median_err_arcsec=float(np.median(e)), median_err_px=float(np.median(e/gm["st"][ok])), high_frequency_scatter_px=float(hfr)),
        trend=dict(formula="off_raw = c0 + c1*s + c2*s^2 (arcsec, s = s_arcsec); already subtracted from off_arcsec, off_R, off_G, off_B; fitted together with the sinusoid", c0=tr[2], c1=tr[1], c2=tr[0], sagitta_arcsec=float(tr[0]*np.ptp(x)**2/8), great_circle_c2_from_lens_model=gcp[0], great_circle_sagitta_arcsec=float(gcp[0]*np.ptp(x)**2/8)),
        wave=dict(rms_offset_arcsec=float(np.std(yd)), rms_offset_weighted_arcsec=float(rms_w), rms_offset_px=float(np.std(yd/gm["st"][ok])), sinusoid_semi_amplitude_arcsec=s["A"], sinusoid_semi_amplitude_err=s["A_sd"], sinusoid_semi_amplitude_px=s["A"]/st, sinusoid_semi_amplitude_px_err=s["A_sd"]/st, period_arcmin=P/60, period_68pct_arcmin=[s["P_lo"]/60, s["P_hi"]/60], period_95pct_arcmin=[v/60 for v in s["P95"]], period_px=P/ss, variance_explained=s["R2"], rms_after_sinusoid_arcsec=float(np.std(y-s["model"])), intrinsic_misfit_arcsec=float(jit), cycles_over_ridge=cyc_all, cycles_with_significant_wave=cyc_sig, peak_to_peak_local_max_arcsec=2*float(aG.max()), rednoise_p_value=pval, rednoise_lag1=r1, components_after_prewhitening=comps, extrema_s_arcmin_offset_arcsec=[[q[0]/60, q[1]] for q in ex], half_periods_arcmin=list(np.diff([q[0] for q in ex])/60), second_harmonic_ratio=float(np.hypot(harm2[2], harm2[3])/np.median(aL))),
        along_streak=dict(thirds=thirds, chirp_fit=ch, predicted_rel_period_change_if_constant_frequency_and_speed=pred, variance_explained_by_period_law=law, local=dict(s_arcmin=grid/60, amplitude_arcsec=aG, period_arcmin=PG/60, significant=wave_ok)),
        brightness=dict(note="dlnF = ln(flux) minus a local cubic (Gaussian window, sigma = P); phase 0 = largest offset towards +n, phase grows along the flight; flux in sRGB-inverted units", photometric_slope_from_stars=PHOT[k], **flux), colour=dict(per_channel=ct, **col), control_mock_camera=ctrl, tone_curve_sensitivity=sens, centre_estimator_amplitudes_arcsec=estA, injection_test=inj,
        derived_with_assumptions=dict(assume="Geminid, 35 km/s, no deceleration, height 82 / 90 / 98 km at mid streak, straight path from the radiant; longitudinal amplitude: if the brightness modulation at P (corrected with the photometric slope) came only from image motion along the streak", range_km=Rg, angular_speed_deg_s=om, implied_frequency_hz=om/(P/3600), implied_longitudinal_amplitude_arcsec=flux["L"]["P"]["rel_amplitude"]/PHOT[k][0]*P/(2*np.pi), implied_longitudinal_amplitude_err=np.hypot(flux["L"]["P"]["err"]/PHOT[k][0], flux["L"]["P"]["rel_amplitude"]*PHOT[k][1]/PHOT[k][0]**2)*P/(2*np.pi), expected_flux_modulation_if_longitudinal_equals_transverse=2*np.pi*s["A"]/P))
    # CSV
    F, eF = L["F"], L["eF"]; X_, Y_ = f.pix(Sg, L["c"]); rows = []; T = trend(arc); nn = lambda v, g: v if g else np.nan
    for i in range(i0, i1+1): rows.append([arc[i], nn(X_[i], ok[i]), nn(Y_[i], ok[i]), nn(off["L"][i]-T[i], ok[i]), nn(err["L"][i], ok[i])]+[nn(off[c][i]-T[i], ok[i]) for c in "RGB"]+[nn(F[i], ok[i]), nn(eF[i], ok[i]), nn(L["sig"][i], ok[i])])
    np.savetxt(os.path.join(HERE, "ridge_A_%s.csv" % k), rows, delimiter=",", fmt=["%.2f", "%.3f", "%.3f", "%.3f", "%.3f", "%.3f", "%.3f", "%.3f", "%.5g", "%.3g", "%.3f"], header="s_arcsec,x_px,y_px,off_arcsec,off_err_arcsec,off_R,off_G,off_B,flux,flux_err,sigma_px", comments="")
    plot(k, f, pl, mask, Sg, arc, i0, i1, ok, x, yd, e, s, trend, off, err, T, aL, phL, trL, grid, aG, PG, wave_ok, eG*max(red, 1), fr, amp, r, z0, zm, phL, ss, st, out, c0)
    if verbose: print("%s done in %.1f s" % (k, time.time()-t0), flush=True)
    return rnd(out)

# ---------------------------------------------------------------- figure
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, RED, GREEN = "#257de0", "#f47230", "#00b894", "#ec4647", "#008a17"
NAMES = {"6194": "IMG_6194 (EOS 6D, 24 mm)", "4861": "IMG_4861 (EOS 6D, 24 mm)", "1dx": "_44P8490-2 (EOS-1D X, 85 mm)", "spiral": "spiral_meteor (1D X + 85 mm plate scale)"}
def plot(k, f, pl, mask, Sg, arc, i0, i1, ok, x, yd, e, s, trend, off, err, T, aL, phL, trL, grid, aG, PG, wave_ok, eG, fr, amp, r, z0, zm, ph, ss, st, out, c0):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": True, "legend.edgecolor": "white", "legend.facecolor": "white", "legend.framealpha": .85, "legend.fontsize": 9})
    fig = plt.figure(figsize=(17, 17.5)); G = fig.add_gridspec(8, 2, width_ratios=[2.7, 1], height_ratios=[.8, .8, 2.1, 1.15, 1.15, 1.15, 1, 1], hspace=.5, wspace=.16, left=.055, right=.985, top=.945, bottom=.04)
    m = lambda v: v/60; xl = (m(arc[i0]-12*ss), m(arc[i1]+12*ss)); ax0 = fig.add_subplot(G[0, 0]); L = [ax0]+[fig.add_subplot(G[i, 0], sharex=ax0) for i in range(1, 8)]
    fig.suptitle("%s   ridge by local profile fits (method A)" % NAMES[k], x=.055, y=.985, ha="left", fontsize=14, fontweight="bold")
    wv = out["wave"]; fig.text(.055, .962, "visible length %.2f deg   |   period %.2f' (68%%: %.2f to %.2f)   |   semi-amplitude %.1f +- %.1f\" = %.2f px   |   rms %.1f\"   |   %.1f periods in the fitted range   |   red-noise p %s" % (out["visible"]["length_deg"], wv["period_arcmin"], *wv["period_68pct_arcmin"], wv["sinusoid_semi_amplitude_arcsec"], wv["sinusoid_semi_amplitude_err"], wv["sinusoid_semi_amplitude_px"], wv["rms_offset_arcsec"], wv["cycles_over_ridge"], "< 0.003" if wv["rednoise_p_value"] < .003 else "= %.2g" % wv["rednoise_p_value"]), fontsize=11, color=INK2)
    tt = np.arange(-9, 9.01, .1); SS, TT = np.meshgrid(Sg, tt, indexing="ij"); X, Y = f.pix(SS, TT); Z = map_coordinates(pl["L"], [Y-f.lo[1], X-f.lo[0]], order=0); lo, hi = np.percentile(Z[i0:i1], [4, 99.3]); ext = [m(arc[0]-.5*ss), m(arc[-1]+.5*ss), -9, 9]
    for a in L[:2]: a.imshow(Z.T, extent=ext, origin="lower", aspect="auto", cmap="gray", vmin=lo, vmax=lo+.75*(hi-lo), interpolation="nearest"); a.grid(False); a.set_ylabel("offset (px)")
    M = map_coordinates(mask.astype(float), [Y-f.lo[1], X-f.lo[0]], order=0); ov = np.zeros(M.T.shape+(4,)); ov[M.T > .5] = (.96, .45, .19, .55); L[1].imshow(ov, extent=ext, origin="lower", aspect="auto", interpolation="nearest"); yr = np.where(ok, r["L"]["c"], np.nan); L[1].plot(m(arc), yr, color=BLUE, lw=1.6)
    L[0].set_title("Straightened streak, luminance (native pixels; across-streak scale magnified)"); L[1].set_title("Fitted ridge (blue) and masked catalogue stars (orange)")
    a = L[2]; a.errorbar(m(x), yd, e, fmt="o", ms=3.2, lw=.7, color=BLUE, mec="none", ecolor="#9dc8f7", label="measured offset, quadratic trend removed"); g = np.linspace(x.min(), x.max(), 3000); a.plot(m(g), s["A"]*np.cos(2*np.pi*g*s["f"]+s["ph"]), color=ORANGE, lw=1.6, label="constant-period sinusoid"); a.plot(m(x), trL+aL*np.cos(phL), color=INK2, lw=1.1, label="local sinusoid (window 0.6 P)"); a.set_ylabel("offset along +n (arcsec)"); lim = 1.12*np.max(abs(yd)); a.set_ylim(-lim, lim); a.legend(loc="lower right", bbox_to_anchor=(1, .985), ncol=3, borderaxespad=0); a.set_title("Transverse offset of the ridge")
    a = L[3]
    for c, col, mk in (("R", RED, "^"), ("B", BLUE, "s")): d = (off[c]-off["G"])[ok]; a.plot(m(x), d, mk, ms=3.2, color=col, mec="none", label="%s - G" % c)
    a.axhline(0, color=BASE, lw=1); dl = 1.08*np.nanmax(abs(np.r_[(off["R"]-off["G"])[ok], (off["B"]-off["G"])[ok]])); a.set_ylim(-dl, dl); a.legend(loc="lower right", bbox_to_anchor=(1, .97), ncol=2, borderaxespad=0); a.set_ylabel("arcsec"); a.set_title("Offset difference between colour channels")
    a = L[4]; q = r["L"]; a.errorbar(m(x), q["F"][ok], q["eF"][ok], fmt="o", ms=2.8, lw=.6, color=BLUE, mec="none", ecolor="#9dc8f7"); a.set_yscale("log"); a.set_ylabel("flux (lin. units x px)"); a.set_title("Brightness per px of streak length (sRGB curve undone)")
    a = L[5]; a.plot(m(x), np.where(zm, z0, np.nan), "o", ms=2.8, color=BLUE, mec="none"); a.axhline(0, color=BASE, lw=1); a.set_ylim(-.65, .65); a.set_ylabel("dlnF"); a.set_title("Relative brightness after removal of the slow run")
    a = L[6]; a.fill_between(m(grid), aG-eG, aG+eG, color=BLUE, alpha=.15, lw=0); a.plot(m(grid), aG, color=BLUE, lw=2); a.set_ylim(0, None); a.set_ylabel("arcsec"); a.set_title("Local semi-amplitude")
    a = L[7]; a.plot(m(grid), np.where(wave_ok, PG/60, np.nan), color=BLUE, lw=2); a.axhline(s["P"]/60, color=INK2, lw=1.5, ls=(0, (6, 4))); a.text(xl[1], s["P"]/60, " mean %.2f'" % (s["P"]/60), va="bottom", ha="right", fontsize=9, color=INK2); a.set_ylim(.6*s["P"]/60, 1.5*s["P"]/60); a.set_ylabel("arcmin"); a.set_title("Local period (where the wave is significant)"); a.set_xlabel("distance along the streak, in the direction of flight (arcmin)")
    ax0.set_xlim(*xl)
    for a in L[:-1]: a.tick_params(labelbottom=False)
    R1 = fig.add_subplot(G[0:3, 1]); R1.plot(1/fr/60, amp, color=BLUE, lw=1.6); R1.set_xscale("log"); R1.set_xlabel("period (arcmin)"); R1.set_ylabel("sinusoid semi-amplitude (arcsec)"); R1.set_title("Amplitude spectrum of the offset"); j = np.argmin(abs(fr-s["f"])); R1.plot(s["P"]/60, amp[j], "o", ms=8, color=ORANGE, mec="white", mew=1.5); R1.text(s["P"]/60*1.12, amp[j], "%.2f'" % (s["P"]/60), va="center", fontsize=10); R1.set_ylim(0, None)
    from matplotlib.ticker import ScalarFormatter, NullFormatter, LogLocator
    R1.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5))); R1.xaxis.set_major_formatter(ScalarFormatter()); R1.xaxis.set_minor_formatter(NullFormatter())
    deg = np.degrees(phL) % 360; bb = np.arange(0, 361, 30); jb = np.digitize(deg, bb); cen = bb[:-1]+15
    def fold(a, v, w, lab, title, lim):
        a.plot(deg[w], v[w], "o", ms=2.6, color="#9dc8f7", mec="none"); mb = [np.median(v[w][jb[w] == i]) if (jb[w] == i).sum() > 2 else np.nan for i in range(1, len(bb))]; se = [1.25*np.std(v[w][jb[w] == i])/np.sqrt(max(1, (jb[w] == i).sum())) if (jb[w] == i).sum() > 2 else np.nan for i in range(1, len(bb))]
        a.errorbar(cen, mb, se, fmt="o-", ms=6, lw=1.6, color=ORANGE, mec="white", mew=1); a.set_xlim(0, 360); a.set_xticks([0, 90, 180, 270, 360]); a.set_ylim(-lim, lim); a.set_ylabel(lab); a.set_title(title)
    fold(fig.add_subplot(G[3:5, 1]), yd-trL, np.isfinite(yd), "offset (arcsec)", "Offset folded with the local phase", lim)
    a = fig.add_subplot(G[5, 1]); fold(a, np.nan_to_num(z0), zm, "dlnF", "Brightness folded with the same phase", .45); a.set_xlabel("phase of the offset wave (deg; 0 = largest +n offset)")
    a = fig.add_subplot(G[6:8, 1]); IY, IX, OK = stepsets(f, Sg, 12.); d = f.T[IY, IX]-np.where(ok, r["L"]["c"], np.nan)[:, None]; br = ok & (r["L"]["A"] > .35*np.nanpercentile(r["L"]["A"][ok], 98)); use = (OK & ~mask[IY, IX])[br]; dd = d[br]; bins = np.arange(-10, 10.01, .25)
    for c, col, ls in (("R", RED, "-"), ("G", GREEN, "--"), ("B", BLUE, ":")):
        v = (pl[c][IY, IX]-r[c]["B0"][:, None])[br]/r[c]["A"][br][:, None]; h = [np.median(v[use & (dd >= u) & (dd < u+.25)]) if (use & (dd >= u) & (dd < u+.25)).sum() > 4 else np.nan for u in bins[:-1]]; a.plot(bins[:-1]+.125, h, color=col, lw=1.8, ls=ls, label=c)
    a.legend(loc="upper right"); a.set_xlabel("distance from the ridge (px, positive along +n)"); a.set_ylabel("relative intensity"); a.set_title("Mean cross-section, bright part (sigma %.2f px)" % np.median(r["L"]["sig"][br])); fig.savefig(os.path.join(HERE, "ridge_A_%s.png" % k), dpi=110, facecolor="white"); plt.close(fig)

if __name__ == "__main__":
    js = os.path.join(HERE, "ridge_A_summary.json"); keys = [a for a in sys.argv[1:] if a in KEYS] or list(KEYS); res = json.load(open(js)) if os.path.exists(js) and len(keys) < 4 else {}
    res["_about"] = dict(script="ridge_A.py", method="local Gaussian + linear background fits on independent 1 px steps along the streak; statistical errors scaled by a Monte Carlo test on real blank sky, systematic floor added", csv_columns="s_arcsec: distance along the axis from the visible start nearer the radiant; x_px, y_px: measured ridge, full frame, 0-based; off_arcsec and off_R/G/B: offset along n = (-u_y, u_x) after the quadratic trend of the luminance ridge was removed; off_err_arcsec: 1 sigma; flux: Gaussian area in linear-light units x px (per px of length); sigma_px: fitted Gaussian width. NaN = masked star or no significant ridge", pixel_scales="own plate solutions (Hipparcos); the supplied c6194.wcs is wrong near the streak because four of its star matches are false",
        spiral_epoch="differential refraction in spiral_meteor.jpg fits 2013-12-13 20:38.5 UTC +- 0.5 min (statistical; site and standard refraction assumed), 2.3 min before the 1dx frame; it is an unscaled crop with the same focal length in px (11947 +- 3 against 11942)")
    if len(keys) > 1:
        from multiprocessing import Pool
        with Pool(2) as pool: out = pool.map(analyse, keys, chunksize=1)
    else: out = [analyse(keys[0])]
    res.update(dict(zip(keys, out)))
    res = {k: res[k] for k in ("_about",)+KEYS if k in res}; json.dump(res, open(js, "w"), indent=1)
