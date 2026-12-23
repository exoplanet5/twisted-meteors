"""From streak images or displacement series to amplitude, period and regularity."""
import numpy as np
from scipy import ndimage as ndi


def ridge(img, margin=14, slope=0.02, half=7, niter=12):
    """Offset [px] of the streak from its straight axis for every column (iterative Gaussian-weighted centroid)."""
    H, W = img.shape; cols = np.arange(margin, W - margin); y0 = margin + slope * (cols - margin); w = np.arange(-half, half + 0.01, 0.5)
    I = ndi.map_coordinates(img, [y0[:, None] + w[None], np.repeat(cols[:, None], len(w), 1)], order=3, mode="nearest")
    I = I - np.median(I[:, np.abs(w) > half - 2], axis=1)[:, None]; c = np.zeros(len(cols)); sg = 1.4
    for _ in range(niter):
        g = np.exp(-0.5 * ((w[None] - c[:, None]) / sg) ** 2) * I; den = g.sum(1); c = np.clip(c + 1.6 * (g * (w[None] - c[:, None])).sum(1) / np.where(den > 0, den, np.inf), -half, half)
    return cols - margin, c


def detrend(s, y, deg=2):
    u = (s - s.mean()) / np.ptp(s); V = np.vander(u, deg + 1); return y - (V @ np.linalg.lstsq(V, y.T if y.ndim > 1 else y, rcond=None)[0]).T


def analyse(s, y, pmin, pmax=None, nper=240, chirp=None):
    """Quadratic detrend, then the best single wave. y: (n, m) or (m,). Returns dict of arrays:
    rms, period (mean period), amp (semi-amplitude), R2 (variance share of the best wave = regularity), cycles, chirp.
    nper = number of trial waves, evenly spaced in frequency. A streak of length L tells waves apart that differ by one cycle over L, so the
    spacing must be well below one cycle: nper="fine" uses 6 trials per cycle and never searches waves shorter than 2.2 samples (those would be
    aliases of slow bends, counted with a false number of waves).
    chirp = list of bunching factors b: the wave may run (1 + b) times faster at the start and (1 - b) times at the end than on average.
    A level layer seen by a falling meteor draws such a wave, because its spacing on the sky shrinks towards the horizon as sin^2(elevation);
    a plain sinusoid then explains little although the eye sees a clear wave. chirp=None: plain sinusoid only."""
    y = np.atleast_2d(np.asarray(y, float)); s = np.asarray(s, float); L = np.ptp(s); pmax = L / 1.5 if pmax is None else pmax
    if nper == "fine": pmin = max(pmin, 2.2 * float(np.median(np.diff(s)))); nper = int(np.clip(6 * L * (1 / pmin - 1 / pmax), 60, 4000))
    r = detrend(s, y); f = np.linspace(1 / pmax, 1 / pmin, nper); Q, _ = np.linalg.qr(np.vander((s - s.mean()) / L, 3)); u = (s - s.min()) / L; var = (r ** 2).sum(1); n = len(r)
    top = np.full(n, -1.0); fb = np.zeros(n); amp = np.zeros(n); cb = np.zeros(n)
    for b in ([0.0] if not chirp else chirp):
        sw = L * (u + b * u * (1 - u))                                           # same ends, waves bunched towards one of them
        for k in range(0, nper, 256):
            a = 2 * np.pi * np.outer(f[k:k + 256], sw); C, S = np.cos(a), np.sin(a); C -= (C @ Q) @ Q.T; S -= (S @ Q) @ Q.T      # trial waves, cleared of the removed bend
            cc, ss, cs = (C * C).sum(1)[:, None], (S * S).sum(1)[:, None], (C * S).sum(1)[:, None]; rc, rs = C @ r.T, S @ r.T; det = np.maximum(cc * ss - cs ** 2, 1e-300)
            pc, ps = (rc * ss - rs * cs) / det, (rs * cc - rc * cs) / det; ex = pc * rc + ps * rs; j = ex.argmax(0); e = ex[j, np.arange(n)]; m = e > top
            top[m] = e[m]; fb[m] = f[k:k + 256][j][m]; amp[m] = np.hypot(pc[j, np.arange(n)], ps[j, np.arange(n)])[m]; cb[m] = b
    return dict(rms=np.sqrt(var / len(s)), period=1 / fb, R2=top / np.maximum(var, 1e-300), amp=amp, cycles=L * fb, resid=r, chirp=cb)


def observed_series(disp_as, dt, omega_as, psf_as, step_as):
    """What a camera records along the streak: displacement averaged over the time the PSF (sigma psf_as) needs to pass, sampled every step_as."""
    d = np.atleast_2d(disp_as); g = ndi.gaussian_filter1d(d, max(psf_as / omega_as / dt, 1e-6), axis=-1, mode="nearest") if psf_as / omega_as / dt > 0.3 else d
    t = np.arange(d.shape[-1]) * dt; s = np.arange(0, omega_as * t[-1], step_as); idx = s / omega_as / dt; i = np.clip(idx.astype(int), 0, d.shape[-1] - 2); w = idx - i
    return s, g[:, i] * (1 - w) + g[:, i + 1] * w
