#!/usr/bin/env python
"""satellites_in_1dx_width.py - are the two satellite trails in _44P8490-2.jpg wider than the stars next to them?

    OMP_NUM_THREADS=2 ~/.venvs/astro313/bin/python analysis/meteor/satellites_in_1dx_width.py      (~5 s)

Both trails run nearly along image x, so their width measures image motion along image y, averaged over the exposure.
Trail: Gaussian cross-section of the mean profile, error from a bootstrap over 12 pieces.  Stars within 450 px: the
profile in the same direction, fitted with a Gaussian smeared by the known diurnal trail (a box of the length that the
sky turned during the exposure).  The difference of the two variances is the extra motion.
Reads the picture, ../wcs/c1dx.wcs and the trail ends in satellites_in_1dx.json; updates that file.
"""
import json
import os
import warnings

import cv2
import numpy as np
import sep
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as ndi
from scipy.optimize import curve_fit
from scipy.special import erf

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
JSON_FILE = os.path.join(HERE, "satellites_in_1dx.json")
SCALE = 17.2                                                     # arcsec per px
SIDEREAL = 15.04107                                              # arcsec per s


def gauss(x, A, c, s, b):
    return A * np.exp(-0.5 * ((x - c) / s) ** 2) + b


def smeared(x, A, c, s, b, box):
    """Gaussian convolved with a box of full width `box`, peak-normalised to A for box -> 0."""
    q = np.sqrt(2) * s
    return A * s * np.sqrt(np.pi / 2) / box * (erf((x - c + box / 2) / q) - erf((x - c - box / 2) / q)) + b


def profile(img, a, b, hw=12):
    L = np.hypot(*(b - a))
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    s, q = np.arange(0, L), np.arange(-hw, hw + 0.01, 0.5)
    I = ndi.map_coordinates(img, [a[1] + s[:, None] * t[1] + q * n[1], a[0] + s[:, None] * t[0] + q * n[0]], order=1)
    I = I - np.median(I[:, np.abs(q) > 6], 1)[:, None]
    I = np.where(ndi.binary_dilation(np.abs(I) > 4 * 1.4826 * np.median(np.abs(I)), iterations=2), np.nan, I)      # stars on the trail
    return q, np.nanmean(I, 0), np.nanstd(I, 0) / np.sqrt(np.maximum(np.isfinite(I).sum(0), 1)), t, n


def main():
    J = json.load(open(JSON_FILE))
    v = cv2.imread(os.path.join(ROOT, "twisted_meteors_images", J["frame"])).astype(float) / 255
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).mean(2) * 1e4
    w = WCS(fits.getheader(os.path.join(ROOT, "analysis", "wcs", "c1dx.wcs")))
    rng = np.random.default_rng(0)
    T = J.get("exposure_from_trails_s", {}).get("value", 6.0)
    stars_out = []
    for o in J["objects"]:
        a, b = (np.array(p, float) for p in o["streak_px"])
        lim_ = ([0, -3, 0.5, -50], [500, 3, 5, 50])
        q, P, E, t, n = profile(lin, a, b)
        fit, cov = curve_fit(gauss, q, P, [P.max(), 0, 1.5, 0], sigma=E, bounds=lim_)
        cuts = [profile(lin, a + (b - a) * k / 12, a + (b - a) * (k + 1) / 12)[1] for k in range(12)]
        bs = []
        for _ in range(200):
            try:
                bs.append(curve_fit(gauss, q, np.nanmean([cuts[k] for k in rng.integers(0, 12, 12)], 0), fit, bounds=lim_)[0][2])
            except RuntimeError:
                pass
        # stars near the trail
        cx, cy = (a + b) / 2
        x0, y0 = int(max(cx - 450, 0)), int(max(cy - 450, 0))
        sub = lin[y0:int(cy + 450), x0:int(cx + 450)].copy(order="C")
        bk = sep.Background(sub, bw=48, bh=48)
        d = sub - bk.back()
        st = sep.extract(d, 6 * bk.globalrms, minarea=6)
        c = w.pixel_to_world(cx, cy)
        moved = np.array(w.world_to_pixel(type(c)(ra=c.ra - SIDEREAL * T * c.ra.unit / 3600, dec=c.dec))) - (cx, cy)      # c.ra in deg
        box = abs(moved @ n)
        yy, xx = np.mgrid[-11:12, -11:12]
        B, W = np.arange(-8, 8.01, 0.5), []
        for x, y, pk in zip(st["x"], st["y"], st["peak"]):
            if pk > lin.max() * 0.55 or pk < 8 * bk.globalrms or not (14 < x < sub.shape[1] - 14 and 14 < y < sub.shape[0] - 14):
                continue
            xi, yi = int(round(x)), int(round(y))
            h, al = (xx + xi - x) * n[0] + (yy + yi - y) * n[1], (xx + xi - x) * t[0] + (yy + yi - y) * t[1]
            m = np.abs(al) < 7
            I = np.histogram(h[m], B, weights=d[yi - 11:yi + 12, xi - 11:xi + 12][m])[0] / np.maximum(np.histogram(h[m], B)[0], 1)
            try:
                f, _ = curve_fit(lambda u, A, c_, s, b_: smeared(u, A, c_, s, b_, box), (B[1:] + B[:-1]) / 2, I, [I.max(), 0, 1.3, 0], bounds=([0, -3, 0.3, -1e3], [1e5, 3, 5, 1e3]))
                W.append(f[2])
            except RuntimeError:
                pass
        W = np.array(W)
        sg, es = float(np.median(W)), float(1.2533 * 1.4826 * np.median(np.abs(W - np.median(W))) / np.sqrt(len(W)))
        s, e = float(fit[2]), float(np.std(bs))
        extra, eex = s ** 2 - sg ** 2, 2 * np.hypot(s * e, sg * es)
        lim = float(np.sqrt(max(extra, 0) + 2 * eex))
        o.update(sigma_px=[round(s, 2), round(e, 2)], star_sigma_px=[round(sg, 2), round(es, 2)], star_count=len(W), star_box_px=round(float(box), 2),
                 width_extra_variance_px2=[round(extra, 2), round(float(eex), 2)], width_extra_rms_limit_arcsec_2sigma=round(lim * SCALE))
        stars_out.append(round(sg, 2))
        print(f"{o['name']}: trail sigma {s:.2f} +- {e:.2f} px (S/N {fit[0] / np.sqrt(cov[0, 0]):.0f}); {len(W)} stars nearby {sg:.2f} +- {es:.2f} px after removing a "
              f"diurnal box of {box:.1f} px; extra variance {extra:+.2f} +- {eex:.2f} px2 -> extra rms < {lim:.2f} px = {lim * SCALE:.0f} arcsec (2 sigma); normal {np.round(n, 2)}")
    J["star_sigma_px_after_removing_diurnal"] = stars_out
    J["extra_vertical_rms_limit_arcsec_2sigma"] = {o["name"]: o["width_extra_rms_limit_arcsec_2sigma"] for o in J["objects"]}
    J["caveat"] = "the widths limit only the image-vertical axis, averaged over the exposure; the meteor wiggles along image x (azimuth)"
    with open(JSON_FILE, "w") as fh:
        json.dump(J, fh, indent=1)


if __name__ == "__main__":
    main()
