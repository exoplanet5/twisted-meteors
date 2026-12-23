"""Angle-of-arrival (AoA) fluctuations for a moving line of sight.

A camera of aperture D looks through thin layers at slant distance d_i. A target that moves at angular speed
omega drags the beam footprint through layer i at d_i*omega; wind adds V_i. The footprint therefore reads the
frozen phase screen along a line, at speed v_i = |d_i*omega*e_s - V_i|.
For one layer (von Karman, geometric tilt averaged over the aperture, Fresnel term for the distance d):
    F(kx,ky)  = 2 pi 0.033 J (k^2+k0^2)^(-11/6) [2 J1(kD/2)/(kD/2)]^2 cos^2(k^2 d/(2 k_opt))
    P_T(k1)   = int ky^2 F dky        (tilt perpendicular to the footprint motion)
    P_L(k1)   = int k1^2 F dky        (tilt along it)
Both are two-sided 1-D spectra in rad^2 per (rad/m); AoA is achromatic apart from the Fresnel term.
"""
import numpy as np
from functools import lru_cache
from scipy.special import j1
from . import ARCSEC


def _filter(k, D):
    x = np.maximum(k * D / 2, 1e-12); return (2 * j1(x) / x) ** 2


@lru_cache(maxsize=4096)
def layer_spectra(D, L0, d, lam=550e-9, n1=150, n2=240, l0=0.0):
    """(k1, P_T, P_L) for J = 1 m^(1/3); k1 in rad/m. Cached."""
    k0 = 2 * np.pi / L0; kopt = 2 * np.pi / lam
    k1 = np.geomspace(1e-3 * min(k0, 1 / D), 60 / D, n1); k2 = np.concatenate([[0], np.geomspace(1e-4 * min(k0, 1 / D), 120 / D, n2)])
    K1, K2 = np.meshgrid(k1, k2, indexing="ij"); K = np.hypot(K1, K2)
    ph = K ** 2 * d / (2 * kopt); cos2 = np.where(ph < 20, np.cos(ph) ** 2, 0.5)
    F = 2 * np.pi * 0.033 * (K ** 2 + k0 ** 2) ** (-11 / 6) * _filter(K, D) * cos2 * np.exp(-(K * l0 / 5.92) ** 2)
    return k1, 2 * np.trapezoid(K2 ** 2 * F, k2, axis=1), 2 * np.trapezoid(K1 ** 2 * F, k2, axis=1)


def tilt_variance(D, J, L0=np.inf, lam=550e-9, d=0.0):
    """One-axis G-tilt variance [rad^2]. For L0 = inf this is 2.84 D^(-1/3) J (tested)."""
    k = np.geomspace(1e-7, 400 / D, 6000); k0 = 0 if not np.isfinite(L0) else 2 * np.pi / L0
    c2 = np.cos(np.minimum(k ** 2 * d * lam / (4 * np.pi), 1e6)) ** 2
    return np.pi * 2 * np.pi * 0.033 * J * np.trapezoid(k ** 3 * (k ** 2 + k0 ** 2) ** (-11 / 6) * _filter(k, D) * c2, k)


def layer_velocity(atm, elev_deg, omega, motion_pa_deg=180.0, view_az_deg=0.0):
    """Footprint velocity per layer in the sky plane, components (right, up) [m/s].
    omega: angular speed [rad/s]; motion_pa: direction of target motion, 0 = up, 90 = right, 180 = straight down.
    Wind 'from' wdir; view_az = azimuth of the line of sight."""
    e = np.radians(elev_deg); d, _ = atm.slant(elev_deg); a = np.radians(motion_pa_deg)
    to = np.radians(atm.wdir + 180.0 - view_az_deg)                       # direction the air moves to, relative to view azimuth
    w_right = atm.wspd * np.sin(to); w_up = -atm.wspd * np.cos(to) * np.sin(e)  # projection on the plane normal to the LOS
    return d * omega * np.sin(a) - w_right, d * omega * np.cos(a) - w_up


def _matrix(atm, D, elev_deg, omega, f, motion_pa_deg, view_az_deg, lam):
    """Two-sided spectral matrix (along-along, across-across, along-across) [rad^2/Hz] summed over layers."""
    d, dJ = atm.slant(elev_deg); vx, vy = layer_velocity(atm, elev_deg, omega, motion_pa_deg, view_az_deg)
    a = np.radians(motion_pa_deg); ex = np.array([np.sin(a), np.cos(a)]); M = np.zeros((3, len(f)))
    for di, Ji, x, y, L0, li in zip(d, dJ, vx, vy, atm.L0, getattr(atm, "l0", np.zeros(len(d)))):
        v = max(np.hypot(x, y), 1e-3); k1, PT, PL = layer_spectra(round(D, 5), round(float(L0), 4), round(float(di), 2), lam, l0=round(float(li), 5)); k = 2 * np.pi * f / v; lk = np.log(np.maximum(k, 1e-30))
        g = lambda P: np.where(k > k1[-1], 0, np.where(k < k1[0], P[0], np.exp(np.interp(lk, np.log(k1), np.log(np.maximum(P, 1e-300)))))) * 2 * np.pi / v * Ji
        L, Tt = g(PL), g(PT); c, q = (x * ex[0] + y * ex[1]) / v, (x * ex[1] - y * ex[0]) / v   # footprint direction in the target frame
        M += np.array([L * c * c + Tt * q * q, L * q * q + Tt * c * c, c * q * (Tt - L)])
    return M


def realise(atm, D, elev_deg, omega, T, dt, rng, motion_pa_deg=180.0, view_az_deg=0.0, lam=550e-9, n=1, pad=4):
    """Random AoA series [arcsec]: two arrays (n, nt), tilt along and across the target motion.
    Layers are independent Gaussian fields, so their spectral matrices add; synthesis from the sum is exact."""
    nt = int(round(T / dt)); N = int(2 ** np.ceil(np.log2(nt * pad))); f = np.fft.rfftfreq(N, dt)
    aa, cc, ac = _matrix(atm, D, elev_deg, omega, f, motion_pa_deg, view_az_deg, lam) * f[1]
    l11 = np.sqrt(aa); l21 = np.where(l11 > 0, ac / np.maximum(l11, 1e-300), 0); l22 = np.sqrt(np.maximum(cc - l21 ** 2, 0))
    z = (rng.standard_normal((2, n, len(f))) + 1j * rng.standard_normal((2, n, len(f)))) / np.sqrt(2)
    for e in (0, -1): z[..., e] = z[..., e].real * np.sqrt(2)
    al = np.fft.irfft(z[0] * l11, N, axis=-1)[:, :nt]; cr = np.fft.irfft(z[0] * l21 + z[1] * l22, N, axis=-1)[:, :nt]
    return al * N * ARCSEC, cr * N * ARCSEC


def spectrum(atm, D, elev_deg, omega, f, motion_pa_deg=180.0, view_az_deg=0.0, lam=550e-9, axis="across", per_layer=False):
    """One-sided temporal PSD [arcsec^2/Hz] of image motion across (or along) the target motion."""
    f = np.asarray(f, float); d, dJ = atm.slant(elev_deg); vx, vy = layer_velocity(atm, elev_deg, omega, motion_pa_deg, view_az_deg)
    a = np.radians(motion_pa_deg); ex = np.array([np.sin(a), np.cos(a)]); tot = np.zeros((len(d), len(f)))
    for i, (di, Ji, x, y, L0, li) in enumerate(zip(d, dJ, vx, vy, atm.L0, getattr(atm, "l0", np.zeros(len(d))))):      # inner scale as in _matrix (it matters for lenses under about 1 cm)
        v = max(np.hypot(x, y), 1e-3); k1, PT, PL = layer_spectra(round(D, 5), round(float(L0), 4), round(float(di), 2), lam, l0=round(float(li), 5)); k = 2 * np.pi * f / v
        g = lambda P: np.where(k > k1[-1], 0, np.where(k < k1[0], P[0], np.exp(np.interp(np.log(np.maximum(k, 1e-30)), np.log(k1), np.log(np.maximum(P, 1e-300))))))
        c2 = ((x * ex[0] + y * ex[1]) / v) ** 2
        S = c2 * g(PT) + (1 - c2) * g(PL) if axis == "across" else c2 * g(PL) + (1 - c2) * g(PT)
        tot[i] = 2 * S * 2 * np.pi / v * Ji * ARCSEC ** 2
    return tot if per_layer else tot.sum(0)
