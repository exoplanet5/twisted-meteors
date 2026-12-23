"""Weak scintillation of an extended source (Codona 1986 approach): the crescent Sun filters the turbulence.

Intensity spectrum on the ground from a layer at distance z (point source, weak fluctuations):
  W(k) = 4 * 2 pi kopt^2 0.033 J k^(-11/3) sin^2(k^2 z / 2 kopt), multiplied by |B(k z)|^2, the squared normalised
Fourier transform of the source brightness at angular frequency k z. The band average over 450-650 nm is included.
"""
import numpy as np

R_SUN = 4.65e-3          # rad


def crescent(tx, ty, seconds_to_totality, moon_ratio=1.03, rate=np.radians(0.4 / 3600)):
    """Limb-darkened Sun minus Moon on separate angular grids tx (across the crescent), ty (along it) [rad].
    The Moon covers the Sun at `rate` (~0.4 arcsec/s); totality when its far limb passes the solar limb."""
    x, y = np.meshgrid(tx, ty, indexing="ij"); r2 = (x ** 2 + y ** 2) / R_SUN ** 2; s = (moon_ratio - 1) * R_SUN + rate * seconds_to_totality
    # centre distance s: totality starts at internal contact, s = R_moon - R_sun; the crescent is rate*seconds thick at x = +R_SUN
    return (r2 <= 1) * (0.4 + 0.6 * np.sqrt(np.clip(1 - r2, 0, 1))) * (np.hypot(x + s, y) > moon_ratio * R_SUN)


def disc(tx, ty):
    x, y = np.meshgrid(tx, ty, indexing="ij"); return (np.hypot(x, y) <= R_SUN).astype(float)


def source_filter(B, tx, ty, kx, ky, z):
    """|FT of brightness|^2 (normalised) at k = kx, ky [rad/m] for a layer at z. Beyond the grid's Nyquist angle frequency the
    transform of these smooth sources is negligible and is set to zero (a plain sum would repeat itself there)."""
    b = B / B.sum(); nx, ny = np.pi / (tx[1] - tx[0]), np.pi / (ty[1] - ty[0]); mx, my = np.abs(kx * z) < nx, np.abs(ky * z) < ny; out = np.zeros((len(kx), len(ky)))
    if mx.any() and my.any():
        Ex, Ey = np.exp(-1j * np.outer(kx[mx] * z, tx)), np.exp(-1j * np.outer(ky[my] * z, ty)); out[np.ix_(mx, my)] = np.abs((Ex @ b) @ Ey.T) ** 2
    return out


def spectrum2d(kx, ky, z, J, B=None, tx=None, ty=None, l_in=5e-3, L0=20.0, lams=(450e-9, 550e-9, 650e-9)):
    K2 = kx[:, None] ** 2 + ky[None] ** 2; amp = 0
    for lam in lams:
        ko = 2 * np.pi / lam; amp = amp + 2 * ko * np.sin(np.minimum(K2 * z / (2 * ko), 1e9)) / len(lams)
    W = amp ** 2 * 2 * np.pi * 0.033 * J * (K2 + (2 * np.pi / L0) ** 2) ** (-11 / 6) * np.exp(-K2 * (l_in / 5.92) ** 2)
    return W if B is None else W * source_filter(B, tx, ty, kx, ky, z)
