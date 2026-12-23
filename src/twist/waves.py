"""Coherent (wave-like) refraction. Straight-ray integration: alpha = integral of grad_perp(n) ds.

Axes: LOS at elevation e in the x-z plane (x = horizontal along the view azimuth, y = horizontal across it).
Wave vector horizontal, at angle psi from x. Deflections in rad: horizontal (across azimuth) and vertical (in elevation).
"""
import numpy as np
from .atmosphere import dn_dT


def billow_deflection(dT, lam_h, H, elev_deg, psi_deg, P_hPa=800.0, T=265.0):
    """Amplitude of the deflection by a sinusoidal temperature wave dT*cos(k x')*sech^2(z/H).
    dT: temperature amplitude [K]; lam_h: horizontal wavelength [m]; H: half-thickness [m].
    The slant path crosses several wavelengths inside a thick layer, which cancels (factor C)."""
    e, psi = np.radians(elev_deg), np.radians(psi_deg); k = 2 * np.pi / np.asarray(lam_h, float); dn = dn_dT(P_hPa, T) * dT
    kz = k * np.abs(np.cos(psi)) / np.tan(e); q = np.minimum(np.pi * kz * H / 2, 600); C = np.where(q < 1e-6, 1.0, q / np.sinh(np.maximum(q, 1e-12)))
    opl = dn * 2 * H / np.sin(e) * C
    return k * np.abs(np.sin(psi)) * opl, k * np.abs(np.cos(psi)) / np.sin(e) * opl


def billow_deflection_numeric(dT, lam_h, H, elev_deg, psi_deg, P_hPa=800.0, T=265.0, n=200001):
    """Brute-force path integral of the same wave (test of the closed form)."""
    e, psi = np.radians(elev_deg), np.radians(psi_deg); k = 2 * np.pi / lam_h; dn = dn_dT(P_hPa, T) * dT
    s = np.linspace(-14 * H / np.sin(e), 14 * H / np.sin(e), n); x, z = s * np.cos(e), s * np.sin(e); env = 1 / np.cosh(np.clip(z / H, -300, 300)) ** 2
    out = []
    for ph in np.linspace(0, np.pi, 13):
        a = k * np.cos(psi) * x + ph
        ny = -dn * env * k * np.sin(psi) * np.sin(a)
        nx = -dn * env * k * np.cos(psi) * np.sin(a); nz = dn * np.cos(a) * env * (-2 / H) * np.tanh(z / H)
        out.append((np.trapezoid(ny, s), np.trapezoid(-np.sin(e) * nx + np.cos(e) * nz, s)))
    o = np.abs(np.array(out)).max(0); return o[0], o[1]


def interface_deflection(dT, slope, elev_deg, psi_deg, P_hPa=800.0, T=265.0):
    """Corrugated thin inversion (temperature jump dT, maximum slope): horizontal and vertical deflection amplitudes.
    Valid for slope << tan(e)."""
    e, psi = np.radians(elev_deg), np.radians(psi_deg); dn = dn_dT(P_hPa, T) * dT
    return dn * slope * np.abs(np.sin(psi)) / np.sin(e), dn * slope * np.abs(np.cos(psi)) / np.sin(e) ** 2


def angular_period_vertical_path(lam_h, h, elev_deg, psi_deg=0.0):
    """Angular period [rad] seen by a target moving vertically: the footprint in a flat layer moves h*de/sin^2(e)."""
    e = np.radians(elev_deg); c = np.maximum(np.abs(np.cos(np.radians(psi_deg))), 1e-6); return lam_h / c * np.sin(e) ** 2 / h


def plume_tilt(dT, thickness, width, P_hPa=950.0, T=265.0):
    """Tilt from warm air (excess dT) of given optical thickness varying across `width` right in front of the lens [rad]."""
    return dn_dT(P_hPa, T) * dT * thickness / width
