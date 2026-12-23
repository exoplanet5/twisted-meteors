"""Could the meteoroid itself fly a helix, or the train drift, with the observed amplitude?"""
import numpy as np
from .atmosphere import standard_atmosphere


def air_density(h_m):
    """Rough neutral density [kg/m^3], log-linear fit through US Std Atm 1976 table values 70-110 km."""
    z = np.array([70, 75, 80, 85, 90, 95, 100, 105, 110]) * 1e3; r = np.array([8.283e-5, 3.992e-5, 1.846e-5, 8.220e-6, 3.416e-6, 1.393e-6, 5.604e-7, 2.325e-7, 9.708e-8])
    return np.exp(np.interp(h_m, z, np.log(r)))


def lateral_acceleration_limit(m_kg, h_m, v=35e3, rho_m=2600.0, CL=1.0):
    """Upper limit of the sideways acceleration [m/s^2] of a compact meteoroid: 0.5 CL rho v^2 A/m."""
    A = np.pi * (3 * m_kg / (4 * np.pi * rho_m)) ** (2 / 3); return 0.5 * CL * air_density(h_m) * v ** 2 * A / m_kg


def helix_requirement(amp_arcsec, f_hz, range_km):
    """Linear semi-amplitude [m], speed [m/s] and acceleration [m/s^2] if the wiggle were real motion at that range."""
    a = amp_arcsec / 206264.8 * range_km * 1e3; w = 2 * np.pi * f_hz; return a, a * w, a * w ** 2


def train_drift(wind_ms, seconds, range_km):
    """Apparent drift [arcsec] of a luminous train carried by the wind."""
    return wind_ms * seconds / (range_km * 1e3) * 206264.8
