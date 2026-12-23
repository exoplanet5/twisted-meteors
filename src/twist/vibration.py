"""Camera and mount motion as angular displacement of the image [arcsec]."""
import numpy as np
from . import ARCSEC


def ring_down(t, f, zeta, amp, phase=0.0, t0=0.0):
    """Damped oscillation starting at t0: amp*exp(-2 pi f zeta (t-t0))*sin(2 pi f sqrt(1-zeta^2)(t-t0)+phase)."""
    u = np.asarray(t, float) - t0; w = 2 * np.pi * f
    return np.where(u >= 0, amp * np.exp(-np.clip(w * zeta * u, 0, 700)) * np.sin(w * np.sqrt(1 - zeta ** 2) * u + phase), 0.0)


def resonant_noise(nt, dt, f, zeta, rms, rng, n=1, corner=1.0):
    """Lightly damped mode driven by wind-like force noise (flat below `corner` Hz, falling as f^(-5/3) above)."""
    N = int(2 ** np.ceil(np.log2(nt * 4))); fr = np.fft.rfftfreq(N, dt); H2 = 1 / ((1 - (fr / f) ** 2) ** 2 + (2 * zeta * fr / f) ** 2)
    S = H2 * (1 + (fr / corner) ** 2) ** (-5 / 6); S[0] = 0
    z = (rng.standard_normal((n, len(fr))) + 1j * rng.standard_normal((n, len(fr)))) * np.sqrt(S)
    x = np.fft.irfft(z, N, axis=-1); return x[:, :nt] * rms / np.sqrt(np.mean(x ** 2))


def torsion_frequency(K, I):
    """Resonance [Hz] of inertia I [kg m^2] on torsional stiffness K [N m/rad]."""
    return np.sqrt(K / I) / 2 / np.pi


def mirror_step(I_mirror=5e-6, swing_deg=45.0, I_camera=0.012):
    """Pitch kick [arcsec] from angular-momentum conservation when the mirror flips: the body turns back by I_m/I_c * swing."""
    return np.radians(swing_deg) * I_mirror / I_camera * ARCSEC


def star_blur_fraction(amp_rms, limit_rms):
    """Largest fraction of the exposure during which a motion of rms amp_rms can act without exceeding limit_rms of extra blur."""
    return np.minimum(1.0, (np.asarray(limit_rms) / np.asarray(amp_rms)) ** 2)
