"""Optical-turbulence, wind and temperature profiles used in ground-based astronomy.

Heights are metres. Cn2 in m^(-2/3). J = integral of Cn2 dz in m^(1/3).
Refractivity: n - 1 = 79e-6 P[hPa]/T[K] (visible light, dry air).
"""
import numpy as np
from . import ARCSEC

G = 9.80665
RD = 287.05


# ---------------------------------------------------------------- reference atmosphere
def standard_atmosphere(z, t0=288.15, p0=1013.25):
    """US Standard Atmosphere 1976 up to 47 km: temperature [K], pressure [hPa]. z above sea level."""
    z = np.atleast_1d(np.asarray(z, float))
    zb = np.array([0., 11e3, 20e3, 32e3, 47e3]); lr = np.array([-6.5e-3, 0., 1e-3, 2.8e-3, 0.])
    tb = [t0]; pb = [p0]
    for i in range(4):
        dz = zb[i + 1] - zb[i]
        tb.append(tb[i] + lr[i] * dz)
        pb.append(pb[i] * (np.exp(-G * dz / RD / tb[i]) if lr[i] == 0 else (tb[i + 1] / tb[i]) ** (-G / RD / lr[i])))
    i = np.clip(np.searchsorted(zb, z, side="right") - 1, 0, 4)
    dz = z - zb[i]; tb = np.array(tb); pb = np.array(pb)
    T = tb[i] + lr[i] * dz
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(lr[i] == 0, pb[i] * np.exp(-G * dz / RD / tb[i]), pb[i] * (T / tb[i]) ** (-G / RD / np.where(lr[i] == 0, 1, lr[i])))
    return T, p


def refractivity(P_hPa, T):
    return 79e-6 * np.asarray(P_hPa) / np.asarray(T)


def dn_dT(P_hPa, T):
    """Magnitude of dn/dT at constant pressure [1/K]."""
    return 79e-6 * np.asarray(P_hPa) / np.asarray(T) ** 2


# ---------------------------------------------------------------- Cn2 models (h above ground)
def hufnagel_valley(h, A=1.7e-14, v=21.0, hs=0.0):
    """Hufnagel-Valley; A = ground strength, v = rms wind 5-20 km [m/s]; hs = site altitude."""
    h = np.asarray(h, float); z = h + hs
    return (0.00594 * (v / 27.0) ** 2 * (1e-5 * z) ** 10 * np.exp(-z / 1000.0)
            + 2.7e-16 * np.exp(-z / 1500.0) + A * np.exp(-h / 100.0))


def slc_night(h):
    """Submarine Laser Communication night model."""
    h = np.maximum(np.asarray(h, float), 1.0)
    return np.select([h <= 18.5, h <= 110, h <= 1500, h <= 7200, h <= 20000],
                     [8.40e-15, 2.87e-12 / h ** 2, 2.5e-16, 8.87e-7 / h ** 3, 2.0e-16 / np.sqrt(h)], 0.0)


def surface_layer(h, cn2_1m, exponent=-2.0 / 3.0, top=30.0):
    """Extra surface-layer turbulence: cn2_1m at 1 m, power law, exponential cut-off at `top`.
    Exponent -4/3 free convection (day), about -2/3 neutral / stable night."""
    h = np.maximum(np.asarray(h, float), 0.5)
    return cn2_1m * h ** exponent * np.exp(-h / top)


def cn2_from_sounding(z, P_hPa, T, u, v):
    """Outer-scale (Tatarskii-type) estimate, HMNSP99 form as given by Ruggiero & DeBenedictis (2002).
    Returns mid-level heights and Cn2. Only as good as the sounding's vertical resolution."""
    z, P, T, u, v = (np.asarray(a, float) for a in (z, P_hPa, T, u, v))
    dz = np.diff(z); zm = 0.5 * (z[1:] + z[:-1]); Pm = np.sqrt(P[1:] * P[:-1]); Tm = 0.5 * (T[1:] + T[:-1])
    th = T * (1000.0 / P) ** 0.2857
    dT = np.diff(T) / dz; S = np.hypot(np.diff(u), np.diff(v)) / dz
    M = -(79e-6 * Pm / Tm) * np.diff(np.log(th)) / dz
    i_tp = tropopause_index(z, T); strat = zm > z[i_tp]
    expo = np.where(strat, 0.757 + 13.819 * S - 57.784 * dT, 0.362 + 16.728 * S - 192.347 * dT)
    return zm, 2.8 * M ** 2 * 0.1 ** (4.0 / 3.0) * 10 ** np.clip(expo, -3, 4)


def tropopause_index(z, T):
    """WMO lapse-rate tropopause (first level >5 km with mean lapse < 2 K/km over the next 2 km)."""
    z = np.asarray(z, float); T = np.asarray(T, float)
    for i in range(len(z) - 1):
        if z[i] < 5000: continue
        j = (z > z[i]) & (z <= z[i] + 2000)
        if j.any() and np.all((T[i] - T[j]) / (z[j] - z[i]) < 2e-3): return i
    return len(z) - 1


# ---------------------------------------------------------------- wind
def bufton_wind(h, vg=5.0, vt=30.0, ht=9400.0, lt=4800.0):
    """Bufton / Greenwood wind: ground wind vg plus Gaussian jet of extra speed vt at height ht."""
    return vg + vt * np.exp(-((np.asarray(h, float) - ht) / lt) ** 2)


# ---------------------------------------------------------------- integrals
def r0_from_J(J, lam=500e-9):
    return (0.423 * (2 * np.pi / lam) ** 2 * J) ** (-3.0 / 5.0)


def J_from_seeing(fwhm_arcsec, lam=500e-9):
    r0 = 0.98 * lam / (fwhm_arcsec / ARCSEC)
    return r0 ** (-5.0 / 3.0) / (0.423 * (2 * np.pi / lam) ** 2)


def seeing_from_J(J, lam=500e-9):
    return 0.98 * lam / r0_from_J(J, lam) * ARCSEC


class Atmosphere:
    """Discrete layers seen from the ground. h: height above the camera; dJ: Cn2 dz per layer (vertical);
    wspd, wdir: wind speed [m/s] and direction it blows FROM [deg]; L0: outer scale [m]."""

    def __init__(self, h, dJ, wspd=None, wdir=None, L0=25.0, name=""):
        self.h = np.asarray(h, float); self.dJ = np.asarray(dJ, float); n = len(self.h)
        self.wspd = np.zeros(n) if wspd is None else np.broadcast_to(np.asarray(wspd, float), n).copy()
        self.wdir = np.full(n, 270.0) if wdir is None else np.broadcast_to(np.asarray(wdir, float), n).copy()
        self.L0 = np.broadcast_to(np.asarray(L0, float), n).copy(); self.name = name

    @classmethod
    def from_model(cls, cn2, n=40, hmin=1.0, hmax=20e3, wind=None, wdir=270.0, L0=25.0, name=""):
        e = np.geomspace(hmin, hmax, n + 1); h = np.sqrt(e[1:] * e[:-1])
        sub = np.array([np.trapezoid(cn2(x), x) for x in (np.linspace(a, b, 24) for a, b in zip(e[:-1], e[1:]))])
        return cls(h, sub, None if wind is None else wind(h), wdir, L0, name)

    def scaled_to_seeing(self, fwhm_zenith_arcsec):
        f = J_from_seeing(fwhm_zenith_arcsec) / self.dJ.sum()
        return Atmosphere(self.h, self.dJ * f, self.wspd, self.wdir, self.L0, self.name)

    @property
    def J(self): return self.dJ.sum()

    def seeing(self, elev_deg=90.0, lam=500e-9): return seeing_from_J(self.J / np.sin(np.radians(elev_deg)), lam)

    def r0(self, elev_deg=90.0, lam=500e-9): return r0_from_J(self.J / np.sin(np.radians(elev_deg)), lam)

    def theta0(self, elev_deg=90.0, lam=500e-9):
        s = np.sin(np.radians(elev_deg)); return (2.914 * (2 * np.pi / lam) ** 2 * np.sum(self.dJ / s * (self.h / s) ** (5 / 3))) ** (-0.6) * ARCSEC

    def tau0(self, lam=500e-9): return (2.914 * (2 * np.pi / lam) ** 2 * np.sum(self.dJ * self.wspd ** (5 / 3))) ** (-0.6)

    def slant(self, elev_deg):
        """Slant distance [m] (flat layers; fine above ~3 deg) and slant-weighted J per layer."""
        s = np.sin(np.radians(elev_deg)); return self.h / s, self.dJ / s


def standard_cases():
    """Named atmospheres spanning good to very bad nights (zenith seeing at 500 nm set explicitly)."""
    jet = lambda v: (lambda h: bufton_wind(h, 5.0, v))
    c = {
        "excellent 0.7in": Atmosphere.from_model(lambda h: hufnagel_valley(h, 5e-15, 17), wind=jet(20)).scaled_to_seeing(0.7),
        "HV5/7": Atmosphere.from_model(lambda h: hufnagel_valley(h), wind=jet(30)),
        "SLC night": Atmosphere.from_model(slc_night, wind=jet(25)),
        "Beijing winter 2.0in": Atmosphere.from_model(lambda h: hufnagel_valley(h, 4e-14, 40), wind=jet(60)).scaled_to_seeing(2.0),
        "strong jet 3in": Atmosphere.from_model(lambda h: hufnagel_valley(h, 3e-14, 57), wind=jet(75)).scaled_to_seeing(3.0),
        "ground layer 4in": Atmosphere.from_model(lambda h: hufnagel_valley(h, 1.7e-13, 21) + surface_layer(h, 3e-13), wind=jet(30)).scaled_to_seeing(4.0),
    }
    for k, a in c.items(): a.name = k
    return c
