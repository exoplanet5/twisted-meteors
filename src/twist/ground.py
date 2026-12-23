"""The ground layer from physics: heat flux and wind in, turbulence out (Monin-Obukhov similarity).

Symbols: H surface heat flux [W/m2], positive = warm surface; u* friction velocity; T* = -H/(rho cp u*); L Obukhov length; zeta = z/L.
  CT2 z^(2/3)/T*^2 = 4.9 (1 - 6.1 zeta)^(-2/3)          warm surface   (Wyngaard 1971 with Andreas' 1988 constants)
                   = 4.9 (1 + 2.2 zeta^(2/3))           cold surface
  free-convection limit: CT2 = 2.7 (g/T)^(-2/3) (H/rho cp)^(4/3) z^(-4/3). Published versions differ by up to ~20 % in H.
  Cn2 = (79e-6 P/T^2)^2 CT2.   Outer scale from sigma_T of the same theory: von Karman L0 = 8 z (convective) to 12 z (neutral).
  Dissipation eps gives the inner scale l0 = 7.4 (nu^3/eps)^(1/4) and the eddy lifetime l^(2/3) eps^(-1/3).
"""
import numpy as np
from .atmosphere import hufnagel_valley, standard_atmosphere, dn_dT, seeing_from_J

G, KAP, CP, RD = 9.81, 0.40, 1005.0, 287.05
R_EARTH = 6.371e6


def _psi_m(z):
    z = np.asarray(z, float); x = (1 - 16 * np.minimum(z, 0)) ** 0.25
    un = 2 * np.log((1 + x) / 2) + np.log((1 + x ** 2) / 2) - 2 * np.arctan(x) + np.pi / 2
    return np.where(z < 0, un, -5 * np.clip(z, 0, 1) - 5 * np.log(np.maximum(z, 1.0)))


class Surface:
    """Solve u*, T*, L for heat flux H, wind U10 at 10 m, roughness z0. zi = depth of the warm mixed layer."""

    def __init__(self, H=-20.0, U10=3.0, z0=0.03, T=270.0, P=930.0, zi=1000.0):
        self.H, self.U10, self.z0, self.T, self.P = float(H), float(U10), float(z0), float(T), float(P); self.rho = P * 100 / RD / T; q = H / self.rho / CP
        self.wstar = (G / T * max(q, 0) * zi) ** (1 / 3); U = np.hypot(U10, 1.2 * self.wstar) if H > 0 else U10; us = KAP * max(U, 0.05) / np.log(10 / z0); self.limited = False
        if q < -1e-9:
            # Cold ground. With the log-linear wind law u* = un a L / (a L + 50), a = ln(10 m / z0), un = neutral value. The heat the wind can carry
            # down, u*^3 T / (kappa g L), has a largest value, reached at L* = 100 m / a where u* = 2/3 un. Below that flux there is one state
            # with L >= L* (found by bisection). If more is asked for, the layer is given that strongest sustained state and marked `limited`:
            # beyond it turbulence collapses into patches and similarity theory no longer holds.
            a = np.log(10 / z0); un = us; Ls = 100.0 / a; ust = lambda L_: un * a * L_ / (a * L_ + 50.0); flux = lambda L_: ust(L_) ** 3 * T / (KAP * G * L_)
            if -q >= flux(Ls): L, q, self.limited = Ls, -flux(Ls), True
            else:
                lo, hi = Ls, 1e9
                for _ in range(200): mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if flux(mid) > -q else (lo, mid)
                L = np.sqrt(lo * hi)
            us = ust(L)
        else:
            for _ in range(200):
                L = -us ** 3 * T / (KAP * G * q) if abs(q) > 1e-9 else 1e9; new = KAP * max(U, 0.05) / max(np.log(10 / z0) - float(_psi_m(10 / L)), 0.5)
                if abs(new - us) < 1e-7: break
                us = 0.5 * us + 0.5 * new
        self.us, self.L, self.q = us, L, q; self.Ts = -q / us; self.zi = zi; self.h_stable = 0.4 * np.sqrt(us * L / 1e-4) if q < 0 else np.inf; self.H_eff = q * self.rho * CP

    def ct2(self, z):
        z = np.maximum(np.asarray(z, float), 5 * self.z0); ze = z / self.L
        f = 4.9 * (1 - 6.1 * np.minimum(ze, 0)) ** (-2 / 3) * (ze < 0) + 4.9 * (1 + 2.2 * np.maximum(ze, 0) ** (2 / 3)) * (ze >= 0)
        top = np.exp(-(z / self.zi) ** 4) if self.q > 0 else np.clip(1 - z / max(self.h_stable, 5.0), 0, 1) ** 1.5
        return self.Ts ** 2 * z ** (-2 / 3) * f * top

    def cn2(self, z): return dn_dT(self.P, self.T) ** 2 * self.ct2(z)

    def eps(self, z):
        z = np.maximum(np.asarray(z, float), 5 * self.z0); ze = np.clip(z / self.L, -1e4, 1e4)
        f = np.where(ze < 0, (1 + 0.5 * np.abs(ze) ** (2 / 3)) ** 1.5, (1 + 2.5 * np.abs(ze) ** 0.6) ** 1.5); return np.maximum(self.us ** 3 / (KAP * z) * f, 1e-7)

    def wind(self, z):
        z = np.maximum(np.asarray(z, float), 1.5 * self.z0); return np.minimum(self.us / KAP * np.maximum(np.log(z / self.z0) - _psi_m(z / self.L), 0.1), max(3 * self.U10, 2.0))

    def outer(self, z):
        ze = np.asarray(z, float) / self.L; return np.where(ze < 0, 8 * z, 12 * z / (1 + 3 * np.maximum(ze, 0)))


def slant(z, elev_deg):
    """Distance along the line of sight to height z above the camera (round Earth)."""
    s = np.sin(np.radians(elev_deg)); z = np.asarray(z, float); return np.sqrt((R_EARTH * s) ** 2 + 2 * R_EARTH * z + z ** 2) - R_EARTH * s


class AirColumn:
    """Everything along a line of sight: ground layer from `Surface`, free air from Hufnagel-Valley scaled to `free_seeing` (zenith, arcsec)."""

    def __init__(self, surface, elev_deg, cam_height=1.6, free_seeing=1.0, jet=35.0, site_alt=600.0, wdir_rel=90.0, n=70, ztop=2e4):
        e = np.geomspace(0.05, ztop, n + 1); self.z = np.sqrt(e[1:] * e[:-1]); self.surface, self.elev, self.cam = surface, elev_deg, cam_height; h = self.z + cam_height; s = surface
        fa = lambda x: hufnagel_valley(x + site_alt, A=0.0, v=21.0, hs=0.0) * (1 - np.exp(-(x / 300.0) ** 2)); zz = np.geomspace(1, ztop, 3000); f = 10 ** 0; scale = (free_seeing / seeing_from_J(np.trapezoid(fa(zz), zz))) ** (5 / 3)
        sub = [np.linspace(a, b, 16) for a, b in zip(e[:-1], e[1:])]; self.J_ground = np.array([np.trapezoid(s.cn2(x + cam_height), x) for x in sub]); self.J_free = np.array([np.trapezoid(fa(x) * scale, x) for x in sub]); self.J_vert = self.J_ground + self.J_free
        self.d = slant(self.z, elev_deg); self.ds = np.diff(slant(e, elev_deg)); self.J = self.J_vert * self.ds / np.diff(e)
        g = self.J_ground / np.maximum(self.J_vert, 1e-40); self.L0 = np.exp(g * np.log(np.maximum(s.outer(h), 0.05)) + (1 - g) * np.log(25.0)); epsf = 1e-4 * np.exp(-h / 3000.0) + 1e-6
        self.eps = np.where(g > 0.5, s.eps(h), epsf); T, P = standard_atmosphere(h + site_alt); nu = 1.33e-5 * (T / 273.15) ** 1.75 * 1013.25 / P; self.l0 = 7.4 * (nu ** 3 / self.eps) ** 0.25
        self.wind = np.maximum(s.wind(np.minimum(h, 200.0)), 0) + jet * np.exp(-((h - 9400) / 4800) ** 2) * (h > 200); self.wdir_rel = np.full(n, float(wdir_rel)); self.ground_share = float(self.J_ground.sum() / self.J_vert.sum())

    # interface used by aoa.realise / aoa.spectrum
    def slant(self, elev_deg): return self.d, self.J

    @property
    def wspd(self): return self.wind

    @property
    def wdir(self): return self.wdir_rel + 180.0

    def seeing_los(self): return seeing_from_J(self.J.sum())

    def seeing_zenith(self): return seeing_from_J(self.J_vert.sum())


REGIMES = {   # name: H [W/m2], U10 [m/s], z0 [m], T [K], note
    "clear night, light wind": (-15, 2.0, 0.03, 268, "typical observing night"),
    "clear night, windy": (-50, 7.0, 0.03, 268, "strongest downward heat flux a clear night sustains"),
    "calm valley inversion": (-5, 0.7, 0.03, 262, "very stable, turbulence nearly off"),
    "city or rock after a hot day": (40, 1.5, 0.3, 290, "ground still gives off heat at night"),
    "warm lake, freezing air": (250, 5.0, 0.0005, 262, "steam fog; cold-air outbreak"),
    "open sea-ice lead": (500, 7.0, 0.0005, 250, "aircraft measurements exceed 500 W/m2"),
    "desert noon": (400, 3.0, 0.03, 308, "daytime maximum, no meteors visible"),
    "beyond nature: 1000 W/m2": (1000, 3.0, 0.03, 300, "extreme cold-air outbreak over a warm current"),
}


def surface(name): H, U, z0, T, _ = REGIMES[name]; return Surface(H, U, z0, T)
