"""Solid (three-dimensional, organised) structures in the refractive index. Each gives grad n at points (x along view, y right, z above ground) and the
stretches of the line of sight that cross it. kappa = -dn/dT = 79e-6 P/T^2 per kelvin."""
import numpy as np, torch
from .atmosphere import dn_dT


class Solid:
    zlo, zhi, step, smax = 0.0, 1e9, 1.0, 5e4
    layered = True          # stretches along the view are set by height, so they differ from ray to ray

    def segments(self, e0, cam):
        s = np.sin(e0); a, b = max((self.zlo - cam) / s, 0.0), min((self.zhi - cam) / s, self.smax)
        if b <= a: return []
        n = int(np.clip(np.ceil((b - a) / self.step), 8, 1500)); x = np.linspace(a, b, n + 1); return list(zip(x[:-1], x[1:]))


class WavyInversion(Solid):
    """Temperature step dT over thickness `thick` at height zi, carried up and down by a wave: isotherm displacement a cos(k x' - omega t) exp(-k|z-zi|).
    lam wavelength, slope = largest slope of the interface (breaking near 0.5-1), psi angle between wave vector and view azimuth, c phase speed."""

    def __init__(self, dT=5.0, thick=3.0, zi=30.0, lam=60.0, slope=0.3, psi_deg=45.0, c=1.0, P=930.0, T=268.0, phase=0.0, cam=1.6, packet=None):
        self.k = 2 * np.pi / lam; self.a = slope / self.k; self.dT, self.th, self.zi, self.c, self.phase, self.packet = dT, thick, zi, c, phase, packet; self.kx, self.ky = self.k * np.cos(np.radians(psi_deg)), self.k * np.sin(np.radians(psi_deg)); self.kap = dn_dT(P, T)
        m = self.a + 3.0 * thick; self.zlo, self.zhi = max(zi - m, 0.0), zi + m; self.step = min(thick / 3, lam / 25)

    def segments(self, e0, cam):
        self.step_s = self.step; s = np.sin(e0); old = self.step; self.step = min(self.th / 3 / s, 2 * np.pi / max(abs(self.kx), 1e-9) / 25, 2 * np.pi / self.k / 6 / max(s, 0.02)); r = super().segments(e0, cam); self.step = old; return r

    def grad(self, x, y, z, t):
        q = self.kx * x + self.ky * y - self.k * self.c * t + self.phase; dz = z - self.zi; ex = torch.exp(-self.k * dz.abs()); ze = self.a * torch.cos(q) * ex; f = (dz - ze) / (self.th / 2); dTdf = self.dT / 2 / torch.cosh(torch.clamp(f, -30, 30)) ** 2; m = -self.kap * dTdf / (self.th / 2)
        s_ = self.a * torch.sin(q) * ex; return m * self.kx * s_, m * self.ky * s_, m * (1 + torch.sign(dz) * self.k * ze)


class VortexStreet(Solid):
    """Warm eddies shed by an obstacle upwind of the lens (upright post, person, wall edge): the one natural source of a steady 5-30 Hz beat.
    Shedding rate f = 0.21 V/size; a sight line that crosses both staggered rows beats at 2 f. Upright eddies bend light only sideways. dT: excess temperature of the eddy cores; dist: distance in front of the lens."""

    layered = False         # fixed distance in front of the lens

    def __init__(self, size=0.05, V=4.0, dT=2.0, dist=0.5, P=930.0, T=268.0, spread=0.35):
        self.f = 0.21 * V / size; self.U = 0.85 * V; self.sp = self.U / self.f; self.dT, self.dist, self.r = dT, dist, spread * size * 1.3; self.b = 0.14 * self.sp; self.kap = dn_dT(P, T); self.step = self.r / 3

    def segments(self, e0, cam):
        w = (self.b + 4 * self.r) / np.cos(e0); c = self.dist / np.cos(e0); a, b = max(c - w, 0.0), c + w      # the eddies stand at HORIZONTAL distance dist
        n = max(int((b - a) / self.step), 12); x = np.linspace(a, b, n + 1); return list(zip(x[:-1], x[1:]))

    def grad(self, x, y, z, t):
        gx = torch.zeros_like(x); gy = torch.zeros_like(x)
        for row in (0, 1):                                                     # two staggered rows drifting to the right (+y)
            xc = self.dist + (self.b if row else -self.b); u = (y - self.U * t) / self.sp - 0.5 * row; dy = (u - torch.round(u)) * self.sp; dx = x - xc; g = self.dT * torch.exp(-(dx ** 2 + dy ** 2) / (2 * self.r ** 2)); gx += self.kap * g * dx / self.r ** 2; gy += self.kap * g * dy / self.r ** 2
        return gx, gy, torch.zeros_like(x)


class GridField(Solid):
    """Temperature field from the flow solver, periodic in its two horizontal directions, blown along by the wind (frozen).
    theta (nx, ny, nz) [K] on spacing (dx, dy, dz); psi: angle of its x axis from the view azimuth; z0: height of its lowest cell above ground."""

    def __init__(self, theta, dx, dy, dz, z0=0.0, psi_deg=0.0, U=0.0, V=0.0, P=930.0, T=268.0, scale=1.0, shift=(0.0, 0.0), step=None, pre=None):
        """pre = (tensor of temperature differences per cell along x, y, z; shape of the field): shared between many fields that differ only in size and
        strength, so that nothing large is built per field. Then `theta` is ignored."""
        self.kap = dn_dT(P, T); self.fac = None
        if pre is not None:
            self.g, self.n = pre; self.fac = torch.tensor([-self.kap * scale / dx, -self.kap * scale / dy, -self.kap * scale / dz], dtype=torch.float64); self.h = (dx, dy, dz); self.z0, self.U, self.V, self.shift = z0, U, V, shift; p = np.radians(psi_deg); self.cp, self.sp = np.cos(p), np.sin(p); self.zlo, self.zhi = z0, z0 + dz * (self.n[2] - 1); self.step = step or min(dx, dz); return
        th = np.asarray(theta, float) * scale; g = [np.gradient(np.concatenate([th[-1:], th, th[:1]], 0), dx, axis=0)[1:-1], np.gradient(np.concatenate([th[:, -1:], th, th[:, :1]], 1), dy, axis=1)[:, 1:-1] if th.shape[1] > 1 else np.zeros_like(th), np.gradient(th, dz, axis=2)]
        self.g = torch.tensor(np.stack(g, -1) * -self.kap, dtype=torch.float32); self.n = th.shape; self.h = (dx, dy, dz); self.z0, self.U, self.V, self.shift = z0, U, V, shift; p = np.radians(psi_deg); self.cp, self.sp = np.cos(p), np.sin(p); self.zlo, self.zhi = z0, z0 + dz * (th.shape[2] - 1); self.step = step or min(dx, dz)

    def segments(self, e0, cam):
        old = self.step; self.step = min(old * 2, old / max(np.sin(e0), 0.35)); r = super().segments(e0, cam); self.step = old; return r

    def grad(self, x, y, z, t):
        X = (self.cp * x + self.sp * y - self.U * t + self.shift[0]) / self.h[0]; Y = (-self.sp * x + self.cp * y - self.V * t + self.shift[1]) / self.h[1]; Z = torch.clamp((z - self.z0) / self.h[2], 0, self.n[2] - 1.001); i, j, k = torch.floor(X), torch.floor(Y), torch.floor(Z); a, b, c = (X - i), (Y - j), (Z - k); i, j, k = i.long() % self.n[0], j.long() % self.n[1], k.long(); i1, j1_, out = (i + 1) % self.n[0], (j + 1) % self.n[1], 0
        for ii, wa in ((i, 1 - a), (i1, a)):
            for jj, wb in ((j, 1 - b), (j1_, b)):
                for kk, wc in ((k, 1 - c), (k + 1, c)): out = out + self.g[ii, jj, kk].to(x.dtype) * (wa * wb * wc)[:, None]
        if self.fac is not None: out = out * self.fac
        gx = self.cp * out[:, 0] - self.sp * out[:, 1]; gy = self.sp * out[:, 0] + self.cp * out[:, 1]; return gx, gy, out[:, 2]

    @staticmethod
    def index_gradients(theta):
        """Temperature differences per cell along the three grid directions (periodic in x and y), for `pre`."""
        th = np.asarray(theta, np.float32); g = [np.gradient(np.concatenate([th[-1:], th, th[:1]], 0), axis=0)[1:-1], np.gradient(np.concatenate([th[:, -1:], th, th[:, :1]], 1), axis=1)[:, 1:-1] if th.shape[1] > 1 else np.zeros_like(th), np.gradient(th, axis=2)]; return torch.tensor(np.stack(g, -1), dtype=torch.float32), th.shape
