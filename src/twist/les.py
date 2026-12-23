"""Compact large-eddy solver for the ground layer (Boussinesq, staggered grid, GPU). Periodic sideways, solid ground, free-slip lid.
  du/dt = -div(uu) - grad p + g theta'/theta0 z + div(2 nu_t S);  dtheta/dt = -div(u theta) + div(nu_t/Pr grad theta);  div u = 0
Second-order central momentum fluxes, limited second-order upwind-biased temperature fluxes (no false over- or undershoots; the unlimited scheme
is U + (D-U)/6 + (U-UU)/3, kappa = -1/3: measured order 2.0, and it smears a 7-cell peak to 0.63 of its height), Smagorinsky with stability
correction, Adams-Bashforth steps, exact FFT/cosine pressure solve. Ground: log-law drag and a prescribed heat flux."""
import numpy as np, torch, time
G = 9.81


class LES:
    def __init__(self, n, h, theta, u, v=None, th0=268.0, Q0=0.0, z0=0.0, cs=0.16, pr=0.5, nu0=1e-5, device=None, seed=0, noise=0.05, noise_z=None, sponge=0.0):
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu"); self.n, self.h = n, h; f = lambda a: torch.tensor(np.broadcast_to(np.asarray(a, np.float32)[None, None], n).copy(), device=self.dev); g = torch.Generator().manual_seed(seed); w = torch.ones(n[2]) if noise_z is None else torch.tensor(np.asarray(noise_z, np.float32)); r = lambda: (noise * w * (torch.rand(*n, generator=g) - 0.5)).to(self.dev)
        self.th = f(theta) + r(); self.u = f(u) + r(); self.v = f(np.zeros(n[2]) if v is None else v) + (r() if n[1] > 1 else 0); self.w = torch.zeros(n, device=self.dev); self.th0, self.Q0, self.z0, self.cs, self.pr, self.nu0, self.t, self.old = th0, Q0, z0, cs, pr, nu0, 0.0, None; self.ubar = torch.tensor(np.asarray(u, np.float32), device=self.dev); self.sponge = sponge; self.thbar = torch.tensor(np.asarray(theta, np.float32), device=self.dev)
        k = lambda m, d: (2 * np.cos(2 * np.pi * np.fft.fftfreq(m)) - 2) / d ** 2; kz = (2 * np.cos(np.pi * np.arange(n[2] + 1) / n[2]) - 2) / h[2] ** 2; L = k(n[0], h[0])[:, None, None] + k(n[1], h[1])[None, :, None] + kz[None, None]; L[0, 0, 0] = 1; self.iL = torch.tensor((1 / L).astype(np.float32), device=self.dev); self.iL[0, 0, 0] = 0

    @staticmethod
    def up(a):                                                                  # value in the cell above (copy at the lid)
        return torch.cat([a[:, :, 1:], a[:, :, -1:]], 2)

    @staticmethod
    def dn(a): return torch.cat([a[:, :, :1], a[:, :, :-1]], 2)

    def project(self, dt):
        dx, dy, dz = self.h; wt = torch.cat([self.w[:, :, 1:], torch.zeros_like(self.w[:, :, :1])], 2); div = (torch.roll(self.u, -1, 0) - self.u) / dx + (torch.roll(self.v, -1, 1) - self.v) / dy + (wt - self.w) / dz
        q = torch.fft.rfft(torch.cat([div, div.flip(2)], 2), dim=2); q = torch.fft.fft(torch.fft.fft(q, dim=1), dim=0) * self.iL; q = torch.fft.ifft(torch.fft.ifft(q, dim=0), dim=1); p = torch.fft.irfft(q * torch.exp(torch.zeros(1, device=self.dev)), n=2 * self.n[2], dim=2)[:, :, : self.n[2]]
        self.u = self.u - (p - torch.roll(p, 1, 0)) / dx; self.v = self.v - (p - torch.roll(p, 1, 1)) / dy; g = (p - self.dn(p)) / dz; g[:, :, 0] = 0; self.w = self.w - g

    def rhs(self):
        u, v, w, th = self.u, self.v, self.w, self.th; dx, dy, dz = self.h; R = torch.roll; up, dn = self.up, self.dn; wt = torch.cat([w[:, :, 1:], torch.zeros_like(w[:, :, :1])], 2)
        ux = (R(u, -1, 0) - u) / dx; vy = (R(v, -1, 1) - v) / dy; wz = (wt - w) / dz; uy = (u - R(u, 1, 1)) / dy; vx = (v - R(v, 1, 0)) / dx; uz = (u - dn(u)) / dz; wx = (w - R(w, 1, 0)) / dx; vz = (v - dn(v)) / dz; wy = (w - R(w, 1, 1)) / dy
        S2 = 2 * (ux ** 2 + vy ** 2 + wz ** 2) + 0.5 * ((uy + vx) ** 2 + R(uy + vx, -1, 0) ** 2) + 0.5 * ((uz + wx) ** 2 + up(uz + wx) ** 2) + 0.5 * ((vz + wy) ** 2 + up(vz + wy) ** 2); N2 = G / self.th0 * (up(th) - dn(th)) / (2 * dz); d = (dx * (dy if self.n[1] > 1 else dx) * dz) ** (1 / 3)
        nt = (self.cs * d) ** 2 * torch.sqrt(torch.clamp(S2 - N2 / self.pr, min=0)) + self.nu0; self.nt = nt
        c = lambda a, b: 0.5 * (a + b); nxy = 0.25 * (nt + R(nt, 1, 0) + R(nt, 1, 1) + R(R(nt, 1, 0), 1, 1)); nxz = 0.25 * (nt + R(nt, 1, 0) + dn(nt) + R(dn(nt), 1, 0)); nyz = 0.25 * (nt + R(nt, 1, 1) + dn(nt) + R(dn(nt), 1, 1))
        Fxx = -c(u, R(u, -1, 0)) ** 2 + 2 * nt * ux; Fyy = -c(v, R(v, -1, 1)) ** 2 + 2 * nt * vy; Fzz = -c(w, wt) ** 2 + 2 * nt * wz
        Fxy = -c(u, R(u, 1, 1)) * c(v, R(v, 1, 0)) + nxy * (uy + vx); Fxz = -c(u, dn(u)) * c(w, R(w, 1, 0)) + nxz * (uz + wx); Fyz = -c(v, dn(v)) * c(w, R(w, 1, 1)) + nyz * (vz + wy)
        if self.z0 > 0: cd = (0.4 / np.log(0.5 * dz / self.z0)) ** 2; sp = torch.sqrt(u[:, :, 0] ** 2 + v[:, :, 0] ** 2 + 0.01); Fxz[:, :, 0] = cd * sp * u[:, :, 0]; Fyz[:, :, 0] = cd * sp * v[:, :, 0]
        else: Fxz[:, :, 0] = 0; Fyz[:, :, 0] = 0
        top = lambda F: torch.cat([F[:, :, 1:], torch.zeros_like(F[:, :, :1])], 2)
        ru = (Fxx - R(Fxx, 1, 0)) / dx + (R(Fxy, -1, 1) - Fxy) / dy + (top(Fxz) - Fxz) / dz; rv = (R(Fxy, -1, 0) - Fxy) / dx + (Fyy - R(Fyy, 1, 1)) / dy + (top(Fyz) - Fyz) / dz
        thp = th - th.mean((0, 1), keepdim=True); rw = (R(Fxz, -1, 0) - Fxz) / dx + (R(Fyz, -1, 1) - Fyz) / dy + (Fzz - dn(Fzz)) / dz + G / self.th0 * c(thp, dn(thp)); rw[:, :, 0] = 0
        if self.z0 > 0: ru = ru + (self.ubar.mean() - u.mean()) / 5.0                       # keep the mean wind
        def flux(vel, a, axis):
            if axis == 2: m, m2, p1 = dn(a), dn(dn(a)), up(a)
            else: m, m2, p1 = R(a, 1, axis), R(a, 2, axis), R(a, -1, axis)
            lim = lambda r: torch.clamp(torch.minimum(torch.minimum(2 * r, (1 + 2 * r) / 3), torch.full_like(r, 2.0)), min=0); e = 1e-9; dc = a - m; s = torch.where(dc.abs() < e, torch.full_like(dc, e), dc); pos = m + 0.5 * lim((m - m2) / s) * dc; neg = a - 0.5 * lim((p1 - a) / s) * dc; return vel * torch.where(vel > 0, pos, neg)
        k = nt / self.pr; Tx = -flux(u, th, 0) + c(k, R(k, 1, 0)) * (th - R(th, 1, 0)) / dx; Ty = -flux(v, th, 1) + c(k, R(k, 1, 1)) * (th - R(th, 1, 1)) / dy; Tz = -flux(w, th, 2) + c(k, dn(k)) * (th - dn(th)) / dz; Tz[:, :, 0] = -self.Q0
        rt = (R(Tx, -1, 0) - Tx) / dx + (R(Ty, -1, 1) - Ty) / dy + (top(Tz) - Tz) / dz; return ru, rv, rw, rt

    def run(self, seconds, cfl=0.35, report=0, stop_wall=None, hook=None):
        t0 = time.time(); end = self.t + seconds; i = 0; dt = None; hx = min(self.h[0], self.h[2], self.h[1] if self.n[1] > 1 else 1e9)
        while self.t < end - 1e-6:
            if i % 8 == 0:
                m = float((self.u.abs() / self.h[0] + self.v.abs() / self.h[1] * (self.n[1] > 1) + self.w.abs() / self.h[2]).max()); nm = float(self.nt.max()) if hasattr(self, "nt") else 0; new = min(cfl / max(m, 1e-6), 0.12 * hx ** 2 / max(nm / self.pr, 1e-9), 0.5)
                if dt is None or abs(new / dt - 1) > 0.05: dt = new; self.old = None
            r = self.rhs(); a, b = (1.5, -0.5) if self.old is not None else (1.0, 0.0); o = self.old or r; self.u = self.u + dt * (a * r[0] + b * o[0]); self.v = self.v + dt * (a * r[1] + b * o[1]); self.w = self.w + dt * (a * r[2] + b * o[2]); self.th = self.th + dt * (a * r[3] + b * o[3]); self.old = r; self.project(dt); self.t += dt; i += 1
            if report and i % report == 0: print(f"t={self.t:.1f} dt={dt:.4f} umax={float(self.u.abs().max()):.2f} wmax={float(self.w.abs().max()):.2f} th {float(self.th.min()):.2f}..{float(self.th.max()):.2f} wall {time.time()-t0:.0f}s", flush=True)
            if hook and i % 40 == 0: hook(self)
            if stop_wall and time.time() - t0 > stop_wall: break
        return i

    def field(self): return self.th.cpu().numpy()
