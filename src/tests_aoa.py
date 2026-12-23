"""Checks of the AoA engine against textbook results and brute-force phase screens."""
import sys, time, numpy as np; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from twist import ARCSEC, atmosphere as A, aoa
t0 = time.time(); ok = True
def check(name, got, want, tol):
    global ok; r = got / want - 1; p = abs(r) < tol; ok &= p; print(f"[{'ok' if p else 'FAIL'}] {name}: got {got:.4g} want {want:.4g} ({r*100:+.1f}%)")
# 1 closed forms
check("G-tilt coefficient 2.84", aoa.tilt_variance(0.1, 1.0) * 0.1 ** (1 / 3), 2.84, 0.01)
J = A.J_from_seeing(1.0); r0 = A.r0_from_J(J); check("r0 for 1 arcsec at 500 nm [m]", r0, 0.1011, 0.01)
check("sigma = sqrt(0.170)(lam/D)(D/r0)^(5/6)", np.sqrt(aoa.tilt_variance(0.1, J)), np.sqrt(0.170) * 5e-6 * (0.1 / r0) ** (5 / 6), 0.02)
hv = A.standard_cases()["HV5/7"]; check("HV5/7 r0 [m]", hv.r0(), 0.05, 0.03); check("HV5/7 theta0 [urad]", hv.theta0() / ARCSEC * 1e6, 7.0, 0.06)
# 2 spectra integrate to the variance, and synthesis reproduces it
one = A.Atmosphere([1000.0], [J], [0.0], L0=20.0); D = 0.07; w = 0.07
v2 = aoa.tilt_variance(D, J, 20.0, d=1000.0) * ARCSEC ** 2
f = np.geomspace(1e-4, 3e5, 6000); check("across PSD integral", np.trapezoid(aoa.spectrum(one, D, 90, w, f), f), v2, 0.03); check("along PSD integral", np.trapezoid(aoa.spectrum(one, D, 90, w, f, axis="along"), f), v2, 0.03)
al, ac = aoa.realise(one, D, 90, w, 4.0, 2e-4, np.random.default_rng(1), n=60); check("synthesis variance across", (ac ** 2).mean(), v2, 0.08); check("synthesis variance along", (al ** 2).mean(), v2, 0.08)
# 2b layers with oblique wind and slow target: variances and cross-covariance of the matrix synthesis
two = A.Atmosphere([500.0, 5000.0], [J, J], [15.0, 40.0], [200.0, 310.0], L0=20.0); fs = np.geomspace(1e-4, 5e3, 4000)
al, ac = aoa.realise(two, 0.1, 40, 1.5e-4, 8.0, 1e-3, np.random.default_rng(3), motion_pa_deg=120, n=300, pad=8); M = aoa._matrix(two, 0.1, 40, 1.5e-4, fs, 120, 0, 550e-9) * 2 * ARCSEC ** 2
check("matrix synthesis: along variance", (al ** 2).mean(), np.trapezoid(M[0], fs), 0.06); check("matrix synthesis: across variance", (ac ** 2).mean(), np.trapezoid(M[1], fs), 0.06)
check("matrix synthesis: isotropy (sum rule)", np.trapezoid(M[0] + M[1], fs), 2 * sum(aoa.tilt_variance(0.1, J / np.sin(np.radians(40)), 20.0, d=h / np.sin(np.radians(40))) for h in (500, 5000)) * ARCSEC ** 2, 0.03)
# 3 brute force: 2-D von Karman phase screens, gradient averaged over the aperture, footprint moved in a straight line
def screens(n, nx, ny, dx, J, L0, lam, rng):
    kx = 2 * np.pi * np.fft.fftfreq(nx, dx); ky = 2 * np.pi * np.fft.fftfreq(ny, dx); K2 = kx[:, None] ** 2 + ky[None] ** 2; k0 = 2 * np.pi / L0
    W = 2 * np.pi * 0.033 * J * (K2 + k0 ** 2) ** (-11 / 6); W[0, 0] = 0; dk = (kx[1]) * (ky[1])   # optical-path PSD (phase/k)
    xx = (np.arange(nx) - nx // 2) * dx; yy = (np.arange(ny) - ny // 2) * dx; ap = np.hypot(xx[:, None], yy[None]) <= D / 2; H = np.fft.fft2(np.fft.ifftshift(ap / ap.sum()))
    for _ in range(n):
        z = (rng.standard_normal((nx, ny)) + 1j * rng.standard_normal((nx, ny))) * np.sqrt(W * dk) * nx * ny
        g = np.fft.ifft2(z * 1j * ky[None] * H); yield g.real; yield g.imag
rng = np.random.default_rng(2); dx = 0.01; nx, ny = 4096, 4096; L0 = 8.0; pk = 0; nn = 0; var = []
for g in screens(3, nx, ny, dx, J, L0, 5e-7, rng):
    cut = g[:, ::64]; var.append(cut.var()); q = np.fft.rfft(cut, axis=0); pk = pk + (abs(q) ** 2).mean(1); nn += 1
k = 2 * np.pi * np.fft.rfftfreq(nx, dx); Psc = pk / nn * dx / (2 * np.pi * nx)                      # two-sided per rad/m
check("phase-screen variance", np.mean(var), aoa.tilt_variance(D, J, L0), 0.10)
k1, PT, PL = aoa.layer_spectra(D, L0, 0.0)
for a, b in ((0.8, 3), (3, 12), (12, 40)):
    m = (k > a) & (k < b); th = np.exp(np.interp(np.log(k[m]), np.log(k1), np.log(PT * J))); check(f"phase-screen transverse PSD, k {a}-{b} rad/m", Psc[m].sum(), th.sum(), 0.12)
print("ALL OK" if ok else "SOME FAILED", f"{time.time()-t0:.1f}s")
