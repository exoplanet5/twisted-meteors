"""Checks of the other modules."""
import sys, time, numpy as np; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from twist import ARCSEC, waves, vibration as vb, camera as cm, wiggle as wg, limits as lm, atmosphere as A, aoa
t0 = time.time(); ok = True
def check(name, got, want, tol):
    global ok; r = got / want - 1; p = abs(r) < tol; ok &= bool(p); print(f"[{'ok' if p else 'FAIL'}] {name}: got {got:.4g} want {want:.4g} ({r*100:+.1f}%)")
for e, psi, lam, H in ((9, 90, 30, 9), (35, 60, 200, 30), (9, 80, 100, 5)):
    a, n = waves.billow_deflection(1.0, lam, H, e, psi), waves.billow_deflection_numeric(1.0, lam, H, e, psi); check(f"billow horizontal e={e} psi={psi}", a[0], n[0], 0.02)
    if psi < 85: check(f"billow vertical   e={e} psi={psi}", a[1], n[1], 0.02)
# end-to-end: a known sinusoid must survive rendering and ridge extraction
cam = cm.CAMERAS["1DX 85mm f/1.2"]; om, f, amp = 14000.0, 20.0, 25.0; dt = 2e-4; T = 0.7; t = np.arange(int(T / dt)) * dt; rng = np.random.default_rng(0)
img = cm.streak_image(cam, om, T, 0 * t, amp * np.sin(2 * np.pi * f * t), dt, noise=0.03, rng=rng); x, y = wg.ridge(img); r = wg.analyse(x * cam.scale, y * cam.scale, 4 * cam.scale)
check("rendered sinusoid: period -> Hz", om / r["period"][0], f, 0.02); check("rendered sinusoid: semi-amplitude", r["amp"][0], amp, 0.06); print("   R2", round(float(r["R2"][0]), 3), "image", img.shape)
# fast path (PSF-time average) equals full rendering for turbulence
atm = A.Atmosphere([60.0, 800.0], [6e-11, 3e-11], [3, 8], L0=20.0); al, ac = aoa.realise(atm, cam.D, 9.0, om / ARCSEC, T, dt, rng); img = cm.streak_image(cam, om, T, al[0], ac[0], dt); x, y = wg.ridge(img)
s, ob = wg.observed_series(ac, dt, om, cam.psf_px * cam.scale, cam.scale); m = min(len(s), len(x)); a, b = wg.detrend(s[:m], ob[0][:m]), wg.detrend(s[:m], y[:m] * cam.scale)
check("fast path vs rendering, rms", a.std(), b.std(), 0.12); check("fast path vs rendering, correlation", np.corrcoef(a, b)[0, 1], 1.0, 0.05)
x = vb.resonant_noise(20000, 1e-3, 20.0, 0.02, 10.0, rng, n=20); check("resonant noise rms", x.std(), 10.0, 0.15)
check("torsion resonance 1000 Nm/rad, 0.0633 kg m2 [Hz]", vb.torsion_frequency(1000, 0.0633), 20.0, 0.01)
check("air density 90 km", lm.air_density(90e3), 3.416e-6, 0.01)
print("mirror step estimate", round(vb.mirror_step(), 1), "arcsec"); print("helix needed for 25 arcsec, 20 Hz, 480 km: a, v, acc =", [float(f'{q:.3g}') for q in lm.helix_requirement(25, 20, 480)], " available (1 g, 85 km):", float(f"{lm.lateral_acceleration_limit(1e-3, 85e3):.3g}"), "m/s2")
print("ALL OK" if ok else "SOME FAILED", f"{time.time()-t0:.1f}s")
