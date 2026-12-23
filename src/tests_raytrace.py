"""Checks of the ground layer and the 3-D ray tracer."""
import sys, time, numpy as np; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from twist import ARCSEC, ground as gr, raytrace as rt, coherent as co, aoa, waves, lab; t0 = time.time(); ok = True
def check(n, got, want, tol):
    global ok; r = got / want - 1; p = abs(r) < tol; ok &= bool(p); print(f"[{'ok' if p else 'FAIL'}] {n}: got {got:.4g} want {want:.4g} ({100*r:+.1f}%)")
rng = np.random.default_rng(1); s = gr.surface("warm lake, freezing air"); D = 0.071
c = gr.AirColumn(s, 9.0, n=36); v = []
for r in range(40): tu = rt.Turbulence(c, D, rng, nk=36); a = rt.trace(np.stack([np.zeros(24), rng.uniform(-.5, .5, 24)], -1), rng.uniform(0, 100, 24), 9.0, tu, iters=1)[:, 0]; src = 0; v.append(a)
rngv = np.random.default_rng(0); x = np.array(v)[..., 0].ravel(); th = sum(aoa.tilt_variance(D, j, L, d=d) for j, L, d in zip(c.J, c.L0, c.d)); check("turbulence: one-axis tilt variance, ray tracer vs theory", x.var(), th, 0.15)
# solids against closed forms
w = co.WavyInversion(dT=2.0, thick=1.0, zi=3000.0, lam=400.0, slope=0.02, psi_deg=60.0, c=0.0); y = np.linspace(-0.06, 0.06, 160); im, parts, _ = rt.trace(np.stack([y, 0 * y], -1), 0 * y, 30.0, None, (w,), return_parts=True); h, ve = waves.interface_deflection(2.0, 0.02, 30.0, 60.0, 930.0, 268.0)
check("thin wavy inversion, sideways amplitude vs formula", np.ptp(parts["solid0"][:, 0, 0]) / 2, h, 0.08); check("thin wavy inversion, vertical amplitude vs formula", np.ptp(parts["solid0"][:, 0, 1]) / 2, ve, 0.08)
z = np.linspace(0, 40, 321); th3 = np.tile((3.0 * np.exp(-((z - 20) / 4) ** 2))[None, None], (64, 1, 1)) * np.sin(2 * np.pi * np.arange(64) / 64)[:, None, None]; g = co.GridField(th3, 0.5, 1.0, z[1], z0=400.0, psi_deg=90.0, step=0.25); y = np.linspace(-0.12, 0.12, 400); _, parts, _ = rt.trace(np.stack([y, 0 * y], -1), 0 * y, 30.0, None, (g,), return_parts=True)
check("grid field: wave of known strength", np.ptp(parts["solid0"][:, 0, 0]) / 2, 2 * np.pi / 32 * g.kap * 3.0 * 4 * np.sqrt(np.pi) / np.sin(np.radians(30)), 0.08)
z = np.linspace(0, 12, 97); lay = co.GridField(np.tile((1.0 / (1 + np.exp(-(z - 6) * 4)))[None, None] * 5.0, (8, 1, 1)), 1.0, 1.0, z[1], z0=100.0, step=0.05); q = np.radians(np.linspace(-1, 1, 9)); _, parts, _ = rt.trace(np.stack([0 * q, q], -1), 0 * q, 5.0, None, (lay,), iters=1, return_parts=True)
check("level layer met by every ray of a falling streak: bending at 4 deg", abs(parts["solid0"][0, 0, 1]), lay.kap * 5.0 / np.tan(np.radians(4)), 0.02); check("  and at 6 deg", abs(parts["solid0"][-1, 0, 1]), lay.kap * 5.0 / np.tan(np.radians(6)), 0.02)
# round Earth: a level layer 1500 m up is met more steeply than the ray left the camera, cos(e_layer) = cos(e) R / (R + h)
hi = co.GridField(np.tile((1.0 / (1 + np.exp(-(z - 6) * 4)))[None, None] * 5.0, (8, 1, 1)), 1.0, 1.0, z[1], z0=1500.0, step=0.05)
for e in (2.0, 5.0):
    _, parts, _ = rt.trace(np.zeros((1, 2)), np.zeros(1), e, None, (hi,), cam_height=0.0, iters=1, return_parts=True); el = np.arccos(np.cos(np.radians(e)) * rt.R_EARTH / (rt.R_EARTH + 1506.0)); check(f"level layer 1.5 km up on a round Earth, seen at {e:.0f} deg (flat Earth would give {hi.kap*5/np.tan(np.radians(e))*206265:.0f} arcsec)", abs(parts["solid0"][0, 0, 1]) * 206265, hi.kap * 5.0 / np.tan(el) * 206265, 0.02)
# convergence of the image solve on a strong billow field: the last pass moves the image by less than the tolerance
from twist import lab; g = lab.billow(dT=7.6, thick=3.9, zi=57, psi_deg=71.8, stage=62); k = lab.Kinematics(lab.merged({"meteor": {"elev_deg": 2.58, "pa_deg": 106.0, "xi_deg": 60.0, "path_km": 28.0}})["meteor"]); tt, src = k.path(300)
i12, _, ch = rt.trace(src, tt, 2.58, None, (g,), iters=40, return_parts=True); i3 = rt.trace(src, tt, 2.58, None, (g,), iters=12); print(f"[{'ok' if ch < 2e-7 else 'FAIL'}] image solve converges: last change {ch*206265:.3f} arcsec; 12 passes differ from the converged image by {np.abs(i3-i12).max()*206265:.3f} arcsec"); ok &= ch < 2e-7
# the light is not at infinity: bending at distance d shifts the image by bending x (1 - d / range)
_, parts, _ = rt.trace(np.zeros((1, 2)), np.zeros(1), 5.0, None, (hi,), cam_height=0.0, iters=1, return_parts=True, source_range=300e3); dl = 1506.0 / np.sin(el); check("finite distance of the light: layer 17 km along the path of a meteor 300 km away", abs(parts["solid0"][0, 0, 1]) * 206265, hi.kap * 5.0 / np.tan(el) * 206265 * (1 - dl / 300e3), 0.01)
# turbulence must not enter the image solve: with a solid present, many passes give the same turbulence part as one straight pass
tu = rt.Turbulence(gr.AirColumn(gr.Surface(-50.0, 4.0), 3.0, n=36), 0.071, np.random.default_rng(4), nk=36); kk = lab.Kinematics(lab.merged({"meteor": {"elev_deg": 3.0, "pa_deg": 90.0}})["meteor"]); tt, sr = kk.path(200); g3 = lab.billow(dT=4.0, thick=3.0, zi=200.0, psi_deg=70.0, stage=52)
a1 = rt.trace(sr, tt, 3.0, tu, (), iters=1)[:, 0]; a2 = rt.trace(sr, tt, 3.0, tu, (g3,), iters=40)[:, 0]; a4 = rt.trace(sr, tt, 3.0, tu, (g3,), iters=90)[:, 0]; a3 = rt.trace(sr, tt, 3.0, None, (g3,), iters=40)[:, 0]; tur = (a1 - sr) * 206265; mix = (a2 - a3) * 206265
p_ = bool(abs(mix.std() / tur.std() - 1) < 0.1 and np.abs(a4 - a2).max() * 206265 < 0.05); ok &= p_      # the ray is lifted by the billows and meets other air, so only the size must agree, not the sample
print(f"[{'ok' if p_ else 'FAIL'}] turbulence is added in one pass (3 deg, billows present): its part is {mix.std():.2f} arcsec rms against {tur.std():.2f} alone; 40 and 90 passes differ by {np.abs(a4 - a2).max()*206265:.3f} arcsec")
vs = co.VortexStreet(size=0.05, V=4.0, dT=2.0); check("vortex street: beat [Hz]", vs.f, 0.21 * 4 / 0.05, 1e-6); t = np.linspace(0, 0.5, 800); im = rt.trace(np.zeros((800, 2)), t, 9.0, None, (vs,), pup=rt.pupil(0.0086, 7)); q = np.abs(np.fft.rfft(im.mean(1)[:, 0] - im.mean(1)[:, 0].mean())); check("vortex street: beat of the image = twice the shedding rate (two staggered rows)", np.fft.rfftfreq(800, t[1])[q.argmax()], 2 * vs.f, 0.06); check("vortex street bends only sideways (vertical/horizontal + 1)", 1 + im[..., 1].std() / im[..., 0].std(), 1.0, 0.02)
sw = lambda e: np.ptp(rt.trace(np.zeros((400, 2)), np.linspace(0, 0.3, 400), e, None, (co.VortexStreet(size=0.05, V=4.0, dT=1.0),), pup=rt.pupil(0.0086, 7), iters=1).mean(1)[:, 0]); check("vortex street seen at 45 deg against 9 deg (path through the eddies grows as 1/cos)", sw(45.0) / sw(9.0), np.cos(np.radians(9)) / np.cos(np.radians(45)), 0.12)
print("ALL OK" if ok else "SOME FAILED", f"{time.time()-t0:.1f}s")
