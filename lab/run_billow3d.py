"""The same billows in full 3-D, to see how much of the optical gain survives when crests break up.
  python lab/run_billow3d.py          rough night: metre-scale turbulence of 0.25 m/s and 0.5 K already present  -> billow3d.npz
  python lab/run_billow3d.py quiet    quiet night: only faint noise (0.005 m/s, 0.005 K), followed until the billows break by themselves  -> billow3d_quiet.npz"""
import sys, os, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist.les import LES, G
dT, th, Ri, T0 = 6.0, 3.0, 0.10, 265.0; dU = np.sqrt(G / T0 * dT * th / Ri); lam = 7.0 * th; L = (2 * lam, 17.5, 20.0); n = (224, 96, 112); h = tuple(a / b for a, b in zip(L, n)); z = (np.arange(n[2]) + 0.5) * h[2] - L[2] / 2; f = np.tanh(2 * z / th); x = np.arange(n[0]) * h[0]
QUIET = len(sys.argv) > 1 and sys.argv[1] == "quiet"
s = LES(n, h, T0 + dT / 2 * f, dU / 2 * f, th0=T0, noise=0.01 if QUIET else 0.12, noise_z=np.exp(-(z / th) ** 2), seed=3); s.w += s.w.new_tensor((0.004 * np.cos(2 * np.pi * x / lam)[:, None, None] * np.exp(-np.abs(z) / th)[None, None]).astype(np.float32)); 
rng = np.random.default_rng(5); K = np.sqrt(sum(np.meshgrid(*[(2 * np.pi * np.fft.fftfreq(a, b)) ** 2 for a, b in zip(n, h)], indexing="ij"))); amp = np.where((K > 2 * np.pi / 8) & (K < 2 * np.pi / 0.8), np.maximum(K, 1e-9) ** (-11 / 6), 0); env = np.exp(-(z / (1.5 * th)) ** 2)
def eddies(a): q = np.fft.ifftn(np.fft.fftn(rng.standard_normal(n)) * amp).real; return (a * q / q.std() * env).astype(np.float32)
if not QUIET: s.u += s.u.new_tensor(eddies(0.25)); s.v += s.u.new_tensor(eddies(0.25)); s.w += s.u.new_tensor(eddies(0.25)); s.th += s.u.new_tensor(eddies(0.5))
s.w[:, :, 0] = 0; s.project(1.0); out = {}; name = "billow3d_quiet" if QUIET else "billow3d"
for t in ((38, 44, 52, 62, 75, 90, 105, 120, 140) if QUIET else (31, 38, 44, 52, 62, 75)):
    s.run(t - s.t); out[f"th{t}"] = (s.field() - T0).astype(np.float32); q = out[f"th{t}"]; m = np.abs(z) < 5; print(f"t={s.t:.0f} s: theta variance in crest-direction / total = {(q - q.mean(1, keepdims=True))[:, :, m].var() / (q - q.mean((0, 1)))[:, :, m].var():.3f}, w max {float(s.w.abs().max()):.2f}", flush=True)
np.savez_compressed(R + f"/lab/results/{name}.tmp.npz", h=h, dT=dT, thick=th, dU=dU, lam=lam, Lz=L[2], **out)
os.replace(R + f"/lab/results/{name}.tmp.npz", R + f"/lab/results/{name}.npz")      # readers never see a half-written file
