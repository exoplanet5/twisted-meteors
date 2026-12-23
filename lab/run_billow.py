"""Billows on a strong ground inversion: dT = 6 K over 3 m, shear chosen for Richardson number 0.10; growth checked against linear theory."""
import sys, os, numpy as np, scipy.linalg as sl; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist.les import LES, G
dT, th, Ri, T0 = 6.0, 3.0, 0.10, 265.0; dU = np.sqrt(G / T0 * dT * th / Ri); lam = 7.0 * th; Lx, Lz = 2 * lam, 24.0
def taylor_goldstein(k, N=360):                                                # w'' eigenproblem for U = dU/2 tanh, theta = dT/2 tanh, inviscid
    z = np.linspace(-Lz / 2, Lz / 2, N + 2)[1:-1]; d = z[1] - z[0]; D2 = (np.diag(np.ones(N - 1), 1) - 2 * np.eye(N) + np.diag(np.ones(N - 1), -1)) / d ** 2; t = np.tanh(2 * z / th); U = dU / 2 * t; U2 = dU / 2 * (-2 * t * (1 - t ** 2)) * (2 / th) ** 2; Tz = dT / 2 * (1 - t ** 2) * 2 / th; I = np.eye(N); L = D2 - k ** 2 * I
    A = np.block([[-1j * k * np.diag(U) @ L + 1j * k * np.diag(U2), -k ** 2 * G / T0 * I], [-np.diag(Tz), -1j * k * np.diag(U)]]); B = np.block([[L, 0 * I], [0 * I, I]]); return sl.eigvals(A, B).real.max()
s1, s2 = taylor_goldstein(2 * np.pi / lam), taylor_goldstein(4 * np.pi / lam)
n = (448, 1, 256); h = (Lx / n[0], 1.0, Lz / n[2]); z = (np.arange(n[2]) + 0.5) * h[2] - Lz / 2; f = np.tanh(2 * z / th); x = np.arange(n[0]) * h[0]
s = LES(n, h, T0 + dT / 2 * f, dU / 2 * f, th0=T0, noise=0.0); s.w += s.w.new_tensor((0.004 * np.cos(2 * np.pi * x / lam)[:, None, None] * np.exp(-np.abs(z) / th)[None, None]).astype(np.float32)); s.w[:, :, 0] = 0; s.project(1.0)
amp = lambda q: abs(np.fft.fft(q.w[:, 0, n[2] // 2].cpu().numpy())[2]) / n[0] * 2; hist, snaps = [], {}
s.run(31, stop_wall=30, hook=lambda q: hist.append((q.t, amp(q))))
H = np.array(hist); m = (H[:, 0] > 12) & (H[:, 0] < 30)      # after the seed has settled into the growing mode
g = np.polyfit(H[m, 0], np.log(H[m, 1]), 1)[0]; print(f"dU={dU:.2f} m/s, wavelength {lam:.0f} m: growth {g:.4f} /s, linear theory {s1:.4f} /s ({100*(g/s1-1):+.0f}%)")
for t in (32, 38, 44, 52, 62): s.run(t - s.t, stop_wall=20); snaps[f"th{t}"] = (s.field() - T0).astype(np.float32); print(f"t={s.t:.0f} s w max {float(s.w.abs().max()):.2f} theta {snaps[f'th{t}'].min():.2f}..{snaps[f'th{t}'].max():.2f}")
np.savez_compressed(R + "/lab/results/billow2d.tmp.npz", h=h, dT=dT, thick=th, dU=dU, Lz=Lz, lam=lam, **snaps)
os.replace(R + "/lab/results/billow2d.tmp.npz", R + "/lab/results/billow2d.npz")      # readers never see a half-written file
