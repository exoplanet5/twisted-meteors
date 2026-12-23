"""Warm surface under cold air (steam-fog lake, open lead): 3-D convective ground layer, 300 W/m2, wind 3 m/s. Checked against similarity theory."""
import sys, os, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from twist.les import LES, G
from twist.ground import Surface
T0, P, H = 262.0, 930.0, 300.0; rho = P * 100 / 287.05 / T0; Q0 = H / rho / 1005; L = (64.0, 32.0, 40.0); n = (224, 112, 140); h = tuple(a / b for a, b in zip(L, n)); z = (np.arange(n[2]) + 0.5) * h[2]; z0 = 0.005; u = 3.0 * np.minimum(np.log(z / z0) / np.log(10 / z0), 1.2)
s = LES(n, h, T0 + np.maximum(z - 30, 0) * 0.1, u, th0=T0, Q0=Q0, z0=z0, noise=0.4, noise_z=np.exp(-z / 6)); ws = (G / T0 * Q0 * 30) ** (1 / 3); print(f"Q0={Q0:.3f} K m/s w*={ws:.2f} m/s turnover {30/ws:.0f} s, cell {h[0]:.2f} m", flush=True)
s.run(30 / ws * 5, report=400, stop_wall=float(sys.argv[1]) if len(sys.argv) > 1 else 540); th = s.field(); f = th - th.mean((0, 1)); sig = f.std((0, 1)); sf = Surface(H, 3.0, z0, T0, P, zi=30)
np.savez_compressed(R + "/lab/results/plumes3d.tmp.npz", theta=f.astype(np.float32), h=h, H=H, T0=T0, P=P, t=s.t, U=float(s.u.mean()), sig=sig, z=z)
os.replace(R + "/lab/results/plumes3d.tmp.npz", R + "/lab/results/plumes3d.npz")      # readers never see a half-written file
for zz in (1, 2, 4, 8, 16):
    k = int(zz / h[2]); q = Q0; free = 1.34 * (q ** 2 * T0 / G / zz) ** (1 / 3); r = 4; ct = ((f - np.roll(f, r, 1)) ** 2)[:, :, k].mean() / (r * h[1]) ** (2 / 3); print(f"z={zz:2d} m: sigma_T {sig[k]:.2f} K (free convection 1.34 (Q^2 T/gz)^1/3 = {free:.2f}), skewness {(f[:,:,k]**3).mean()/sig[k]**3:+.2f}, CT2 at 4 cells {ct:.2f} (similarity {float(sf.ct2(zz)):.2f}) K2 m^-2/3")
