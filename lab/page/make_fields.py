"""Billow fields for the browser: temperature / dT on a coarse grid, lengths in units of the inversion thickness, 16-bit."""
import sys, os, json, base64, numpy as np; from scipy.ndimage import gaussian_filter, zoom
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); d = np.load(R + "/lab/results/billow2d.npz"); th, h = float(d["thick"]), d["h"]; o = {}
for s in (44, 52, 62): F = gaussian_filter(d[f"th{s}"][:, 0], 2, mode=("wrap", "nearest"))[:, 48:208][::2, ::2] / float(d["dT"]); o[str(s)] = base64.b64encode((F * 32000 * 1.0).round().clip(-32767, 32767).astype("<i2").tobytes()).decode()
json.dump(dict(nx=224, nz=80, hx=2 * h[0] / th, hz=2 * h[2] / th, z0=(80 * h[2] - 0.5 * h[2]) / th, th=o), open(R + "/lab/page/fields.json", "w")); print({k: len(v) // 1024 for k, v in o.items()}, "KB")
