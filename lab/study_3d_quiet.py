"""Life of billows on a quiet night in full 3-D (faint noise only): optical gain and regularity at each stage, from roll-up to breakdown.
Compared with the straight 2-D billows used for the gain tables. Same sight lines, four places along the crest."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src")
from multiprocessing import Pool
def one(a):
    import torch; torch.set_num_threads(1)      # below: flat Earth (R_EARTH huge), because the gain is wanted as a function of the angle at which the ray meets the layer
    from twist import coherent as co, raytrace as rt, wiggle as wg; rt.R_EARTH = 1e13; from scipy.ndimage import gaussian_filter
    fn, st, psi, e, mo = a; d = np.load(R + f"/lab/results/{fn}.npz"); h = d["h"]; F = d[f"th{st}"]; F = gaussian_filter(F, tuple(0.19 / v if n > 1 else 0 for v, n in zip(h, F.shape)), mode=("wrap", "wrap", "nearest")); lam, z0 = float(d["lam"]), 1000.0; s = np.sin(np.radians(e)); dist = z0 / s; q_ = []
    for k in range(1 if fn == "billow2d" else 4):
        g = co.GridField(F, *h, z0=z0 - float(d["Lz"]) / 2, psi_deg=psi, step=float(h[2]) * (1.5 if fn == "billow2d" else 0.8), scale=0.02, shift=(0.0, 4.4 * k)); proj = abs(np.cos(np.radians(psi))) / s if mo == "falls" else abs(np.sin(np.radians(psi))); w = min(4 * lam / dist / proj, 0.5 * np.radians(e) if mo == "falls" else 0.5); q = np.linspace(-w / 2, w / 2, 240); src = np.stack([0 * q, q], -1) if mo == "falls" else np.stack([q, 0 * q], -1)
        _, p, _ = rt.trace(src, 0 * q, e, None, (g,), cam_height=0.0, iters=1, return_parts=True); m = wg.analyse(q, p["solid0"][:, 0, 0 if mo == "falls" else 1] / (g.kap * 0.02 * float(d["dT"])), w / 40, nper=100); q_.append((float(m["amp"][0]), float(m["R2"][0]), float(np.ptp(m["resid"]) / 2), 4.0 / float(m["cycles"][0])))      # last: length of the optical wave in units of the first wavelength (the window spans four of them)
    return dict(file=fn, stage=st, psi=psi, e=e, mo=mo, gain=float(np.mean([x[0] for x in q_])), R2=float(np.mean([x[1] for x in q_])), whole=float(np.mean([x[2] for x in q_])), wavelength=float(np.median([x[3] for x in q_])))
if __name__ == "__main__":
    d3 = np.load(R + "/lab/results/billow3d_quiet.npz"); S3 = sorted(int(k[2:]) for k in d3.files if k.startswith("th") and k[2:].isdigit()); z = (np.arange(d3["th52"].shape[2]) + 0.5) * float(d3["h"][2]) - float(d3["Lz"]) / 2; m = np.abs(z) < 5
    life = {s: dict(crest_share=float((d3[f"th{s}"] - d3[f"th{s}"].mean(1, keepdims=True))[:, :, m].var() / (d3[f"th{s}"] - d3[f"th{s}"].mean((0, 1)))[:, :, m].var()), height_m=float(np.ptp(z[np.abs(d3[f"th{s}"].mean((0, 1))) < 0.4 * float(d3["dT"]) / 2 * 1.0]))) for s in S3}
    for s in S3: F = np.abs(np.fft.fft(d3[f"th{s}"][:, :, d3["th52"].shape[2] // 2].mean(1))) * 2 / d3["th52"].shape[0]; life[s].update(wave1=float(F[2]), wave2=float(F[1]))      # temperature wave at mid-height: first wavelength (two fit in the box) and its double (after the billows pair)
    jobs = [(f, s, a, e, mo) for f, ss in (("billow3d_quiet", S3), ("billow2d", (38, 44, 52, 62))) for s in ss for a in (60, 75, 82) for e in (3, 5, 9, 16) for mo in ("falls", "sideways")]
    with Pool(5) as p: res = p.map(one, jobs, chunksize=4)
    adv = float(d3["thick"]) / float(d3["dU"]); json.dump(dict(res=res, life=life, advective_time_s=adv, thick=float(d3["thick"]), dU=float(d3["dU"]), lam=float(d3["lam"])), open(R + "/lab/results/gain3d_quiet.json", "w"))
    print(f"layer {float(d3['thick'])} m, shear {float(d3['dU']):.2f} m/s: one advective time = {adv:.2f} s; wavelength {float(d3['lam']):.0f} m")
    for fn, ss in (("billow2d", (38, 44, 52, 62)), ("billow3d_quiet", S3)):
        print(f"\n{fn}: best gain of the regular wave over directions (regularity), by stage")
        for s in ss:
            row = []
            for mo in ("falls", "sideways"):
                for e in (3, 5, 9, 16): q = [r for r in res if r["file"] == fn and r["stage"] == s and r["mo"] == mo and r["e"] == e]; b = max(q, key=lambda r: r["gain"] * (r["R2"] > 0.45)); row.append(f"{b['gain']:.1f}({b['R2']:.2f},x{b['wavelength']:.1f})")
            print(f"  t={s:3d} s" + (f" crest share {life[s]['crest_share']:.2f}, wave {life[s]['wave1']:.2f} K, double wave {life[s]['wave2']:.2f} K" if fn != "billow2d" else " " * 17) + "  falling 3/5/9/16 deg: " + " ".join(row[:4]) + "   sideways: " + " ".join(row[4:]))
