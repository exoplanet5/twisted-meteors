"""twistlab command line. See ./twistlab --help"""
import argparse, json, os, sys, time, numpy as np
from . import ARCSEC, lab, ground as gr, plotstyle as ps
from .plotstyle import plt


def figure(o, path, title=""):
    sc = o["sc"]; fig = plt.figure(figsize=(11, 6.6)); gs = fig.add_gridspec(3, 4, height_ratios=[0.8, 1.35, 1.35], hspace=0.62, wspace=0.5); a = fig.add_subplot(gs[0, :]); im = lab.picture(o); a.imshow(im, cmap="gray", vmin=0, vmax=1, aspect="auto", extent=[0, im.shape[1], -14, 14], origin="lower"); a.set_yticks([]); a.grid(False); a.set_xlabel("pixels along the streak"); a.set_title(title or "What the camera records")
    b = fig.add_subplot(gs[1, :]); b.plot(o["s_obs"] / 3600, o["obs"], color=ps.INK, lw=1.4); b.set_xlabel("along the streak (deg)"); b.set_ylabel("sideways (\")"); b.axhspan(-o["scale"] / 2, o["scale"] / 2, color="#dddddd", lw=0); m = o["m"]; b.set_title(f"swing {m['pp']/2:.1f}\" ({m['pp']/o['scale']:.2f} px peak to peak), wave {m['period_deg']:.2f} deg, regularity {m['R2']:.2f}, {m['cycles']:.1f} waves: " + ("looks twisted" if m["twist"] else "not a clear twist"))
    c = fig.add_subplot(gs[2, :2]); f = np.fft.rfftfreq(len(o["t"]), o["t"][1] - o["t"][0]); y = o["across"] - np.polyval(np.polyfit(o["t"], o["across"], 2), o["t"]); c.loglog(f[1:], np.abs(np.fft.rfft(y * np.hanning(len(y))))[1:], color=ps.BLUE, lw=1.4); c.set_xlabel("beat (Hz)"); c.set_ylabel("strength"); c.set_title("Rhythm")
    d = fig.add_subplot(gs[2, 2])
    if "star" in o: d.plot(o["star"][:, 0] / o["scale"], o["star"][:, 1] / o["scale"], color=ps.ORANGE, lw=0.5); L = max(1.5, 1.2 * np.abs(o["star"]).max() / o["scale"]); d.set_xlim(-L, L); d.set_ylim(-L, L); d.set_aspect("equal"); d.set_title("A star's path (px)")
    e = fig.add_subplot(gs[2, 3]); e.axis("off"); e.text(0, 1, f"seeing {o['seeing_zenith']:.1f}\" overhead\n{o['seeing_los']:.1f}\" on this sight line\nspeed {np.degrees(o['omega']):.1f} deg/s\nlength {np.degrees(o['L']):.1f} deg in {o['T']:.2f} s\nrange {o['R']/1e3:.0f} km\npixel {o['scale']:.1f}\"" + (f"\nair blur {o['blur_as']:.0f}\"" if "blur_as" in o else ""), va="top", fontsize=10.5); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def main():
    p = argparse.ArgumentParser(prog="twistlab", description="Ray-trace meteor and satellite streaks through a physical atmosphere."); s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("run", help="run a scenario file and write a picture and numbers"); r.add_argument("file"); r.add_argument("--out", default=None); r.add_argument("--star", type=float, default=4.0, help="exposure of the comparison star [s]"); r.add_argument("--samples", type=int, default=900)
    s.add_parser("regimes", help="list the ground conditions and what they give"); t = s.add_parser("stats", help="statistics of random streaks for a scenario (turbulence only)"); t.add_argument("file"); t.add_argument("-n", type=int, default=300); s.add_parser("template", help="print a scenario file with every setting"); a = p.parse_args()
    if a.cmd == "template": print(json.dumps({**lab.DEFAULT, "solids": [{"type": "billow3d", "dT": 8.0, "thick": 15.0, "zi": 600.0, "psi_deg": 70.0, "stage": 75, "drift": 3.0}]}, indent=2)); return
    if a.cmd == "regimes":
        for n, (H, U, z0, T, note) in gr.REGIMES.items(): su = gr.Surface(H, U, z0, T); q = np.median(lab.turbulence_stats({"ground": {"H": H, "U10": U, "z0": z0, "T": T}}, 80)["rms"]); print(f"{n:30s} H={H:5d} W/m2 wind={U:.1f} m/s  Cn2(2 m)={float(su.cn2(2)):.1e}  85 mm lens at 9 deg: {q:.1f}\" rms   {note}")
        return
    sc = json.load(open(a.file)); name = os.path.splitext(os.path.basename(a.file))[0]
    if a.cmd == "stats": q = lab.turbulence_stats(sc, a.n); print(json.dumps({k: [round(float(v), 3) for v in np.percentile(q[k], [5, 50, 95])] for k in ("rms", "pp", "period_deg", "R2", "cycles")} | {"share_twisted": float(np.mean(q["twist"])), "seeing_zenith": float(q["seeing_zenith"])}, indent=1)); return
    t0 = time.time(); o = lab.run(sc, nt=a.samples, npupil=19, star_s=a.star); out = a.out or os.path.join(lab.LABDIR, "runs", name); os.makedirs(out, exist_ok=True); figure(o, out + "/streak.png", sc.get("title", name)); res = {**o["m"], "residual_as": o["residual_as"], "caustic": o["fold"], "scale_as_px": o["scale"], "omega_deg_s": float(np.degrees(o["omega"])), "length_deg": float(np.degrees(o["L"])), "seeing_zenith": o["seeing_zenith"], "seeing_los": o["seeing_los"], "blur_as": o.get("blur_as"), "star_rms_right_up": o["star"].std(0).tolist()}
    json.dump(res, open(out + "/result.json", "w"), indent=1); np.savetxt(out + "/offset.csv", np.c_[o["s_obs"], o["obs"]], delimiter=",", header="along_arcsec,sideways_arcsec", comments="", fmt="%.3f"); print(f"{out}/streak.png  swing {res['pp']/2:.1f}\"  wave {res['period_deg']:.2f} deg  regularity {res['R2']:.2f}  twisted: {res['twist']}  ({time.time()-t0:.0f} s)")


if __name__ == "__main__": main()
