"""How often could air twist a photographed meteor? An order-of-magnitude chain, every link with its range:
  (1) share of recorded meteors that are low enough (distance and extinction make low meteors faint),
  (2) share of night time with organised billows on an inversion in the line of sight,
  (3) chance that such a night and such a meteor give a noticeable twist (the blind search).
The result is compared with how often wavy streaks are reported."""
import sys, os, json, numpy as np; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RE, H = 6371.0, 90.0
e = np.radians(np.linspace(0.5, 90, 3600)); rng = np.sqrt((RE * np.sin(e)) ** 2 + 2 * RE * H + H * H) - RE * np.sin(e); th = np.arcsin(rng * np.cos(e) / (RE + H)); area = 2 * np.pi * (RE + H) ** 2 * (1 - np.cos(th)); dA = -np.gradient(area, e)      # meteor-layer area per unit elevation
X = 1 / (np.sin(e) + 0.50572 * (np.degrees(e) + 6.07995) ** -1.6364)                                     # Kasten-Young airmass
def loss(k): return 2.5 * np.log10(rng / 100.0) + k * (X - 1)      # magnitudes lost on the sensor against a meteor 100 km overhead. A streak is trailed: its light per pixel is flux x time on the pixel,
#                                                                    and a meteor twice as far crosses the pixels half as fast, so the trail fades as 1/distance (2.5 log), not as 1/distance^2 (5 log).
out = dict(elev=[2, 3, 5, 8, 10, 15, 30], table=[], shares={}); ed = np.degrees(e)
print("height above horizon: distance, airmass, trail brightness lost (extinction 0.25 mag per airmass), meteors left for population index 2.5")
for a in out["elev"]:
    i = np.argmin(abs(ed - a)); out["table"].append(dict(alt=a, range_km=float(rng[i]), airmass=float(X[i]), loss_mag=float(loss(0.25)[i]), left=float(2.5 ** -loss(0.25)[i]))); print(f"  {a:2d} deg: {rng[i]:5.0f} km, airmass {X[i]:4.1f}, {loss(0.25)[i]:4.1f} mag fainter, 1 in {2.5**loss(0.25)[i]:,.0f} as many reach the same apparent brightness")
print("\nshare of all recorded meteors (whole sky above 2 deg) that lie 2-8 deg up, and 2-5 deg up:")
for r in (2.0, 2.5, 3.0):
    for k in (0.20, 0.25, 0.35):
        w = dA * r ** -loss(k); m = ed >= 2; f8 = np.trapezoid((w * (ed < 8) * m), e) / np.trapezoid(w * m, e); f5 = np.trapezoid((w * (ed < 5) * m), e) / np.trapezoid(w * m, e); out["shares"][f"{r},{k}"] = [float(f8), float(f5)]; print(f"  population index {r}, extinction {k}: {100*f8:.2f} %  and {100*f5:.3f} %")
lo, mid, hi = [np.percentile([v[0] for v in out["shares"].values()], p) for p in (0, 50, 100)]; out["low_share"] = [float(lo), float(mid), float(hi)]
# a camera aimed low sees only low meteors, but few: counts in a field 2-17 deg high against the same field aimed at 45 deg (per unit solid angle)
w = dA * 2.5 ** -loss(0.25) / np.cos(e); out["low_field_rate"] = float(np.mean(w[(ed >= 2) & (ed < 17)]) / np.mean(w[(ed >= 37) & (ed < 53)])); print(f"\na field aimed 2-17 deg up records {out['low_field_rate']:.2f} times as many meteors per square degree as one aimed 37-53 deg up")
try:
    S = json.load(open(R + "/lab/results/search.json")); g = [r for r in S if r["ok"]]; g = [r for r in g if r.get("clean", True)]; low = [r for r in g if r["elev"] < 8]; hit = {k: float(np.mean([r["lens"][k]["twist"] for r in low])) for k in ("24 mm", "85 mm", "200 mm")}; allp = {k: float(np.mean([r["lens"][k]["twist"] for r in g])) for k in hit}; out["twist_given_billows_low"] = hit; out["n_low"] = len(low)
    print(f"\nblind search, nights with a billow layer in view: noticeable twist for meteors 2-8 deg up ({len(low)} cases): " + ", ".join(f"{k} {100*v:.1f} %" for k, v in hit.items()) + "; for all heights: " + ", ".join(f"{k} {100*v:.2f} %" for k, v in allp.items()))
    fb = (0.003, 0.01, 0.03); out["billow_time"] = fb      # share of night time with organised billows in view at a site prone to inversions (see the literature review, section 5)
    print("share of night time with organised billows on an inversion: taken as 0.3 % to 3 % (1 % central) at a site prone to inversions")
    for k, v in hit.items():
        per_low = [f * v for f in fb]; per_all = [per_low[0] * lo, per_low[1] * mid, per_low[2] * hi]; out[f"per_low_{k}"] = per_low; out[f"per_all_{k}"] = per_all
        print(f"  {k}: one air-made twist per {1/max(per_low[1],1e-12):,.0f} low meteors ({1/max(per_low[2],1e-12):,.0f} to {1/max(per_low[0],1e-12):,.0f}); per {1/max(per_all[1],1e-15):,.0f} recorded meteors of a whole-sky sample ({1/max(per_all[2],1e-15):,.0f} to {1/max(per_all[0],1e-15):,.0f})")
    out["reported"] = [2 / 1610, 3 / 603]; print(f"reported wavy streaks: 2 of 1,610 and 3 of 603 photographed meteors, about 1 in 200 to 1 in 800")
except FileNotFoundError: print("search.json not found: run study_search.py first")
json.dump(out, open(R + "/lab/results/rate.json", "w"))
