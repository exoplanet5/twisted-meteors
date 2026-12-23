"""Write example scenarios taken from the blind search (lab/results/search_strong.json), so that ./twistlab run reproduces them.
The case number is the search's own; its random choices are replayed exactly."""
import sys, os, json; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + "/src"); sys.path.insert(0, R + "/lab")
sys.argv = ["study_search", "0", "strong"]; import study_search as ss; from twist import lab
PICKS = {"natural_twist_85mm": (249, None, "85 mm lens: meteor moving sideways {elev:.1f} deg above the horizon, billows on a {dT:.1f} K inversion {thick:.0f} m thick, {zi:.0f} m up"),
         "natural_twist_85mm_3deg": (1300, None, "85 mm lens: meteor moving sideways {elev:.1f} deg up, {dT:.1f} K inversion {thick:.0f} m thick, {zi:.0f} m up"),
         "natural_twist_85mm_6deg": (373, None, "85 mm lens: meteor {elev:.1f} deg up, {dT:.1f} K inversion {thick:.0f} m thick, {zi:.0f} m up (a small twist, 1.3 pixels)"),
         "natural_twist_200mm": (373, {"f_mm": 200.0, "N": 2.8, "pitch_um": 4.3}, "200 mm lens: the same meteor and air as natural_twist_85mm_6deg")}
cap = {}; make, run = lab.billow3d, lab.run
def fake_run(sc, **kw): cap["sc"] = sc; raise RuntimeError("captured")
lab.billow3d = lambda **kw: (cap.__setitem__("billow", kw), make(**kw))[1]; lab.run = fake_run
for name, (i, cam, title) in PICKS.items():
    q = ss.one(i); sc = cap["sc"]; b = cap["billow"]; b = {k: (list(v) if isinstance(v, tuple) else v) for k, v in b.items()}; out = {"title": title.format(elev=q["elev"], dT=q["dT"], thick=q["thick"], zi=q["zi"]), "meteor": sc["meteor"], "ground": sc["ground"], "free_seeing": sc["free_seeing"], "seed": sc["seed"], "solids": [dict(type="billow3d", **b)], "from_search_case": i}
    if cam: out["camera"] = cam
    json.dump(out, open(R + f"/lab/scenarios/{name}.json", "w"), indent=1); print(name, "<- case", i, {k: round(v, 2) for k, v in q.items() if k in ("dT", "thick", "zi", "elev", "psi", "pa", "stage", "shear")})
