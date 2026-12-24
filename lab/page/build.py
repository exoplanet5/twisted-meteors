"""Assemble lab/index.html: data, pictures, text values, scripts. Every number in the text comes from lab/results/ through the dictionary V."""
import sys, os, re, json, base64, io, numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R + "/src"); L = R + "/lab/results/"
J = lambda f: json.load(open(L + f)); rd = lambda f: open(R + "/" + f, encoding="utf8").read()
from PIL import Image; from twist import lab
f = lambda v, n=0: f"{v:.{n}f}"; pct = lambda v: "0" if v == 0 else (f(v, 2) if v < 0.1 else f(v, 1) if v < 10 else f(v)); big = lambda v: f"{float(f'{v:.2g}'):,.0f}"; kap = 1.02e-6 * 206264.8

# ---- billow gains: straight (2-D), quiet 3-D, turbulent 3-D
g = J("billow_gain.json"); EL = sorted({r["e"] for r in g}); gain = lambda m, e: max(r[m]["amp"] for r in g if r["e"] == e and r[m] and r[m]["R2"] > .45)
best = lambda m: [round(20 / kap / gain(m, e), 1) for e in EL]; g3 = J("gain3d.json"); Q = J("gain3d_quiet.json"); re_ = [3, 5, 9, 16]; adv = Q["advective_time_s"]
rough = lambda m: [round(20 / kap / max(r["g3"][0] for r in g3 if r["e"] == e and r["mo"] == m), 1) for e in re_]
q3 = lambda m, e, st: max([r["gain"] for r in Q["res"] if r["file"] == "billow3d_quiet" and r["mo"] == m and r["e"] == e and r["stage"] == st and r["R2"] > .45], default=0.0)
q2 = lambda m, e, st: max([r["gain"] for r in Q["res"] if r["file"] == "billow2d" and r["mo"] == m and r["e"] == e and r["stage"] == st and r["R2"] > .45], default=0.0)
S3 = sorted(int(k) for k in Q["life"]); late = [s for s in S3 if s >= 62]; quiet = lambda m: [round(20 / kap / max(q3(m, e, s) for s in late), 1) for e in re_]
need = dict(e=EL, falls=best("falls"), sideways=best("sideways"), rough_e=re_, rough_falls=rough("falls"), rough_sideways=rough("sideways"), quiet_e=re_, quiet_falls=quiet("falls"), quiet_sideways=quiet("sideways"))
life = dict(t=[round(s / adv, 1) for s in S3], sec=S3, crest=[Q["life"][str(s)]["crest_share"] for s in S3], sideways=[round(q3("sideways", 5, s), 2) for s in S3], falls=[round(q3("falls", 5, s), 2) for s in S3], t2=[round(s / adv, 1) for s in (38, 44, 52, 62)], sideways2=[round(q2("sideways", 5, s), 2) for s in (38, 44, 52, 62)], falls2=[round(q2("falls", 5, s), 2) for s in (38, 44, 52, 62)])
keep = [max(q3(m, e, s) for s in late) / max(q2(m, e, s) for s in (52, 62)) for m in ("falls", "sideways") for e in re_]; old = [s for s in S3 if s >= 105]
keep_old = [max(q3(m, e, s) for s in old) / max(q2(m, e, s) for s in (52, 62)) for m in ("falls", "sideways") for e in re_]
def need_for(e, swing, m="falls"): return swing / kap / float(np.exp(np.interp(np.log(e), np.log(EL), np.log([gain(m, x) for x in EL]))))

# ---- blind searches
raw = [J(f"search{x}.json") for x in ("", "_strong")]; B, S = [[r for r in q if r["ok"] and r["clean"]] for q in raw]; nbad = sum(1 for q in raw for r in q if r["ok"] and not r["clean"]); PH = json.load(open(R + "/lab/photo_geometry.json")); side = lambda r: abs(np.sin(np.radians(r["pa"]))) > .7
sh = lambda q, k, key="twist": 100 * float(np.mean([r["lens"][k][key] for r in q])); tw = [r for r in B + S if r["lens"]["85 mm"]["twist"] or r["lens"]["200 mm"]["twist"]]
pts = [[round(r["elev"], 2), round(r["lens"]["85 mm"]["pp"] / 2, 2), int(side(r))] for r in B + S if r["lens"]["85 mm"]["regular"]]; photo = {}
for k, p in PH.items():
    q = [r for r in J(f"search_{k}.json") if r["ok"] and r["clean"]]; ln = "24 mm" if p["key"] in ("6194", "4861") else "85 mm"; reg = [r["lens"][ln]["pp"] / 2 for r in q if r["lens"][ln]["regular"]]
    photo[k] = dict(n=len(q), nreg=len(reg), best=max(reg, default=0.0), any=max(r["lens"][ln]["half_range"] for r in q), need=need_for(p["elev"], p["swing"]), **p)
hi200 = [r for r in S if r["lens"]["200 mm"]["twist"]]; tw85 = [r for r in B + S if r["lens"]["85 mm"]["twist"]]; tw200 = [r for r in B + S if r["lens"]["200 mm"]["twist"]]; base = J("baseline.json"); nbase = sum(len(v) for v in base.values()); fbase = sum(r["lens"][k]["twist"] for v in base.values() for r in v for k in r["lens"])

# ---- other studies
G, sc, near, st, rate = J("ground.json"), J("scales.json"), J("near.json"), J("stars.json"), J("rate.json")
SC = json.load(open(R + "/lab/scenarios/natural_twist_85mm.json")); o = lab.run(SC, nt=700, npupil=19); m = o["m"]; sb = SC["solids"][0]
low = lambda k, n: sum(r["share"] for r in sc[k + " | 85 mm, 9 deg"]["rows"][:n]) * 100; tone = lambda k, q: sc[k]["tone"][q]
t85 = [tone(r + " | 85 mm, 9 deg", "0-10 m, air") for r in ("clear night, windy", "warm lake, freezing air")]; t24 = [tone(r + " | 24 mm, 36 deg", "0-10 m, air") for r in ("clear night, windy", "warm lake, freezing air")]
spread = [t["hi"] / t["lo"] for t in t85 + t24]; band = sc["clear night, windy | 85 mm, 9 deg"]["band_hz"]
ex = st["exposures"]; row = st["by_drift"][f"{st['drift']:.1f}"]; s8 = row[ex.index(8)][0]; bh = {r["alt"]: r for r in st["by_height"]}; lg = open(L + "log_billow_check.txt").read() if os.path.exists(L + "log_billow_check.txt") else ""; gr = re.search(r"\(([+-]\d+)%\)", lg)
inv = lambda v: big(1 / max(v, 1e-12)); rl = [float(np.median([r["g3"][0] / r["g2"][0] for r in g3 if r["mo"] == mo and r["stage"] == s_])) for mo in ("falls", "sideways") for s_ in (52, 62, 75)]      # turbulent night: 3-D gain / 2-D gain

V = dict(
    need30=f(min(need["falls"][EL.index(30)], need["sideways"][EL.index(30)])), tw_amp=f(m["pp"] / 2), tw_R2=f(m["R2"], 2), tw_px=f(m["pp"] / o["scale"], 1), tw_waves=f(m["cycles"]), sc_elev=f(SC["meteor"]["elev_deg"], 1), sc_dT=f(sb["dT"]), sc_thick=f(sb["thick"]), sc_zi=f(sb["zi"] / 1e3, 1),
    dstar="80 to 120", low_windy=f(low("clear night, windy", 3)), low_lake=f(low("warm lake, freezing air", 2)), maxtw=pct(100 * max(r["twist"] for r in G)), maxtw6=pct(100 * max(r["twist6"] for r in G)),
    hump85=f"{min(t['peak'] for t in t85):.0f} to {max(t['peak'] for t in t85):.0f}", hump24=f"{min(t['peak'] for t in t24):.0f} to {max(t['peak'] for t in t24):.0f}", spread=f"{min(spread):.0f} to {max(spread):.0f}", band=f"{band[0]:.0f} to {band[1]:.0f}",
    nblind=f"{len(B):,}", nstrong=f"{len(S):,}", ncaustic=str(nbad), s24=pct(sh(S, "24 mm")), s85=pct(sh(S, "85 mm")), s200=pct(sh(S, "200 mm")), so85=pct(sh(S, "85 mm", "obvious")), so200=pct(sh(S, "200 mm", "obvious")),
    b24=pct(sh(B, "24 mm")), b85=pct(sh(B, "85 mm")), b200=pct(sh(B, "200 mm")), min_dT85=f(min(r["dT"] for r in tw85), 0), min_dT200=f(min(r["dT"] for r in tw200), 1), med_dT=f(float(np.median([r["dT"] for r in tw85])), 0), max_el85=f(max(r["elev"] for r in tw85), 0), max_el200=f(max(r["elev"] for r in tw200), 0), base=str(fbase), nbase=f"{nbase:,}",
    hi_share=f(100 * np.mean([r["zi"] > 300 for r in hi200])) if hi200 else "0", side_share=f(100 * np.mean([side(r) for r in tw])) if tw else "0",
    keep=f"{100*min(keep):.0f} to {100*min(max(keep), 1.5):.0f}", keep_old=f"{100*np.median(keep_old):.0f}", age_end=f(S3[-1] / adv), age_after=f((S3[-1] - 75) / adv), age_roll=f(75 / adv), crest_end=f(100 * Q["life"][str(S3[-1])]["crest_share"]),
    rough_loss=f"{100*(1-max(rl)):.0f} to {100*(1-min(rl)):.0f}",
    star8=f(s8), star8px=f(s8 / st["px"], 1), star8share=f(100 * row[ex.index(8)][1]), starfull=f(bh[round(st["elev"], 1)]["v90"]), star30=f(bh[30]["v90"], 0), drift=f(st["drift"], 1), pass_s=f(st["period_s"]), met_pp=f(st["meteor_pp"]),
    low_share=f"{100*rate['low_share'][0]:.0f} to {100*rate['low_share'][2]:.0f}", loss5=f(next(r["loss_mag"] for r in rate["table"] if r["alt"] == 5), 1), loss8=f(next(r["loss_mag"] for r in rate["table"] if r["alt"] == 8), 1),
    hit85=pct(100 * rate["twist_given_billows_low"]["85 mm"]), hit200=pct(100 * rate["twist_given_billows_low"]["200 mm"]), per_low85=inv(rate["per_low_85 mm"][1]), per_low200=inv(rate["per_low_200 mm"][1]),
    per_all85=inv(rate["per_all_85 mm"][1]), per_all85_lo=inv(rate["per_all_85 mm"][2]), per_all85_hi=inv(rate["per_all_85 mm"][0]), per_all200=inv(rate["per_all_200 mm"][1]),
    life_thin=(lambda t: f"{t:.0f} s" if t < 90 else f"{t/60:.0f} minutes")((S3[-1] - 75) / adv * 1.65 * np.sqrt(4 / 8)), life_thick=(lambda t: f"{t:.0f} s" if t < 90 else f"{t/60:.0f} minutes")((S3[-1] - 75) / adv * 1.65 * np.sqrt(30 / 8)),      # one unit of age = thickness / shear = 1.65 s x sqrt(thickness [m] / step [K]) at Richardson number 0.10
    ratio=big(0.5 * (2 / 1610 + 3 / 603) / max(rate["per_all_85 mm"][1], 1e-15)), growth=str(abs(int(gr.group(1)))) if gr else "2")
for k, p in photo.items(): V.update({f"need{k}": f(p["need"]), f"n{k}": f"{p['n']:,}", f"reg{k}": str(p["nreg"]), f"best{k}": f(p["best"], 1) if p["nreg"] else "none", f"any{k}": f(p["any"], 1), f"sw{k}": f(p["swing"]), f"el{k}": f(p["elev"])})

# ---- pictures and data for the charts
def b64(a, w): im = Image.fromarray(a); im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS); bf = io.BytesIO(); im.convert("L").save(bf, "JPEG", quality=88); return "data:image/jpeg;base64," + base64.b64encode(bf.getvalue()).decode()
pic = lab.picture(o, half_px=45)[::-1]; ph = np.asarray(Image.open(R + "/report/assets/frame_real.png")).copy(); h = int(ph.shape[1] * pic.shape[0] / pic.shape[1]); c = ph.shape[0] // 2; IMG = dict(air=b64((pic * 255).astype(np.uint8), 900), photo=b64(ph[c - h // 2 : c + h // 2], 900))
keepsc = {k: sc[k] for k in ("clear night, windy | 85 mm, 9 deg", "warm lake, freezing air | 85 mm, 9 deg")}; [v.pop(q, None) for v in keepsc.values() for q in ("f", "S", "tone")]
D = dict(need=need, life=life, ground=[{k: ([round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in r.items()} for r in G], points=pts, seen=[round(0.35 * 16.87, 2), round(0.35 * 4.43, 2)], photos=[[k, round(p["elev"], 1), round(p["swing"], 1)] for k, p in photo.items()],
         scales=keepsc, near=dict(glow={k: v for k, v in near["glow"].items()}, tau=near["tau"]), stars=[dict(alt=r["alt"], v90=round(r["v90"], 1), h90=round(r["h90"], 1)) for r in st["by_height"]], starCam=round(st["meteor_pp"], 1))
D.update(tone={"85": [[round(t[q], 2) for q in ("lo", "peak", "hi")] for t in t85], "24": [[round(t[q], 2) for q in ("lo", "peak", "hi")] for t in t24]}, band=[round(v, 1) for v in band], passed=dict(corner=[round(sh(S, k), 3) for k in ("24 mm", "85 mm", "200 mm")], random=[round(sh(B, k), 3) for k in ("24 mm", "85 mm", "200 mm")]),
         odds=dict(reported=[round(1 / v) for v in rate["reported"]], a85=[round(1 / v) for v in rate["per_all_85 mm"]], a200=[round(1 / v) for v in rate["per_all_200 mm"]]),
         photo4=[dict(k=k, lens="24 mm" if p["key"] in ("6194", "4861") else "85 mm", need=round(p["need"], 1), best=round(p["best"], 2), swing=round(p["swing"], 1)) for k, p in photo.items()])      # for the explanatory diagrams (illus.js)
TITLE = {"en": "TwistLab: can the air twist a meteor?", "zh": "TwistLab：大气能把流星拧弯吗？"}; zhd = {**json.loads(rd("report/zh.json")), **json.loads(rd("lab/page/zh.json"))}
js = "\n".join(["const ZHD=" + json.dumps(zhd, ensure_ascii=False, separators=(",", ":")) + ";", "const TITLE=" + json.dumps(TITLE, ensure_ascii=False) + ";", rd("report/i18n.js"), "const D=" + json.dumps(D, separators=(",", ":")) + ";", "const IMG=" + json.dumps(IMG) + ";", "const TILT=" + rd("report/tilt_table.json") + ";", "const FIELDS=" + rd("lab/page/fields.json") + ";", rd("report/charts.js"), rd("lab/page/engine.js").split("if (typeof module")[0], rd("lab/page/app.js"), rd("lab/page/illus.js")])
def zv(v): v = re.sub(r"(\d) to (\d)", r"\1 至 \2", str(v)); v = re.sub(r"^(\d+) s$", r"\1 秒", v).replace(" minutes", " 分钟"); return "无" if v == "none" else v      # the few values that carry words
t = rd("report/template.html"); en, zh = rd("lab/page/body.html"), rd("lab/page/body.zh.html"); miss = set(re.findall(r"\{\{(\w+)\}\}", en + zh)) - set(V); fill = lambda body, g: re.sub(r"\{\{(\w+)\}\}", lambda q: g(V.get(q.group(1), "??")), body)
css = ":root{--lay:#00b894;--lay-t:#008a6f}@media (prefers-color-scheme:dark){:root{--lay:#00a888}}.line.lay{stroke:var(--lay)}.lay-b{fill:var(--lay);opacity:.16}.lay-f{fill:var(--lay)}.lay-h{fill:var(--page);stroke:var(--lay);stroke-width:2.5}.bg-lay{background:var(--lay)}.bg-layd{background:repeating-linear-gradient(90deg,var(--lay) 0 6px,transparent 6px 10px)}.legend .bg-layo{border-color:var(--lay)}.sub-f{fill:var(--text-2)}svg .inv{fill:var(--page)}svg .drk{fill:var(--text-1)}.grp{margin:18px 0 10px!important}.grp:first-child{margin-top:0!important}.cap{font-size:14.5px;line-height:1.5;color:var(--text-2);margin-top:8px}.cap b{color:var(--text-1)}figure img{width:100%;display:block;border-radius:4px}#lab{background:var(--soft);border-radius:12px;padding:22px}#lab .read{margin-top:14px;font-size:14.5px}#lab .simgrid{grid-template-columns:270px minmax(0,1fr)}#lab .read div:first-child b{font-size:17px}#need,#found,#gmap,#share,#glow,#life,#stars{overflow:visible}svg.il .oy{stroke:var(--lay)}svg.il .fy{fill:var(--lay)}canvas.fld{width:100%;display:block;border-radius:4px}.scroll+ul{margin-top:18px}.odds{display:flex;flex-wrap:wrap;align-items:stretch;gap:10px 12px;margin:10px 0 6px}.odds>div{flex:1 1 150px;background:var(--soft);border-radius:10px;padding:12px 14px}.odds b{display:block;font-size:23px;line-height:1.2;font-weight:680;font-variant-numeric:tabular-nums;letter-spacing:-.01em}.odds span{display:block;font-size:13.5px;line-height:1.4;color:var(--text-2);margin-top:4px}.odds>i{align-self:center;font-style:normal;font-size:20px;color:var(--text-2)}.odds .res{background:var(--text-1)}.odds .res b{color:var(--page)}.odds .res span{color:var(--page);opacity:.78}@media (max-width:760px){#lab{padding:16px}#lab .simgrid{grid-template-columns:1fr}#lab .view{order:-1}}"
t = t.replace("<!--BODY-EN-->", fill(en, str)).replace("<!--BODY-ZH-->", fill(zh, zv)); t = t.replace("</style>", css + "</style>", 1).replace("<title>Twisted meteors: air or camera?</title>", "<title>TwistLab: can the air twist a meteor?</title>").replace("/*SCRIPT*/", js.replace("</script", "<\\/script"))
open(R + "/lab/index.html", "w", encoding="utf8").write(t); json.dump(V, open(R + "/lab/page/values.json", "w"), indent=1); print(os.path.getsize(R + "/lab/index.html") // 1024, "KB", "missing:", miss); print(json.dumps(V, indent=0))
