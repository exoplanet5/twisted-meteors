"""Assemble the self-contained page report/index.html from template.html, data.json, scripts and images."""
import json, os, re, base64
H = os.path.dirname(os.path.abspath(__file__)); rd = lambda f: open(H + "/" + f, encoding="utf8").read()
D = json.loads(rd("data.json")); rec = D.get("reconciled_summary"); D["rec"] = D.pop("rec_table", None); D.pop("reconciled_summary", None); D.pop("loose_ends", None)
img = {f[:-4]: "data:image/jpeg;base64," + base64.b64encode(open(H + "/assets/" + f, "rb").read()).decode() for f in sorted(os.listdir(H + "/assets")) if f.endswith(".jpg")}
REC = json.loads(rd("recorder.json")); KIT = REC.pop("kit"); RCSS = REC.pop("css")      # isometric recorder figure: drawing, kit source and styles from recorder/build.mjs
zhd = json.loads(rd("zh.json")) if os.path.exists(H + "/zh.json") else {}; TITLE = {"en": "Twisted meteors: air or camera?", "zh": "扭曲的流星：是大气还是相机？"}
js = "\n".join(["const ZHD=" + json.dumps(zhd, ensure_ascii=False, separators=(",", ":")) + ";", "const TITLE=" + json.dumps(TITLE, ensure_ascii=False) + ";", rd("i18n.js"), "const D=" + json.dumps(D, separators=(",", ":")) + ";", "const IMG=" + json.dumps(img) + ";", "const TILT=" + rd("tilt_table.json") + ";", rd("charts.js"), rd("sim.js").split("if (typeof module")[0], rd("page.js"), rd("illus.js"), rd("simui.js"), "const REC=" + json.dumps(REC, ensure_ascii=False, separators=(",", ":")) + ";\n(() => {\n" + KIT + "\n" + rd("recorder_live.js") + "\n})();"])
vals = json.loads(rd("values.json")) if os.path.exists(H + "/values.json") else {}; LV = H + "/../lab/page/values.json"; vals.update({"lab_" + k: v for k, v in json.load(open(LV, encoding="utf8")).items()} if os.path.exists(LV) else {});      # numbers of the general study that this page quotes: {{lab_...}}
zv = lambda v: re.sub(r"(\d) to (\d)", r"\1 至 \2", str(v))      # values are numbers; a few are ranges
fill = lambda body, f: re.sub(r"\{\{(\w+)\}\}", lambda m: f(vals.get(m.group(1), "??")), body); en = rd("body.html"); zh = rd("body.zh.html") if os.path.exists(H + "/body.zh.html") else en
missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", en + zh)) - set(vals)); t = rd("template.html").replace("</style>", RCSS + "</style>", 1).replace("<!--BODY-EN-->", fill(en, str)).replace("<!--BODY-ZH-->", fill(zh, zv))
open(H + "/index.html", "w", encoding="utf8").write(t.replace("/*SCRIPT*/", js.replace("</script", "<\\/script"))); print("index.html", os.path.getsize(H + "/index.html") // 1024, "KB", "MISSING VALUES: " + ", ".join(missing) if missing else "")
