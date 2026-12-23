"""Attach the reference list to review_body.md -> literature_review.md. References come from F1-F6; citations corrected by the second reading (V_*.json) replace the originals."""
import json, glob, os, re
D = os.path.dirname(os.path.abspath(__file__)); src, fixed = {}, {}
for p in sorted(glob.glob(D + "/F*.json")):
    for s in json.load(open(p))["sources"]: src.setdefault(s["id"], s)
for p in sorted(glob.glob(D + "/V_*.json")):
    for v in json.load(open(p))["verdicts"]:
        if v.get("corrected_citation"): fixed[v["source_id"]] = (v["corrected_citation"], v.get("exists"))
body = open(D + "/review_body.md").read(); ids = []
for grp in re.findall(r"\[([A-Za-z0-9, ]+)\]", body):
    for i in grp.split(","):
        i = i.strip()
        if i in src and i not in ids: ids.append(i)
        elif i not in src and re.fullmatch(r"[A-Z][A-Za-z]+[0-9]{2,8}[a-z]?|[A-Z][A-Za-z]+", i): raise SystemExit(f"unknown source tag [{i}]")
def ref(i):
    s = src[i]
    if i in fixed: t = fixed[i][0]
    else: t = f"{s.get('authors') or ''} ({s.get('year')}). {s.get('title') or '(title not recorded)'}. {s.get('venue') or ''}".strip()
    u = s.get("url") or ""; t = t.rstrip(". ") + "." + (f" {u}" if u and u not in t else ""); o = s.get("opened")
    how = {"READ": "read", "ABSTRACT": "abstract only", "SECONDARY": "through a citing source", True: "opened", False: "not opened"}.get(o, str(o).replace("_", " "))
    return f"- **[{i}]** {t} *({how}{'' if s.get('title_checked', True) else '; title from memory'})*"
out = body + "\n## References\n\n" + f"{len(ids)} of the {len(src)} collected sources are cited above; the rest are in the `F*.json` files with their key facts.\n\n" + "\n".join(ref(i) for i in sorted(ids, key=str.lower)) + "\n"
open(D + "/literature_review.md", "w").write(out); print(len(ids), "cited of", len(src), "sources;", len(out.split()), "words")
