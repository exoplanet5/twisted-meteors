"""Both languages of a page must have the same structure: the same tags and attributes in the same order (alt and aria-label may differ) and the same placeholders."""
import re, sys, os, collections
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ok = True
for en, zh in (("report/body.html", "report/body.zh.html"), ("lab/page/body.html", "lab/page/body.zh.html")):
    if not os.path.exists(R + "/" + zh): print(f"[skip] {zh} does not exist yet"); continue
    a, b = (open(R + "/" + f, encoding="utf8").read() for f in (en, zh)); tags = lambda s: [re.sub(r'\s(alt|aria-label)="[^"]*"', "", t) for t in re.findall(r"<[^>]+>", s)]; ta, tb = tags(a), tags(b)
    ph = lambda s: collections.Counter(re.findall(r"\{\{\w+\}\}", s)); bad = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None if len(ta) == len(tb) else min(len(ta), len(tb)))
    p = bad is None and ph(a) == ph(b); ok &= p; print(f"[{'ok' if p else 'FAIL'}] {zh}: {len(tb)} tags, {sum(ph(b).values())} placeholders" + ("" if bad is None else f"; first difference at tag {bad}: {ta[bad:bad+1]} vs {tb[bad:bad+1]}") + ("" if ph(a) == ph(b) else f"; placeholders differ: {dict((ph(a) - ph(b)) + (ph(b) - ph(a)))}"))
sys.exit(0 if ok else 1)
