"""List what is still English when a page is shown in Chinese. Input: DOM dumps made with
  chrome --headless --dump-dom "file://.../index.html?lang=zh" > dom.html
Usage: find_untranslated.py dom.html [more.html ...]. Text drawn by the scripts (charts, legends, tables, buttons) is checked; the two <template> blocks are skipped."""
import re, sys, html
OKW = re.compile(r"^(?:[\d\s.,:;/+\-−–×±%°′″()\[\]²³⁻⁰¹⁴⁵⁶⁷⁸⁹ᐟ=<>~·|]|EN|Hz|mm|cm|km|ms|px|m/s|m|s|K|W/m²|UTC|rms|f/|Cn²|T1|T2|MEO|GEO|GNSS|Starlink|HMNSP99|Dewan|TwistLab|D|A|B|C|X|1D|6D|Dec|°/s|″/px|[A-D]，)+$")
for f in sys.argv[1:]:
    s = open(f, encoding="utf8").read(); s = re.sub(r"<template.*?</template>", "", s, flags=re.S); s = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", s, flags=re.S); m = re.search(r"<main>(.*)</main>", s, re.S); body = m.group(1) if m else s
    found = []
    for t in re.findall(r">([^<>]+)<", body) + re.findall(r'aria-label="([^"]*)"', body):
        t = html.unescape(t).strip()
        if t and re.search(r"[A-Za-z]{2,}", t) and not re.search(r"[\u4e00-\u9fff]", t) and not OKW.match(t) and t not in found: found.append(t)
    print(f"== {f}: {len(found)} strings without Chinese"); [print("  " + repr(t)) for t in found]
