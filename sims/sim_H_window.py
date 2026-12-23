"""Frequency window of a streak: motion at f becomes a wave of angular period omega/f. It is recorded if the streak holds
at least 1.5 cycles (f > 1.5 omega/L) and the blur does not wash it out (f < omega/(4 sigma): amplitude down by ~e^-1.2)."""
import json, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
o_ = json.load(open(R + "/sims/observed.json")); m_ = lambda n, k, b: (n, o_[k]["omega_as"], o_[k]["length_as"], b, o_[k]["length_as"] / o_[k]["omega_as"])
rows = [m_("Meteor A, 85 mm", "1dx", 18.6), m_("Meteor B, 85 mm", "spiral", 18.6), m_("Meteor C, 24 mm", "6194", 36), m_("Meteor D, 24 mm", "4861", 36), ("Starlink, 616 mm telescope", 1617, 6237, 1.3, 3.9), ("GNSS satellite (MEO), 616 mm", 32.0, 6237, 1.3, 195), ("Geostationary satellite, 616 mm", 15.04, 4512, 1.3, 300), ("Star on a fixed tripod, 85 mm, 6 s", 15, 90, 18.6, 6)]
out = [dict(name=n, omega=o, f_min=1.5 * o / L, f_max=o / (4 * s), duration=T, usable=bool(o / (4 * s) > 1.5 * o / L * 1.5)) for n, o, L, s, T in rows]
for r in out: print(f"{r['name']:34s} {r['f_min']:8.3f} - {r['f_max']:8.2f} Hz  {'usable' if r['usable'] else 'nothing resolved'}")
json.dump(out, open(R + "/sims/sim_H.json", "w"), indent=1)
