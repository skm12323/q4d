#!/usr/bin/env python3
"""Summarise mtp_eval stats: chain conditional acceptance d1/d2/d3 and E(d=2), E(d=3) per category, KL per step.
usage: mtp_table.py files..."""
import json, sys
for p in sys.argv[1:]:
    r = json.load(open(p))
    name = p.split("/")[-1].replace(".stats.json", "")
    for k in ("prose_zh", "prose_en", "code"):
        c = r["chain"].get(k)
        if not c:
            continue
        al = r["allanchor"].get(k)
        print(f"{name:22s} {k:9s} n={c['n']:5d} cond={'/'.join(f'{x:.3f}' for x in c['cond'])} E2={c['E'][1]:.3f} E3={c['E'][2]:.3f}"
              f" | all cond={'/'.join(f'{x:.3f}' for x in al['cond'])} E3={al['E'][2]:.3f}")
    if "kl_per_step" in r:
        print(f"{name:22s} KL(ref||this) per step {r['kl_per_step']}")
