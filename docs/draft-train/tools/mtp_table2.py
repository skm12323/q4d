#!/usr/bin/env python3
"""Round-2 summaries of mtp_eval (nd=5) stats: chain cond d1..d5 and E(d=2..5) per class, reliability tables,
and the cost-model replay (.sim.json) if present.
usage: mtp_table2.py [--rel] [--sim] prefix ...   (prefix = res/me2_<tag>_<name>_{dev,code} without suffix)"""
import json, sys, os
args = sys.argv[1:]
rel = "--rel" in args; sim = "--sim" in args
args = [a for a in args if not a.startswith("--")]
for p in args:
    r = json.load(open(p + ".stats.json"))
    nm = os.path.basename(p)
    for k in ("prose_zh", "prose_en", "code"):
        c = r["chain"].get(k)
        if c:
            print(f"{nm:28s} {k:9s} n={c['n']:5d} cond {'/'.join(f'{x:.3f}' for x in c['cond'])}  E2..5 {'/'.join(f'{x:.3f}' for x in c['E'][1:])}")
    if rel:
        for kind in ("reliability_step", "reliability_cum"):
            for grp, steps in r[kind].items():
                for st, b in steps.items():
                    cells = " ".join(f"{bk}:{v[1] / max(v[0], 1):.2f}({v[0]})" for bk, v in b.items())
                    print(f"   {kind[12:]:4s} {grp:6s} step{st} {cells}")
    if sim and os.path.exists(p + ".sim.json"):
        s = json.load(open(p + ".sim.json"))
        for pol, g in s.items():
            print(f"   sim {pol:8s} " + "  ".join(f"{k}: {v['tok_s']} tok/s E={v['E']} T={v['mean_T']}" for k, v in g.items()))
