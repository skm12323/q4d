#!/usr/bin/env python3
"""Summarise replay stats files: chain E(n=3), E(n=4), E(n=7) for prose_zh / prose_en and their 50:50 mean.
usage: p1table.py [--base base.stats.json] files..."""
import json, sys
args = sys.argv[1:]
base = None
if args and args[0] == "--base":
    base = json.load(open(args[1])); args = args[2:]


def row(r):
    c = r["chain"]
    out = {}
    for n, i in (("E3", 2), ("E4", 3), ("E7", 6)):
        zh, en = c["prose_zh"]["E"][i], c["prose_en"]["E"][i]
        out[n] = (zh, en, (zh + en) / 2)
    out["a1"] = (c["prose_zh"]["cond"][0], c["prose_en"]["cond"][0])
    return out


B = row(base) if base else None
print(f"{'file':44s} {'E3 zh/en/50':>22s} {'E4 zh/en/50':>22s} {'E7 50':>7s} {'a1 zh/en':>12s}" + ("   dE3 zh/en/50        dE4 zh/en/50" if B else ""))
for p in args:
    R = row(json.load(open(p)))
    s = f"{p.split('/')[-1].replace('.stats.json',''):44s} " + " ".join(f"{R[k][0]:.3f}/{R[k][1]:.3f}/{R[k][2]:.3f}" for k in ("E3", "E4")) \
        + f" {R['E7'][2]:.3f}  {R['a1'][0]:.3f}/{R['a1'][1]:.3f}"
    if B:
        s += "  " + "  ".join("/".join(f"{R[k][j]-B[k][j]:+.3f}" for j in range(3)) for k in ("E3", "E4"))
    print(s)
