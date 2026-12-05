#!/usr/bin/env python3
"""Split an exported dev feature dir into 3 disjoint, language-balanced shards (symlinked shards + index subsets).
usage: mkshards.py <feat dir> <meta.jsonl>"""
import json, os, sys
d, meta = sys.argv[1:3]
M = {json.loads(l)["id"]: json.loads(l) for l in open(meta, encoding="utf-8")}
lines = open(os.path.join(d, "index.jsonl")).readlines()
by = {"zh": [], "en": []}
for l in lines:
    by[M[json.loads(l)["id"]]["lang"]].append(l)
for k in range(3):
    o = f"{d}_s{k}"
    os.makedirs(o, exist_ok=True)
    for f in os.listdir(d):
        if f.startswith("feats_") and not os.path.exists(os.path.join(o, f)):
            os.symlink(os.path.abspath(os.path.join(d, f)), os.path.join(o, f))
    sel = by["zh"][k::3] + by["en"][k::3]
    open(os.path.join(o, "index.jsonl"), "w").writelines(sel)
    print(o, len(sel))
