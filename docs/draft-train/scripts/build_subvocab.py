#!/usr/bin/env python3
"""Build the 32K draft sub-vocabulary from TRAIN token statistics only.
Order: required runtime tokens (EOS/EOG, chat/tool/think specials, mask) -> train tokens by count (continuation
counts, then prompt counts as tie-break) -> fill with the lowest unseen token ids (BPE merge order ~ frequency).
Reports per-language label coverage on train and dev.
usage: build_subvocab.py <train index.jsonl,...> <dev index.jsonl,...> <meta.jsonl> <out.npy> [size]"""
import json, sys, collections
import numpy as np

train_idx, dev_idx, meta_p, out = sys.argv[1:5]
SIZE = int(sys.argv[5]) if len(sys.argv) > 5 else 32768
REQUIRED = [248044, 248045, 248046, 248077] + list(range(248044, 248080))   # specials block incl. EOS/EOG, im_*, think, tool, mask
meta = {}
for l in open(meta_p, encoding="utf-8"):
    d = json.loads(l); meta[d["id"]] = d


def load(paths):
    out = []
    for p in paths.split(","):
        for l in open(p):
            out.append(json.loads(l))
    return out


tr = load(train_idx)
cnt_c, cnt_p = collections.Counter(), collections.Counter()
for it in tr:
    cnt_c.update(it["toks"][it["np"]:])
    cnt_p.update(it["toks"][:it["np"]])
ids = []
seen = set()
for t in REQUIRED:
    if t not in seen and t < 248320:
        ids.append(t); seen.add(t)
for t, _ in sorted(cnt_c.items(), key=lambda x: (-x[1], -cnt_p.get(x[0], 0), x[0])):
    if len(ids) >= SIZE:
        break
    if t not in seen:
        ids.append(t); seen.add(t)
n_from_train = len(ids)
for t, _ in sorted(cnt_p.items(), key=lambda x: (-x[1], x[0])):
    if len(ids) >= SIZE:
        break
    if t not in seen:
        ids.append(t); seen.add(t)
n_from_prompt = len(ids) - n_from_train
t = 0
while len(ids) < SIZE:
    if t not in seen:
        ids.append(t); seen.add(t)
    t += 1
arr = np.array(sorted(ids), dtype=np.int64)
np.save(out, arr)
S = set(arr.tolist())


def coverage(items):
    c = collections.defaultdict(lambda: [0, 0])
    for it in items:
        cat = meta.get(it["id"], {}).get("cat", it["id"][:2])
        for tok in it["toks"][it["np"]:]:
            for k in (cat, "ALL"):
                c[k][0] += tok in S; c[k][1] += 1
    return {k: {"cover": round(v[0] / v[1], 5), "n": v[1]} for k, v in c.items()}


rep = {"size": len(arr), "required": len(set(REQUIRED)), "from_train_cont": n_from_train, "from_train_prompt": n_from_prompt,
       "distinct_train_cont": len(cnt_c), "train_cov": coverage(tr), "dev_cov": coverage(load(dev_idx))}
json.dump(rep, open(out.replace(".npy", ".json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
