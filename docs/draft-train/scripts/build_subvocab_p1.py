#!/usr/bin/env python3
"""P1 draft sub-vocabularies of several sizes from TRAIN statistics (nested: each size is a prefix of one ranking).
Ranking: required runtime tokens (specials block incl. EOS/EOG, chat/tool/think, mask) -> train continuation tokens
by count -> train prompt tokens by count -> remaining CJK tokens by id (engine sub96kz heuristic) -> remaining
tokens by id (BPE merge order ~ frequency).
Also reports dev label coverage per language for each size and for optional external lists (.npy / .i32).
usage: build_subvocab_p1.py <train index.jsonl,...> <dev index.jsonl,...> <meta.jsonl> <vocab.json> <out_prefix>
        [--sizes 32768,49152,65536,98304] [--extra name=path ...]
writes <out_prefix>{32k,48k,64k,96k}.npy and <out_prefix>report.json"""
import json, sys, collections, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("train"); ap.add_argument("dev"); ap.add_argument("meta"); ap.add_argument("vocab"); ap.add_argument("out")
ap.add_argument("--sizes", default="32768,49152,65536,98304")
ap.add_argument("--extra", action="append", default=[])
ap.add_argument("--fill", choices=["cjk_first", "interleave"], default="cjk_first", help="order of the non-train fill")
a = ap.parse_args()
NV = 248320
REQUIRED = list(range(248044, 248080))
meta = {}
for l in open(a.meta, encoding="utf-8"):
    d = json.loads(l); meta[d["id"]] = d


def load(paths):
    seen = {}
    for p in paths.split(","):
        for l in open(p):
            d = json.loads(l)
            seen[(p, d["i"])] = d
    out = list(seen.values())
    for it in out:                      # P0 duplicate-EOS fix (same as featdata.py)
        t = it["toks"]
        if len(t) >= 2 and t[-1] == 248046 and t[-2] == 248046:
            it["toks"] = t[:-1]
    return out


tr, dv = load(a.train), load(a.dev)
cc, cp = collections.Counter(), collections.Counter()
for it in tr:
    cc.update(it["toks"][it["np"]:]); cp.update(it["toks"][:it["np"]])

# CJK detection via GPT-2 byte-level BPE strings
vocab = json.load(open(a.vocab, encoding="utf-8"))
bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}


def text(t):
    try:
        return bytes(dec[ch] for ch in t).decode("utf-8")
    except Exception:
        return None


cjk = sorted(i for t, i in vocab.items() if (lambda s: s is not None and any("　" <= ch <= "鿿" or "＀" <= ch <= "￯" for ch in s))(text(t)))
rank, seen = [], set()


def push(t):
    if t not in seen and 0 <= t < NV:
        rank.append(t); seen.add(t)


for t in REQUIRED:
    push(t)
for t, _ in sorted(cc.items(), key=lambda x: (-x[1], -cp.get(x[0], 0), x[0])):
    push(t)
n_cont = len(rank)
for t, _ in sorted(cp.items(), key=lambda x: (-x[1], x[0])):
    push(t)
n_prompt = len(rank) - n_cont
if a.fill == "cjk_first":
    for t in cjk:
        push(t)
else:                                   # alternate: next CJK id, next non-CJK id (both ascending)
    cs_ = set(cjk); non = [t for t in range(NV) if t not in cs_]
    for x, y in zip(cjk, non):
        push(x); push(y)
for t in range(NV):
    push(t)


def coverage(S, items):
    c = collections.defaultdict(lambda: [0, 0])
    for it in items:
        md = meta.get(it["id"], {})
        k = md.get("cat", "?")
        for tok in it["toks"][it["np"]:]:
            for kk in (k, "ALL"):
                c[kk][0] += tok in S; c[kk][1] += 1
    return {k: round(v[0] / v[1], 5) for k, v in c.items()}


rep = {"distinct_train_cont": len(cc), "train_cont_tokens": sum(cc.values()), "n_from_train_cont": n_cont, "n_from_prompt": n_prompt,
       "n_cjk_vocab": len(cjk), "sizes": {}}
for sz in [int(x) for x in a.sizes.split(",")]:
    arr = np.array(sorted(rank[:sz]), dtype=np.int64)
    name = f"{sz // 1024}k"
    np.save(f"{a.out}{name}.npy", arr)
    S = set(arr.tolist())
    rep["sizes"][name] = {"train_cov": coverage(S, tr), "dev_cov": coverage(S, dv)}
for e in a.extra:
    name, path = e.split("=", 1)
    arr = np.load(path) if path.endswith(".npy") else np.fromfile(path, dtype="<i4").astype(np.int64)
    S = set(arr.tolist())
    np.save(f"{a.out}{name}.npy", np.array(sorted(S), dtype=np.int64))
    rep["sizes"][name] = {"size": len(S), "train_cov": coverage(S, tr), "dev_cov": coverage(S, dv)}
json.dump(rep, open(f"{a.out}report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
