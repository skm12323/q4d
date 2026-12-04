#!/usr/bin/env python3
"""Anchor check: compare spec_probe drafts (llama.cpp, decode-time features) with PyTorch replay drafts
(prefill features) at the same anchor positions.
usage: anchor_align.py <probe.jsonl> <replay.anchors.json> <export index.jsonl>
Anchor of a probe draft cycle = np-1 + number of continuation tokens committed before it."""
import json, sys, collections
probe, anchors, index = sys.argv[1:4]
A = json.load(open(anchors))
MG = A.pop("__margin1__", None)
mm = {"match": [], "mismatch": []}
NP = {}
for l in open(index):
    d = json.loads(l); NP[d["id"]] = d["np"]
cum = {}
st = collections.defaultdict(lambda: collections.Counter())
examples = []
for l in open(probe):
    r = json.loads(l)
    if r.get("sum"):
        continue
    pid = r["pid"]
    if pid not in cum:
        cum[pid] = NP[pid] - 1
    a = cum[pid]
    if r["n_draft"] > 0:
        mine = A[pid].get(str(a))
        if mine is not None:
            d = r["draft"]
            k = min(len(d), len(mine))
            cat = "prose" if r["cat"].startswith("prose") else "code+agent"
            for c in (cat, "ALL"):
                s = st[c]
                s["n"] += 1
                s["p1"] += d[0] == mine[0]
                s["top3"] += d[:3] == mine[:3]
                s["all7"] += d[:k] == mine[:k]
                # first-3 agreement restricted to positions the target accepted (what matters for acceptance)
                acc = r["acc"]
                s["acc_same"] += (sum(1 for j in range(k) if j < len(mine) and d[:j + 1] == mine[:j + 1] and True) >= 0)
                m_acc = 0
                tg = r["tgt"]
                while m_acc < min(k, len(tg)) and mine[m_acc] == tg[m_acc]:
                    m_acc += 1
                s["acc_eq"] += (min(acc, 3) == min(m_acc, 3))
            if MG is not None:
                mm["match" if d[0] == mine[0] else "mismatch"].append(MG[pid][str(a)])
            if d[:3] != mine[:3] and len(examples) < 12:
                examples.append({"pid": pid, "a": a, "probe": d[:3], "torch": mine[:3], "tgt": r["tgt"][:3]})
    cum[pid] += len(r["tgt"])
out = {}
for c, s in st.items():
    n = s["n"]
    out[c] = {"n": n, "pos1_match": round(s["p1"] / n, 4), "first3_match": round(s["top3"] / n, 4),
              "all7_match": round(s["all7"] / n, 4), "accepted_len_le3_equal": round(s["acc_eq"] / n, 4)}
print(json.dumps(out, indent=1))
if MG is not None:
    import statistics
    for k, v in mm.items():
        if v:
            v = sorted(v)
            print(f"pos1 selector top1-top2 margin ({k}, n={len(v)}): median {statistics.median(v):.3f}, "
                  f"p90 {v[int(0.9*len(v))]:.3f}, share<0.5: {sum(x < 0.5 for x in v)/len(v):.3f}, share<1.0: {sum(x < 1.0 for x in v)/len(v):.3f}")
print("examples of first-3 mismatch:")
for e in examples:
    print(json.dumps(e))
