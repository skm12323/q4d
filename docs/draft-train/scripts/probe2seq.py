#!/usr/bin/env python3
"""probe jsonl (spec_probe per-cycle log) + prompts jsonl -> export input {"id","cat","text","cont"}.
The continuation is the concatenation of the per-cycle target tokens, cut after the first EOS."""
import json, sys
EOS = {248046, 248044}
probe, prompts, out = sys.argv[1:4]
P = {}
for l in open(prompts, encoding="utf-8"):
    d = json.loads(l); P[d["id"]] = d
seqs = {}
order = []
for l in open(probe, encoding="utf-8"):
    d = json.loads(l)
    if d.get("sum"): continue
    if d["pid"] not in seqs: seqs[d["pid"]] = []; order.append(d["pid"])
    seqs[d["pid"]].extend(d["tgt"])
with open(out, "w", encoding="utf-8") as f:
    for pid in order:
        c = seqs[pid]
        for i, t in enumerate(c):
            if t in EOS: c = c[:i + 1]; break
        f.write(json.dumps({"id": pid, "cat": P[pid]["cat"], "text": P[pid]["text"], "cont": c}, ensure_ascii=False) + "\n")
print(len(order), "seqs")
