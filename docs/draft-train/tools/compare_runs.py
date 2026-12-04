#!/usr/bin/env python3
"""Continuous vs interrupted+resumed run: steps, data order, losses, final weights.
usage: compare_runs.py <runA dir> <runB dir>"""
import json, sys, os
import torch
from safetensors.torch import load_file


def steps(d):
    S, ev = {}, []
    for l in open(os.path.join(d, "log.jsonl")):
        r = json.loads(l)
        if "event" in r:
            ev.append(r)
        else:
            S.setdefault(r["step"], []).append(r)   # a step recomputed after a kill appears twice
    return S, ev


a, b = sys.argv[1:3]
SA, EA = steps(a)
SB, EB = steps(b)
print("events B:", [(e["event"], e.get("step"), e.get("resumed")) for e in EB])
recomputed = {s: v for s, v in SB.items() if len(v) > 1}
print("steps recomputed in B after the kill:", sorted(recomputed))
for s, v in recomputed.items():
    print(f"  step {s}: first loss {v[0]['loss']:.6f} / recomputed {v[1]['loss']:.6f} / same seqs {v[0]['seqs'] == v[1]['seqs']}")
same_order = all(SA[s][-1]["seqs"] == SB[s][-1]["seqs"] for s in SA if s in SB)
dl = [abs(SA[s][-1]["loss"] - SB[s][-1]["loss"]) for s in SA if s in SB]
dg = [abs(SA[s][-1]["gn"] - SB[s][-1]["gn"]) for s in SA if s in SB]
print(f"steps A={len(SA)} B={len(SB)} same data order={same_order} max|dloss|={max(dl):.3g} max|dgradnorm|={max(dg):.3g}")
wa = load_file(os.path.join(a, "final.safetensors"))
wb = load_file(os.path.join(b, "final.safetensors"))
eq = all(torch.equal(wa[k], wb[k]) for k in wa)
md = max((wa[k].float() - wb[k].float()).abs().max().item() for k in wa)
print(f"final weights bitwise equal={eq} max|dw|={md:.3g} tensors={len(wa)}")
