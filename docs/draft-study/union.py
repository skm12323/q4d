#!/usr/bin/env python3
"""Expert union U(T): mean number of distinct routed experts per layer over T consecutive generated tokens.
usage: union.py router.txt"""
import sys, collections
seqs = []; cur = None
for l in open(sys.argv[1]):
    if l.startswith("#"):
        _, pid, cat, n, nl, nu = l.split(); cur = (cat, int(nl), int(nu), []); seqs.append(cur); continue
    ids = list(map(int, l.split())); cur[3].append(ids)
res = collections.defaultdict(lambda: collections.defaultdict(list))
for cat, nl, nu, rows in seqs:
    g = "prose" if cat.startswith("prose") else "code+agent"
    for T in range(1, 9):
        for s in range(0, len(rows) - T + 1):
            u = 0
            for L in range(nl - 1):  # last layer is cropped to the output row in a prefill batch
                u += len(set(x for r in rows[s:s+T] for x in r[L*nu:(L+1)*nu]))
            res[g][T].append(u / (nl - 1)); res["ALL"][T].append(u / (nl - 1))
indep = lambda T: 256 * (1 - (1 - 8/256) ** T)
print("T   " + "  ".join(f"{g:>10s}" for g in res) + "  independent")
for T in range(1, 9):
    print(f"{T}   " + "  ".join(f"{sum(res[g][T])/len(res[g][T]):10.2f}" for g in res) + f"  {indep(T):10.2f}")
