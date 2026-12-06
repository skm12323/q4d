#!/usr/bin/env python3
"""按 CUDA graph 发射分组的 q4d kernel 剖析（配合 Q4D_NO_PDL=1、nsys --cuda-graph-trace=node --export sqlite）。

同一次 graph 发射的 kernel 共享 correlationId。按每次发射的 kernel 数归类（T=1 解码、验证 T、MTP 草稿等各自固定），
对每类取中位发射的类别耗时。用法：nsys_graph_breakdown.py x.sqlite [最少 kernel 数]
"""
import sqlite3, sys, re, statistics as S
from collections import defaultdict

CATS = [  # (类别, 正则)；先匹配先得
    ("HC split", r"hc_split"),
    ("HC up_mix", r"hc_up_mix"),
    ("HC combine/init", r"hc_combine|hc_init|hc_ss|hc_xn|hc_lo"),
    ("expert", r"expert_gemv|k_expert"),
    ("GDN", r"gdn"),
    ("QSA attn", r"qsa_attn"),
    ("QSA idx/prep", r"k_idx|qsa_prep|idx_"),
    ("router/swiglu", r"router|swiglu|moe_|union"),
    ("dense gemv", r"gemv2|gemv8|k_gemv|gemv"),
    ("argmax/head", r"argmax"),
    ("PLE/embed", r"ple|embed"),
]

def cat(name):
    for c, rx in CATS:
        if re.search(rx, name):
            return c
    return "other"

def main():
    db = sqlite3.connect(sys.argv[1])
    minn = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    strs = dict(db.execute("select id, value from StringIds"))
    rows = db.execute("select correlationId, start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL "
                      "where graphNodeId is not null").fetchall()
    launches = defaultdict(list)
    for cid, s, e, n in rows:
        nm = strs.get(n, str(n))
        if "q4d" not in nm:
            continue
        launches[cid].append((s, e, nm))
    groups = defaultdict(list)
    for cid, ks in launches.items():
        if len(ks) >= minn:
            groups[len(ks)].append(ks)
    for nk in sorted(groups):
        L = groups[nk]
        if len(L) < 3:
            continue
        spans, kern, bycat = [], [], defaultdict(list)
        for ks in L:
            spans.append((max(e for _, e, _ in ks) - min(s for s, _, _ in ks)) / 1e3)
            kern.append(sum(e - s for s, e, _ in ks) / 1e3)
            c = defaultdict(float)
            for s, e, nm in ks:
                c[cat(nm)] += (e - s) / 1e3
            for k in set(cat(nm) for _, _, nm in ks):
                bycat[k].append(c[k])
        print(f"== {nk} kernels/launch, {len(L)} launches: span {S.median(spans):.0f} us, kernel sum {S.median(kern):.0f} us")
        for k, v in sorted(bycat.items(), key=lambda kv: -S.median(kv[1])):
            print(f"   {k:16s} {S.median(v):8.0f}")

if __name__ == "__main__":
    main()
