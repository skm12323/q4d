#!/usr/bin/env python3
"""每 token 权重读取字节核算：读 GGUF 张量表，路由专家按 top-k/n_expert 折算，MTP/token_embd/PLE 不计。
用法: python tools/gguf_bytes.py <shard1.gguf>"""
import sys, collections
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
cat = collections.defaultdict(int); n_exp = 256; topk = 8
for t in r.tensors:
    n = t.name; b = int(t.n_bytes)
    if n.startswith("blk.40") : cat["mtp(blk.40) [not per token]"] += b; continue
    if n in ("token_embd.weight",): cat["token_embd [1 row/token]"] += b; continue
    if "per_layer_token_embd" in n: cat["ple [rows only]"] += b; continue
    if "_exps" in n: cat["routed experts x 8/256"] += b * topk // n_exp; continue
    if "shexp" in n: cat["shared expert"] += b; continue
    if n.startswith("output"): cat["lm head / output norm"] += b; continue
    key = n.split(".",2)[-1].rsplit(".",1)[0] if n.startswith("blk.") else n
    if key.startswith("hc_") or "hc" in key.split("_")[0]: cat["HC: "+key] += b
    elif key.startswith("attn_qkv_gate") or key.startswith("ssm") or key.startswith("attn"): cat["attn/GDN: "+key] += b
    else: cat["other: "+key] += b
tot = 0
for k, v in sorted(cat.items(), key=lambda x: -x[1]):
    print(f"{v/1e6:10.1f} MB  {k}")
    if "not per token" not in k and "1 row" not in k and "rows only" not in k: tot += v
print(f"per-token weight read (once each) ~ {tot/1e9:.3f} GB  -> floor {tot/1.79e12*1e3:.2f} ms")
