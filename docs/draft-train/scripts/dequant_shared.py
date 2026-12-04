#!/usr/bin/env python3
"""Dequantize the target's shared tensors used by DFlash2 (token_embd IQ4_NL, output Q6_K) to BF16 .npy-like torch files.
usage: dequant_shared.py <target.gguf (part 1)> <out_dir>"""
import sys, time, numpy as np, gguf, torch, hashlib
src, out = sys.argv[1:3]
r = gguf.GGUFReader(src)
for t in r.tensors:
    if t.name not in ("token_embd.weight", "output.weight"): continue
    t0 = time.time()
    a = gguf.quants.dequantize(t.data, t.tensor_type)  # -> float32 [rows, cols] numpy (ggml ne reversed)
    a = np.asarray(a, dtype=np.float32).reshape(int(t.shape[1]), int(t.shape[0]))
    ten = torch.from_numpy(a)
    name = t.name.split(".")[0]
    torch.save({"w": ten.to(torch.bfloat16), "w32_sha": hashlib.sha256(a.tobytes()).hexdigest(), "qtype": t.tensor_type.name}, f"{out}/{name}.pt")
    print(t.name, t.tensor_type.name, a.shape, f"{time.time()-t0:.1f}s", float(np.abs(a).mean()))
