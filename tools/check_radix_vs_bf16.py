#!/usr/bin/env python3
"""核对 RadixArk NVFP4 专家的打包顺序：反量化后与 BF16 原权重的相对误差（顺序对 ~0.1，反了 ~1.4）。"""
import json, os, sys, numpy as np, torch
from safetensors import safe_open
from gguf import GGUFReader
rx, bf_shards = sys.argv[1], sys.argv[2:]
wmap = json.load(open(os.path.join(rx, "model.safetensors.index.json")))["weight_map"]
bf = {}
for p in bf_shards:
    for t in GGUFReader(p).tensors:
        if t.name in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.20.ffn_up_exps.weight"):
            bf[t.name] = t
lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
for name, t in bf.items():
    il = int(name.split(".")[1]); kind = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[name.split(".")[2].split("_")[1]]
    n_in, n_out, n_exp = [int(x) for x in t.shape]
    W = torch.from_numpy(np.asarray(t.data).view(np.uint16).reshape(n_exp, n_out, n_in).astype(np.int16)).view(torch.bfloat16).float().numpy()
    for e in (0, 123):
        b = f"model.language_model.layers.{il}.mlp.experts.{e}.{kind}"
        f = safe_open(os.path.join(rx, wmap[b + ".weight"]), framework="pt")
        wq = f.get_tensor(b + ".weight").numpy(); sc = f.get_tensor(b + ".weight_scale").float().numpy(); g = float(f.get_tensor(b + ".weight_scale_2").float())
        for order, codes in (("lo-first", np.stack([wq & 15, wq >> 4], -1)), ("hi-first", np.stack([wq >> 4, wq & 15], -1))):
            deq = lut[codes.reshape(n_out, n_in)] * sc.repeat(16, axis=1) * g
            ref = W[e]
            print(f"{name} e{e} {order}: rel rms err {np.sqrt(((deq-ref)**2).mean()/(ref**2).mean()):.4f}")
