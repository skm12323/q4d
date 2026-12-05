#!/usr/bin/env python3
"""Extract the MTP block (GGUF blk.40) to a torch file.
  BF16 source  : the Unsloth BF16 GGUF shard holding blk.40 (trainable start point)
  Q4 source    : UD-Q4_K_XL shard 1, dequantized (what is deployed: mostly Q5_K)
Tensors are stored in torch layout [out, in] (ggml ne reversed); experts [256, out, in]. The quant type of every
tensor in the source is kept in "qtype" so that the requantizer can reproduce the deployed types.
usage: mtp_weights.py <gguf> <out.pt>"""
import sys, time, numpy as np, gguf, torch

src, out = sys.argv[1:3]
r = gguf.GGUFReader(src)
W, Q = {}, {}
t0 = time.time()
for t in r.tensors:
    if not t.name.startswith("blk.40."):
        continue
    name = t.name[len("blk.40."):].replace(".weight", "")
    shape = [int(x) for x in t.shape][::-1]
    if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        a = np.asarray(t.data, dtype=np.float32).reshape(shape)
        ten = torch.from_numpy(a.copy())
    elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
        a = np.asarray(t.data).view(np.uint16).reshape(shape)
        ten = torch.from_numpy(a.astype(np.int16).copy()).view(torch.bfloat16)
    else:
        a = gguf.quants.dequantize(t.data, t.tensor_type)
        ten = torch.from_numpy(np.asarray(a, dtype=np.float32).reshape(shape).copy()).to(torch.bfloat16)
    W[name] = ten
    Q[name] = t.tensor_type.name
    print(f"{name:28s} {t.tensor_type.name:5s} {tuple(ten.shape)} {ten.dtype}", flush=True)
torch.save({"w": W, "qtype": Q, "src": src}, out)
print("saved", out, len(W), f"{time.time() - t0:.1f}s")
