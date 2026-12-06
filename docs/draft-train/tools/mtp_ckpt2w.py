#!/usr/bin/env python3
"""Assemble full MTP weights from an init weights file and a training checkpoint (trainable params only).
usage: mtp_ckpt2w.py <init.pt> <ckpt.pt> <out.pt>"""
import sys, torch
init, ck, out = sys.argv[1:4]
W = dict(torch.load(init, map_location="cpu")["w"])
c = torch.load(ck, map_location="cpu", weights_only=False)
for k, v in c["params"].items():
    W[k] = v
torch.save({"w": W, "step": c["state"]["step"], "from": ck}, out)
print("step", c["state"]["step"], "params", len(c["params"]))
