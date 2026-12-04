#!/usr/bin/env python3
"""Local-naming draft safetensors (train.py final/export) -> HF DFlash2 directory (config.json + model.safetensors)
usage: to_hf.py <local.safetensors> <out_dir>"""
import sys, os, shutil, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safetensors.torch import load_file, save_file
from dflash2 import DFlash2
src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
m = DFlash2()
m.load_hf(src)
sd = m.hf_state_dict()
orig = load_file(os.path.expanduser("~/models/draft/Qwen4-35B-A3B-Dflash2/model.safetensors"))
assert set(sd) == set(orig), set(sd) ^ set(orig)
for k in sd:
    assert sd[k].shape == orig[k].shape, k
save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
shutil.copy(os.path.expanduser("~/models/draft/Qwen4-35B-A3B-Dflash2/config.json"), out)
print("wrote", out, len(sd), "tensors")
