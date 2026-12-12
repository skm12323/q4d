#!/usr/bin/env python3
"""MTP 层附加文件（sidecar）：把一个 UD-Q4_K_XL 分片 1 里的 MTP 层（blk.40.*）原样抽成一个小 GGUF，或把它写回另一份分片 1。

  extract <分片 1.gguf> <sidecar.gguf>
      抽出所有 blk.40.* 张量（量化类型与字节原样不变）。
  apply <sidecar.gguf> <目标分片 1 副本.gguf>
      按张量名在目标文件里找同名张量，类型、形状、字节数必须一致，然后原位覆盖数据（只改这些字节，其余不动）。
      目标应是 Unsloth 公开的 Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 的副本。

依赖 llama.cpp 的 gguf-py（PYTHONPATH 指向 <llama.cpp>/gguf-py）与 numpy。
"""
import sys

import numpy as np
import gguf

PREFIX = "blk.40."


def tensors(path):
    r = gguf.GGUFReader(path)
    return r, {t.name: t for t in r.tensors}


def extract(src, out):
    _, ts = tensors(src)
    sel = [t for n, t in ts.items() if n.startswith(PREFIX)]
    if not sel:
        sys.exit(f"no {PREFIX}* tensors in {src}")
    w = gguf.GGUFWriter(out, arch="qwen4-mtp-sidecar")
    w.add_string("sidecar.source_prefix", PREFIX)
    for t in sel:
        raw = np.asarray(t.data).view(np.uint8).reshape(-1)
        # 逻辑形状按 GGUF 顺序（ne0 在前）；raw_dtype 保留原量化类型
        shape = [int(x) for x in reversed(t.shape.tolist())]
        w.add_tensor(t.name, raw, raw_shape=shape, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out}: {len(sel)} tensors, {sum(int(t.n_bytes) for t in sel) / 1e6:.1f} MB of tensor data")


def apply(sidecar, dst):
    _, side = tensors(sidecar)
    r, ts = tensors(dst)
    plan = []
    for n, s in side.items():
        d = ts.get(n)
        if d is None:
            sys.exit(f"{n}: not in {dst}")
        if d.tensor_type != s.tensor_type or list(d.shape) != list(s.shape) or int(d.n_bytes) != int(s.n_bytes):
            sys.exit(f"{n}: type/shape/size differ (dst {d.tensor_type.name} {list(d.shape)} {int(d.n_bytes)}, "
                     f"sidecar {s.tensor_type.name} {list(s.shape)} {int(s.n_bytes)})")
        plan.append((int(d.data_offset), np.asarray(s.data).view(np.uint8).reshape(-1)))
    del r, ts
    with open(dst, "r+b") as f:
        for off, raw in plan:
            f.seek(off)
            f.write(raw.tobytes())
    print(f"patched {len(plan)} tensors in {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("extract", "apply"):
        sys.exit(__doc__)
    (extract if sys.argv[1] == "extract" else apply)(sys.argv[2], sys.argv[3])
