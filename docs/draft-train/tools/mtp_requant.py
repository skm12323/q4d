#!/usr/bin/env python3
"""Re-quantize trained MTP (blk.40) tensors to exactly the GGUF types of the deployed UD-Q4_K_XL blk.40 and
(optionally) patch them into a copy of shard 1.

Types are taken from the source shard tensor by tensor (Q5_K for the matrices, BF16 for the indexer, F32 for norms
and routers); every replacement has the same type, shape and byte size as the original, so the copy is patched in
place at the original data offsets (header, metadata and all other tensors stay byte-identical).
Q5_K quantization uses ggml's own ggml_quantize_chunk (no imatrix) through ctypes.

usage: mtp_requant.py <trained.pt> <src shard1.gguf> --deq-out <requantized-dequantized.pt> [--patch <dst copy of shard1>]
"""
import argparse, ctypes, os, sys, time
import numpy as np, gguf, torch

# libggml-base.so of a llama.cpp build; override with GGML_BASE_LIB
LIB = os.environ.get("GGML_BASE_LIB", os.path.expanduser("~/draft-study/llama.cpp-tap/build/bin/libggml-base.so"))
GGML_TYPE = {"F32": 0, "Q5_K": 13, "Q6_K": 14, "Q8_0": 8, "BF16": 30, "Q4_K": 12}


def quantize(arr2d, tname, lib):
    """arr2d float32 [nrows, n_per_row] -> bytes in ggml type tname"""
    if tname == "F32":
        return np.ascontiguousarray(arr2d, dtype=np.float32).tobytes()
    if tname == "BF16":
        t = torch.from_numpy(np.ascontiguousarray(arr2d, dtype=np.float32)).to(torch.bfloat16)
        return t.view(torch.int16).numpy().tobytes()
    nrows, npr = arr2d.shape
    src = np.ascontiguousarray(arr2d, dtype=np.float32)
    row_size = lib.ggml_row_size(GGML_TYPE[tname], npr)
    dst = np.zeros(nrows * row_size, dtype=np.uint8)
    n = lib.ggml_quantize_chunk(GGML_TYPE[tname], src.ctypes.data_as(ctypes.c_void_p), dst.ctypes.data_as(ctypes.c_void_p),
                                0, nrows, npr, None)
    assert n == nrows * row_size, (n, nrows * row_size)
    return dst.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trained"); ap.add_argument("src")
    ap.add_argument("--deq-out", required=True)
    ap.add_argument("--patch", default=None)
    a = ap.parse_args()
    lib = ctypes.CDLL(LIB)
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    W = torch.load(a.trained, map_location="cpu")["w"]
    r = gguf.GGUFReader(a.src)
    out_deq, patches, report = {}, [], []
    t0 = time.time()
    for t in r.tensors:
        if not t.name.startswith("blk.40."):
            continue
        name = t.name[len("blk.40."):].replace(".weight", "")
        tname = t.tensor_type.name
        ne = [int(x) for x in t.shape]                 # ggml order: ne0 = n_per_row
        npr = ne[0]; nrows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        if name not in W:
            print("keep (not in trained)", name); continue
        w = W[name].float().reshape(-1).numpy().reshape(nrows, npr)
        b = quantize(w, tname, lib)
        assert len(b) == t.n_bytes, (name, len(b), t.n_bytes)
        orig = bytes(np.asarray(t.data).view(np.uint8).reshape(-1))
        changed = b != orig
        patches.append((t.data_offset, b, name, changed))
        if tname == "F32":
            deq = np.frombuffer(b, dtype=np.float32)
        elif tname == "BF16":
            deq = torch.from_numpy(np.frombuffer(b, dtype=np.int16).copy()).view(torch.bfloat16).float().numpy()
        else:
            deq = gguf.quants.dequantize(np.frombuffer(b, dtype=np.uint8).reshape(nrows, -1), t.tensor_type)
        deq = np.asarray(deq, dtype=np.float32).reshape(W[name].shape)
        rel = float(np.linalg.norm(deq - W[name].float().numpy()) / max(np.linalg.norm(W[name].float().numpy()), 1e-30))
        out_deq[name] = torch.from_numpy(deq).to(torch.bfloat16 if tname not in ("F32",) else torch.float32)
        report.append((name, tname, changed, round(rel, 5)))
        print(f"{name:28s} {tname:5s} changed={changed} rel_err_vs_trained={rel:.5f}", flush=True)
    torch.save({"w": out_deq, "src": a.src, "from": a.trained}, a.deq_out)
    if a.patch:
        assert os.path.exists(a.patch) and os.path.getsize(a.patch) == os.path.getsize(a.src), "make the copy first (cp src dst)"
        with open(a.patch, "r+b") as f:
            for off, b, name, changed in patches:
                f.seek(off); f.write(b)
            f.flush(); os.fsync(f.fileno())
        # verify
        r2 = gguf.GGUFReader(a.patch)
        byname = {t.name: t for t in r2.tensors}
        for off, b, name, changed in patches:
            tt = byname["blk.40." + name + ".weight"]
            assert bytes(np.asarray(tt.data).view(np.uint8).reshape(-1)) == b, name
        print("patched + verified", a.patch, len(patches), "tensors")
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
