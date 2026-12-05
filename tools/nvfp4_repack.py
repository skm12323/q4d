#!/usr/bin/env python3
"""把 ModelOpt NVFP4（RadixArk/Qwen4-35B-A3B-NVFP4）的路由专家无损重打包进 llama.cpp GGUF。

用 base GGUF（shard 1，含主干与专家）的全部元数据和张量，只替换 blk.N.ffn_{gate,up,down}_exps.weight：
  - ModelOpt：weight uint8 [out, in/2]（偶数元素在低 4 位）、weight_scale FP8-E4M3 [out, in/16]、
    weight_scale_2 FP32 标量（每专家每投影一个）、input_scale（W4A4 激活尺度，这里不用：按只量化权重评测）。
  - ggml NVFP4：64 元素块 = d[4]（UE4M3，每 16 元素一个）+ qs[32]（每 16 元素 8 字节：前 8 个低 4 位、后 8 个高 4 位）；
    E2M1 码与 ModelOpt 相同，UE4M3 与正的 E4M3 同位型 -> 逐字节搬运，无损。
  - 每专家全局尺度写成伴随张量 blk.N.ffn_*_exps.scale（F32 [n_expert]），ggml_mul_mat_id_ext 按专家选取。
输出与 base 同名（同 split 元数据），放在 --out-dir；PLE 分片由调用方链接过去。
用法: PYTHONPATH=~/src/llama.cpp/gguf-py python nvfp4_repack.py --base <shard1.gguf> --radix <dir> --out-dir <dir> [--check]
"""
import argparse, json, os, sys
import numpy as np
import torch
from safetensors import safe_open
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType

PROJ = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


def e2m1_reorder(packed: np.ndarray) -> np.ndarray:
    """ModelOpt 行 [.., in/2]（字节 j = 元素 2j 低位 | 2j+1 高位）-> ggml 每 16 元素子块 8 字节（i<8 低位, i>=8 高位）。"""
    lo = packed & 0x0F
    hi = packed >> 4
    codes = np.stack([lo, hi], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)  # [.., in] 每元素一个码
    c = codes.reshape(*codes.shape[:-1], -1, 16)                                            # [.., in/16, 16]
    out = (c[..., :8] | (c[..., 8:] << 4)).astype(np.uint8)                                 # [.., in/16, 8]
    return out


def to_blocks(packed: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """-> ggml block_nvfp4 字节 [.., in/64 * 36]。"""
    qs = e2m1_reorder(packed)                                   # [.., in/16, 8]
    nsub = qs.shape[-2]
    qs = qs.reshape(*qs.shape[:-2], nsub // 4, 32)             # [.., in/64, 32]
    d = scales_u8.reshape(*scales_u8.shape[:-1], nsub // 4, 4)  # [.., in/64, 4]
    blk = np.concatenate([d, qs], axis=-1)                      # [.., in/64, 36]
    return blk.reshape(*blk.shape[:-2], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--radix", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check", action="store_true", help="对每层第一个专家做反量化自检")
    a = ap.parse_args()

    wmap = json.load(open(os.path.join(a.radix, "model.safetensors.index.json")))["weight_map"]
    handles = {}

    def get(name):
        f = wmap[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(a.radix, f), framework="pt")
        return handles[f].get_tensor(name)

    r = GGUFReader(a.base)
    arch = None
    for f in r.fields.values():
        if f.name == "general.architecture":
            arch = bytes(f.parts[f.data[0]]).decode()
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, os.path.basename(a.base))
    w = GGUFWriter(out_path, arch, use_temp_file=True)   # 张量先落临时文件，不在内存里攒 ~18 GB
    is_exp = lambda n: (lambda p: len(p) == 4 and p[0] == "blk" and p[3] == "weight" and p[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))(n.split("."))
    # 只替换 RadixArk 里有 NVFP4 数据的层（blk.40 = MTP 层在 RadixArk 里是 BF16，原样保留）
    has_nv = lambda n: f"model.language_model.layers.{int(n.split('.')[1])}.mlp.experts.0.gate_proj.weight_scale" in wmap
    is_exp_raw = is_exp
    is_exp = lambda n: is_exp_raw(n) and has_nv(n)
    n_new = sum(1 for t in r.tensors if is_exp(t.name))   # 每个被替换的专家张量多一个 .scale
    # 元数据原样复制（跳过 writer 自己写的 GGUF.* 与 architecture）
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == "general.architecture":
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            et = f.types[-1]
            if et == gguf.GGUFValueType.STRING:
                val = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
            else:
                val = [f.parts[i].tolist()[0] for i in f.data]
            w.add_key_value(f.name, val, vt, sub_type=et)
        elif vt == gguf.GGUFValueType.STRING:
            w.add_key_value(f.name, bytes(f.parts[f.data[0]]).decode("utf-8", "replace"), vt)
        else:
            v = f.parts[f.data[0]].tolist()[0]
            if f.name == "split.tensors.count":
                v += n_new
            w.add_key_value(f.name, v, vt)

    n_rep = 0
    for t in r.tensors:
        name = t.name
        parts = name.split(".")
        if is_exp(name):
            il = int(parts[1]); kind = parts[2].split("_")[1]
            ne = [int(x) for x in t.shape]          # ggml 顺序 [in, out, n_expert]
            n_in, n_out, n_exp = ne
            pre = f"model.language_model.layers.{il}.mlp.experts"
            blocks = np.empty((n_exp, n_out, n_in // 64 * 36), dtype=np.uint8)
            gscale = np.empty(n_exp, dtype=np.float32)
            for e in range(n_exp):
                base = f"{pre}.{e}.{PROJ[kind]}"
                wq = get(base + ".weight").numpy()                                   # uint8 [out, in/2]
                ws = get(base + ".weight_scale").view(torch.uint8).numpy()          # [out, in/16]
                g = float(get(base + ".weight_scale_2").float().item())
                assert wq.shape == (n_out, n_in // 2) and ws.shape == (n_out, n_in // 16), (base, wq.shape, ws.shape)
                assert not (ws & 0x80).any(), base + ": negative block scale"
                blocks[e] = to_blocks(wq, ws)
                gscale[e] = g
                if a.check and e == 0:
                    deq = gguf.quants.dequantize(blocks[e].reshape(-1), GGMLQuantizationType.NVFP4).reshape(n_out, n_in) * g
                    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
                    codes = np.stack([wq & 15, wq >> 4], -1).reshape(n_out, n_in)
                    sc = get(base + ".weight_scale").float().numpy().repeat(16, axis=1)
                    ref = lut[codes] * sc * g
                    err = np.abs(deq - ref).max()
                    print(f"check {name} e0: max|ggml-modelopt| = {err:.3g}", flush=True)
                    assert err == 0.0
            w.add_tensor(name, blocks, raw_dtype=GGMLQuantizationType.NVFP4)   # 字节形状 [n_exp, out, in/64*36]
            w.add_tensor(name[:-len(".weight")] + ".scale", gscale)
            n_rep += 1
            print(f"{name}: NVFP4 {n_exp}x{n_out}x{n_in}, scale range {gscale.min():.3g}..{gscale.max():.3g}", flush=True)
        else:
            w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"wrote {out_path}: {n_rep} expert tensors repacked", flush=True)


if __name__ == "__main__":
    main()
