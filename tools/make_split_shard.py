#!/usr/bin/env python3
"""把一个 GGUF 分片（例如 UD-Q4_K_XL 的 shard 2 = IQ4_NL n-gram 表）改写成另一套 split 的第 N 片：
复制全部张量与非 split 元数据，只改 split.no / split.count / split.tensors.count。
用途：BF16 GGUF 只下了 shard 1-2，用 IQ4_NL 表替身做 shard 3，所有被测模型共用同一张 PLE 表。
用法: PYTHONPATH=~/src/llama.cpp/gguf-py python make_split_shard.py <src.gguf> <dst.gguf> --no 2 --count 3 --tensors-count N
"""
import argparse
import gguf
from gguf import GGUFReader, GGUFWriter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--no", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--tensors-count", type=int, required=True)
    a = ap.parse_args()
    r = GGUFReader(a.src)
    arch = None
    for f in r.fields.values():
        if f.name == "general.architecture":
            arch = bytes(f.parts[f.data[0]]).decode()
    w = GGUFWriter(a.dst, arch, use_temp_file=False)
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == "general.architecture":
            continue
        vt = f.types[0]
        if f.name == "split.no":
            w.add_key_value(f.name, a.no, vt); continue
        if f.name == "split.count":
            w.add_key_value(f.name, a.count, vt); continue
        if f.name == "split.tensors.count":
            w.add_key_value(f.name, a.tensors_count, vt); continue
        if vt == gguf.GGUFValueType.ARRAY:
            et = f.types[-1]
            val = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data] if et == gguf.GGUFValueType.STRING \
                else [f.parts[i].tolist()[0] for i in f.data]
            w.add_key_value(f.name, val, vt, sub_type=et)
        elif vt == gguf.GGUFValueType.STRING:
            w.add_key_value(f.name, bytes(f.parts[f.data[0]]).decode("utf-8", "replace"), vt)
        else:
            w.add_key_value(f.name, f.parts[f.data[0]].tolist()[0], vt)
    for t in r.tensors:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close()
    print("wrote", a.dst, len(r.tensors), "tensors")


if __name__ == "__main__":
    main()
