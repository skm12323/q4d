#!/usr/bin/env python3
"""草稿子词表扩展（M3，2026-12-05）：在 P0 的 32K 子词表上补代码与中文，得到 96K 版（engine/data/sub96kz.i32）。
顺序：P0 32K（含特殊 token）-> 代码语料频次最高的 token 补到 40K -> GGUF 词表中含 CJK 字符的 token 按 id 升序补到 80K
-> 其余非 CJK token 按 id 升序补到 96K（BPE 合并顺序近似频率）。
代码语料：服务器上 python3.12 标准库 .py、/usr/include .h、/usr/share/doc .md、llama.cpp 内 js/ts/sh/rs/go/java，约 17.9 MB，
用 llama-tokenize 切成 ids（5.1M token）。
用法: build_subvocab_ext.py <sub32k.i32> <code_ids.txt (llama-tokenize --ids 输出)> <model shard1.gguf> <out.i32>
需要 llama.cpp 的 gguf-py 在 PYTHONPATH 上。"""
import collections
import sys

import numpy as np
from gguf import GGUFReader

sub32, code_ids, gguf_path, out = sys.argv[1:5]
S = set(np.fromfile(sub32, dtype="<i4").tolist())

ids = [int(x) for x in open(code_ids).read().strip().strip("[]").split(",")]
for t, _ in collections.Counter(ids).most_common():
    if len(S) >= 40960:
        break
    S.add(t)

r = GGUFReader(gguf_path)
f = r.fields["tokenizer.ggml.tokens"]
toks = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
# GPT-2 字节级 BPE 的字节映射
bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}


def text(t):
    try:
        return bytes(dec[ch] for ch in t).decode("utf-8")
    except Exception:
        return None


def is_cjk(s):
    return s is not None and any("　" <= ch <= "鿿" or "＀" <= ch <= "￯" for ch in s)


cjk = [i for i, t in enumerate(toks) if is_cjk(text(t))]
for t in cjk:
    if len(S) >= 81920:
        break
    S.add(t)
cset = set(cjk)
t = 0
while len(S) < 98304:
    if t not in cset:
        S.add(t)
    t += 1
np.array(sorted(S), dtype="<i4").tofile(out)
print("wrote", out, len(S))
