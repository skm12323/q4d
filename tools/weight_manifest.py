#!/usr/bin/env python3
"""生成"一个 token 的权重读取清单"：按执行顺序列出 shard1 内每段要读的 (文件偏移, 字节数, 名字)。

路由专家每层随机取 8 个（固定种子），从 3D 专家张量里切出该专家的那一片。
MTP（blk.40）、token_embd、PLE 不计入（不是每 token 整读）。
用法: python tools/weight_manifest.py <shard1.gguf> <out.txt> [--seed 0]
输出每行: offset nbytes name phase   （offset 为文件内绝对偏移；phase 相同的连续区段之间没有数据依赖，
可在同一相位内读完，相位变化处才需要全网格同步）
"""
import sys, random, argparse
from gguf import GGUFReader

ORDER = [  # 每层内的大致执行顺序
    "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up",
    "attn_qkv_gate", "ssm_beta_alpha", "ssm_conv1d", "ssm_a", "ssm_dt", "ssm_norm", "ssm_out",
    "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "indexer", "attn_output",
    "ple", "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up",
    "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp",
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
]


PHASE = [  # 关键词 -> 相位名；同一相位内无依赖
    ("hc_attn_norm", "hc_a_down"), ("hc_attn_down_inject", "hc_a_down"), ("hc_attn_up", "hc_a_up"),
    ("attn_qkv_gate", "proj"), ("ssm_beta_alpha", "proj"), ("attn_q.", "proj"), ("attn_k.", "proj"),
    ("attn_v.", "proj"), ("indexer", "proj"), ("ssm_conv1d", "mix"), ("ssm_a", "mix"), ("ssm_dt", "mix"),
    ("ssm_norm", "mix"), ("attn_q_norm", "mix"), ("attn_k_norm", "mix"), ("ssm_out", "out"), ("attn_output", "out"),
    ("ple", "ple"), ("hc_ffn_norm", "hc_f_down"), ("hc_ffn_down_inject", "hc_f_down"), ("hc_ffn_up", "hc_f_up"),
    ("ffn_gate_inp", "router"), ("ffn_gate_shexp", "router"), ("ffn_up_shexp", "router"),
    ("ffn_gate_exps", "exp_gu"), ("ffn_up_exps", "exp_gu"), ("ffn_down_exps", "exp_down"), ("ffn_down_shexp", "exp_down"),
]


def phase(name):
    for k, v in PHASE:
        if k in name:
            return v
    return "misc"


def rank(name):
    for i, k in enumerate(ORDER):
        if k in name:
            return i
    return len(ORDER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=8)
    a = ap.parse_args()
    r = GGUFReader(a.gguf)
    rng = random.Random(a.seed)
    layers = {}
    tail = []
    for t in r.tensors:
        n = t.name
        if n.startswith("blk.40") or n == "token_embd.weight" or "per_layer_token_embd" in n:
            continue
        off = int(t.data_offset); nb = int(t.n_bytes)
        if n.startswith("blk."):
            L = int(n.split(".")[1]); layers.setdefault(L, []).append((n, off, nb, t))
        else:
            tail.append((n, off, nb, t))
    out = []
    for L in sorted(layers):
        ents = sorted(layers[L], key=lambda x: rank(x[0]))
        experts = None
        for n, off, nb, t in ents:
            if "_exps" in n:
                ne = int(t.shape[-1])  # gguf shape: [in, out, n_expert]
                per = nb // ne
                if experts is None:
                    experts = sorted(rng.sample(range(ne), a.topk))
                for e in experts:
                    out.append((off + e * per, per, f"{n}[{e}]", f"L{L}.{phase(n)}"))
            else:
                out.append((off, nb, n, f"L{L}.{phase(n)}"))
    for n, off, nb, t in sorted(tail, key=lambda x: x[0]):  # output_norm, output
        out.append((off, nb, n, "head"))
    with open(a.out, "w") as f:
        for off, nb, n, ph in out:
            f.write(f"{off} {nb} {n} {ph}\n")
    tot = sum(x[1] for x in out)
    nph = sum(1 for i in range(len(out)) if i == 0 or out[i][3] != out[i-1][3])
    print(f"{len(out)} regions, {nph} phases, {tot/1e9:.3f} GB -> {a.out}")


if __name__ == "__main__":
    main()
