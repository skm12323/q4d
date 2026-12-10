#!/usr/bin/env python3
"""长上下文第 0 步：分析 Q4D_DUMP_SEL 转储的逐步逐层选块，估算 KV 卸载到主机后每步要经 PCIe 补的量。

记录：int32 [pos, layer, n, cells...]；cells 前 KPOOL*ntop 个是选中池展开的 cell，后面是最近的尾部 cell。
统计（按池 = 4 个 token；每层每 token K+V 约 2 KiB，每池 8 KiB）：
  - 相邻步重合率：|S_t ∩ S_{t-1}| / |S_t|
  - 缓存模拟：每层显存放"最近 R 个 token 的窗口" + LRU 选中池缓存（容量 C 池），统计每步未命中池数 → 每步补的字节
用法：sel_analyze.py <sel_xxx.bin> [...]
"""
import sys, struct, collections
import numpy as np

KPOOL = 4
POOL_BYTES = KPOOL * 2048   # 每层每池 K+V（512 + 512 个 fp16）


def load(path):
    a = np.fromfile(path, dtype=np.int32)
    recs, i = {}, 0
    while i + 3 <= len(a):
        pos, layer, n = int(a[i]), int(a[i + 1]), int(a[i + 2])
        cells = a[i + 3:i + 3 + n]
        recs[(pos, layer)] = cells       # 预热步与第一步同位置：保留后一次
        i += 3 + n
    return recs


def analyze(path):
    recs = load(path)
    layers = sorted({l for _, l in recs})
    poss = sorted({p for p, _ in recs})
    print(f"\n{path}: {len(poss)} steps, layers {layers}, pos {poss[0]}..{poss[-1]}")
    for R in (0, 8192, 16384):
        for C in (512, 1024, 2048, 4096):
            miss_tot, sel_tot = 0, 0
            for l in layers:
                lru = collections.OrderedDict()
                first = True
                for p in poss:
                    c = recs.get((p, l))
                    if c is None: continue
                    pools = set((c // KPOOL).tolist())
                    cur_pool = p // KPOOL
                    miss = 0
                    for q in pools:
                        if R and q * KPOOL >= p - R: continue        # 最近窗口常驻显存
                        if q in lru: lru.move_to_end(q)
                        else:
                            miss += 1; lru[q] = True
                            if len(lru) > C: lru.popitem(last=False)
                    if not first:   # 第一步是冷启动（预取整组），不计
                        miss_tot += miss; sel_tot += len(pools)
                    first = False
            per_step = miss_tot / max(len(poss) - 1, 1)
            print(f"  window {R:5d} + LRU {C:4d} pools/layer: miss {per_step:7.1f} pools/step (all layers) = "
                  f"{per_step * POOL_BYTES / 2**20:6.2f} MiB/step, miss rate {100 * miss_tot / max(sel_tot, 1):5.2f}%")
    # 相邻步重合率
    ov = []
    for l in layers:
        prev = None
        for p in poss:
            c = recs.get((p, l))
            if c is None: continue
            s = set((c // KPOOL).tolist())
            if prev is not None and s: ov.append(len(s & prev) / len(s))
            prev = s
    print(f"  adjacent-step pool overlap: mean {100 * np.mean(ov):.1f}%  p10 {100 * np.percentile(ov, 10):.1f}%  min {100 * np.min(ov):.1f}%")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        analyze(f)
