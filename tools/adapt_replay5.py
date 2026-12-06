#!/usr/bin/env python3
"""自适应深度（累乘概率策略）离线回放，最大深度可到 5（M4 下一阶段第 2 项）。

输入：固定 d=5 的 Q4D_SPEC_LOG（每轮 5 个草稿步的 top-1 概率与接受数 a），以及固定 d=1/2/3 的日志（取 T=2/3/4 的验证时间）；
T=5 的验证时间取 d=3 与 d=5 之间插值，T=6 取 d=5 日志。
策略：起草第 k+1 步当 Π_{i≤k} p_i ≥ td（且 k < Dmax）；起草后只验证 Π_{i≤j} p_i ≥ tv 的前缀 j（至少 1 行草稿）。
用法：adapt_replay5.py <d5 目录> <d1 目录> <d2 目录> <d3 目录> [每步额外开销 µs]
"""
import glob, os, sys, statistics as S
from collections import defaultdict


def load(path):
    rows = []
    for ln in open(path):
        f = ln.split()
        if len(f) < 12:
            continue
        rows.append(dict(c=int(f[0]), draft=float(f[3]), verify=float(f[5]), commit=float(f[7]), catch=float(f[9]),
                         a=int(f[11]), p=[float(x) for x in f[13:]]))
    st = [i for i, r in enumerate(rows) if r["c"] == 0]
    return rows[st[-1]:] if st else rows


def by_class(d):
    out = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "*.txt"))):
        out[os.path.basename(p).split("_")[0]].extend(load(p))
    return out


def main():
    d5, d1, d2, d3 = (by_class(x) for x in sys.argv[1:5])
    ovh = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
    for cls in sorted(d5):
        R = d5[cls]
        V = {2: S.median(r["verify"] for r in d1[cls]), 3: S.median(r["verify"] for r in d2[cls]),
             4: S.median(r["verify"] for r in d3[cls]), 6: S.median(r["verify"] for r in R)}
        V[5] = (V[4] + V[6]) / 2
        step = S.median(r["draft"] for r in d1[cls])
        commit = S.median(r["commit"] for r in R)
        pool = d1[cls] + d2[cls] + d3[cls] + R
        catch = {}
        for a in range(6):
            v = [r["catch"] for r in pool if r["a"] == a]
            catch[a] = S.median(v) if v else catch[a - 1] + 110

        def sim(td, tv, dmax, fixed=None):
            tok = tim = 0.0
            for r in R:
                p = r["p"]
                cp = []
                c = 1.0
                for x in p:
                    c *= x
                    cp.append(c)
                if fixed:
                    dd = dv = fixed
                else:
                    dd = 1
                    while dd < dmax and cp[dd - 1] >= td:
                        dd += 1
                    dv = 1
                    while dv < dd and cp[dv] >= tv:
                        dv += 1
                a = min(r["a"], dv)
                tok += a + 1
                tim += dd * (step + (0 if fixed else ovh)) + V[dv + 1] + catch[a] + commit
            return tok / tim * 1e6, tok / len(R)

        print(f"== {cls}: {len(R)} 轮 | V2..6 " + "/".join(f"{V[t]:.0f}" for t in range(2, 7)) + f" 草稿/步 {step:.0f}")
        for d in (1, 2, 3, 5):
            ts, tc = sim(0, 0, d, fixed=d)
            print(f"   固定 d{d}: {ts:6.1f} tok/s ({tc:.2f} token/轮)")
        for dmax in (3, 4, 5):
            best = max((sim(td, tv, dmax)[0], td, tv) for td in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9) for tv in (0.4, 0.5, 0.6, 0.7))
            ts80 = sim(0.8, 0.6, dmax)[0]
            print(f"   自适应 ≤{dmax}: 0.8/0.6 {ts80:6.1f} | 最优 td={best[1]} tv={best[2]} {best[0]:6.1f}")


if __name__ == "__main__":
    main()
