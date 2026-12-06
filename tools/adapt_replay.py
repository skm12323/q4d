#!/usr/bin/env python3
"""自适应深度的离线回放（M4 P2b）。

输入：固定 d=3 的 Q4D_SPEC_LOG（每轮：草稿/验证/提交/追赶 µs、接受数 a、3 个草稿步的 MTP top-1 概率），
以及 d=1/2 的日志（取各 T 的验证时间与追赶时间）。
策略：第 1 步总是起草；若 p1 >= t2 再起草第 2 步；若已起草第 2 步且 p2 >= t3 再起草第 3 步。
回放：a' = min(a, d')，每轮 token = a'+1；时间 = 草稿(d') + 验证(d'+1) + 追赶(a') + 提交。
用法：adapt_replay.py <d3 日志目录> <d1 日志目录> <d2 日志目录> [每步额外开销 µs]
"""
import glob, os, sys, statistics as S
from collections import defaultdict


def load(path):
    rows = []
    for ln in open(path):
        f = ln.split()
        if len(f) < 12:
            continue
        r = dict(c=int(f[0]), d=int(f[1][1:]), draft=float(f[3]), verify=float(f[5]), commit=float(f[7]), catch=float(f[9]),
                 a=int(f[11]), p=[float(x) for x in f[13:]])
        rows.append(r)
    # 同一文件可能含多次运行（c 从 0 重新开始）：取最后一段
    starts = [i for i, r in enumerate(rows) if r["c"] == 0]
    return rows[starts[-1]:] if starts else rows


def by_class(d):
    out = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "*.txt"))):
        out[os.path.basename(p).split("_")[0]].append(load(p))
    return out


def main():
    d3, d1, d2 = (by_class(x) for x in sys.argv[1:4])
    extra = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0
    for cls in sorted(d3):
        runs3 = d3[cls]
        allr = [r for run in runs3 for r in run]
        # 计时参数：各 T 的验证中位数、每步草稿、按接受数的追赶、提交
        V = {2: S.median(r["verify"] for run in d1[cls] for r in run),
             3: S.median(r["verify"] for run in d2[cls] for r in run),
             4: S.median(r["verify"] for r in allr)}
        step = S.median(r["draft"] for run in d1[cls] for r in run)
        commit = S.median(r["commit"] for r in allr)
        catch = {}
        pool = [r for dd in (d1, d2, d3) for run in dd[cls] for r in run]
        for a in range(4):
            v = [r["catch"] for r in pool if r["a"] == a]
            catch[a] = S.median(v) if v else None
        for a in range(4):
            if catch[a] is None:
                catch[a] = catch[a - 1] + 50
        def sim(t2, t3, fixed=None, ovh=extra):
            tok = tim = 0.0
            for r in allr:
                p1, p2 = r["p"][0], r["p"][1]
                if fixed:
                    dd = fixed
                else:
                    dd = 1 + (p1 >= t2) + ((p1 >= t2) and (p2 >= t3))
                a = min(r["a"], dd)
                tok += a + 1
                tim += dd * (step + (0 if fixed else ovh)) + V[dd + 1] + catch[a] + commit
            return tok / tim * 1e6, tok / len(allr)
        print(f"== {cls}: {len(runs3)} 条提示, {len(allr)} 轮 | V2/3/4 {V[2]:.0f}/{V[3]:.0f}/{V[4]:.0f} 草稿/步 {step:.0f} "
              f"追赶 a=0..3 {' '.join(f'{catch[a]:.0f}' for a in range(4))}")
        for d in (1, 2, 3):
            ts, tc = sim(0, 0, fixed=d)
            print(f"   固定 d{d}: {ts:6.1f} tok/s  ({tc:.2f} token/轮)")
        # 策略 B：按累乘概率决定。起草第 k+1 步当 Π_{i≤k} p_i ≥ td；起草后只验证 Π_{i≤j} p_i ≥ tv 的前缀 j（至少 1 行草稿）
        def simB(td, tv, ovh=extra):
            tok = tim = 0.0
            for r in allr:
                p = r["p"]; cp = [p[0], p[0] * p[1], p[0] * p[1] * p[2]]
                dd = 1 + (cp[0] >= td) + ((cp[0] >= td) and (cp[1] >= td))
                dv = 1
                while dv < dd and cp[dv] >= tv: dv += 1
                a = min(r["a"], dv)
                tok += a + 1
                tim += dd * (step + ovh) + V[dv + 1] + catch[a] + commit
            return tok / tim * 1e6, tok / len(allr)
        bb = []
        gB = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
        for td in gB:
            for tv in gB:
                ts, tc = simB(td, tv); bb.append((ts, td, tv, tc))
        bb.sort(reverse=True)
        for ts, td, tv, tc in bb[:4]:
            print(f"   累乘 td={td:.2f} tv={tv:.2f}: {ts:6.1f} tok/s  ({tc:.2f} token/轮)")
        for td, tv in ((0.5, 0.5), (0.6, 0.5), (0.5, 0.4), (0.4, 0.4)):
            ts, tc = simB(td, tv); print(f"   累乘(共用) td={td:.2f} tv={tv:.2f}: {ts:6.1f}")
        best = []
        grid = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.01]
        for t2 in grid:
            for t3 in grid:
                ts, tc = sim(t2, t3)
                best.append((ts, t2, t3, tc))
        best.sort(reverse=True)
        for ts, t2, t3, tc in best[:5]:
            print(f"   自适应 t2={t2:.2f} t3={t3:.2f}: {ts:6.1f} tok/s  ({tc:.2f} token/轮)")


if __name__ == "__main__":
    main()
