#!/usr/bin/env python3
"""从 nsys 报告里估算单路 decode 每个 token 的 GPU 开销结构。

取最后 --window-ms 毫秒（稳态解码段），统计：kernel 数、GPU 忙碌时间（区间并集）、空闲间隙、
按 kernel 名聚合的耗时 Top-N。除以 --tokens 得到每 token 平均值。
用法: python nsys_decode_stats.py report.nsys-rep --tokens 64 [--window-ms 0]
  --window-ms 0 表示自动：从最后一个 kernel 往前，找到第一个 >50ms 的空闲间隙为止。
"""
import argparse, sqlite3, subprocess, os, collections


def load(rep):
    db = rep.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(db):
        subprocess.run(["/usr/local/cuda-13.0/bin/nsys", "export", "-t", "sqlite", "-o", db, "-f", "true", rep],
                       check=True, capture_output=True)
    con = sqlite3.connect(db)
    rows = con.execute("""SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                          JOIN StringIds s ON k.shortName = s.id ORDER BY k.start""").fetchall()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep"); ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--window-ms", type=float, default=0); ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    k = load(a.rep)
    if a.window_ms > 0:
        t0 = k[-1][1] - a.window_ms * 1e6
        w = [r for r in k if r[0] >= t0]
    else:
        i = len(k) - 1
        while i > 0 and k[i][0] - k[i - 1][1] < 50e6:
            i -= 1
        w = k[i:]
    wall = w[-1][1] - w[0][0]
    busy, cur_s, cur_e = 0, w[0][0], w[0][1]
    gaps = []
    for s, e, _ in w[1:]:
        if s > cur_e:
            busy += cur_e - cur_s; gaps.append(s - cur_e); cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    n = a.tokens
    print(f"window: {wall/1e6:.1f} ms, {len(w)} kernels, tokens={n}")
    print(f"per token: {wall/n/1e3:.1f} us wall -> {n/(wall/1e9):.1f} tok/s | {len(w)/n:.0f} kernels | "
          f"busy {busy/n/1e3:.1f} us ({100*busy/wall:.0f}%) | idle {(wall-busy)/n/1e3:.1f} us | "
          f"avg kernel {busy/len(w)/1e3:.2f} us")
    if gaps:
        gaps.sort()
        print(f"gaps: n={len(gaps)} median {gaps[len(gaps)//2]/1e3:.2f} us, p90 {gaps[int(len(gaps)*.9)]/1e3:.2f} us")
    agg = collections.defaultdict(lambda: [0, 0])
    for s, e, name in w:
        agg[name][0] += e - s; agg[name][1] += 1
    print(f"\n{'kernel':60s} {'us/tok':>8s} {'calls/tok':>9s} {'%busy':>6s}")
    for name, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:a.top]:
        print(f"{name[:60]:60s} {t/n/1e3:8.1f} {c/n:9.1f} {100*t/busy:6.1f}")


if __name__ == "__main__":
    main()
