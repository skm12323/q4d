#!/usr/bin/env python3
"""#2 树形验证 阶段 0：汇总 Q4D_TREE_SIM 的逐轮记录，估算"每轮 token 数：现在 vs 理论树形"与扣除多验证行成本后的净收益。

输入：bench/tree_sim.sh 的输出目录，每条提示三份文件（同名）：
  <名>.sim  Q4D_TREE_SIM 逐轮记录（每个 run 一块，取最后一块 = 计时那次）：a deff lookup rank p0..p{D-1}
            rank：0 无拒绝；2 / 3 首个被拒位置的真 token 是该位置 MTP 第 2 / 3 名；4 不在前 3；5 查找草稿轮被拒；-1 自检失败
  <名>.log  Q4D_SPEC_LOG 逐轮计时（可缺；缺时用 .out 的平均每轮时间与下面的 MEAS 表）
  <名>.out  q4d_spec 的输出（gpu loop 行、GPU == GREEDY）
类别按文件名：agent_{edit,quote,multi}_* 与 {code,prose,zh}_*。

模拟（贪心输出确定，所以"多验证一条分支能否多接受"可精确判断，只差分支后面链的长度）：
  一轮的现在产出 = a + 1。在位置 k 多放一个分支节点（MTP 第 2 名，第 3 名可选），若 a == k 且真 token 等于该候选，
  这一轮多接受 1 个 token（分支节点本身；其验证行再给出下一个 token 作奖励，所以产出 a + 2）。
  分支后面再接 L 个 MTP 链节点时，乐观估计多接受 min(L, 下一轮实际接受数)（下一轮的 MTP 起草用了真隐藏状态，所以偏乐观）。
策略（分支位置在起草时就要定下，只能用当时已知的 MTP 概率）：
  b0     首个草稿位置总是分 2 支（最小形态）
  b0<θ   首位 top-1 概率 p0 < θ 时才分支
  bk<θ   第一个 p_k < θ 的位置 k 分支（k < 有效深度）
  每种都可取前 3 名（多 2 行）与链长 L ∈ {0, 1, 2}。
成本：多出的验证行按同一次运行里各 T 的验证中位数计 vt(T + e) − vt(T)（T + e > 13 时该轮不分支），
  链节点每个另加一步 MTP（--mtp-ms），每个分支轮另加固定开销（--fixed-us，GDN 分叉 / 树形掩码等，默认 0）。
用法：tools/tree_sim.py <目录> [--mtp-ms 0.35] [--fixed-us 0] [--verbose]
"""
import argparse, glob, os, re, statistics
from collections import defaultdict

VMAX_DEEP = 13
# 12-09 GPU 循环内各 T 的验证中位数（ms），与 tools/lookup_replay.py 相同；没有逐轮计时时使用
MEAS = {2: 4.287, 3: 5.282, 4: 6.083, 5: 7.725, 6: 8.593, 7: 9.712, 8: 10.777, 9: 12.993, 10: 13.957, 11: 14.794, 12: 15.821, 13: 17.339}
THETAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def cls_of(name):
    m = re.match(r"agent_(edit|quote|multi)_", name)
    if m: return m[1]
    m = re.match(r"(code|prose|zh)_", name)
    return m[1] if m else "other"


def last_block(lines, start_re):
    blocks, cur = [], None
    for ln in lines:
        if start_re(ln):
            cur = []; blocks.append(cur); continue
        if cur is not None and ln.strip(): cur.append(ln)
    return blocks[-1] if blocks else []


def load_sim(path):
    lines = open(path).read().split("\n")
    rows = []
    for ln in last_block(lines, lambda l: l.startswith("# tree-sim run")):
        v = ln.split()
        rows.append(dict(a=int(v[0]), deff=int(v[1]), use=int(v[2]), rank=int(v[3]), p=[float(x) for x in v[4:]]))
    return rows


def load_log(path):
    """Q4D_SPEC_LOG 最后一个 run（c 从 0 重新计数）：每轮总时间（ms）与验证时间、T"""
    if not os.path.exists(path): return []
    blocks, cur = [], None
    for ln in open(path, errors="ignore"):
        m = re.match(r"(\d+) D\d+ draft_us ([\d.]+) verify_us ([\d.]+) commit_us ([\d.]+) catchup_us ([\d.-]+) T (\d+) a (\d+)", ln)
        if not m: continue
        c = int(m[1])
        if c == 0 or cur is None: cur = []; blocks.append(cur)
        d, v, cm, cu = (float(m[i]) for i in range(2, 6))
        cur.append(dict(total=(d + v + cm + max(cu, 0.0)) / 1e3, verify=v / 1e3, T=int(m[6]), a=int(m[7])))
    return blocks[-1] if blocks else []


def load_out(path):
    if not os.path.exists(path): return None
    txt = open(path, errors="ignore").read()
    m = re.search(r"^gpu loop : (\d+) tokens in ([\d.]+) s -> ([\d.]+) tok/s \| cycles (\d+)", txt, re.M)
    if not m: return None
    return dict(tok=int(m[1]), secs=float(m[2]), tps=float(m[3]), cyc=int(m[4]), greedy="(GPU == GREEDY)" in txt)


def verify_table(log):
    by = defaultdict(list)
    for r in log: by[r["T"]].append(r["verify"])
    tab = {T: statistics.median(v) for T, v in by.items() if len(v) >= 5}
    # 缺的 T 用 MEAS 的差值从相邻已测 T 外推；全缺则直接用 MEAS
    def vt(T):
        if T in tab: return tab[T]
        near = min(tab, key=lambda t: abs(t - T)) if tab else None
        if near is None: return MEAS.get(T, MEAS[13] + 1.4 * (T - 13))
        return tab[near] + MEAS.get(T, MEAS[13]) - MEAS.get(near, MEAS[13])
    return vt


def policies():
    out = []
    for L in (0, 1, 2):
        for top3 in (False, True):
            out.append(("b0", 1.01, top3, L))
            for th in THETAS[:-1]:
                out.append(("b0", th, top3, L))
                out.append(("bk", th, top3, L))
    return out


def branch_pos(r, kind, th):
    if r["use"]: return None
    p = r["p"]
    if kind == "b0":
        return 0 if (th > 1 or (p and 0 <= p[0] < th)) else None
    for k in range(min(r["deff"], len(p))):
        if 0 <= p[k] < th: return k
    return None


def simulate(items, pol, mtp_ms, fixed_ms):
    kind, th, top3, L = pol
    tok_now = tok_tree = t_now = t_tree = 0.0
    nb = nh = 0
    for it in items:
        rows, base, vt = it["rows"], it["base"], it["vt"]
        for i, r in enumerate(rows):
            n = r["a"] + 1
            tok_now += n; t_now += base[i]
            k = branch_pos(r, kind, th)
            e = (2 if top3 else 1) * (1 + L)
            T = r["deff"] + 1
            if k is None or T + e > VMAX_DEEP:
                tok_tree += n; t_tree += base[i]; continue
            nb += 1
            extra = vt(T + e) - vt(T) + fixed_ms + (2 if top3 else 1) * L * mtp_ms
            gain = 0
            hit = r["a"] == k and (r["rank"] == 2 or (top3 and r["rank"] == 3))
            if hit:
                nh += 1
                nxt = rows[i + 1] if i + 1 < len(rows) else None
                follow = nxt["a"] if (nxt and not nxt["use"]) else 0
                gain = 1 + min(L, follow)
            tok_tree += n + gain; t_tree += base[i] + extra
    if not t_now or not t_tree: return None
    return dict(tpr_now=tok_now / max(1, sum(len(it["rows"]) for it in items)),
                tpr_tree=tok_tree / max(1, sum(len(it["rows"]) for it in items)),
                theory=100 * (tok_tree / tok_now - 1), net=100 * ((tok_tree / t_tree) / (tok_now / t_now) - 1),
                branched=nb, hits=nh)


def pol_name(p):
    kind, th, top3, L = p
    s = kind if th > 1 else f"{kind}<{th:.1f}"
    return s + (" top3" if top3 else " top2") + (f" +链{L}" if L else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--mtp-ms", type=float, default=0.35, help="分支链每个节点多一步 MTP 的成本（ms）")
    ap.add_argument("--fixed-us", type=float, default=0.0, help="每个分支轮的固定额外开销（µs）")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    by_cls = defaultdict(list)
    warn = []
    for sf in sorted(glob.glob(os.path.join(args.dir, "*.sim"))):
        name = os.path.basename(sf)[:-4]
        rows = load_sim(sf)
        if not rows: warn.append(f"{name}: 没有记录"); continue
        log = load_log(os.path.join(args.dir, name + ".log"))
        out = load_out(os.path.join(args.dir, name + ".out"))
        if out and not out["greedy"]: warn.append(f"{name}: 没有 GPU == GREEDY（统计开关不应改变输出，请检查）")
        if len(log) == len(rows) and all(l["a"] == r["a"] for l, r in zip(log, rows)):
            base = [l["total"] for l in log]
        else:
            if log: warn.append(f"{name}: 计时日志与记录对不上（{len(log)} vs {len(rows)} 轮），改用平均每轮时间")
            cyc_ms = out["secs"] * 1e3 / out["cyc"] if out and out["cyc"] else 10.0
            base = [cyc_ms] * len(rows)
        bad = sum(r["rank"] < 0 for r in rows)
        if bad: warn.append(f"{name}: 自检失败 {bad} 轮（前 3 名的第 1 名不等于草稿）")
        by_cls[cls_of(name)].append(dict(name=name, rows=rows, base=base, vt=verify_table(log)))
    for w in warn: print("注意：" + w)
    order = [c for c in ("edit", "quote", "multi", "code", "prose", "zh", "other") if c in by_cls]
    pols = policies()
    best_overall = best_theory = -1e9
    print(f"\n成本参数：多出的验证行按各运行实测 vt(T)；分支链每节点 {args.mtp_ms} ms MTP；每分支轮固定 {args.fixed_us} µs")
    print("类别 | 轮数 | 每轮 token 现在 | 首位被拒率 | 首位被拒时 top2 / top2-3 命中 | 任意首拒 top2 命中 | 最小形态 b0 top2：每轮 token / 理论 / 净 | 最佳策略：理论 / 净")
    for c in order:
        items = by_cls[c]
        rows = [r for it in items for r in it["rows"]]
        mtp = [r for r in rows if not r["use"]]
        z0 = [r for r in mtp if r["a"] == 0 and r["deff"] > 0]
        rej = [r for r in mtp if 2 <= r["rank"] <= 4]
        h2_0 = sum(r["rank"] == 2 for r in z0); h3_0 = sum(r["rank"] in (2, 3) for r in z0)
        h2 = sum(r["rank"] == 2 for r in rej)
        res = {p: simulate(items, p, args.mtp_ms, args.fixed_us / 1e3) for p in pols}
        res = {p: v for p, v in res.items() if v}
        m0 = res[("b0", 1.01, False, 0)]
        bp = max(res, key=lambda p: res[p]["net"])
        best_overall = max(best_overall, res[bp]["net"])
        best_theory = max(best_theory, max(v["theory"] for p, v in res.items() if p[3] == 0))   # 只算第一层分支（链长的估计偏乐观）
        print(f"{c} | {len(rows)} | {m0['tpr_now']:.3f} | {len(z0) / max(1, len(mtp)):.1%} | "
              f"{h2_0 / max(1, len(z0)):.1%} / {h3_0 / max(1, len(z0)):.1%} | {h2 / max(1, len(rej)):.1%} | "
              f"{m0['tpr_tree']:.3f} / {m0['theory']:+.1f}% / {m0['net']:+.1f}% | "
              f"{pol_name(bp)}：{res[bp]['theory']:+.1f}% / {res[bp]['net']:+.1f}%（分支 {res[bp]['branched']} 轮，命中 {res[bp]['hits']}）")
        if args.verbose:
            for p in sorted(res, key=lambda p: -res[p]["net"])[:12]:
                v = res[p]
                print(f"    {pol_name(p):>20}  每轮 {v['tpr_tree']:.3f}  理论 {v['theory']:+.2f}%  净 {v['net']:+.2f}%  分支 {v['branched']} 命中 {v['hits']}")
    print()
    print(f"理论收益（第一层分支、每轮 token，不计多验证行成本）各类最高 {best_theory:+.1f}%；扣成本后的净收益各类最高 {best_overall:+.1f}%。")
    if best_theory < 3.0:
        print("结论：理论收益 < 3%，按任务要求停在阶段 0。")
    elif best_overall < 3.0:
        print("结论：理论收益 ≥ 3%，但扣掉多验证行的成本后净收益 < 3%：树形验证要先把多行成本压下来（或只在低置信轮分支）才值得做。")
    else:
        print("结论：净收益 ≥ 3%，可以继续阶段 1–3，以净收益最高的策略为目标形态。")

if __name__ == "__main__":
    main()
