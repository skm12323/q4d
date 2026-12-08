#!/usr/bin/env python3
"""离线回放：估算"后缀 / n-gram 查找草稿 + MTP"混合投机在给定提示上的收益（P4 阶段 0）。

输入：bench/agent24.sh 的输出目录（每条提示一份 <名>.tok：第 1 行提示 token，第 2 行贪心输出 token；
<名>.out：q4d_spec 的输出，取 GPU 循环的 tok/s 与每轮 token 数作为纯 MTP 基线）。

模拟（贪心输出是确定的，所以查找草稿的接受数可以精确算出）：
  每轮开始时已知 x = out[pos]。在"提示 + out[:pos+1]"里找与末尾最长匹配（长度 ≥ min_match，最长 max_match）的最近一次出现，
  取其后 L ≤ max_draft 个 token 作草稿；接受数 = 与 out[pos+1:] 的公共前缀长度，本轮产出 = 接受数 + 1。
  成本 = 验证(T = L + 1) + MTP 追赶(接受数)。没有命中的轮次按纯 MTP 的实测平均（每轮 token 与每轮时间）计。
成本模型（ms，GPU 循环内实测量级）：验证(T) = V2 + DV × (T − 2)；MTP 合并追赶 = C0 + C1 × 接受数。
用法：lookup_replay.py <目录> [--min-match 3] [--max-draft 8] [--sweep]
"""
import argparse, glob, os, re

V2, DV, C0, C1 = 4.10, 0.83, 0.25, 0.06

# 实测（2026-12-09，深验证合入后，GPU 循环内各 T 的验证中位数，ms）；设 Q4D_REPLAY_LINEAR=1 用线性模型
MEAS = {2: 4.287, 3: 5.282, 4: 6.083, 5: 7.725, 6: 8.593, 7: 9.712, 8: 10.777, 9: 12.993, 10: 13.957, 11: 14.794, 12: 15.821, 13: 17.339}

def verify_ms(T):
    if not os.environ.get("Q4D_REPLAY_LINEAR") and T in MEAS: return MEAS[T]
    return V2 + DV * (T - 2)

def load(d):
    items = []
    for tf in sorted(glob.glob(os.path.join(d, "*.tok"))):
        name = os.path.basename(tf)[:-4]
        lines = open(tf).read().split("\n")
        prompt = [int(x) for x in lines[0].split()]; out = [int(x) for x in lines[1].split()]
        of = os.path.join(d, name + ".out")
        txt = open(of, errors="ignore").read() if os.path.exists(of) else ""
        m = re.search(r"^gpu loop : (\d+) tokens in ([\d.]+) s -> ([\d.]+) tok/s \| cycles (\d+), tokens/cycle ([\d.]+)", txt, re.M)
        if not m or len(out) < 8: continue
        ntok, secs, tps, cyc, tpc = int(m[1]), float(m[2]), float(m[3]), int(m[4]), float(m[5])
        items.append(dict(name=name, prompt=prompt, out=out, mtp_tps=tps, mtp_tpc=tpc, mtp_cyc_ms=secs * 1e3 / cyc))
    return items

def lookup(ctx, min_match, max_match, max_draft):
    """在 ctx 里找与末尾最长匹配（≥ min_match）的最近一次出现，返回其后的 token（≤ max_draft）"""
    n = len(ctx)
    for k in range(min(max_match, n - 1), min_match - 1, -1):
        suf = ctx[n - k:]
        # 从后往前找最近一次出现（不含末尾本身）
        for s in range(n - k - 1, -1, -1):
            if ctx[s:s + k] == suf:
                cont = ctx[s + k:s + k + max_draft]
                if cont: return cont, k
                break
    return [], 0

def simulate_ema(it, min_match, max_draft, thr, alpha=0.3, max_match=12):
    """自适应：查找草稿最近的接受率（EMA，按接受数 / 提议数）≥ thr 才用查找；未用查找的轮次仍"影子"评估查找是否会成功
    （设备上可以免费算：查找草稿和真实输出都在历史里），用来更新 EMA。草稿长度 = clamp(上一次查找接受数 + 2, 2, max_draft)。"""
    out, prompt = it["out"], it["prompt"]
    pos, t_ms, cycles, look_cyc, look_tok = 0, 0.0, 0, 0, 0
    ema, cap = 0.5, max_draft
    while int(pos) < len(out) - 1:
        p = int(pos)
        ctx = prompt + out[:p + 1]
        draft, k = lookup(ctx, min_match, max_match, cap)
        acc = 0
        while acc < len(draft) and p + 1 + acc < len(out) and draft[acc] == out[p + 1 + acc]: acc += 1
        use = bool(draft) and ema >= thr
        if use:
            t_ms += verify_ms(len(draft) + 1) + C0 + C1 * acc
            pos = p + acc + 1; look_cyc += 1; look_tok += acc + 1
            cap = max(2, min(max_draft, acc + 2))
        else:
            t_ms += it["mtp_cyc_ms"]; pos += it["mtp_tpc"]
        if draft: ema = (1 - alpha) * ema + alpha * (acc / len(draft))
        cycles += 1
    return len(out) / (t_ms / 1e3), look_cyc / max(cycles, 1), look_tok / max(look_cyc, 1)

def simulate(it, min_match, max_draft, max_match=12, min_draft=1):
    out, prompt = it["out"], it["prompt"]
    pos, t_ms, cycles, look_cyc, look_tok = 0, 0.0, 0, 0, 0
    mtp_frac = 0.0
    while int(pos) < len(out) - 1:
        p = int(pos)
        ctx = prompt + out[:p + 1]
        draft, k = lookup(ctx, min_match, max_match, max_draft)
        if len(draft) >= min_draft:
            acc = 0
            while acc < len(draft) and p + 1 + acc < len(out) and draft[acc] == out[p + 1 + acc]: acc += 1
            t_ms += verify_ms(len(draft) + 1) + C0 + C1 * acc
            pos = p + acc + 1; look_cyc += 1; look_tok += acc + 1
        else:   # 纯 MTP 轮：按实测平均
            t_ms += it["mtp_cyc_ms"]; pos += it["mtp_tpc"]; mtp_frac += 1
        cycles += 1
    tps = len(out) / (t_ms / 1e3)
    return tps, look_cyc / max(cycles, 1), look_tok / max(look_cyc, 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--min-match", type=int, default=3)
    ap.add_argument("--max-draft", type=int, default=8); ap.add_argument("--sweep", action="store_true"); ap.add_argument("--ema", action="store_true")
    a = ap.parse_args()
    items = load(a.dir)
    if not items: print("no data"); return
    classes = sorted({re.sub(r"_\d+$", "", it["name"]) for it in items})
    if a.ema:
        for m in (6,):
            for d in (3, 4, 5, 6, 8, 10, 12):
                for thr in (0.8,):
                    row = []
                    for c in classes:
                        sel = [i for i in items if i["name"].startswith(c)]
                        tok = sum(len(i["out"]) for i in sel); tsec = sum(len(i["out"]) / simulate_ema(i, m, d, thr)[0] for i in sel)
                        row.append(f"{c} {tok / tsec:.1f}")
                    print(f"EMA min_match={m} max_draft={d} thr={thr}: " + "  ".join(row))
        return
    configs = [(m, d) for m in (2, 3, 4, 6) for d in (3, 4, 6, 8, 12)] if a.sweep else [(a.min_match, a.max_draft)]
    classes = sorted({re.sub(r"_\d+$", "", it["name"]) for it in items})
    print("纯 MTP（实测）：" + "  ".join(f"{c} {sum(len(i['out']) for i in items if i['name'].startswith(c)) / sum(len(i['out']) / i['mtp_tps'] for i in items if i['name'].startswith(c)):.1f}" for c in classes))
    for m, d in configs:
        row = []
        for c in classes:
            sel = [i for i in items if i["name"].startswith(c)]
            tok = sum(len(i["out"]) for i in sel); tsec = 0.0; fr = []; ln = []
            for i in sel:
                tps, f, l = simulate(i, m, d); tsec += len(i["out"]) / tps; fr.append(f); ln.append(l)
            row.append(f"{c} {tok / tsec:.1f}（查找轮 {100 * sum(fr) / len(fr):.0f}%，每轮 {sum(ln) / len(ln):.1f}）")
        print(f"min_match={m} max_draft={d}: " + "  ".join(row))

if __name__ == "__main__":
    main()
