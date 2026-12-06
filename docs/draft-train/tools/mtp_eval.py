#!/usr/bin/env python3
"""Greedy chained-draft replay of the MTP block on teacher-forced target h_nextn rows (engine-exact drafting:
step 0 = (x_a, h_{a-1}) at position a; step k = (draft_{k-1}, R_{k-1}) at a+k; own KV rows; argmax head).
For every anchor a in [np-1, n-2] it drafts --nd tokens; acceptance = leading matches with the sequence.
Writes <out>.jsonl (chain cycles, analyze.py-compatible), <out>.anchors.json, <out>.stats.json (chain + all-anchor
stats as replay.py), optional anchor alignment against a spec_probe log (--probe) and optional KL(ref || this) per
draft step against reference weights (--kl-ref; both models fed the same teacher tokens, each its own residual).
usage: mtp_eval.py --feats DIR --weights mtp.pt --out PREFIX [--nd 3] [--cats meta.jsonl] [--sub ids.npy]
                   [--probe probe.jsonl] [--kl-ref ref.pt] [--max-seqs N]"""
import argparse, json, os, sys, time, collections
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp import load_mtp, HC, E
from featdata import FeatSet
from replay import chain_stats, allanchor_stats

CH = 256
BUCKETS = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
BUCKETS_S = ["<0.2", "0.2-0.4", "0.4-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-0.95", ">=0.95"]


def bucket(p):
    for i, b in enumerate(BUCKETS):
        if p < b:
            return i
    return len(BUCKETS) - 1


@torch.no_grad()
def draft_seq(m, toks, H, n_draft, np_, sub=None, teacher_inputs=False, ref=None):
    """returns drafts [A, n_draft] (global ids) for anchors np_-1..n-2 and optional KL sums per step."""
    n = toks.shape[0]
    R0, Kt, Vt = m.teacher(toks, H)
    if ref is not None:
        rR0, rKt, rVt = ref.teacher(toks, H)
    anchors = torch.arange(np_ - 1, n - 1, device=toks.device)
    out, probs = [], []
    kl = np.zeros(n_draft); kln = np.zeros(n_draft)
    for s in range(0, len(anchors), CH):
        a = anchors[s:s + CH]
        R = R0[a]
        lg = m.logits(m.head_mixed(R), sub)
        d = [lg.argmax(-1)]
        pr = [torch.softmax(lg, -1).max(-1).values]
        if ref is not None:
            rR = rR0[a]
            rlg = ref.logits(ref.head_mixed(rR), sub)
            kl[0] += kl_sum(rlg, lg); kln[0] += len(a)
        own_k, own_v, rown_k, rown_v = [], [], [], []
        for k in range(1, n_draft):
            valid = (a + k) <= n - 1
            tin = toks[(a + k).clamp(max=n - 1)] if teacher_inputs or ref is not None else d[-1]
            if sub is not None and not (teacher_inputs or ref is not None):
                tin = sub[tin]
            R, kk, vv = m.roll_step(tin, R, a, k, Kt, Vt, own_k, own_v)
            own_k.append(kk); own_v.append(vv)
            lg = m.logits(m.head_mixed(R), sub)
            d.append(lg.argmax(-1))
            pr.append(torch.softmax(lg, -1).max(-1).values)
            if ref is not None:
                rR, rk, rv = ref.roll_step(tin, rR, a, k, rKt, rVt, rown_k, rown_v)
                rown_k.append(rk); rown_v.append(rv)
                rlg = ref.logits(ref.head_mixed(rR), sub)
                kl[k] += kl_sum(rlg[valid], lg[valid]); kln[k] += int(valid.sum())
        D = torch.stack(d, 1)
        if sub is not None:
            D = sub[D]
        out.append(D); probs.append(torch.stack(pr, 1))
    return torch.cat(out).cpu().numpy(), kl, kln, torch.cat(probs).float().cpu().numpy()


def kl_sum(ref_logits, logits):
    lp = torch.log_softmax(logits.float(), -1)
    lq = torch.log_softmax(ref_logits.float(), -1)
    return float((lq.exp() * (lq - lp)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--shared", default=os.path.expanduser("~/draft-train/shared"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--nd", type=int, default=3)
    ap.add_argument("--cats", default=None)
    ap.add_argument("--sub", default=None)
    ap.add_argument("--probe", default=None)
    ap.add_argument("--kl-ref", default=None)
    ap.add_argument("--teacher-inputs", action="store_true", help="feed sequence tokens instead of own drafts (same conditional acceptance)")
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--ids", default=None, help="optional file with sequence ids to keep (one per line)")
    a = ap.parse_args()
    t0 = time.time()
    fs = FeatSet(a.feats, (0, 1, 2, 3))
    if a.ids:
        keep = set(x.strip() for x in open(a.ids) if x.strip())
        fs.items = [it for it in fs.items if it["id"] in keep]
    if a.max_seqs:
        fs.items = fs.items[:a.max_seqs]
    cats = {}
    if a.cats:
        for l in open(a.cats, encoding="utf-8"):
            d = json.loads(l); cats[d["id"]] = d["cat"]
    m = load_mtp(a.weights, train_names=()).eval()
    emb = torch.load(f"{a.shared}/token_embd.pt")["w"].cuda()
    head = torch.load(f"{a.shared}/output.pt")["w"].cuda()
    m.set_shared(emb, head)
    ref = None
    if a.kl_ref:
        ref = load_mtp(a.kl_ref, train_names=()).eval(); ref.set_shared(emb, head)
    sub = None
    if a.sub:
        ids = np.load(a.sub) if a.sub.endswith(".npy") else np.fromfile(a.sub, dtype="<i4").astype(np.int64)
        sub = torch.from_numpy(ids).long().cuda()
    t1 = time.time()
    rows, anchors, allacc = [], {}, collections.defaultdict(list)
    probs_all = {}
    rel_step = collections.defaultdict(lambda: np.zeros(2, dtype=np.int64))
    rel_cum = collections.defaultdict(lambda: np.zeros(2, dtype=np.int64))
    KL = np.zeros(a.nd); KLN = np.zeros(a.nd)
    for it in fs.items:
        pid, n, np_ = it["id"], it["n"], it["np"]
        cat = cats.get(pid, it["id"][:2])
        toks = torch.tensor(it["toks"][:n], device="cuda")
        H = fs.feats(it).float().view(n, HC, E)
        D, kl, kln, PR = draft_seq(m, toks, H, a.nd, np_, sub, a.teacher_inputs, ref)
        KL += kl; KLN += kln
        T = it["toks"]
        ad, prob = {}, {}
        for j, an in enumerate(range(np_ - 1, n - 1)):
            k = min(a.nd, n - 1 - an)
            acc = 0
            while acc < k and D[j][acc] == T[an + 1 + acc]:
                acc += 1
            if k == a.nd:
                allacc[cat].append(acc)
            ad[an] = D[j][:k].tolist()
            prob[an] = [round(float(x), 4) for x in PR[j][:k]]
            # reliability: per step (conditional on the chain being alive) and cumulative
            alive, cum = True, 1.0
            for s_ in range(k):
                pp = float(PR[j][s_]); cum *= pp
                ok = D[j][s_] == T[an + 1 + s_]
                if alive:
                    rel_step[(cat, s_, bucket(pp))] += np.array([1, int(ok)])
                rel_cum[(cat, s_, bucket(cum))] += np.array([1, int(alive and ok)])
                alive = alive and ok
        anchors[pid] = ad
        probs_all[pid] = prob
        an, cyc = np_ - 1, 0
        while an < n - 1:
            d = ad[an]; acc = 0
            while acc < len(d) and d[acc] == T[an + 1 + acc]:
                acc += 1
            tgt = T[an + 1: an + 2 + acc]
            rows.append({"pid": pid, "cat": cat, "cyc": cyc, "n_draft": len(d), "acc": acc, "tgt": tgt, "draft": d, "a": an})
            cyc += 1; an += acc + 1
    t2 = time.time()
    res = {"chain": chain_stats(rows, a.nd), "allanchor": allanchor_stats(allacc, a.nd), "t_load": round(t1 - t0, 1),
           "t_eval": round(t2 - t1, 1), "n_seq": len(fs.items), "weights": a.weights, "sub": a.sub,
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    if ref is not None:
        res["kl_per_step"] = (KL / np.maximum(KLN, 1)).round(5).tolist()
        res["kl_ref"] = a.kl_ref
    def rel_table(R):
        out = {}
        for (c, st, b), (n_, k_) in sorted(R.items()):
            grp = "prose" if c.startswith("prose") else c
            out.setdefault(grp, {}).setdefault(str(st + 1), {}).setdefault(BUCKETS_S[b], [0, 0])
            v = out[grp][str(st + 1)][BUCKETS_S[b]]; v[0] += int(n_); v[1] += int(k_)
        return out
    res["reliability_step"] = rel_table(rel_step)
    res["reliability_cum"] = rel_table(rel_cum)
    json.dump(probs_all, open(a.out + ".probs.json", "w"))
    if a.probe:
        res["align"] = align(a.probe, anchors, {it["id"]: it["np"] for it in fs.items}, a.nd)
    with open(a.out + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(anchors, open(a.out + ".anchors.json", "w"))
    json.dump(res, open(a.out + ".stats.json", "w"), indent=1)
    for k in ("prose_en", "prose_zh", "prose(all)", "code", "agent", "ALL"):
        c = res["chain"].get(k); al = res["allanchor"].get(k)
        if c:
            print(f"{k:11s} chain n={c['n']:5d} cond={c['cond']} E={c['E']} | all n={al['n']} cond={al['cond']}")
    print(json.dumps({k: v for k, v in res.items() if k not in ("chain", "allanchor")}))


def align(probe, anchors, NP, nd):
    st = collections.Counter(); cum = {}
    for l in open(probe):
        r = json.loads(l)
        if r.get("sum") or r["pid"] not in anchors:
            continue
        pid = r["pid"]
        if pid not in cum:
            cum[pid] = NP[pid] - 1
        an = cum[pid]
        if r["n_draft"] > 0 and an in anchors[pid]:
            mine, d = anchors[pid][an], r["draft"]
            k = min(len(d), len(mine), nd)
            st["n"] += 1
            st["p1"] += d[0] == mine[0]
            st["first2"] += d[:min(2, k)] == mine[:min(2, k)]
            st["firstk"] += d[:k] == mine[:k]
            tg = r["tgt"]
            ma = 0
            while ma < min(k, len(tg)) and mine[ma] == tg[ma]:
                ma += 1
            st["acc_eq"] += min(r["acc"], k) == min(ma, k)
        cum[pid] += len(r["tgt"])
    n = max(st["n"], 1)
    return {"n": st["n"], "pos1_match": round(st["p1"] / n, 4), "first2_match": round(st["first2"] / n, 4),
            f"first{nd}_match": round(st["firstk"] / n, 4), "accepted_len_equal": round(st["acc_eq"] / n, 4)}


if __name__ == "__main__":
    main()
