#!/usr/bin/env python3
"""Greedy replay of the DFlash2 draft on teacher-forced target features.

For every anchor position a in [np-1, n-2] the draft proposes up to 7 tokens (context = feature rows < a,
anchor = toks[a]); acceptance = leading matches with toks[a+1..]. Writes
  * <out>.jsonl  : chain cycles (advance 1+acc from the first anchor), analyze.py-compatible
  * <out>.anchors.json : all-anchor drafts {pid: {a: draft}} for the anchor check against spec_probe
and prints chain + all-anchor stats.
usage: replay.py --feats DIR --weights ST --shared DIR --out PREFIX [--layers 20,24,28,32,36] [--stored ...]
                 [--sub ids.npy] [--q8] [--n 7] [--cats data/repro.jsonl]
"""
import argparse, json, sys, time, os, collections
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dflash2 import load_draft, BLOCK
from featdata import FeatSet

EOS = {248046, 248044}


def q8_sim_(model):
    """Simulate Q8_0 (blocks of 32 along the input dim, absmax/127 scale, fp16 scale) on all 2-D matmul weights
    of the 5 layers, fc and selector hidden. Codebooks are row-read and also quantized per row block."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() != 2:
                continue
            w = p.float()
            r, c = w.shape
            if c % 32:
                continue
            wb = w.view(r, c // 32, 32)
            s = (wb.abs().amax(-1, keepdim=True) / 127.0).half().float()
            q = torch.where(s > 0, (wb / s).round().clamp(-127, 127), torch.zeros_like(wb))
            p.copy_((q * s).view(r, c).to(p.dtype))


@torch.no_grad()
def run(model, fs, cats, n_draft=7, sub=False, bs=256, want_anchors=True):
    rows, anchors, margins_all = [], {}, {}
    allacc = collections.defaultdict(list)
    for it in fs.items:
        pid = it["id"]
        cat = cats.get(pid, "?")
        toks = torch.tensor(it["toks"], device="cuda")
        n, np_ = it["n"], it["np"]
        feats = fs.feats(it)
        pos = torch.arange(n, device="cuda")
        kvs = model.ctx_kv(feats, pos)
        A = torch.arange(np_ - 1, n - 1, device="cuda")
        drafts, margins = [], []
        for s in range(0, len(A), bs):
            a = A[s:s + bs]
            h = model.block_forward(kvs, toks[a], a, n, n=n_draft)
            drafts.append(model.draft_greedy(h, toks[a], sub=sub))
            margins.append(model.last_margin[:, 0].float().cpu())
        D = torch.cat(drafts).cpu().numpy()
        MG = torch.cat(margins).numpy()
        T = it["toks"]
        ad, mg = {}, {}
        # all-anchor acceptance
        for j, a in enumerate(range(np_ - 1, n - 1)):
            k = min(n_draft, n - 1 - a)
            acc = 0
            while acc < k and D[j][acc] == T[a + 1 + acc]:
                acc += 1
            if k == n_draft:
                allacc[cat].append(acc)
            ad[a] = D[j][:k].tolist()
            mg[a] = round(float(MG[j]), 4)
        if want_anchors:
            anchors[pid] = ad
            margins_all[pid] = mg
        # chain from the first anchor
        a, cyc = np_ - 1, 0
        while a < n - 1:
            d = ad[a]
            acc = 0
            while acc < len(d) and d[acc] == T[a + 1 + acc]:
                acc += 1
            tgt = T[a + 1: a + 2 + acc] if a + 1 + acc < n else T[a + 1: n]
            rows.append({"pid": pid, "cat": cat, "cyc": cyc, "n_draft": len(d), "acc": acc, "tgt": tgt, "draft": d, "a": a})
            cyc += 1
            a += acc + 1
    anchors["__margin1__"] = margins_all
    return rows, anchors, allacc


def chain_stats(rows, nmax=7):
    g = collections.defaultdict(list)
    for r in rows:
        if r["n_draft"] != nmax:
            continue
        g[r["cat"]].append(r["acc"])
        if r["cat"].startswith("prose"):
            g["prose(all)"].append(r["acc"])
        g["ALL"].append(r["acc"])
    return {c: summarize(v, nmax) for c, v in g.items()}


def summarize(accs, nmax=7):
    n = len(accs)
    pk = [sum(1 for x in accs if x >= k) / n for k in range(1, nmax + 1)]
    cond = [pk[0]] + [pk[k] / pk[k - 1] if pk[k - 1] else 0 for k in range(1, nmax)]
    E = [1 + sum(pk[:d]) for d in range(1, nmax + 1)]
    return {"n": n, "cond": [round(x, 4) for x in cond], "E": [round(x, 4) for x in E]}


def allanchor_stats(allacc, nmax=7):
    out = {c: summarize(v, nmax) for c, v in allacc.items()}
    pr = sum((v for c, v in allacc.items() if c.startswith("prose")), [])
    if pr:
        out["prose(all)"] = summarize(pr, nmax)
    out["ALL"] = summarize(sum(allacc.values(), []), nmax)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--weights", default=os.path.expanduser("~/models/draft/Qwen4-35B-A3B-Dflash2/model.safetensors"))
    ap.add_argument("--shared", default=os.path.expanduser("~/draft-train/shared"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--stored", default="20,24,28,32,36")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--sub", default=None)
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--cats", default=None, help="jsonl with id/cat (defaults: index ids prefix)")
    a = ap.parse_args()
    stored = [int(x) for x in a.stored.split(",")]
    use = [int(x) for x in a.layers.split(",")] if a.layers else stored
    fs = FeatSet(a.feats, stored, use)
    cats = {}
    if a.cats:
        for l in open(a.cats, encoding="utf-8"):
            d = json.loads(l); cats[d["id"]] = d["cat"]
    sub_ids = torch.from_numpy(np.load(a.sub)).long() if a.sub else None
    t0 = time.time()
    model = load_draft(a.weights, a.shared, sub_ids=sub_ids).eval()
    if a.q8:
        q8_sim_(model)
    t1 = time.time()
    rows, anchors, allacc = run(model, fs, cats, n_draft=a.n, sub=sub_ids is not None)
    t2 = time.time()
    with open(a.out + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(a.out + ".anchors.json", "w") as f:
        json.dump(anchors, f)
    res = {"chain": chain_stats(rows, a.n), "allanchor": allanchor_stats(allacc, a.n),
           "t_load": round(t1 - t0, 2), "t_replay": round(t2 - t1, 2), "n_seq": len(fs),
           "weights": a.weights, "layers": use, "sub": a.sub, "q8": a.q8,
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    json.dump(res, open(a.out + ".stats.json", "w"), indent=1)
    for k in ("prose_en", "prose_zh", "prose(all)", "code", "agent", "ALL"):
        c = res["chain"].get(k); al = res["allanchor"].get(k)
        if c:
            print(f"{k:12s} chain n={c['n']:5d} a1={c['cond'][0]:.3f} E3={c['E'][2]:.3f} E7={c['E'][-1]:.3f} | "
                  f"all-anchor n={al['n']:5d} a1={al['cond'][0]:.3f} E3={al['E'][2]:.3f} E4={al['E'][3]:.3f} E7={al['E'][-1]:.3f}")
    print(json.dumps({k: res[k] for k in ("t_load", "t_replay", "n_seq", "peak_mem_gb")}))


if __name__ == "__main__":
    main()
