#!/usr/bin/env python3
"""Train/eval consistency check: on the same sequences and ALL anchors, compute the training objective (train.py
seq_loss: sub-head CE, selector CE, head top-1, selector top-1 with gold predecessor) and the replay acceptance
(dflash2 draft_greedy walk, leading matches with the sequence) for several weight files.
If a checkpoint lowers the training loss on a set but also lowers acceptance on that same set, objective and
inference disagree (bug or wrong objective); if loss rises on dev only, it is plain overfitting.
usage: evalcons.py --feats DIR [--feats2 DIR] --meta META --sub SUB --weights a.st,b.st --names orig,b [--max-seqs 40]"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
from dflash2 import DFlash2, BLOCK


@torch.no_grad()
def evaluate(m, data, sub_pos, sub_ids, max_seqs):
    tot = {"wsum": 0.0, "ce": 0.0, "sce": 0.0}
    nv = np.zeros(BLOCK - 1); t1 = np.zeros(BLOCK - 1); s1 = np.zeros(BLOCK - 1)
    acc_hist = np.zeros(BLOCK)                        # leading-match counts 0..7 of the walk, full-length anchors
    for idx in range(min(max_seqs, len(data.seqs))):
        b = data.build(idx, 0, 0, anchor_every=1)
        fs = data.sets[b["si"]]
        it = b["it"]
        a = fs.mm(it["shard"])[it["off"]: it["off"] + it["n"]]
        b["feats"] = torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16).reshape(it["n"], -1)
        _, st = T.seq_loss(m, b, sub_pos, sub_ids, "cuda")
        for k in tot:
            tot[k] += st[k]
        nv += st["n_insub"]; t1 += st["top1"]; s1 += st["seltop1"]
        # replay walk on the same anchors
        toks = torch.from_numpy(b["toks"]).cuda()
        n = it["n"]
        feats = b["feats"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kvs = m.ctx_kv(feats, torch.arange(n, device="cuda"))
        A = torch.from_numpy(b["A"]).cuda()
        A = A[A + BLOCK - 1 <= n - 1]
        for s in range(0, len(A), 256):
            aa = A[s:s + 256]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = T.block_forward_flat(m, kvs, toks, aa, n)
                d = m.draft_greedy(h, toks[aa], sub=True)
            tgt = toks[aa[:, None] + torch.arange(1, BLOCK, device="cuda")[None]]
            eq = (d == tgt).int().cumprod(1).sum(1)
            acc_hist += np.bincount(eq.cpu().numpy(), minlength=BLOCK)
    nacc = acc_hist.sum()
    pk = [acc_hist[k:].sum() / nacc for k in range(1, BLOCK)]
    return {"ce": tot["ce"] / tot["wsum"], "sce": tot["sce"] / tot["wsum"],
            "head_top1": (t1 / np.maximum(nv, 1)).round(4).tolist(), "sel_top1": (s1 / np.maximum(nv, 1)).round(4).tolist(),
            "walk_a1": round(pk[0], 4), "walk_E7": round(1 + sum(pk), 4), "walk_E3": round(1 + sum(pk[:3]), 4), "n_anchor": int(nacc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", action="append", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--max-seqs", type=int, default=40)
    ap.add_argument("--shared", default=os.path.expanduser("~/draft-train/shared"))
    a = ap.parse_args()
    T.DEVT = "cuda"
    sub_ids = torch.from_numpy(np.load(a.sub)).long()
    emb = torch.load(f"{a.shared}/token_embd.pt")["w"].cuda()
    head = torch.load(f"{a.shared}/output.pt")["w"].cuda()
    out = {}
    for w, name in zip(a.weights.split(","), a.names.split(",")):
        m = DFlash2(); m.load_hf(w); m = m.cuda().to(torch.bfloat16).eval()
        m.set_shared(emb, head, sub_ids.cuda()); m.head_sub = head[sub_ids.cuda()].contiguous()
        for fd in a.feats:
            data = T.Data([fd], a.meta, sub_ids)
            r = evaluate(m, data, data.sub_pos, sub_ids, a.max_seqs)
            out[f"{name}@{os.path.basename(fd)}"] = r
            print(name, fd, json.dumps(r), flush=True)
        del m; torch.cuda.empty_cache()
    print("peak_gb", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    json.dump(out, open("res/evalcons.json", "w"), indent=1)


if __name__ == "__main__":
    main()
