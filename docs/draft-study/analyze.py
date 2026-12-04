#!/usr/bin/env python3
"""Analyse spec_probe JSONL logs.

usage:
  analyze.py chain <log.jsonl> [...]        per-category chain stats: depth-k conditional accept, E(d) for d=1..n
  analyze.py tree  <log.jsonl>              MTP top-k / tree / confidence analysis from a probabilistic (q) run
Only draft cycles (n_draft > 0) are counted; re-evaluation cycles (n_draft == 0) are skipped.
"""
import json, sys, collections

CATS = ["prose_en", "prose_zh", "code", "agent", "think_prose_en", "think_prose_zh", "think_code", "think_agent"]


def load(paths):
    rows = []
    for p in paths:
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            if d.get("sum"):
                continue
            rows.append(d)
    return rows


def group(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["cat"]].append(r)
        g["prose(all)" if r["cat"].startswith("prose") else ("think(all)" if r["cat"].startswith("think") else "nonprose(all)")].append(r)
        g["ALL"].append(r)
    return g


def chain(paths):
    rows = [r for r in load(paths) if r["n_draft"] > 0]
    g = group(rows)
    nmax = max(r["n_draft"] for r in rows)
    print(f"{'cat':14s} {'cycles':>6s} " + " ".join(f"a{k}|<{k}".rjust(8) for k in range(1, nmax + 1))
          + "   " + " ".join(f"E(d={d})".rjust(7) for d in range(1, nmax + 1)) + "   meanAcc+1")
    out = {}
    for cat in CATS + ["prose(all)", "nonprose(all)", "think(all)", "ALL"]:
        rs = g.get(cat, [])
        rs = [r for r in rs if r["n_draft"] == nmax]   # full-length drafts only (drop end-of-generation truncation)
        if not rs:
            continue
        n = len(rs)
        # P(first k all accepted)
        pk = [sum(1 for r in rs if r["acc"] >= k) / n for k in range(1, nmax + 1)]
        cond = [pk[0]] + [pk[k] / pk[k - 1] if pk[k - 1] else 0 for k in range(1, nmax)]
        E = [1 + sum(pk[:d]) for d in range(1, nmax + 1)]
        mean = sum(r["acc"] + 1 for r in rs) / n
        out[cat] = {"n": n, "cond": cond, "E": E}
        print(f"{cat:14s} {n:6d} " + " ".join(f"{c:8.3f}" for c in cond) + "   " + " ".join(f"{e:7.3f}" for e in E) + f"   {mean:.3f}")
    return out


def tree(path):
    """From a probabilistic MTP run: for each draft position j (only where all earlier drafts matched the
    target), record the target token's rank in the draft's top-10 and the draft's top-1 probability."""
    rows = [r for r in load([path]) if r["n_draft"] > 0 and "q" in r]
    g = group(rows)
    res = {}
    for cat in CATS + ["prose(all)", "nonprose(all)", "think(all)", "ALL"]:
        rs = g.get(cat, [])
        if not rs:
            continue
        # per depth: list of (rank or None, p_top1, p_of_target)
        per = collections.defaultdict(list)
        for r in rs:
            tgt, dr, q = r["tgt"], r["draft"], r["q"]
            for j in range(len(dr)):
                if j >= len(tgt):
                    break
                qs = sorted(q[j], key=lambda c: -c[1])   # DFlash2 lattice q is not sorted
                ids = [c[0] for c in qs]
                ps = [c[1] for c in qs]
                t = tgt[j]
                rank = ids.index(t) if t in ids else None
                per[j + 1].append((rank, ps[0] if ps else 0.0, ps[rank] if rank is not None else 0.0))
                if dr[j] != t:      # path diverged: later positions are conditioned on a wrong token
                    break
        res[cat] = per
    print("hit@k at each depth, conditioned on the path so far being correct (target token in draft top-k)")
    print(f"{'cat':14s} {'d':>2s} {'n':>5s} " + " ".join(f"top{k}".rjust(6) for k in (1, 2, 3, 4, 8)))
    for cat, per in res.items():
        for d in sorted(per):
            xs = per[d]
            n = len(xs)
            hk = [sum(1 for x in xs if x[0] is not None and x[0] < k) / n for k in (1, 2, 3, 4, 8)]
            print(f"{cat:14s} {d:2d} {n:5d} " + " ".join(f"{h:6.3f}" for h in hk))
    # calibration of top-1 prob at depth 1 (prose vs code)
    print("\ncalibration, depth 1: P(top1 correct | p_top1 bucket)")
    for cat in ("prose(all)", "code", "agent"):
        xs = res.get(cat, {}).get(1, [])
        if not xs:
            continue
        bk = collections.defaultdict(lambda: [0, 0])
        for rank, p1, _ in xs:
            b = min(int(p1 * 10), 9)
            bk[b][0] += 1
            bk[b][1] += (rank == 0)
        print(cat, " ".join(f"[{b/10:.1f}-{(b+1)/10:.1f}) n={v[0]} acc={v[1]/v[0]:.2f}" for b, v in sorted(bk.items())))
    return res


def summary(paths):
    """Variable-length drafters (n-gram): per category, share of forwards that carried a draft, mean draft
    length, mean accepted, and E_all = tokens / target forwards (re-evaluation passes excluded)."""
    raw = []
    for p in paths:
        raw += [json.loads(l) for l in open(p, encoding="utf-8")]
    stats = collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # fwd, drafted, draft_tok, acc_tok, tokens
    prev = None
    for r in raw:
        if r.get("sum"):
            prev = None
            continue
        reeval = r["n_draft"] == 0 and prev is not None and prev["n_draft"] > 0 and prev["acc"] < prev["n_draft"]
        prev = r
        for cat in (r["cat"], "prose(all)" if r["cat"].startswith("prose") else ("think(all)" if r["cat"].startswith("think") else "nonprose(all)"), "ALL"):
            s_ = stats[cat]
            s_[4] += len(r["tgt"])
            if reeval:
                continue
            s_[0] += 1
            if r["n_draft"] > 0:
                s_[1] += 1; s_[2] += r["n_draft"]; s_[3] += r["acc"]
    print(f"{'cat':14s} {'fwd':>6s} {'drafted%':>8s} {'len':>5s} {'acc':>5s} {'E_all':>6s}")
    for cat in CATS + ["prose(all)", "nonprose(all)", "think(all)", "ALL"]:
        if cat not in stats:
            continue
        f, d, dt, at, t = stats[cat]
        print(f"{cat:14s} {f:6d} {100*d/f:8.1f} {dt/max(d,1):5.2f} {at/max(d,1):5.2f} {t/f:6.3f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "chain":
        chain(sys.argv[2:])
    elif mode == "summary":
        summary(sys.argv[2:])
    elif mode == "tree":
        tree(sys.argv[2])
