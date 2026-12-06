#!/usr/bin/env python3
"""Replay the engine's speculative loop on mtp_eval drafts (+ top-1 probabilities) with the engine cost model.
Policies:  fixed:D      draft D steps, verify all
           adapt:D      draft step 1 always, step k+1 while cumulative top-1 prob >= P_DRAFT (max D);
                        verify the longest prefix with cumulative prob >= P_VERIFY (engine adaptive depth)
Per cycle: time = 0.20 ms * drafted + V(T) + 0.14 ms * accepted;  T = verified drafts + 1;  committed = accepted + 1.
V(T): T=2/3/4 = 4.5/5.7/6.7 ms (engine), T=5/6 = +1.0 ms per row, T=1 = 3.5 ms (assumed).
usage: mtp_sim.py <eval prefix> <feat index.jsonl> <meta.jsonl> [--ids file]"""
import json, sys, collections, argparse

V = {1: 3.5, 2: 4.5, 3: 5.7, 4: 6.7, 5: 7.7, 6: 8.7}
P_DRAFT, P_VERIFY = 0.8, 0.6


def run(policy, D, drafts, probs, T, np_, n):
    a, toks, ms, cyc, ver = np_ - 1, 0, 0.0, 0, 0
    while a < n - 1:
        d, p = drafts[str(a)], probs[str(a)]
        k = min(D, len(d))
        if policy == "fixed":
            nd, nv = k, k
        else:
            nd, cum = 1 if k else 0, 1.0
            for j in range(k):
                cum *= p[j]
                if j + 1 < k and cum >= P_DRAFT:
                    nd = j + 2
                else:
                    break
            nv, cum = 0, 1.0
            for j in range(nd):
                cum *= p[j]
                if cum >= P_VERIFY:
                    nv = j + 1
                else:
                    break
        acc = 0
        while acc < nv and d[acc] == T[a + 1 + acc]:
            acc += 1
        ms += 0.20 * nd + V[nv + 1] + 0.14 * acc
        toks += acc + 1; cyc += 1; ver += nv + 1
        a += acc + 1
    return toks, ms, cyc, ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix"); ap.add_argument("index"); ap.add_argument("meta")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--sweep", action="store_true", help="also sweep the adaptive thresholds (P_DRAFT, P_VERIFY) at D=5")
    a = ap.parse_args()
    drafts = json.load(open(a.prefix + ".anchors.json")); probs = json.load(open(a.prefix + ".probs.json"))
    cat = {json.loads(l)["id"]: json.loads(l)["cat"] for l in open(a.meta, encoding="utf-8")}
    keep = set(x.strip() for x in open(a.ids)) if a.ids else None
    items = [json.loads(l) for l in open(a.index)]
    out = {}
    for pol in ["fixed:1", "fixed:2", "fixed:3", "fixed:4", "fixed:5", "adapt:3", "adapt:5"]:
        policy, D = pol.split(":"); D = int(D)
        agg = collections.defaultdict(lambda: [0, 0.0, 0, 0])
        for it in items:
            pid = it["id"]
            if pid not in drafts or (keep and pid not in keep):
                continue
            n = len(drafts[pid]) + it["np"]
            T = it["toks"]
            t, ms, c, v = run(policy, D, drafts[pid], probs[pid], T, it["np"], min(n, len(T)))
            g = cat.get(pid, "?")
            for k in (g,):
                x = agg[k]; x[0] += t; x[1] += ms; x[2] += c; x[3] += v
        out[pol] = {g: {"tok_s": round(1000 * x[0] / x[1], 1), "E": round(x[0] / x[2], 3), "mean_T": round(x[3] / x[2], 2)} for g, x in agg.items()}
    if a.sweep:
        global P_DRAFT, P_VERIFY
        for pd in (0.5, 0.6, 0.7, 0.8, 0.9):
            for pv in (0.3, 0.4, 0.5, 0.6):
                P_DRAFT, P_VERIFY = pd, pv
                agg = collections.defaultdict(lambda: [0, 0.0, 0, 0])
                for it in items:
                    pid = it["id"]
                    if pid not in drafts or (keep and pid not in keep):
                        continue
                    n = len(drafts[pid]) + it["np"]
                    t, ms, c, v = run("adapt", 5, drafts[pid], probs[pid], it["toks"], it["np"], min(n, len(it["toks"])))
                    x = agg[cat.get(pid, "?")]; x[0] += t; x[1] += ms; x[2] += c; x[3] += v
                out[f"adapt:5 pd={pd} pv={pv}"] = {g: {"tok_s": round(1000 * x[0] / x[1], 1), "E": round(x[0] / x[2], 3), "mean_T": round(x[3] / x[2], 2)} for g, x in agg.items()}
        P_DRAFT, P_VERIFY = 0.8, 0.6
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.prefix + ".sim.json", "w"), indent=1)


if __name__ == "__main__":
    main()
