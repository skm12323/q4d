#!/usr/bin/env python3
"""Multi-step fine-tune of the built-in MTP block (blk.40) with self-rollout (plan §4 fallback recipe).

Per sequence: teacher-forced pass over all positions (x_j, h_{j-1}) with the target's h_nextn rows -> step-0 residual
R0 and the MTP KV rows. For anchors a (continuation positions, 1/anchor_every kept, re-drawn per epoch) the block then
drafts K-1 more steps exactly like the engine: step k reads (x_{a+k}, R_{k-1}) at position a+k and attends to KV rows
0..a plus its own earlier rows. Input tokens are the sequence tokens: a chained draft only matters while all earlier
drafts were accepted, i.e. equal to those tokens. Loss = sum_k w_k CE(full-vocab logits of step k, teacher top-1 at
a+k+1), step k supervised only while the sequence prefix a+1..a+k equals the teacher top-1 (no divergence).
Frozen: target, embeddings, shared output head, routed experts (default), indexer (inactive for ctx <= 2051).
Lease-aware (--max-sec), resumable checkpoints, periodic dev walk evaluation (best kept), CUDA memory cap.
"""
import argparse, json, math, os, random, sys, time, hashlib, queue, threading
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp import MTP, TRAINABLE_DEFAULT, EXPERTS, HC, E
from featdata import FeatSet


def now():
    return time.time()


class Data:
    def __init__(self, feat_dirs, label_dirs, meta, exclude=None):
        lab = {}
        for d in label_dirs:
            for l in open(os.path.join(d, "index.jsonl")):
                it = json.loads(l)
                lab[it["id"]] = (it.get("mis", []), it.get("amax_mis", []))
        self.meta = {}
        for l in open(meta, encoding="utf-8"):
            x = json.loads(l); self.meta[x["id"]] = x
        ex = set(x.strip() for x in open(exclude)) if exclude else set()
        self.sets = [FeatSet(d, (0, 1, 2, 3)) for d in feat_dirs]
        self.seqs = []
        for si, fs in enumerate(self.sets):
            for it in fs.items:
                if it["id"] in ex or it["id"] not in lab:
                    continue
                mis, am = lab[it["id"]]
                n = it["n"]
                keep = [(p, v) for p, v in zip(mis, am) if p < n]
                it["mis"], it["amax_mis"] = [p for p, _ in keep], [v for _, v in keep]
                self.seqs.append((si, it))
        self.ncont = [it["n"] - it["np"] for _, it in self.seqs]

    def updates(self, seed, ep, tok):
        rng = random.Random(seed * 1000 + ep)
        order = list(range(len(self.seqs))); rng.shuffle(order)
        ups, cur, acc = [], [], 0
        for i in order:
            cur.append(i); acc += self.ncont[i]
            if acc >= tok:
                ups.append(cur); cur, acc = [], 0
        if cur:
            ups.append(cur)
        return ups

    def build(self, idx, seed, ep, every, K):
        si, it = self.seqs[idx]
        n, np_ = it["n"], it["np"]
        toks = np.asarray(it["toks"][:n], dtype=np.int64)
        amax = toks.copy()
        if it["mis"]:
            amax[np.asarray(it["mis"])] = np.asarray(it["amax_mis"])
        agree = amax == toks
        rng = np.random.default_rng(hash((seed, ep, idx)) & 0xFFFFFFFF)
        A = np.arange(np_ - 1, n - 1)
        A = A[rng.random(len(A)) < 1.0 / every] if every > 1 else A
        if len(A) == 0:
            A = np.array([np_ - 1])
        lab = np.zeros((len(A), K), dtype=np.int64); val = np.zeros((len(A), K), dtype=bool)
        for j, a in enumerate(A):
            ok = True
            for k in range(K):
                pos = a + k + 1
                if pos > n - 1 or not ok:
                    break
                lab[j, k] = amax[pos]; val[j, k] = True
                ok = bool(agree[pos])            # step k+1 needs the sequence token at a+k+1 to be the teacher's
        fs = self.sets[si]
        a_ = fs.mm(it["shard"])[it["off"]: it["off"] + n]
        H = torch.from_numpy(np.ascontiguousarray(a_)).view(torch.bfloat16).reshape(n, HC, E)
        return {"idx": idx, "toks": toks, "A": A, "lab": lab, "val": val, "H": H, "ncont": n - np_}


def prefetch(data, plan, seed, every, K, depth=2):
    q = queue.Queue(maxsize=depth)

    def work():
        for ep, u, idxs in plan:
            items = [data.build(i, seed, ep, every, K) for i in idxs]
            for b in items:
                b["H"] = b["H"].pin_memory()
            q.put((ep, u, items))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while True:
        x = q.get()
        if x is None:
            return
        yield x


SUB = {"ids": None, "pos": None, "W": None}   # optional draft sub-vocab head (engine sub64k_p1)


def load_ids(path):
    return np.load(path) if path.endswith(".npy") else np.fromfile(path, dtype="<i4").astype(np.int64)


def head_ce(m, R, lab):
    """lab: global ids (or sub positions when a sub head is active, -1 = outside, masked by the caller)."""
    mixed = m.head_mixed(R)
    W = m.head if SUB["W"] is None else SUB["W"]
    lg = (mixed.to(torch.bfloat16) @ W.t()).float()
    lab_ = lab.clamp(min=0)
    return F.cross_entropy(lg, lab_, reduction="none"), (lg.argmax(-1) == lab_)


def seq_loss(m, b, K, wk, dev, ch=256):
    toks = torch.from_numpy(b["toks"]).to(dev)
    H = b["H"].to(dev, non_blocking=True).float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        R0, Kt, Vt = m.teacher(toks, H)
    A_all = torch.from_numpy(b["A"]).to(dev)
    lab_all = torch.from_numpy(b["lab"]).to(dev); val_all = torch.from_numpy(b["val"]).to(dev)
    total = 0.0
    st = {"n": np.zeros(K), "top1": np.zeros(K), "ce": np.zeros(K)}
    for s in range(0, len(A_all), ch):
        a = A_all[s:s + ch]; lab = lab_all[s:s + ch]; val = val_all[s:s + ch]
        R = R0[a]
        own_k, own_v = [], []
        loss = 0.0
        for k in range(K):
            if k > 0:
                tin = toks[(a + k).clamp(max=toks.shape[0] - 1)]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    R, kk, vv = m.roll_step(tin, R, a, k, Kt, Vt, own_k, own_v)
                own_k.append(kk); own_v.append(vv)
            lk = lab[:, k] if SUB["pos"] is None else SUB["pos"][lab[:, k]]
            ce, hit = checkpoint(head_ce, m, R, lk, use_reentrant=False)
            v = (val[:, k] & (lk >= 0)).float()
            loss = loss + wk[k] * (ce * v).sum()
            st["n"][k] += float(v.sum()); st["top1"][k] += float((hit.float() * v).sum()); st["ce"][k] += float((ce.detach() * v).sum())
            if not bool(val[:, k].any()):
                break
        total = total + loss
    return total, st


@torch.no_grad()
def walk_eval(m, data, idxs, K, dev):
    """all-anchor conditional acceptance with sequence-token inputs, per language: a1, a2|1, a3|2, E(d=2), E(d=3)."""
    hist = {}
    for i in idxs:
        si, it = data.seqs[i]
        n, np_ = it["n"], it["np"]
        lang = data.meta.get(it["id"], {}).get("cat", "?")
        toks = torch.tensor(it["toks"][:n], device=dev)
        H = data.sets[si].feats(it, device=dev).float().view(n, HC, E)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            R0, Kt, Vt = m.teacher(toks, H)
        A = torch.arange(np_ - 1, n - 1 - K, device=dev)
        h_ = hist.setdefault(lang, np.zeros(K + 1))
        for s in range(0, len(A), 256):
            a = A[s:s + 256]
            R = R0[a]; own_k, own_v = [], []; d = []
            for k in range(K):
                if k > 0:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        R, kk, vv = m.roll_step(toks[a + k], R, a, k, Kt, Vt, own_k, own_v)
                    own_k.append(kk); own_v.append(vv)
                if SUB["W"] is None:
                    d.append(m.logits(m.head_mixed(R)).argmax(-1))
                else:
                    d.append(SUB["ids"][(m.head_mixed(R).to(torch.bfloat16) @ SUB["W"].t()).float().argmax(-1)])
            D = torch.stack(d, 1)
            tgt = toks[a[:, None] + torch.arange(1, K + 1, device=dev)[None]]
            eq = (D == tgt).int().cumprod(1).sum(1)
            h_ += np.bincount(eq.cpu().numpy(), minlength=K + 1)
    out = {}
    for lang, h in hist.items():
        pk = [h[k:].sum() / max(h.sum(), 1) for k in range(1, K + 1)]
        cond = [pk[0]] + [pk[k] / pk[k - 1] if pk[k - 1] else 0 for k in range(1, K)]
        out[lang] = {"cond": [round(x, 4) for x in cond], "E": [round(1 + sum(pk[:d]), 4) for d in range(1, K + 1)], "n": int(h.sum())}
    return out


def save_ckpt(path, m, opt, state, names):
    t0 = now(); tmp = path + ".tmp"
    obj = {"params": {k: m.w(k).detach().cpu() for k in names}, "opt": opt.state_dict(), "state": state,
           "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(), "py": random.getstate(), "np": np.random.get_state()}}
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return now() - t0


def export(path, m):
    torch.save({"w": {k: v.detach().cpu().clone() for k, v in m.state_out().items()}}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--meta", required=True); ap.add_argument("--init", required=True)
    ap.add_argument("--shared", default=os.path.expanduser("~/draft-train/shared"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--eval-feats", default=None); ap.add_argument("--eval-labels", default=None)
    ap.add_argument("--eval-every", type=int, default=25); ap.add_argument("--eval-seqs", type=int, default=60)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--wk", default="1,1,0.5")
    ap.add_argument("--sub", default=None, help="train/evaluate through a sub-vocab head (int32 .i32 or .npy ids)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--tok-per-update", type=int, default=16384)
    ap.add_argument("--anchor-every", type=int, default=2)
    ap.add_argument("--train-experts", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-sec", type=float, default=1e9)
    ap.add_argument("--ckpt-every-sec", type=float, default=270)
    ap.add_argument("--mem-frac", type=float, default=0.6)
    a = ap.parse_args()
    T0 = now()
    os.makedirs(a.out, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    names = list(TRAINABLE_DEFAULT) + (list(EXPERTS) if a.train_experts else [])
    W = torch.load(a.init, map_location="cpu")["w"]
    m = MTP(W, names).to(dev)
    del W
    m.set_shared(torch.load(f"{a.shared}/token_embd.pt")["w"].to(dev), torch.load(f"{a.shared}/output.pt")["w"].to(dev))
    if a.sub:
        ids = torch.from_numpy(load_ids(a.sub)).long().to(dev)
        pos = torch.full((m.head.shape[0],), -1, dtype=torch.long, device=dev); pos[ids] = torch.arange(len(ids), device=dev)
        SUB["ids"], SUB["pos"], SUB["W"] = ids, pos, m.head[ids].contiguous()
    params = [m.w(k) for k in names if k in m.names]
    n_train = sum(p.numel() for p in params)
    decay = [p for p in params if p.dim() >= 2]; nodecay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    wk = [float(x) for x in a.wk.split(",")]
    data = Data(a.feats.split(","), a.labels.split(","), a.meta, a.exclude)
    ev = None
    if a.eval_feats:
        ev = Data([a.eval_feats], a.eval_labels.split(","), a.meta)
        step_ = max(1, len(ev.seqs) // a.eval_seqs)
        ev_idx = list(range(0, len(ev.seqs), step_))[:a.eval_seqs]
    plan = []
    for ep in range(a.epochs):
        for u, idxs in enumerate(data.updates(a.seed, ep, a.tok_per_update)):
            plan.append((ep, u, idxs))
    total = len(plan); warm = max(1, round(0.05 * total))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        p = (s - warm) / max(1, total - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    state = {"step": 0, "tokens": 0, "plan_sha": hashlib.sha256(json.dumps([p[2] for p in plan]).encode()).hexdigest()[:16]}
    ck = os.path.join(a.out, "ckpt.pt"); resumed = False
    if os.path.exists(ck):
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        assert obj["state"]["plan_sha"] == state["plan_sha"], "data plan changed"
        with torch.no_grad():
            for k, v in obj["params"].items():
                m.w(k).copy_(v.to(dev))
        opt.load_state_dict(obj["opt"]); state = obj["state"]
        torch.set_rng_state(obj["rng"]["torch"]); torch.cuda.set_rng_state(obj["rng"]["cuda"])
        random.setstate(obj["rng"]["py"]); np.random.set_state(obj["rng"]["np"]); resumed = True
        del obj
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    log.write(json.dumps({"event": "start", "step": state["step"], "resumed": resumed, "n_train": n_train, "total": total,
                          "n_seqs": len(data.seqs), "args": vars(a), "t_load": round(now() - T0, 1)}) + "\n"); log.flush()
    print(f"start step={state['step']}/{total} resumed={resumed} n_train={n_train/1e6:.1f}M seqs={len(data.seqs)} load={now()-T0:.1f}s", flush=True)
    t_eval = 0.0

    def do_eval(step):
        nonlocal t_eval
        t0 = now(); m.eval(); r = walk_eval(m, ev, ev_idx, a.K, dev); m.train(); t_eval = now() - t0
        prose = [v for k, v in r.items() if k.startswith("prose")]
        d1 = float(np.mean([v["cond"][0] for v in prose])); c2 = float(np.mean([v["cond"][1] for v in prose]))
        e3 = float(np.mean([v["E"][2] for v in prose])) if a.K >= 3 else float(np.mean([v["E"][-1] for v in prose]))
        rec = {"event": "eval", "step": step, "prose_d1": round(d1, 4), "prose_c2": round(c2, 4), "prose_E3": round(e3, 4), "by_cat": r, "t_eval": round(t_eval, 1)}
        if "E3_init" not in state:
            state["E3_init"], state["d1_init"], state["best_E3"], state["best_step"] = e3, d1, e3, 0
        elif e3 > state["best_E3"]:
            state["best_E3"], state["best_step"] = e3, step
            export(os.path.join(a.out, "best.pt"), m); rec["best"] = True
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"eval step={step} prose d1={d1:.4f} c2={c2:.4f} E3={e3:.4f} {json.dumps(r)} t={t_eval:.1f}s", flush=True)

    if ev is not None and "E3_init" not in state:
        do_eval(0)
    t_ck = now(); ck_est = 15.0; step_times = []
    m.train()
    for ep, u, items in prefetch(data, plan[state["step"]:], a.seed, a.anchor_every, a.K):
        ts = now()
        for g in opt.param_groups:
            g["lr"] = lr_at(state["step"])
        Wtot = sum(float((torch.from_numpy(b["val"]).float() * torch.tensor(wk[:a.K])[None]).sum()) for b in items)
        agg = {"n": np.zeros(a.K), "top1": np.zeros(a.K), "ce": np.zeros(a.K)}
        ntok = 0
        for b in items:
            loss, st = seq_loss(m, b, a.K, wk, dev)
            (loss / max(Wtot, 1.0)).backward()
            for k in agg:
                agg[k] += st[k]
            ntok += b["ncont"]
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize()
        state["step"] += 1; state["tokens"] += ntok
        dt = now() - ts; step_times.append(dt)
        rec = {"step": state["step"], "epoch": ep, "lr": lr_at(state["step"] - 1), "ntok": ntok, "gn": round(gn, 4), "dt": round(dt, 2),
               "ce": (agg["ce"] / np.maximum(agg["n"], 1)).round(4).tolist(), "top1": (agg["top1"] / np.maximum(agg["n"], 1)).round(4).tolist(),
               "n": agg["n"].tolist(), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"step {state['step']}/{total} ce={rec['ce']} top1={rec['top1']} gn={gn:.3f} dt={dt:.1f}s tok/s={ntok/dt:.0f} peak={rec['peak_gb']}GB", flush=True)
        done = state["step"] >= total
        if ev is not None and (state["step"] % a.eval_every == 0 or done):
            do_eval(state["step"])
        est = max(step_times[-3:])
        need_stop = (now() - T0) + est + ck_est + 20 + (t_eval if ev is not None and (state["step"] + 1) % a.eval_every == 0 else 0) > a.max_sec
        if done or need_stop or now() - t_ck > a.ckpt_every_sec:
            ct = save_ckpt(ck, m, opt, state, [k for k in names if k in m.names]); ck_est = max(ck_est, ct); t_ck = now()
            log.write(json.dumps({"event": "ckpt", "step": state["step"], "t": round(ct, 1)}) + "\n"); log.flush()
            print(f"ckpt step={state['step']} {ct:.1f}s", flush=True)
        if done:
            export(os.path.join(a.out, "final.pt"), m)
            log.write(json.dumps({"event": "done", "step": state["step"]}) + "\n"); break
        if need_stop:
            log.write(json.dumps({"event": "lease_stop", "step": state["step"]}) + "\n"); break
    log.write(json.dumps({"event": "exit", "step": state["step"], "elapsed": round(now() - T0, 1)}) + "\n"); log.flush()
    print(f"exit step={state['step']} elapsed={now()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
