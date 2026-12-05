#!/usr/bin/env python3
"""DFlash2 fine-tuning on exported Q4 target features (P0 small trial).

Data: feat_export dirs (index.jsonl with toks/np/mis/amax_mis + BF16 shards) and a meta jsonl (id -> cat/lang/sampling).
Per sequence: anchors a in [np-1, n-2], each kept with prob 1/4 (re-drawn per epoch, seeded); block = [toks[a], MASK x 7],
context = feature rows < a. Labels = teacher top-1 under the real prefix (prefill argmax); within a block supervision runs
up to and including the first position where the teacher top-1 differs from the sequence token, deeper positions masked.
Loss = sum_i w_i * (CE over the 32K sub-vocab head + CE of the selector over top-16 candidates (+gold) given the gold
predecessor) / sum w, w = 1.0 (i<=3), 0.5 (i>=4). Out-of-sub-vocab labels are masked (coverage logged).
Updates accumulate ~16384 continuation tokens. AdamW FP32 master weights, BF16 autocast.
Lock-lease aware: --max-sec stops at an update boundary, saves a full resumable checkpoint and exits.
"""
import argparse, json, math, os, random, sys, time, threading, queue, hashlib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dflash2 import DFlash2, MASK_ID, BLOCK, TOPK, rms, rope, N_HEAD, N_KV, HD, SWA
from featdata import FeatSet

DEVT = "cuda"
W_POS = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5])


def peak_gb():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEVT == "cuda" else 0.0


def now():
    return time.time()


# ------------------------------------------------------------------ model forward for training (flattened attention)
def block_forward_flat(m, kvs, toks, anchors, n_ctx, n=BLOCK - 1):
    B = anchors.shape[0]
    T = n + 1
    dev = anchors.device
    bt = torch.full((B, T), MASK_ID, dtype=torch.long, device=dev)
    bt[:, 0] = toks[anchors]
    h = m.embed[bt].float()
    bpos = (anchors[:, None] + torch.arange(T, device=dev)[None]).reshape(-1)        # [BT]
    cpos = torch.arange(n_ctx, device=dev)
    qa = anchors.repeat_interleave(T)                                                 # anchor of each query row
    m_ctx = (cpos[None, :] < qa[:, None]) & ((bpos[:, None] - cpos[None, :]) < SWA)  # [BT, N]
    bid = torch.arange(B, device=dev).repeat_interleave(T)
    ii = torch.arange(T, device=dev).repeat(B)
    m_blk = (bid[:, None] == bid[None, :]) & (ii[None, :] <= ii[:, None])            # [BT, BT]
    mask = torch.cat([m_ctx, m_blk], dim=1)[None, None]                               # [1,1,BT,N+BT]
    for li, L in enumerate(m.layers):
        kc, vc = kvs[li]
        xn = rms(h, L.input_layernorm).view(B, T, -1)
        adyn = L.attn_conv_proj(xn)
        xn = m.conv(xn, adyn, L.attn_conv_base, 0).reshape(B * T, -1)
        q = rope(rms(L.q_proj(xn).view(B * T, N_HEAD, HD), L.q_norm), bpos)
        k = rope(rms(L.k_proj(xn).view(B * T, N_KV, HD), L.k_norm), bpos)
        v = L.v_proj(xn).view(B * T, N_KV, HD)
        K = torch.cat([kc.to(k.dtype), k], 0).transpose(0, 1)[None]                   # [1,2,N+BT,128]
        V = torch.cat([vc.to(v.dtype), v], 0).transpose(0, 1)[None]
        Q = q.transpose(0, 1)[None]                                                   # [1,16,BT,128]
        o = F.scaled_dot_product_attention(Q, K.repeat_interleave(N_HEAD // N_KV, 1), V.repeat_interleave(N_HEAD // N_KV, 1),
                                           attn_mask=mask, scale=1.0 / math.sqrt(HD))
        o = o[0].transpose(0, 1).reshape(B, T, N_HEAD * HD)
        out = m.conv(L.o_proj(o), adyn, L.attn_conv_base, 1)
        ffn_inp = out + h.view(B, T, -1)
        xm = rms(ffn_inp, L.post_attention_layernorm)
        fdyn = L.mlp_conv_proj(xm)
        xm = m.conv(xm, fdyn, L.mlp_conv_base, 0)
        f = L.down_proj(F.silu(L.gate_proj(xm)) * L.up_proj(xm))
        f = m.conv(f, fdyn, L.mlp_conv_base, 1)
        h = (f + ffn_inp).reshape(B * T, -1)
    return rms(h, m.norm).view(B, T, -1)


# ------------------------------------------------------------------ data
class Data:
    def __init__(self, feat_dirs, meta_path, sub_ids):
        self.sets = [FeatSet(d) for d in feat_dirs]
        meta = {}
        for l in open(meta_path, encoding="utf-8"):
            d = json.loads(l)
            meta[d["id"]] = d
        self.seqs = []
        for si, fs in enumerate(self.sets):
            for it in fs.items:
                md = meta.get(it["id"], {})
                self.seqs.append((si, it, md))
        self.sub_pos = torch.full((248320,), -1, dtype=torch.long)
        self.sub_pos[sub_ids] = torch.arange(len(sub_ids))
        self.ncont = [it["n"] - it["np"] for _, it, _ in self.seqs]

    def labels(self, it):
        """teacher top-1 per position (prefill argmax), and agree flag (teacher == sequence token)."""
        toks = np.asarray(it["toks"], dtype=np.int64)
        amax = toks.copy()
        if it.get("mis"):
            amax[np.asarray(it["mis"])] = np.asarray(it["amax_mis"])
        return toks, amax, amax == toks

    def epoch_order(self, seed, epoch):
        rng = random.Random(seed * 1000 + epoch)
        order = list(range(len(self.seqs)))
        rng.shuffle(order)
        return order

    def updates(self, order, tok_per_update):
        ups, cur, acc = [], [], 0
        for i in order:
            cur.append(i); acc += self.ncont[i]
            if acc >= tok_per_update:
                ups.append(cur); cur, acc = [], 0
        if cur:
            ups.append(cur)
        return ups

    def build(self, idx, seed, epoch, anchor_every=4):
        si, it, md = self.seqs[idx]
        toks, amax, agree = self.labels(it)
        n, np_ = it["n"], it["np"]
        rng = np.random.default_rng(hash((seed, epoch, idx)) & 0xFFFFFFFF)
        A = np.arange(np_ - 1, n - 1)
        keep = rng.random(len(A)) < 1.0 / anchor_every
        if keep.sum() == 0:
            keep[rng.integers(len(A))] = True
        A = A[keep]
        lab = np.zeros((len(A), BLOCK - 1), dtype=np.int64)
        valid = np.zeros((len(A), BLOCK - 1), dtype=bool)
        prev = np.zeros((len(A), BLOCK - 1), dtype=np.int64)
        for j, a in enumerate(A):
            p_tok = toks[a]
            for i in range(1, BLOCK):
                pos = a + i
                if pos > n - 1:
                    break
                lab[j, i - 1] = amax[pos]
                prev[j, i - 1] = p_tok
                valid[j, i - 1] = True
                if not agree[pos]:
                    break                       # supervise the divergence position with the teacher label, mask deeper
                p_tok = toks[pos]
        return {"idx": idx, "si": si, "it": it, "md": md, "toks": toks, "A": A, "lab": lab, "valid": valid, "prev": prev}


def prefetch(data, plan, seed, depth=2):
    """plan: list of (epoch, update_no, [seq idx]) ; yields (epoch, upd, batch list) with features loaded (pinned)."""
    q = queue.Queue(maxsize=depth)

    def work():
        for ep, u, idxs in plan:
            items = []
            for i in idxs:
                b = data.build(i, seed, ep)
                fs = data.sets[b["si"]]
                a = fs.mm(b["it"]["shard"])[b["it"]["off"]: b["it"]["off"] + b["it"]["n"]]
                b["feats"] = torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16).reshape(b["it"]["n"], -1)
                if torch.cuda.is_available():
                    b["feats"] = b["feats"].pin_memory()
                items.append(b)
            q.put((ep, u, items))
        q.put(None)
    th = threading.Thread(target=work, daemon=True)
    th.start()
    while True:
        x = q.get()
        if x is None:
            return
        yield x


# ------------------------------------------------------------------ loss
def seq_loss(m, b, sub_pos, sub_ids, dev, sel_w=1.0, sel_mode="inject"):
    toks = torch.from_numpy(b["toks"]).to(dev)
    n = b["it"]["n"]
    feats = b["feats"].to(dev, non_blocking=True)
    A = torch.from_numpy(b["A"]).to(dev)
    with torch.autocast(DEVT, dtype=torch.bfloat16):
        kvs = m.ctx_kv(feats, torch.arange(n, device=dev))
        hf = block_forward_flat(m, kvs, toks, A, n)                     # [B, 8, E]
    h = hf[:, 1:].float()                                              # [B, 7, E]
    lab = torch.from_numpy(b["lab"]).to(dev)
    valid = torch.from_numpy(b["valid"]).to(dev)
    prev = torch.from_numpy(b["prev"]).to(dev)
    lsub = sub_pos.to(dev)[lab]                                        # -1 if not in sub-vocab
    insub = valid & (lsub >= 0)
    w = W_POS.to(dev)[None, :].expand_as(lab) * insub
    Wsub = m.head_sub                                                  # [32K, E] bf16
    with torch.autocast(DEVT, dtype=torch.bfloat16):
        logits = (h.to(torch.bfloat16) @ Wsub.t()).float()             # [B,7,32K]
    tgt = lsub.clamp(min=0)
    ce = F.cross_entropy(logits.view(-1, logits.shape[-1]), tgt.view(-1), reduction="none").view_as(lab)
    # selector: top-16 candidates (+gold), score = unary + <succ[c], pred[prev] * gate>
    with torch.no_grad():
        ci = logits.topk(TOPK, dim=-1).indices                         # [B,7,16] sub positions
        has = (ci == tgt[..., None]).any(-1)
        ci[..., -1] = torch.where(has, ci[..., -1], tgt)
        gpos = (ci == tgt[..., None]).float().argmax(-1)               # gold slot
    unary = logits.gather(-1, ci)                                      # [B,7,16]
    cand = sub_ids.to(dev)[ci]                                         # global ids
    with torch.autocast(DEVT, dtype=torch.bfloat16):
        gate = m.sel_hidden(hf[:, 1:])                                 # [B,7,R]
    pe = m.sel_pred[prev].float() * gate.float()                       # [B,7,R]
    succ = m.sel_succ[cand].float()                                    # [B,7,16,R]
    sc = unary + torch.einsum("bikr,bir->bik", succ, pe)
    sce = F.cross_entropy(sc.view(-1, TOPK), gpos.view(-1), reduction="none").view_as(lab)
    # sel_mode "inject" (P0 runs A-D): gold forced into slot 16 when outside the head top-16, selector trained on it.
    # "mask": selector CE only where the gold is a real top-16 candidate (what the inference walk can pick); P0 found
    # that "inject" lowers selector CE and raises teacher-forced selector top-1 while the greedy walk gets worse.
    ws = w * has if sel_mode == "mask" else w
    lsum = (w * ce + sel_w * ws * sce).sum()
    with torch.no_grad():
        top1 = logits.argmax(-1) == tgt
        stats = {"wsum": w.sum().item(), "ce": (w * ce).sum().item(), "sce": (ws * sce).sum().item(), "has": (has & insub).sum(0).cpu().numpy(),
                 "n_valid": valid.sum(0).cpu().numpy(), "n_insub": insub.sum(0).cpu().numpy(),
                 "top1": (top1 & insub).sum(0).cpu().numpy(),
                 "seltop1": ((sc.argmax(-1) == gpos) & insub).sum(0).cpu().numpy(), "blocks": len(b["A"])}
    return lsum, stats


# ------------------------------------------------------------------ periodic dev eval (greedy walk, all anchors)
@torch.no_grad()
def walk_eval(m, data, dev, nmax=BLOCK - 1):
    """chain-free acceptance: for every anchor with 7 full positions, leading matches of the selector walk with the
    sequence; returns a1, E3, E4, E7 per language and overall (E_k = 1 + sum_{j<=k} P(acc>=j))."""
    hist = {}
    for si, it, md in data.seqs:
        fs = data.sets[si]
        lang = md.get("lang", "?")
        n = it["n"]
        toks = torch.tensor(it["toks"], device=dev)
        feats = fs.feats(it, device=dev)
        with torch.autocast(DEVT, dtype=torch.bfloat16):
            kvs = m.ctx_kv(feats, torch.arange(n, device=dev))
        A = torch.arange(it["np"] - 1, n - 1 - nmax, device=dev)
        h_ = hist.setdefault(lang, np.zeros(nmax + 1))
        for s in range(0, len(A), 256):
            aa = A[s:s + 256]
            with torch.autocast(DEVT, dtype=torch.bfloat16):
                hf = block_forward_flat(m, kvs, toks, aa, n)
                d = m.draft_greedy(hf, toks[aa], sub=True)
            tgt = toks[aa[:, None] + torch.arange(1, nmax + 1, device=dev)[None]]
            eq = (d == tgt).int().cumprod(1).sum(1)
            h_ += np.bincount(eq.cpu().numpy(), minlength=nmax + 1)

    def summ(h):
        pk = [h[k:].sum() / max(h.sum(), 1) for k in range(1, nmax + 1)]
        return {"a1": round(pk[0], 4), "E3": round(1 + sum(pk[:3]), 4), "E4": round(1 + sum(pk[:4]), 4), "E7": round(1 + sum(pk), 4)}
    out = {k: summ(v) for k, v in hist.items()}
    langs = [k for k in out if k in ("zh", "en")]
    res = {"E3": round(float(np.mean([out[k]["E3"] for k in langs])) if langs else summ(sum(hist.values()))["E3"], 4),
           "E4": round(float(np.mean([out[k]["E4"] for k in langs])) if langs else summ(sum(hist.values()))["E4"], 4)}
    res["by_lang"] = out
    return res


# ------------------------------------------------------------------ checkpoint
def save_ckpt(path, m, opt, state, train_names):
    t0 = now()
    tmp = path + ".tmp"
    sd = {k: v.detach().cpu() for k, v in m.named_parameters() if k in train_names}
    obj = {"params": sd, "opt": opt.state_dict(), "state": state,
           "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None, "py": random.getstate(), "np": np.random.get_state()}}
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    # verify readable
    chk = torch.load(path, map_location="cpu", weights_only=False)
    assert chk["state"]["step"] == state["step"]
    del chk
    return now() - t0, os.path.getsize(path)


def export_weights(path, m):
    """full draft weights in local naming (safetensors) for replay / conversion."""
    from safetensors.torch import save_file
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in m.state_dict().items()}
    save_file(sd, path)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True, help="comma list of feat dirs")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--init", default=os.path.expanduser("~/models/draft/Qwen4-35B-A3B-Dflash2/model.safetensors"))
    ap.add_argument("--shared", default=os.path.expanduser("~/draft-train/shared"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["proj", "joint", "all"], default="joint", help="all = joint + selector codebooks (395M)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--tok-per-update", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--sel-w", type=float, default=1.0)
    ap.add_argument("--sel-mode", choices=["inject", "mask"], default="mask", help="P0 runs A-E used inject; P1 default mask")
    ap.add_argument("--eval-feats", default="", help="dev feat dir for periodic walk-E eval (keep best.safetensors)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-max-seqs", type=int, default=80)
    ap.add_argument("--w-pos", default="1,1,1,0.5,0.5,0.5,0.5", help="CE weights of draft positions 1..7")
    ap.add_argument("--mem-frac", type=float, default=0.6, help="cap of the CUDA caching allocator (fraction of the card)")
    ap.add_argument("--max-sec", type=float, default=1e9, help="lease budget incl. load/save; stop at an update boundary")
    ap.add_argument("--ckpt-every-sec", type=float, default=270)
    ap.add_argument("--stop-after-steps", type=int, default=-1, help="simulate an interruption after N updates (no final save)")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-seqs", type=int, default=0)
    a = ap.parse_args()
    T_START = now()
    os.makedirs(a.out, exist_ok=True)
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    global DEVT
    dev = a.device
    DEVT = "cuda" if dev.startswith("cuda") else "cpu"
    global W_POS
    W_POS = torch.tensor([float(x) for x in a.w_pos.split(",")])
    if DEVT == "cuda" and a.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    sub_ids = torch.from_numpy(np.load(a.sub)).long()
    data = Data(a.feats.split(","), a.meta, sub_ids)
    if a.limit_seqs:
        data.seqs = data.seqs[:a.limit_seqs]; data.ncont = data.ncont[:a.limit_seqs]

    m = DFlash2()
    m.load_hf(a.init)
    if a.mode == "proj":
        train_names = {"fc.weight", "hidden_norm"}
    elif a.mode == "all":
        train_names = {k for k, _ in m.named_parameters()}
    else:
        train_names = {k for k, _ in m.named_parameters() if k not in ("sel_pred", "sel_succ")}
    for k, p in m.named_parameters():
        p.requires_grad_(k in train_names)
    m = m.to(dev)
    for k, p in m.named_parameters():                       # frozen params in bf16, trainable fp32 masters
        if k not in train_names:
            p.data = p.data.to(torch.bfloat16)
    emb = torch.load(f"{a.shared}/token_embd.pt")["w"].to(dev)
    head = torch.load(f"{a.shared}/output.pt")["w"].to(dev)
    m.set_shared(emb, head, sub_ids.to(dev))
    m.head_sub = head[sub_ids.to(dev)].contiguous()
    n_train = sum(p.numel() for k, p in m.named_parameters() if k in train_names)
    params = [p for k, p in m.named_parameters() if k in train_names]
    decay = [p for p in params if p.dim() >= 2]
    nodecay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)

    # full plan (all epochs), deterministic
    plan = []
    for ep in range(a.epochs):
        for u, idxs in enumerate(data.updates(data.epoch_order(a.seed, ep), a.tok_per_update)):
            plan.append((ep, u, idxs))
    total = len(plan)
    warm = max(1, round(0.05 * total))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        p = (s - warm) / max(1, total - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    state = {"step": 0, "tokens": 0, "mode": a.mode, "lr": a.lr, "seed": a.seed, "total_steps": total,
             "plan_sha": hashlib.sha256(json.dumps([p[2] for p in plan]).encode()).hexdigest()[:16]}
    ck = os.path.join(a.out, "ckpt.pt")
    resumed = False
    if os.path.exists(ck):
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        assert obj["state"]["plan_sha"] == state["plan_sha"], "data plan changed"
        with torch.no_grad():
            for k, p in m.named_parameters():
                if k in obj["params"]:
                    p.copy_(obj["params"][k].to(p.device))
        opt.load_state_dict(obj["opt"])
        state = obj["state"]
        torch.set_rng_state(obj["rng"]["torch"])
        if obj["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(obj["rng"]["cuda"])
        random.setstate(obj["rng"]["py"]); np.random.set_state(obj["rng"]["np"])
        resumed = True
        del obj
    t_load = now() - T_START
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    log.write(json.dumps({"event": "start", "resumed": resumed, "step": state["step"], "t_load": round(t_load, 2),
                          "n_train_params": n_train, "total_steps": total, "args": vars(a)}) + "\n"); log.flush()
    print(f"start step={state['step']}/{total} resumed={resumed} n_train={n_train/1e6:.1f}M load={t_load:.1f}s", flush=True)

    evdata = Data([a.eval_feats], a.meta, sub_ids) if a.eval_feats else None
    if evdata is not None:
        sel = list(range(0, len(evdata.seqs), max(1, len(evdata.seqs) // a.eval_max_seqs)))[: a.eval_max_seqs]
        evdata.seqs = [evdata.seqs[i] for i in sel]
    t_eval_est = 0.0

    def do_eval():
        t0 = now()
        m.eval()
        r = walk_eval(m, evdata, dev)
        m.train()
        r["t_eval"] = round(now() - t0, 1)
        return r

    if evdata is not None and "best_E3" not in state:
        r0 = do_eval(); t_eval_est = r0["t_eval"]
        state["best_E3"], state["best_step"], state["E3_init"] = r0["E3"], 0, r0["E3"]
        log.write(json.dumps({"event": "eval", "step": 0, **r0}) + "\n"); log.flush()
        print(f"eval step=0 {r0}", flush=True)
    t_last_ck = now()
    step_times = []
    ck_time_est = 15.0
    ck_count = 0
    if DEVT == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep, u, items in prefetch(data, plan[state["step"]:], a.seed):
        ts = now()
        for g in opt.param_groups:
            g["lr"] = lr_at(state["step"])
        # exact normalization: total weight of this update known from labels
        Wtot = 0.0
        for b in items:
            lsub = data.sub_pos[torch.from_numpy(b["lab"])]
            Wtot += float((W_POS[None, :] * (torch.from_numpy(b["valid"]) & (lsub >= 0))).sum())
        agg = {"ce": 0.0, "sce": 0.0, "wsum": 0.0, "blocks": 0, "n_valid": 0, "n_insub": 0, "top1": 0, "seltop1": 0, "has": 0}
        ntok = 0
        for b in items:
            lsum, st = seq_loss(m, b, data.sub_pos, sub_ids, dev, a.sel_w, a.sel_mode)
            (lsum / Wtot).backward()
            for k in agg:
                agg[k] = agg[k] + st[k]
            ntok += b["it"]["n"] - b["it"]["np"]
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if DEVT == "cuda":
            torch.cuda.synchronize()
        state["step"] += 1
        state["tokens"] += ntok
        dt = now() - ts
        step_times.append(dt)
        rec = {"step": state["step"], "epoch": ep, "upd": u, "tokens": state["tokens"], "ntok": ntok, "lr": lr_at(state["step"] - 1),
               "loss": (agg["ce"] + a.sel_w * agg["sce"]) / max(agg["wsum"], 1e-9), "ce": agg["ce"] / max(agg["wsum"], 1e-9),
               "sce": agg["sce"] / max(agg["wsum"], 1e-9), "gn": gn, "blocks": agg["blocks"],
               "top1_pos": (agg["top1"] / np.maximum(agg["n_insub"], 1)).round(4).tolist(),
               "seltop1_pos": (agg["seltop1"] / np.maximum(agg["n_insub"], 1)).round(4).tolist(),
               "gold_in_top16_pos": (agg["has"] / np.maximum(agg["n_insub"], 1)).round(4).tolist(),
               "cover_pos": (agg["n_insub"] / np.maximum(agg["n_valid"], 1)).round(4).tolist(),
               "dt": round(dt, 3), "tok_s": round(ntok / dt, 1), "peak_gb": peak_gb(),
               "seqs": [b["idx"] for b in items]}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"step {state['step']}/{total} ep{ep} loss={rec['loss']:.4f} ce={rec['ce']:.4f} sce={rec['sce']:.4f} "
              f"top1={rec['top1_pos'][:3]} gn={gn:.3f} dt={dt:.1f}s tok/s={rec['tok_s']} peak={rec['peak_gb']}GB", flush=True)
        if a.stop_after_steps > 0 and state["step"] >= a.stop_after_steps:
            print("simulated interruption (no save)", flush=True)
            log.write(json.dumps({"event": "killed", "step": state["step"]}) + "\n"); log.flush()
            os._exit(3)
        done = state["step"] >= total
        el = now() - T_START
        est = max(step_times[-3:]) if step_times else 60
        if evdata is not None and (state["step"] % a.eval_every == 0 or done):
            r = do_eval(); t_eval_est = max(t_eval_est, r["t_eval"])
            better = r["E3"] > state["best_E3"]
            if better:
                state["best_E3"], state["best_step"] = r["E3"], state["step"]
                export_weights(os.path.join(a.out, "best.safetensors"), m)
            log.write(json.dumps({"event": "eval", "step": state["step"], "best": better, **r}) + "\n"); log.flush()
            print(f"eval step={state['step']} {r} best={better}", flush=True)
        el = now() - T_START
        need_stop = el + est + ck_time_est + 20 + (t_eval_est if evdata is not None and (state["step"] + 1) % a.eval_every == 0 else 0) > a.max_sec
        if done or need_stop or (now() - t_last_ck) > a.ckpt_every_sec:
            ckt, cks = save_ckpt(ck, m, opt, state, train_names)
            ck_time_est = max(ck_time_est, ckt)
            ck_count += 1
            t_last_ck = now()
            log.write(json.dumps({"event": "ckpt", "step": state["step"], "t_save": round(ckt, 2), "bytes": cks}) + "\n"); log.flush()
            print(f"ckpt step={state['step']} {cks/2**30:.2f}GB {ckt:.1f}s", flush=True)
        if done:
            t0 = now()
            export_weights(os.path.join(a.out, "final.safetensors"), m)
            log.write(json.dumps({"event": "done", "step": state["step"], "t_export": round(now() - t0, 2)}) + "\n")
            break
        if need_stop:
            log.write(json.dumps({"event": "lease_stop", "step": state["step"], "elapsed": round(now() - T_START, 1)}) + "\n")
            break
    log.write(json.dumps({"event": "exit", "step": state["step"], "elapsed": round(now() - T_START, 1),
                          "peak_gb": peak_gb()}) + "\n"); log.flush()
    print(f"exit step={state['step']} elapsed={now()-T_START:.1f}s", flush=True)


if __name__ == "__main__":
    main()
