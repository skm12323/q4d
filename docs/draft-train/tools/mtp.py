"""PyTorch MTP block of Qwen4-35B-A3B (GGUF blk.40), written to mirror llama.cpp dd6b0fa graph_mtp
(src/models/qwen4exp.cpp) and the engine (engine/src/q4d/mtp.cpp):

  position p processes (x_p, h_{p-1})  [h_{-1} = 0], KV row written at p
  X[s]  = [rmsnorm(emb(x)) * enorm , rmsnorm(h[s]) * hnorm[s]]          (4096 per HC stream s = 0..3)
  R[s]  = eh_proj . X[s]                                               (2048)
  mixed, inj = HC_MIX(R, hc_attn);  R += QSA(mixed) * 2 sigmoid(inj)    (dense causal attention: ctx <= 2051)
  mixed, inj = HC_MIX(R, hc_ffn);   R += MoE(mixed) * 2 sigmoid(inj)
  R is the residual handed to the next draft step as its h;  head: HC_MIX(R, nextn.hc_head) -> output . mixed
Chained drafting (engine): step 0 uses the target's h_{P-1}; step k > 0 uses the previous step's R as h and the
previous draft token as x, at position P + k, attending to the MTP KV rows 0..P (catch-up with real h) plus its own
earlier draft rows.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

E = 2048
HC = 4
NH, NKV, HD = 16, 2, 256
NROT, THETA = 64, 1e7
NEXP, TOPK, FF = 256, 8, 512
EPS = 1e-6
V = 248320

TRAINABLE_DEFAULT = ("nextn.eh_proj", "nextn.enorm", "nextn.hnorm", "nextn.hc_head_down", "nextn.hc_head_up",
                     "nextn.hc_head_norm", "hc_attn_down_inject", "hc_attn_up", "hc_attn_norm", "hc_ffn_down_inject",
                     "hc_ffn_up", "hc_ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm",
                     "ffn_gate_inp", "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")
EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
UNUSED = ("indexer.k_norm", "indexer.k_proj", "indexer.q_norm", "indexer.q_proj")   # only active for ctx > 2051


def rms(x, w=None, eps=EPS):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y


def rope_neox(x, pos):
    """x [..., T, H, D]; rotates the first NROT dims (neox pairs i, i+NROT/2), base THETA. pos [T]."""
    half = NROT // 2
    inv = THETA ** (-torch.arange(0, half, device=x.device, dtype=torch.float64) * 2 / NROT)
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    cos = ang.cos().float()[:, None, :]
    sin = ang.sin().float()[:, None, :]
    xf = x.float()
    x1, x2, rest = xf[..., :half], xf[..., half:NROT], xf[..., NROT:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)


class MTP(nn.Module):
    def __init__(self, W, train_names=TRAINABLE_DEFAULT, master_dtype=torch.float32, frozen_dtype=torch.bfloat16):
        super().__init__()
        self.names = []
        for k, v in W.items():
            if k in UNUSED:
                continue
            v = v.reshape(-1) if v.dim() == 2 and v.shape[0] == 1 else v
            trainable = k in train_names
            p = nn.Parameter(v.to(master_dtype if trainable else frozen_dtype).clone(), requires_grad=trainable)
            self.register_parameter(k.replace(".", "__"), p)
            self.names.append(k)
        self.register_buffer("emb", torch.zeros(1, E), persistent=False)
        self.register_buffer("head", torch.zeros(1, E), persistent=False)

    def w(self, k):
        return getattr(self, k.replace(".", "__"))

    def set_shared(self, emb, head):
        self.emb, self.head = emb, head

    def state_out(self):
        return {k: self.w(k).detach() for k in self.names}

    # ---------------- pieces (x: [T, ...]) ----------------
    def lin(self, x, k):
        w = self.w(k)
        return x.to(torch.bfloat16) @ w.to(torch.bfloat16).t()

    def hc_mix(self, R, norm, down, up, inject=True):
        """R [T, 4, 2048] -> mixed [T, 2048], inj [T, 4] (or None)."""
        T = R.shape[0]
        xn = rms(R, self.w(norm).view(HC, E))                        # [T,4,2048] f32
        v = self.lin(xn.reshape(T, HC * E), down).float() / HC
        lo = F.silu(v[:, :256])
        inj = v[:, 256:256 + HC] if inject else None
        gate = self.lin(lo, up).float().view(T, HC, E)
        mixed = (xn * torch.sigmoid(gate)).mean(1)
        return mixed, inj

    @staticmethod
    def hc_combine(R, y, inj):
        return R + y.float()[:, None, :] * (2 * torch.sigmoid(inj))[:, :, None]

    def inp(self, tok, h):
        """tok [T] ids, h [T, 4, 2048] -> R [T, 4, 2048] f32"""
        e = rms(self.emb[tok], self.w("nextn.enorm"))                 # [T,2048]
        hn = rms(h, self.w("nextn.hnorm").view(HC, E))                 # [T,4,2048]
        X = torch.cat([e[:, None, :].expand(-1, HC, -1), hn], -1)      # [T,4,4096]
        return self.lin(X, "nextn.eh_proj").float()

    def qkv(self, x, pos):
        T = x.shape[0]
        qg = self.lin(x, "attn_q").float().view(T, NH, 2 * HD)
        q = rms(qg[..., :HD], self.w("attn_q_norm"))
        gate = qg[..., HD:]
        k = rms(self.lin(x, "attn_k").float().view(T, NKV, HD), self.w("attn_k_norm"))
        v = self.lin(x, "attn_v").float().view(T, NKV, HD)
        q, k = rope_neox(q, pos), rope_neox(k, pos)
        return q, k, v, gate

    def attn_out(self, o, gate):
        T = o.shape[0]
        o = o.reshape(T, NH, HD) * torch.sigmoid(gate)
        return self.lin(o.reshape(T, NH * HD), "attn_output").float()

    def moe(self, x):
        T = x.shape[0]
        rl = x.float() @ self.w("ffn_gate_inp").float().t()           # [T,256] f32
        p = torch.softmax(rl, -1)
        wv, ids = p.topk(TOPK, -1)
        wv = wv / wv.sum(-1, keepdim=True).clamp(min=2 ** -14)
        xb = x.to(torch.bfloat16)
        y = torch.zeros(T, E, device=x.device, dtype=torch.float32)
        flat = ids.reshape(-1)
        order = torch.argsort(flat)
        counts = torch.bincount(flat, minlength=NEXP).tolist()
        tok_of = (order // TOPK)
        wflat = wv.reshape(-1)[order]
        g_all, u_all, d_all = self.w("ffn_gate_exps"), self.w("ffn_up_exps"), self.w("ffn_down_exps")
        s = 0
        outs = []
        for e_, c in enumerate(counts):
            if c == 0:
                continue
            ti = tok_of[s:s + c]
            xe = xb[ti]
            h = F.silu(xe @ g_all[e_].to(torch.bfloat16).t()) * (xe @ u_all[e_].to(torch.bfloat16).t())
            ye = (h @ d_all[e_].to(torch.bfloat16).t()).float() * wflat[s:s + c, None]
            outs.append((ti, ye))
            s += c
        for ti, ye in outs:
            y = y.index_add(0, ti, ye)
        sh = F.silu(self.lin(x, "ffn_gate_shexp")) * self.lin(x, "ffn_up_shexp")
        sh = self.lin(sh, "ffn_down_shexp").float()
        sg = torch.sigmoid(x.float() @ self.w("ffn_gate_inp_shexp").float().reshape(-1))
        return y + sh * sg[:, None]

    def ffn_block(self, R):
        mixed, inj = self.hc_mix(R, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up")
        return self.hc_combine(R, self.moe(mixed), inj)

    def head_mixed(self, R):
        mixed, _ = self.hc_mix(R, "nextn.hc_head_norm", "nextn.hc_head_down", "nextn.hc_head_up", inject=False)
        return mixed

    def logits(self, mixed, sub=None):
        W = self.head if sub is None else self.head[sub]
        return (mixed.to(torch.bfloat16) @ W.t()).float()

    # ---------------- teacher-forced pass over a whole sequence ----------------
    def teacher(self, toks, H):
        """toks [n], H [n, 4, 2048] (target h_nextn rows). Position j sees (x_j, h_{j-1}).
        Returns R [n,4,2048] (step-0 residual at every position), K, V [n,2,256] (MTP KV rows)."""
        n = toks.shape[0]
        hin = torch.cat([torch.zeros_like(H[:1]), H[:-1]], 0)
        pos = torch.arange(n, device=toks.device)
        R = self.inp(toks, hin)
        mixed, inj = self.hc_mix(R, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up")
        q, k, v, gate = self.qkv(mixed, pos)
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None].to(torch.bfloat16),
                                           k.repeat_interleave(NH // NKV, 1).transpose(0, 1)[None].to(torch.bfloat16),
                                           v.repeat_interleave(NH // NKV, 1).transpose(0, 1)[None].to(torch.bfloat16),
                                           is_causal=True, scale=1.0 / math.sqrt(HD))[0].transpose(0, 1)
        R = self.hc_combine(R, self.attn_out(o.float(), gate), inj)
        R = self.ffn_block(R)
        return R, k, v

    # ---------------- one chained draft step for a batch of anchors ----------------
    def roll_step(self, tok, h, anchors, step, Kt, Vt, own_k, own_v):
        """tok [A] input ids, h [A,4,2048] previous residual, position = anchors + step.
        Attends to teacher rows 0..anchor (Kt/Vt [n,2,256]) and to own earlier draft rows own_k/own_v
        (lists of [A,2,256], positions anchor+1..anchor+step-1) and itself. Returns R, k, v."""
        A = tok.shape[0]
        pos = anchors + step
        R = self.inp(tok, h)
        mixed, inj = self.hc_mix(R, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up")
        q, k, v, gate = self.qkv(mixed, pos)                           # q [A,16,256], k/v [A,2,256]
        n = Kt.shape[0]
        g = NH // NKV
        qh = q.view(A, NKV, g, HD)
        st = torch.einsum("akgd,nkd->akgn", qh.to(torch.bfloat16), Kt.to(torch.bfloat16)).float() / math.sqrt(HD)
        cmask = torch.arange(n, device=tok.device)[None, :] <= anchors[:, None]          # [A,n]
        st = st.masked_fill(~cmask[:, None, None, :], float("-inf"))
        ok = torch.stack(own_k + [k], 1)                               # [A,s,2,256]
        ov = torch.stack(own_v + [v], 1)
        so = torch.einsum("akgd,askd->akgs", qh, ok.float()) / math.sqrt(HD)
        p = torch.softmax(torch.cat([st, so], -1), -1)
        o = torch.einsum("akgn,nkd->akgd", p[..., :n].to(torch.bfloat16), Vt.to(torch.bfloat16)).float() + \
            torch.einsum("akgs,askd->akgd", p[..., n:], ov.float())
        R = self.hc_combine(R, self.attn_out(o.reshape(A, NH, HD), gate), inj)
        R = self.ffn_block(R)
        return R, k, v


def load_mtp(path, device="cuda", train_names=TRAINABLE_DEFAULT):
    obj = torch.load(path, map_location="cpu")
    W = obj["w"] if "w" in obj else obj
    return MTP(W, train_names).to(device)
