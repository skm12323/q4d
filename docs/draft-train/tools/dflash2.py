"""PyTorch DFlash2 draft (RadixArk/Qwen4-35B-A3B-Dflash2), written to mirror llama.cpp dd6b0fa
(src/models/dflash.cpp + dflash2.cpp + common/speculative.cpp DFlash2 greedy lattice walk).

Layout conventions (validated against llama.cpp drafts, see P0 anchor check):
  * context features: 5 taps x 2048 in target_layer_ids order -> fc -> RMSNorm(hidden_norm) -> per-layer K/V
  * block: [anchor, MASK x n] at positions a..a+n; block index i (>=1) predicts the token at position a+i
  * context visible to a block anchored at a: feature rows at positions < a (sliding window 2048)
  * attention: causal (dflash.attention.causal = true), GQA 16/2, neox RoPE theta 1e7 over 128 dims
  * DFlash2 conv (k=2, group 16): weight[t,tap,c] = dyn[t,side,tap,c//16] + base[side,tap,c],
    out[t] = sum_tap weight[t,tap] * x[t-tap] inside the block (zero left padding)
  * selector: score(k | pred) = logit(c_k) + <succ[c_k], pred_emb[pred] * (W_h @ h_final)>, greedy walk
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

MASK_ID = 248077
N_EMBD = 2048
N_HEAD = 16
N_KV = 2
HD = 128
N_LAYER = 5
BLOCK = 8
TOPK = 16
RANK = 256
GROUP = 16
KERNEL = 2
THETA = 1e7
EPS = 1e-6
SWA = 2048
N_TAPS = 5


def rms(x, w, eps=EPS):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def rope(x, pos):
    """x [..., T, H, HD], pos [T] (int64) -> neox rotation."""
    half = HD // 2
    inv = THETA ** (-torch.arange(0, half, device=x.device, dtype=torch.float64) * 2 / HD)
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    cos = ang.cos().float()[:, None, :]
    sin = ang.sin().float()[:, None, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


class DFlash2(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(N_TAPS * N_EMBD, N_EMBD, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(N_EMBD))
        self.layers = nn.ModuleList()
        for _ in range(N_LAYER):
            L = nn.Module()
            L.input_layernorm = nn.Parameter(torch.ones(N_EMBD))
            L.post_attention_layernorm = nn.Parameter(torch.ones(N_EMBD))
            L.q_proj = nn.Linear(N_EMBD, N_HEAD * HD, bias=False)
            L.k_proj = nn.Linear(N_EMBD, N_KV * HD, bias=False)
            L.v_proj = nn.Linear(N_EMBD, N_KV * HD, bias=False)
            L.o_proj = nn.Linear(N_HEAD * HD, N_EMBD, bias=False)
            L.q_norm = nn.Parameter(torch.ones(HD))
            L.k_norm = nn.Parameter(torch.ones(HD))
            L.gate_proj = nn.Linear(N_EMBD, 6144, bias=False)
            L.up_proj = nn.Linear(N_EMBD, 6144, bias=False)
            L.down_proj = nn.Linear(6144, N_EMBD, bias=False)
            L.attn_conv_base = nn.Parameter(torch.zeros(2, KERNEL, N_EMBD))
            L.attn_conv_proj = nn.Linear(N_EMBD, 2 * KERNEL * (N_EMBD // GROUP), bias=False)
            L.mlp_conv_base = nn.Parameter(torch.zeros(2, KERNEL, N_EMBD))
            L.mlp_conv_proj = nn.Linear(N_EMBD, 2 * KERNEL * (N_EMBD // GROUP), bias=False)
            self.layers.append(L)
        self.norm = nn.Parameter(torch.ones(N_EMBD))
        self.sel_hidden = nn.Linear(N_EMBD, RANK, bias=False)
        self.sel_pred = nn.Parameter(torch.zeros(1, RANK))   # replaced on load, [vocab, rank]
        self.sel_succ = nn.Parameter(torch.zeros(1, RANK))
        # frozen shared target tensors (buffers): token embedding and LM head (dequantized from the Q4 GGUF)
        self.register_buffer("embed", torch.zeros(1, N_EMBD), persistent=False)
        self.register_buffer("head", torch.zeros(1, N_EMBD), persistent=False)
        self.register_buffer("sub_ids", torch.zeros(0, dtype=torch.long), persistent=False)

    # ---- weights ----
    HF_MAP = {
        "fc.weight": "fc.weight", "hidden_norm.weight": "hidden_norm", "norm.weight": "norm",
        "candidate_selector.hidden_projection.weight": "sel_hidden.weight",
        "candidate_selector.predecessor_codebook": "sel_pred",
        "candidate_selector.successor_codebook": "sel_succ",
    }
    HF_LAYER = {
        "input_layernorm.weight": "input_layernorm", "post_attention_layernorm.weight": "post_attention_layernorm",
        "self_attn.q_proj.weight": "q_proj.weight", "self_attn.k_proj.weight": "k_proj.weight",
        "self_attn.v_proj.weight": "v_proj.weight", "self_attn.o_proj.weight": "o_proj.weight",
        "self_attn.q_norm.weight": "q_norm", "self_attn.k_norm.weight": "k_norm",
        "mlp.gate_proj.weight": "gate_proj.weight", "mlp.up_proj.weight": "up_proj.weight",
        "mlp.down_proj.weight": "down_proj.weight",
        "attention_conv.base_kernel": "attn_conv_base", "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
        "mlp_conv.base_kernel": "mlp_conv_base", "mlp_conv.kernel_projection.weight": "mlp_conv_proj.weight",
    }

    def hf_to_local(self, k):
        if k in self.HF_MAP:
            return self.HF_MAP[k]
        p = k.split(".")
        assert p[0] == "layers", k
        return f"layers.{p[1]}." + self.HF_LAYER[".".join(p[2:])]

    def local_to_hf(self):
        inv = {v: k for k, v in self.HF_MAP.items()}
        out = {}
        for name in self.state_dict().keys():
            if name in inv:
                out[name] = inv[name]
            elif name.startswith("layers."):
                p = name.split(".")
                rest = ".".join(p[2:])
                hf = {v: k for k, v in self.HF_LAYER.items()}[rest]
                out[name] = f"layers.{p[1]}.{hf}"
        return out

    def load_hf(self, path):
        sd = load_file(path)
        if "sel_pred" in sd or any(k.startswith("layers.0.q_proj") for k in sd):
            local = sd                       # our own checkpoint format
        else:
            local = {self.hf_to_local(k): v for k, v in sd.items()}
        self.sel_pred = nn.Parameter(torch.empty_like(local["sel_pred"]))
        self.sel_succ = nn.Parameter(torch.empty_like(local["sel_succ"]))
        self.load_state_dict(local, strict=True)
        return self

    def hf_state_dict(self):
        m = self.local_to_hf()
        return {m[k]: v.detach().to(torch.bfloat16).contiguous() for k, v in self.state_dict().items()}

    def set_shared(self, embed, head, sub_ids=None):
        self.embed = embed
        self.head = head
        if sub_ids is not None:
            self.sub_ids = sub_ids

    # ---- forward pieces ----
    def ctx_kv(self, feats, pos):
        """feats [N, 5*2048] (bf16), pos [N] -> per-layer (K [N,2,128] roped, V [N,2,128])."""
        g = rms(self.fc(feats), self.hidden_norm)
        kvs = []
        for L in self.layers:
            k = rms(L.k_proj(g).view(-1, N_KV, HD), L.k_norm)
            k = rope(k, pos)
            v = L.v_proj(g).view(-1, N_KV, HD)
            kvs.append((k, v))
        return kvs

    @staticmethod
    def conv(x, dyn, base, side):
        """x [B, T, E], dyn [B, T, 512], base [2, KERNEL, E] -> [B, T, E]"""
        B, T, E = x.shape
        d = dyn.view(B, T, 2, KERNEL, E // GROUP)[:, :, side]            # [B,T,K,G]
        w = d.repeat_interleave(GROUP, dim=-1) + base[side].to(d.dtype)  # [B,T,K,E]
        out = w[:, :, 0] * x
        for tap in range(1, min(KERNEL, T)):
            prev = F.pad(x[:, :T - tap], (0, 0, tap, 0))
            out = out + w[:, :, tap] * prev
        return out

    def block_forward(self, kvs, anchor_tok, anchor_pos, n_ctx_pos, n=BLOCK - 1):
        """kvs: context K/V for positions 0..n_ctx_pos-1 (rows indexed by position).
        anchor_tok [B], anchor_pos [B] (block b sees context rows < anchor_pos[b]).
        Returns final normed hidden [B, n+1, E]."""
        B = anchor_tok.shape[0]
        T = n + 1
        dev = anchor_tok.device
        toks = torch.full((B, T), MASK_ID, dtype=torch.long, device=dev)
        toks[:, 0] = anchor_tok
        h = self.embed[toks].to(self.fc.weight.dtype)                     # [B,T,E]
        bpos = anchor_pos[:, None] + torch.arange(T, device=dev)[None, :]  # [B,T]
        # mask: queries (b,i) over keys [ctx 0..N-1] + [block (b',j)]
        N = n_ctx_pos
        cpos = torch.arange(N, device=dev)
        m_ctx = (cpos[None, None, :] < anchor_pos[:, None, None]) & ((bpos[:, :, None] - cpos[None, None, :]) < SWA)
        m_ctx = m_ctx.expand(B, T, N)
        ii = torch.arange(T, device=dev)
        m_blk = ii[None, :] <= ii[:, None]                                  # [T,T] causal
        flat_pos = bpos.reshape(-1)
        for li, L in enumerate(self.layers):
            kc, vc = kvs[li]
            xn = rms(h, L.input_layernorm)
            adyn = L.attn_conv_proj(xn)
            xn = self.conv(xn, adyn, L.attn_conv_base, 0)
            q = rms(L.q_proj(xn).view(B, T, N_HEAD, HD), L.q_norm)
            k = rms(L.k_proj(xn).view(B, T, N_KV, HD), L.k_norm)
            v = L.v_proj(xn).view(B, T, N_KV, HD)
            q = rope(q.reshape(B * T, N_HEAD, HD), flat_pos).view(B, T, N_HEAD, HD)
            k = rope(k.reshape(B * T, N_KV, HD), flat_pos).view(B, T, N_KV, HD)
            att = self.attend(q, k, v, kc, vc, m_ctx, m_blk)
            out = L.o_proj(att)
            out = self.conv(out, adyn, L.attn_conv_base, 1)
            ffn_inp = out + h
            xm = rms(ffn_inp, L.post_attention_layernorm)
            fdyn = L.mlp_conv_proj(xm)
            xm = self.conv(xm, fdyn, L.mlp_conv_base, 0)
            f = L.down_proj(F.silu(L.gate_proj(xm)) * L.up_proj(xm))
            f = self.conv(f, fdyn, L.mlp_conv_base, 1)
            h = f + ffn_inp
        return rms(h, self.norm)

    @staticmethod
    def attend(q, k, v, kc, vc, m_ctx, m_blk):
        """q [B,T,16,128], k/v [B,T,2,128]; kc/vc [N,2,128]; per-block keys = ctx (masked) + own block (causal)."""
        B, T = q.shape[:2]
        N = kc.shape[0]
        # keys per block: [B, N+T, 2, 128] (context shared, broadcast)
        kk = torch.cat([kc[None].expand(B, N, N_KV, HD), k], dim=1)
        vv = torch.cat([vc[None].expand(B, N, N_KV, HD), v], dim=1)
        mask = torch.cat([m_ctx, m_blk[None].expand(B, T, T)], dim=2)        # [B,T,N+T]
        qh = q.transpose(1, 2)                                              # [B,16,T,128]
        kh = kk.transpose(1, 2).repeat_interleave(N_HEAD // N_KV, dim=1)    # [B,16,N+T,128]
        vh = vv.transpose(1, 2).repeat_interleave(N_HEAD // N_KV, dim=1)
        o = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask[:, None], scale=1.0 / math.sqrt(HD))
        return o.transpose(1, 2).reshape(B, T, N_HEAD * HD)

    def logits(self, hfin, sub=False):
        W = self.head[self.sub_ids] if sub else self.head
        return hfin.float() @ W.float().t() if hfin.dtype == torch.float32 else (hfin @ W.to(hfin.dtype).t()).float()

    # ---- greedy lattice walk (inference) ----
    @torch.no_grad()
    def draft_greedy(self, hfin, anchor_tok, sub=False, topk=TOPK):
        """hfin [B, T, E] -> drafts [B, T-1] (global token ids) via the DFlash2 selector walk."""
        B, T, _ = hfin.shape
        lg = self.logits(hfin[:, 1:], sub=sub)                             # [B, T-1, V]
        cv, ci = lg.topk(topk, dim=-1)                                      # unary + candidate idx
        cand = self.sub_ids[ci] if sub else ci                              # global ids
        gate = self.sel_hidden(hfin[:, 1:]).float()                         # [B, T-1, R]
        succ = self.sel_succ[cand].float()                                  # [B, T-1, K, R]
        prev = anchor_tok.clone()
        out = torch.empty(B, T - 1, dtype=torch.long, device=hfin.device)
        marg = torch.empty(B, T - 1, device=hfin.device)
        for i in range(T - 1):
            pe = self.sel_pred[prev].float() * gate[:, i]                    # [B,R]
            sc = cv[:, i] + torch.einsum("bkr,br->bk", succ[:, i], pe)
            top2 = sc.topk(2, dim=-1).values
            marg[:, i] = top2[:, 0] - top2[:, 1]
            k = sc.argmax(-1)
            prev = cand[torch.arange(B, device=hfin.device), i, k]
            out[:, i] = prev
        self.last_margin = marg
        return out


def load_draft(st_path, shared_dir, device="cuda", dtype=torch.bfloat16, sub_ids=None):
    m = DFlash2()
    m.load_hf(st_path)
    m = m.to(device=device, dtype=dtype)
    emb = torch.load(f"{shared_dir}/token_embd.pt")["w"].to(device)
    head = torch.load(f"{shared_dir}/output.pt")["w"].to(device)
    m.set_shared(emb, head, None if sub_ids is None else sub_ids.to(device))
    return m
