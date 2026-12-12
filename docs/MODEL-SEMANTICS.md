# Qwen4-35B-A3B（qwen4exp）decode 语义（T=1）

依据：llama.cpp `dd6b0fad`（引擎现在构建在 `4f96610ea` + `engine/patches/` 上；两者之间 `qwen4exp.cpp` 只改了 MTP 的 `hnorm`，见下面的注），`src/models/qwen4exp.cpp`、`delta-net-base.cpp`、`llama-memory-hybrid-idx.cpp`，以及 ggml CPU 参考实现（副本在 `docs/ref/llama/`）。自研引擎逐算子对齐的就是这里写的东西；有歧义的地方以 llama.cpp 的中间张量转储为准（名字写在【】里，就是 `cb()` 的名字）。

> **注（12-12 公开前复核）**：`4f96610ea` 把 MTP 输入的 `nextn.hnorm` 从“每路 HC 流各自 RMS”（`[n_embd, hc]`，dd6b0fad）改成“对整个 hc·n_embd 残差做一次 RMS”（`[hc_dim]`，提交注释说这与参考 MTP 一致）。本引擎的 `k_mtp_input`（`kernels.cu`）和 `docs/draft-train` 的微调都还按每路 RMS 做。只影响草稿质量，不影响输出（输出只由验证前向决定）；微调权重是按每路语义训的，所以 `mtp-n2a` 不受影响，但原版 MTP 层在本引擎里的接受率可能偏低。

## 超参数（GGUF）
| | |
|---|---|
| n_embd | 2048 |
| 层数 | 40（`block_count`=41，blk.40 是 MTP） |
| 层类型 | `il % 4 == 3` 为 QSA（10 层），其余为 GDN（30 层） |
| 注意力 | 16 Q 头 / 2 KV 头，head_dim 256，`kq_scale` = 1/√256；q 头 h 用 kv 头 h/8 |
| RoPE | IMRoPE，只转前 64 维（sections 11/11/10/0），base 1e7；纯文本时三段位置相同 |
| GDN | K 头 16、V 头 32、state 128（S_v=S_k=128），d_inner 4096，conv 核 4；v 头 h 用 q/k 头 **h % 16**（平铺，不是交错） |
| MoE | 256 专家 top-8，专家 ff 512，共享专家 ff 512（带 sigmoid 门） |
| HC | 4 路残差，低秩 256 |
| 索引器 | 4 头 × 128，top_k 2048 cell，块长 kpool=4 → 每 token 最多 512 块 |
| PLE | 只在第 1 层；三元组哈希 16 头 × 128 维；EOS=248044 |
| RMS eps | 1e-6 |

## 一个 token 的前向

```
x0 = tok_embd[t]                            (2048, F32)     # token_embd 在 CPU 上
R  = [x0, x0, x0, x0]                       (4, 2048)       【hc_init】
for il in 0..39:
    if il == 1: R = PLE(R)                                   # 见下
    mixed, inj = HC_MIX(R, hc_attn_*)                        【hc_mixed】【hc_inject】
    y = GDN(mixed) if il%4 != 3 else QSA(mixed)              【linear_attn_out】/【attn_output】
    R = HC_COMBINE(R, y, inj)                                【hc_combine】
    mixed, inj = HC_MIX(R, hc_ffn_*)
    y = MOE(mixed) + sigmoid(shexp_gate·mixed) * SHEXP(mixed)【ffn_out】
    R = HC_COMBINE(R, y, inj)                                【l_last】
h_nextn = R (4×2048)                                         【h_nextn】（给 MTP）
out = HC_MIX(R, hc_head_*).mixed                             【result_norm】
logits = output · out                                        【result_output】
```

### HC_MIX(R, norm, down_inject, up)
```
xn[s] = rmsnorm(R[s]) * norm[s]             # 每路单独 RMSNorm，norm 是 (2048, 4)，已折算成 1+w
v     = down_inject · flatten(xn) / 4       # 8192 → 260：前 256 为 lo，后 4 为 inject
lo    = silu(v[0:256]);  inj = v[256:260]
gate  = up · lo                             # 256 → 8192
mixed = mean_s( xn[s] * sigmoid(gate[s]) )  # (2048)
```
head 版（`hc_head_*`）是分开的 down/up，没有 inject。

### HC_COMBINE(R, y, inj)
`R[s] += y * 2*sigmoid(inj[s])`

### GDN（`build_layer_attn_linear`）
```
qkv  = attn_qkv_gate[0:8192 行] · x        # 实际是融合张量：前 8192 行 qkv，后 4096 行 z
z    = attn_qkv_gate[8192:12288] · x
ba   = ssm_beta_alpha · x                   # 64：前 32 beta，后 32 alpha
beta = sigmoid(ba[0:32])
g    = softplus(ba[32:64] + ssm_dt) * ssm_a # ssm_a = -exp(A_log)
conv_in = [conv_state(3×8192), qkv]         # 状态存 r_l，布局 [3, 8192]（每通道 3 个历史值连续）
c    = silu( Σ_k conv1d[k,ch] * conv_in[k,ch] )   # 核 4；然后把最后 3 列写回 r_l
q = c[0:2048] (16×128)；k = c[2048:4096] (16×128)；v = c[4096:8192] (32×128)
q,k  = l2norm（= rmsnorm(x, eps/128) / √128）
for v 头 h（32）：kh = h % 16
    S_h *= exp(g[h])                        # S 存成转置：M[j][i] = S[i][j]，s_l 为 [128,128,32]
    d[j] = (v[h][j] - Σ_i S[i][j] k[kh][i]) * beta[h]
    S[i][j] += k[kh][i] * d[j]
    o[h][j] = Σ_i S[i][j] q[kh][i] / √128
o    = rmsnorm(o[h]) * ssm_norm * sigmoid(z[h])   # 每头 128 维的 RMSNorm；sigmoid 门（不是 silu）
out  = ssm_out · o                          # 4096 → 2048
```

### QSA（`build_layer_attn`）
```
qg   = attn_q · x                           # 16 头 × (256 q + 256 gate) 交错：头 h 的 q 在 [512h, 512h+256)
q    = rmsnorm_head(q) * attn_q_norm；k = rmsnorm_head(attn_k · x) * attn_k_norm；v = attn_v · x
q,k  = imrope(前 64 维, pos)
写入 KV（F16，[512, n_ctx]，cell = pos）
sel  = 索引器选出的 cell（见下）；上下文 ≤ 2048+3 时 = 全部 0..pos
o    = softmax(q·k_sel/16) · v_sel          # GQA：q 头 h 用 kv 头 h/8
o   *= sigmoid(gate)
out  = attn_output · o                      # 4096 → 2048
```

**索引器（上下文 > 2048 时才影响结果）**：token 秩 r（序列内 0 起），块长 4。
- 可见块数 nv = (r+1)/4；尾部 cell 数 = (r+1)%4（r, r-1, …，含自身）。
- 每个块的池化键 = mean(块内 4 个 raw 键) → rmsnorm(index_k_norm) → rope 到块首成员的位置；存放在块最后一个成员的 cell 行里（`raw | pooled`）。raw 键 = index_k_proj · x（不 norm、不 rope）。
- q_idx = rope(rmsnorm_head(index_q_proj · x))，4 头 × 128。
- score(块) = Σ_h relu(q_idx[h] · pooled) / √128；不可见块为 -inf。
- 取分数 top min(n_pool, 512) 个块的全部 cell，加上尾部 cell，做上面的注意力。

### MoE（`build_moe_ffn`，softmax 门控、归一化）
```
p   = softmax(ffn_gate_inp · x)             # F32，256 个
ids = top-8（同分取小编号）；w = p[ids] / max(Σ p[ids], 2^-14)
y   = Σ_k w_k * down_e( silu(gate_e·x) * up_e·x )
sh  = down_sh( silu(gate_sh·x) * up_sh·x ) * sigmoid(ffn_gate_inp_shexp · x)
```

### PLE（第 1 层，`build_ple`）
- 主机侧：取当前 token 与前 2 个 token（遇 EOS 截断，缺失视为 EOS），对 n=2、3 分别 `mixed = ⊕ ctx[j]*mult[j]`，每个 n 有 8 个头：`row = mixed % vocab[h] + offset[h]` → 16 行。
- `emb` = 这 16 行拼成 2048 维（IQ4_NL 表，在 CPU 内存里）。
- `key = ple_key·emb`，`value = ple_value·emb`（各 → 8192 = 4 路 × 2048）。
- `s[r] = Σ (rmsnorm(key[r])*nk[r]) · (rmsnorm(R[r])*nq[r]) / √2048`；`gate[r] = sigmoid(sign(s)·√max(|s|,1e-6))`。
- `gated[r] = value_bcast * gate[r]`（value 是 2048 维，4 路共享）。
- `nrm = rmsnorm_per_stream(gated) * ple_norm_conv`；对 8192 个通道做因果深度卷积（核 4，膨胀 3，历史 9 个时刻存在 p_l），silu。
- `R += gated + conv_out`

## 状态（llama.cpp 内的位置）
| 状态 | 位置 | 形状 |
|---|---|---|
| GDN state | `mem_recr->s_l[il]` | F32 [128×128×32]（转置存放） |
| GDN conv 历史 | `mem_recr->r_l[il]` | F32 [3 × 8192] |
| PLE conv 历史 | `mem_recr->p_l[1]` | F32 [9 × 8192] |
| QSA K/V | `mem_attn->layers[i].k / v` | F16 [512, n_ctx]，`v_trans=0` |
| 索引器 raw/pooled 键 | `mem_idx`（`raw | pooled`，每行 2×128） | 待查 |
| MTP（blk.40）KV | 独立的 MTP context | 主预填充不会填 |
