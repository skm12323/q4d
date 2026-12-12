#include "launch.cuh"
#include "spec_kernels.cuh"
#include <cuda_fp16.h>

namespace q4d {

namespace {

__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// 一个 IQ4_NL 块（18B）的第 j 个元素（j < 32）
__device__ __forceinline__ float iq4nl_at(const uint8_t* blk, int j) {
    const float d = __half2float(__ushort_as_half((uint16_t) (blk[0] | (blk[1] << 8))));
    const uint8_t q = blk[2 + (j & 15)];
    return d * (float) kIq4nl[j < 16 ? (q & 0xf) : (q >> 4)];
}

template <bool LastToken>
__global__ void k_embed_iq4nl(const uint8_t* table, size_t row_bytes, const int32_t* tokens, int n_embd, float* out,
                              const int32_t* last_token) {
    pdl_sync();
    const int32_t token = LastToken && blockIdx.x + 1 == gridDim.x ? *last_token : tokens[blockIdx.x];
    const uint8_t* row = table + (size_t) token * row_bytes;
    float* o = out + (size_t) blockIdx.x * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) o[i] = iq4nl_at(row + (i / 32) * 18, i % 32);
}

// 块 = 行 r；16 组 × 128 元素，256 线程每线程 8 个元素
__global__ void k_ple_rows(PleParams p, const int32_t* hist, const int32_t* pos_n, const int32_t* vtok, float* out) {
    pdl_sync();
    const int r = blockIdx.x;
    const int pos = pos_n[0];
    __shared__ int64_t c[3];
    if (threadIdx.x == 0) {
        c[0] = vtok[r];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int ap = pos + r - s;   // 绝对位置
            int32_t t;
            if (cut || ap < 0) t = -1;
            else t = ap >= pos ? vtok[ap - pos] : hist[ap];
            cut = cut || t < 0 || t == p.eos;
            c[s] = cut ? p.eos : t;
        }
    }
    __syncthreads();
    float* o = out + (size_t) r * N_EMBD;
    for (int i = threadIdx.x; i < N_EMBD; i += blockDim.x) {
        const int h = i / 128, e = i % 128;
        const int n = h < 8 ? 2 : 3;
        uint64_t mixed = (uint64_t) c[0] * p.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) c[j] * p.mult[j];
        const int64_t row = (int64_t) (mixed % p.vocab[h] + p.offset[h]);
        float v = iq4nl_at(p.table + (size_t) row * p.row_bytes + (e / 32) * 18, e % 32);
        if (p.scale != 1.f) v *= p.scale;
        o[i] = v;
    }
}

__global__ void k_accept(AcceptArgs g) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    int a = 0;
    const int depth = g.deff ? *g.deff : g.D;
    while (a < depth && g.draft[a] == g.vout[a]) ++a;
    const int pos = g.pos_n[0];
    for (int r = 0; r <= a; ++r) g.hist[pos + r] = g.vtok[r];
    g.pos_n[0] = pos + a + 1; g.pos_n[1] += a + 1;
    // Use the ring written by verify, even if a deep window rejected draft[0].
    const int next = g.pos_n[2] + a + 1;
    g.pos_n[2] = depth + 1 >= RECUR_SLOTS ? next % DEEP_SLOTS : next % RECUR_SLOTS;
    *g.a_out = a; *g.x = g.vout[a];
    g.stats[0] += 1; g.stats[1] += a;
    if (*g.stop) return;
    auto is_eog = [&](int t) { for (int i = 0; i < g.n_eog; ++i) if (g.eog[i] == t) return true; return false; };
    int n = *g.nout;
    for (int r = 0; r <= a && n < g.max_out; ++r) {
        g.out[n++] = g.vtok[r];
        if (is_eog(g.vtok[r])) { *g.stop = 1; break; }
    }
    if (!*g.stop && is_eog(g.vout[a]) && n < g.max_out) { g.out[n++] = g.vout[a]; *g.stop = 1; }
    if (n >= g.max_out) *g.stop = 1;
    *g.nout = n;
}

__global__ void k_select_rows(float* dst, const float* base, size_t stride, int n, const int32_t* a) {
    pdl_sync();
    const float* s = base + (size_t) (*a) * stride;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = s[i];
}

__global__ void k_set_pos_from(int32_t* mp, const int32_t* ps, int off) {
    pdl_sync();
    if (threadIdx.x == 0) { mp[0] = ps[0] + off; mp[1] = ps[0] + off; }
}

__global__ void k_build_vtok(int32_t* dst, const int32_t* x, const int32_t* draft, int D) {
    pdl_sync();
    const int i = threadIdx.x;
    if (i == 0) dst[0] = *x;
    else if (i <= D) dst[i] = draft[i - 1];
}

__global__ void k_copy_i32(int32_t* dst, const int32_t* src) { pdl_sync(); if (threadIdx.x == 0) *dst = *src; }

struct Conds { cudaGraphConditionalHandle h[VMAX_DEEP]; };
__global__ void k_set_catchup(Conds c, int n, const int32_t* a) {
    pdl_sync();
    if (threadIdx.x == 0) for (int i = 0; i < n; ++i) cudaGraphSetConditional(c.h[i], *a >= i + 1 ? 1u : 0u);
}
__global__ void k_set_deep(Conds c, int n, const int32_t* value, bool cumulative) {
    pdl_sync();
    const int i = threadIdx.x;
    if (i < n) {
        const int depth = MTP_MAX_DRAFT + 1 + i;
        cudaGraphSetConditional(c.h[i], (cumulative ? *value >= depth : *value == depth) ? 1u : 0u);
    }
}
template <bool Merge>
__global__ void k_set_loop(cudaGraphConditionalHandle h, const int32_t* stop, int32_t* ncyc, int cap, const int32_t* pos_n, int step,
                           int tail_cap, int ctx_cap, Conds merge, int nmerge, const int32_t* a, int32_t* mtp_pos) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    const int n = ++*ncyc;
    const bool go = !*stop && n < cap && pos_n[1] + step <= tail_cap && pos_n[0] + step <= ctx_cap;
    cudaGraphSetConditional(h, go ? 1u : 0u);
    if constexpr (Merge) {
        const int accepted = *a;
        mtp_pos[0] = mtp_pos[1] = pos_n[0] - accepted;
        for (int j = 0; j < nmerge; ++j) cudaGraphSetConditional(merge.h[j], go && min(accepted, nmerge - 1) == j ? 1u : 0u);
    }
}

__global__ void k_stamp(uint64_t* buf, const int32_t* cyc, int slot, int nslots, int cap, bool prev_cycle) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[(size_t) ((cyc[0] - (int) prev_cycle) % cap) * nslots + slot] = t;
}
__global__ void k_top1_prob(const float* x, int n, float* out) {
    pdl_sync();
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sh[w] = m;
    __syncthreads();
    m = -INFINITY; for (int i = 0; i < nw; ++i) m = fmaxf(m, sh[i]);
    __syncthreads();
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += expf(x[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sh[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int i = 0; i < nw; ++i) t += sh[i]; *out = 1.f / t; }
}
__global__ void k_log_cycle(int32_t* cyc, const int32_t* a, const float* probs, int D, const int32_t* deff, float* logbuf, int cap) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    float* row = logbuf + (size_t) (cyc[0] % cap) * (2 + D);
    row[0] = (float) *a;
    for (int k = 0; k < D; ++k) row[1 + k] = probs[k];
    row[1 + D] = (float)(1 + (deff ? *deff : D));
    cyc[0] += 1;
}

// ---- #2 树形验证 阶段 0（Q4D_TREE_SIM）
__device__ __forceinline__ bool t3_better(float v, int i, float w, int j) { return v > w || (v == w && i < j); }
__device__ __forceinline__ void t3_insert(float (&v)[3], int (&id)[3], float x, int i) {
    if (!t3_better(x, i, v[2], id[2])) return;
    if (t3_better(x, i, v[1], id[1])) {
        v[2] = v[1]; id[2] = id[1];
        if (t3_better(x, i, v[0], id[0])) { v[1] = v[0]; id[1] = id[0]; v[0] = x; id[0] = i; }
        else { v[1] = x; id[1] = i; }
    } else { v[2] = x; id[2] = i; }
}
// 一个块（1024 线程）：每线程局部前 3 -> warp 内蝶形合并 -> 每 warp 写共享内存 -> 线程 0 合并
__global__ void k_top3(const float* x, int n, const int32_t* subids, int32_t* out) {
    pdl_sync();
    float v[3] = {-INFINITY, -INFINITY, -INFINITY}; int id[3] = {0x7fffffff, 0x7fffffff, 0x7fffffff};
    for (int i = threadIdx.x; i < n; i += blockDim.x) t3_insert(v, id, x[i], i);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov[3]; int oi[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) { ov[k] = __shfl_xor_sync(0xffffffffu, v[k], off); oi[k] = __shfl_xor_sync(0xffffffffu, id[k], off); }
#pragma unroll
        for (int k = 0; k < 3; ++k) t3_insert(v, id, ov[k], oi[k]);
    }
    __shared__ float sv[32][3]; __shared__ int si[32][3];
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) for (int k = 0; k < 3; ++k) { sv[w][k] = v[k]; si[w][k] = id[k]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int ww = 1; ww < (int) (blockDim.x >> 5); ++ww)
            for (int k = 0; k < 3; ++k) t3_insert(v, id, sv[ww][k], si[ww][k]);
        for (int k = 0; k < 3; ++k) {
            const int i = id[k];
            out[k] = (i < 0 || i >= n) ? -1 : (subids ? subids[i] : i);
        }
    }
}
__global__ void k_tree_sim(TreeSimArgs g) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    const int a = *g.a;
    const int depth = g.deff ? *g.deff : g.D;
    const int use = g.lk_use ? *g.lk_use : 0;
    int rank = 0;
    if (a < depth) {
        if (use) rank = 5;
        else if (a >= g.D) rank = -1;
        else {
            const int32_t* t = g.top3 + 3 * a;
            const int truth = g.vout[a];
            if (t[0] != g.draft[a]) rank = -1;
            else if (t[1] == truth) rank = 2;
            else if (t[2] == truth) rank = 3;
            else rank = 4;
        }
    }
    float* row = g.buf + (size_t) (g.cyc[0] % g.cap) * (4 + g.D);
    row[0] = (float) a; row[1] = (float) depth; row[2] = (float) use; row[3] = (float) rank;
    for (int k = 0; k < g.D; ++k) row[4 + k] = g.probs ? g.probs[k] : -1.f;
    g.cyc[0] += 1;
}

}  // namespace

void top3_ids(const float* logits, int n, const int32_t* subids, int32_t* out, cudaStream_t st) {
    q4d_launch(k_top3, 1, 1024, 0, st, logits, n, subids, out);
}
void tree_sim_record(const TreeSimArgs& a, cudaStream_t st) { q4d_launch(k_tree_sim, 1, 32, 0, st, a); }

void stamp(uint64_t* buf, const int32_t* cyc, int slot, int nslots, int cap, cudaStream_t st, bool prev_cycle) {
    q4d_launch(k_stamp, 1, 32, 0, st, buf, cyc, slot, nslots, cap, prev_cycle);
}
void top1_prob(const float* logits, int n, float* out, cudaStream_t st) { q4d_launch(k_top1_prob, 1, 1024, 0, st, logits, n, out); }
void log_cycle(int32_t* cyc, const int32_t* a, const float* probs, int D, const int32_t* deff, float* logbuf, int cap, cudaStream_t st) {
    q4d_launch(k_log_cycle, 1, 32, 0, st, cyc, a, probs, D, deff, logbuf, cap);
}

void embed_iq4nl_rows(const uint8_t* table, size_t row_bytes, const int32_t* tokens, int n, int n_embd, float* out,
                      cudaStream_t st, const int32_t* last_token) {
    q4d_launch(last_token ? k_embed_iq4nl<true> : k_embed_iq4nl<false>, n, 256, 0, st, table, row_bytes, tokens, n_embd, out, last_token);
}
void ple_rows(const PleParams& p, const int32_t* hist, const int32_t* pos_n, const int32_t* vtok, int T, float* out,
              cudaStream_t st) {
    q4d_launch(k_ple_rows, T, 256, 0, st, p, hist, pos_n, vtok, out);
}
void spec_accept(const AcceptArgs& a, cudaStream_t st) { q4d_launch(k_accept, 1, 32, 0, st, a); }
void select_rows(float* dst, const float* base, size_t stride, int n, const int32_t* a, cudaStream_t st) {
    q4d_launch(k_select_rows, 8, 256, 0, st, dst, base, stride, n, a);
}
void set_pos_from(int32_t* mp, const int32_t* ps, int off, cudaStream_t st) { q4d_launch(k_set_pos_from, 1, 32, 0, st, mp, ps, off); }
void build_vtok(int32_t* dst, const int32_t* x, const int32_t* draft, int D, cudaStream_t st) {
    q4d_launch(k_build_vtok, 1, 32, 0, st, dst, x, draft, D);
}
void copy_i32(int32_t* dst, const int32_t* src, cudaStream_t st) { q4d_launch(k_copy_i32, 1, 32, 0, st, dst, src); }
// ---- M4 P2b 自适应深度
// 每轮开头清除后续草稿和概率，有效深度置 1。合并路径保留已经算好的首步概率。
__global__ void k_adapt_reset(int32_t* draft, float* probs, int D, int32_t* deff, bool keep_first) {
    pdl_sync();
    const int t = threadIdx.x;
    if (t >= 1 && t < D) draft[t] = -1;
    if (t < D && (t != 0 || !keep_first)) probs[t] = -1.f;
    if (t == 0) *deff = 1;
}
// 第 k 步（k ≥ 1）是否起草：前 k 步都已起草（deff == k）且累乘概率 Π_{i<k} p_i ≥ td；起草则 deff = k+1
__global__ void k_set_draft_cond(cudaGraphConditionalHandle h, const float* probs, float td, int k, int32_t* deff,
                                 const int32_t* lk_use) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    if (lk_use && *lk_use) { cudaGraphSetConditional(h, 0u); return; }   // 本轮用查找草稿：不再起草
    float cp = 1.f;
    for (int i = 0; i < k; ++i) cp *= probs[i];
    const bool go = *deff == k && cp >= td;
    if (go) *deff = k + 1;
    cudaGraphSetConditional(h, go ? 1u : 0u);
}
// 验证深度：起草后只验证累乘概率 Π_{i≤j} p_i ≥ tv 的前缀（至少 1 行草稿）；之后的草稿作废（置 -1，接受自然截断）。
// 第 i 个 IF 对应 T = i + 2（验证深度 = i + 1）
__global__ void k_set_verify_conds(Conds c, int n, int32_t* deff, const float* probs, float tv, int32_t* draft,
                                   const int32_t* lk_use) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    const int dd = *deff;
    int dv = 1; float cp = probs[0];
    if (lk_use && *lk_use) dv = dd;   // 查找草稿：全部验证
    else while (dv < dd) { cp *= probs[dv]; if (cp < tv) break; ++dv; }
    for (int k = dv; k < n; ++k) draft[k] = -1;
    *deff = dv;
    for (int i = 0; i < n; ++i) cudaGraphSetConditional(c.h[i], min(dv, n) == i + 1 ? 1u : 0u);
}
void adapt_reset(int32_t* draft, float* probs, int D, int32_t* deff, bool keep_first, cudaStream_t st) {
    q4d_launch(k_adapt_reset, 1, 32, 0, st, draft, probs, D, deff, keep_first);
}
void set_draft_cond(cudaGraphConditionalHandle h, const float* probs, float td, int k, int32_t* deff, cudaStream_t st,
                    const int32_t* lk_use) {
    k_set_draft_cond<<<1, 32, 0, st>>>(h, probs, td, k, deff, lk_use);
}
void set_verify_conds(const cudaGraphConditionalHandle* h, int n, int32_t* deff, const float* probs, float tv, int32_t* draft,
                      cudaStream_t st, const int32_t* lk_use) {
    Conds c{}; for (int i = 0; i < n; ++i) c.h[i] = h[i];
    k_set_verify_conds<<<1, 32, 0, st>>>(c, n, deff, probs, tv, draft, lk_use);
}
void set_catchup_conds(const cudaGraphConditionalHandle* h, int n, const int32_t* a, cudaStream_t st) {
    Conds c{}; for (int i = 0; i < n; ++i) c.h[i] = h[i];
    k_set_catchup<<<1, 32, 0, st>>>(c, n, a);
}
void set_deep_conds(const cudaGraphConditionalHandle* h, int n, const int32_t* value, bool cumulative, cudaStream_t st) {
    Conds c{};
    for (int i = 0; i < n; ++i) c.h[i] = h[i];
    k_set_deep<<<1, 32, 0, st>>>(c, n, value, cumulative);
}
void set_loop_cond(cudaGraphConditionalHandle h, const int32_t* stop, int32_t* ncyc, int cap, const int32_t* pos_n, int step,
                   int tail_cap, int ctx_cap, cudaStream_t st) {
    k_set_loop<false><<<1, 32, 0, st>>>(h, stop, ncyc, cap, pos_n, step, tail_cap, ctx_cap, Conds{}, 0, nullptr, nullptr);
}
void set_merge_conds(const cudaGraphConditionalHandle* h, int n, const int32_t* a, int32_t* mtp_pos,
                     cudaGraphConditionalHandle loop, const int32_t* stop, int32_t* ncyc, int cap, const int32_t* pos_n,
                     int step, int tail_cap, int ctx_cap, cudaStream_t st) {
    Conds c{}; for (int i = 0; i < n; ++i) c.h[i] = h[i];
    k_set_loop<true><<<1, 32, 0, st>>>(loop, stop, ncyc, cap, pos_n, step, tail_cap, ctx_cap, c, n, a, mtp_pos);
}

// ---- P4 查找草稿
__global__ void k_lookup_scan(const int32_t* hist, const int32_t* pos_n, const int32_t* x, LookupState* lk, int kmax) {
    pdl_sync();
    const int P = pos_n[0], xv = *x;
    uint32_t best = 0;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < P; s += gridDim.x * blockDim.x) {
        if (hist[s] != xv) continue;
        int m = 1;
        while (m < kmax && s - m >= 0 && hist[s - m] == hist[P - m]) ++m;   // 上下文第 P-m 个 token 在 hist 里（m ≥ 1）
        const uint32_t v = ((uint32_t) m << 24) | (uint32_t) s;
        if (v > best) best = v;
    }
    for (int o = 16; o > 0; o >>= 1) { const uint32_t u = __shfl_xor_sync(0xffffffffu, best, o); best = u > best ? u : best; }
    if ((threadIdx.x & 31) == 0 && best) atomicMax(&lk->best, best);
}
__global__ void k_lookup_decide(const int32_t* hist, const int32_t* pos_n, const int32_t* x, LookupState* lk, int32_t* draft,
                                float* probs, int32_t* deff, int dl, int tail_cap, int ctx_cap, int min_match, float thr, float alpha) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    const int P = pos_n[0], xv = *x;
    auto tok = [&](int i) { return i < P ? hist[i] : (i == P ? xv : -1); };
    if (lk->cap <= 0) lk->cap = dl;
    if (lk->lp > 0) {   // 影子评估上一轮的提议（位置 pp+1.. 的已知 token）
        const int known = P - lk->pp, n = lk->lp < known ? lk->lp : known;
        int acc = 0;
        while (acc < n && lk->prop[acc] == tok(lk->pp + 1 + acc)) ++acc;
        const float ratio = n > 0 ? (float) acc / (float) (acc < n ? lk->lp : n) : 0.f;
        lk->ema = (1.f - alpha) * lk->ema + alpha * ratio;
        if (lk->use) { const int c = acc + 2; lk->cap = min(c, dl); }
    }
    const uint32_t b = lk->best; lk->best = 0;
    const int m = (int) (b >> 24), s = (int) (b & 0xffffffu);
    // Leave a position for x. The WHILE still reserves only the MTP window.
    const int limit = min(lk->cap, min(tail_cap - pos_n[1], ctx_cap - P) - 1);
    int L = 0;
    if (m >= min_match)
        for (int i = 0; i < limit; ++i) { const int t = tok(s + 1 + i); if (t < 0) break; lk->prop[i] = t; ++L; }
    lk->lp = L; lk->pp = P;
    lk->use = (L >= 1 && lk->ema >= thr) ? 1 : 0;
    if (lk->use) {
        for (int i = 0; i < dl; ++i) { draft[i] = i < L ? lk->prop[i] : -1; probs[i] = i < L ? 1.f : -1.f; }
        *deff = L;
    }
}
void lookup_scan(const int32_t* hist, const int32_t* pos_n, const int32_t* x, LookupState* lk, int kmax, cudaStream_t st) {
    q4d_launch(k_lookup_scan, 120, 256, 0, st, hist, pos_n, x, lk, kmax);
}
void lookup_decide(const int32_t* hist, const int32_t* pos_n, const int32_t* x, LookupState* lk, int32_t* draft, float* probs,
                   int32_t* deff, int dl, int tail_cap, int ctx_cap, int min_match, float thr, float alpha, cudaStream_t st) {
    q4d_launch(k_lookup_decide, 1, 32, 0, st, hist, pos_n, x, lk, draft, probs, deff, dl, tail_cap, ctx_cap, min_match, thr, alpha);
}

}  // namespace q4d
