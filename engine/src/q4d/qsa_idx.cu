// QSA 索引器：语义见 docs/MODEL-SEMANTICS.md「索引器」。
// 缓存行布局与 llama.cpp 一致：[raw 128 | pooled 128]，F16；池化键只写在块最后一个成员的行里。
// 所有长度从设备端 pos_n 推出，便于 CUDA graph 捕获。
#include "launch.cuh"
#include "qsa_idx.cuh"
#include <algorithm>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cmath>

namespace q4d {

namespace {

__device__ __forceinline__ float h2f_(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f2h_(float f) { return __half_as_ushort(__float2half(f)); }

__device__ float bsum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}

// IMRoPE（sections 11/11/10）作用于 128 维向量的前 64 维：频率对 i 的扇区 i%3 -> 位置 t/h/w
__device__ void rope128(float* x /*smem*/, int pt, int ph, int pw) {
    __syncthreads();
    const int t = threadIdx.x;
    float r = 0.f;
    if (t < ROPE_DIMS) {
        const int i = t < 32 ? t : t - 32;
        const int s = i % 3;
        const int p = s == 0 ? pt : (s == 1 ? ph : pw);
        const float theta = (float) p * powf(ROPE_BASE, -2.f * (float) i / (float) ROPE_DIMS);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = x[i], x1 = x[i + 32];
        r = t < 32 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    if (t < ROPE_DIMS) x[t] = r;
    __syncthreads();
}

__device__ __forceinline__ const uint16_t* idx_row(const uint16_t* base, int n_base, const uint16_t* tail, int c) {
    return c < n_base ? base + (size_t) c * 256 : tail + (size_t) (c - n_base) * 256;
}

// 1 个块 / 行，128 线程
template <bool MultiRow>
__global__ void k_idx_prep(const float* kraw, const float* qraw, const float* qnw, const float* knw, const int32_t* pos_n,
                           const uint16_t* ibase, int n_base, uint16_t* itail, float* qi) {
    pdl_sync();
    __shared__ float x[IDX_DIM];
    __shared__ float sh[32];
    const int t = threadIdx.x;
    const int rr = MultiRow ? blockIdx.y : 0;
    const int p0 = pos_n[0], p = p0 + rr, nt = pos_n[1] + rr;
    if constexpr (MultiRow) {
        qraw += rr * IDX_HEADS * IDX_DIM;
        qi += rr * IDX_HEADS * IDX_DIM;
    }
    uint16_t* row = itail + (size_t) nt * 256;
    row[t] = f2h_(kraw[rr * IDX_DIM + t]);
    row[IDX_DIM + t] = 0;
    // 查询：4 头，每头 rmsnorm * q_norm，再 rope（位置 p,p,p）
    if (!MultiRow || (p + 1) / KPOOL > IDX_TOPK / KPOOL) {
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float v = qraw[h * IDX_DIM + t];
            const float ss = bsum(v * v, sh);
            x[t] = v / sqrtf(ss / IDX_DIM + RMS_EPS) * qnw[t];
            rope128(x, p, p, p);
            qi[h * IDX_DIM + t] = x[t];
            __syncthreads();
        }
    }
    // 块凑满：池化（读回 F16 raw 行，与 llama 从缓存 gather 一致）
    if ((p + 1) % KPOOL == 0) {
        __syncthreads();
        float m = 0.f;
        for (int k = 0; k < KPOOL; ++k) {
            const int c = p - (KPOOL - 1) + k;
            if constexpr (MultiRow) {
                // Other CTAs may still be writing this window's raw cache.
                // Round the immutable projection to cache precision before pooling.
                if (c >= p0) {
                    m += h2f_(f2h_(kraw[(c - p0) * IDX_DIM + t]));
                    continue;
                }
            }
            const uint16_t* r = c == p ? row : idx_row(ibase, n_base, itail, c);
            m += h2f_(r[t]);
        }
        m *= 1.f / KPOOL;
        const float ss = bsum(m * m, sh);
        x[t] = m / sqrtf(ss / IDX_DIM + RMS_EPS) * knw[t];
        rope128(x, p - (KPOOL - 1), 0, 0);
        row[IDX_DIM + t] = f2h_(x[t]);
    }
}

__device__ __forceinline__ void idx_score_pool(const float* qi, const uint16_t* r, float* score) {
    const int lane = threadIdx.x & 31;
    float pk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pk[i] = h2f_(r[lane + 32 * i]);
    float s = 0.f;
    for (int h = 0; h < IDX_HEADS; ++h) {
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) d += qi[h * IDX_DIM + lane + 32 * i] * pk[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        s += fmaxf(d, 0.f);
    }
    if (lane == 0) *score = s * (1.f / sqrtf((float) IDX_DIM));
}

// Each warp scores a pool in one row, with the same dot and head sum as T=1.
template <bool MultiRow>
__global__ void k_idx_score(const float* qi, const int32_t* pos_n, const uint16_t* ibase, int n_base, const uint16_t* itail,
                            float* score) {
    pdl_sync();
    constexpr int Warps = 8;
    const int rr = MultiRow ? blockIdx.y : 0;
    const int nv = (pos_n[0] + rr + 1) / KPOOL;
    const int first = blockIdx.x * Warps + threadIdx.x / 32;
    if constexpr (MultiRow) {
        if (nv <= IDX_TOPK / KPOOL) return;
        qi += rr * IDX_HEADS * IDX_DIM;
        score += rr * IDX_MAX_POOLS;
        for (int j = first; j < nv; j += gridDim.x * Warps) {
            const auto* pooled = idx_row(ibase, n_base, itail, KPOOL * j + KPOOL - 1) + IDX_DIM;
            idx_score_pool(qi, pooled, score + j);
        }
    } else if (first < nv) {
        const auto* pooled = idx_row(ibase, n_base, itail, KPOOL * first + KPOOL - 1) + IDX_DIM;
        idx_score_pool(qi, pooled, score + first);
    }
}


// 多行打分（M4 长上下文，Claude）：一个 warp 一次读 P 个池化键，对所有需要打分的行逐行算（每行的查询读一次、复用到 P 个池），
// 每个 (行, 池) 的点积、butterfly 归约与头求和次序与 idx_score_pool 完全相同。
template <int P>   // P = 8：8 池 × 4 头 = 32 个点积 / warp
__global__ void __launch_bounds__(256) k_idx_score_rows(const float* qi, const int32_t* pos_n, const uint16_t* ibase, int n_base,
                                                         const uint16_t* itail, float* score, int rows) {
    pdl_sync();
    const int p0 = pos_n[0];
    const int nvl = (p0 + rows) / KPOOL;   // 最后一行可见池数
    if (nvl <= IDX_TOPK / KPOOL) return;
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * 8 + threadIdx.x / 32, nwarps = gridDim.x * 8;
    for (int j0 = warp * P; j0 < nvl; j0 += nwarps * P) {
        float pk[P][4];
#pragma unroll
        for (int q = 0; q < P; ++q) {
            const int j = j0 + q;
            if (j < nvl) {
                const uint16_t* r = idx_row(ibase, n_base, itail, KPOOL * j + KPOOL - 1) + IDX_DIM;
#pragma unroll
                for (int i = 0; i < 4; ++i) pk[q][i] = h2f_(r[lane + 32 * i]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) pk[q][i] = 0.f;
            }
        }
        for (int rr = 0; rr < rows; ++rr) {
            const int nv = (p0 + rr + 1) / KPOOL;
            if (nv <= IDX_TOPK / KPOOL || j0 >= nv) continue;
            const float* qr = qi + rr * IDX_HEADS * IDX_DIM;
            float qv[IDX_HEADS][4];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[h][i] = qr[h * IDX_DIM + lane + 32 * i];
            float* sr = score + rr * IDX_MAX_POOLS;
            // 32 个点积（池 q、头 h → 下标 4q+h）：每 lane 先算自己 4 个元素的部分和，再做"转置" butterfly：
            // 每步与 lane^n 配对、各留一半点积，配对与加法次序和逐个点积的 xor butterfly 完全相同，最后 lane l 持有点积 l。
            float v[32];
#pragma unroll
            for (int q = 0; q < P; ++q)
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    float d = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) d += qv[h][i] * pk[q][i];
                    v[q * IDX_HEADS + h] = d;
                }
#pragma unroll
            for (int n = 16; n > 0; n >>= 1) {
                const bool up = lane & n;
#pragma unroll
                for (int k = 0; k < n; ++k) {
                    const float mine = up ? v[k + n] : v[k];
                    const float oth = up ? v[k] : v[k + n];
                    v[k] = mine + __shfl_xor_sync(0xffffffffu, oth, n);
                }
            }
            const int base = lane & ~3;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) s += fmaxf(__shfl_sync(0xffffffffu, v[0], base + h), 0.f);
            const int jj = j0 + (lane >> 2);
            if ((lane & 3) == 0 && jj < nv) sr[jj] = s * (1.f / sqrtf((float) IDX_DIM));
        }
    }
}

// 1 个块（1024 线程）：选块并生成 cell 列表。nv <= 512 时全选；否则双调排序取前 512。
template <bool MultiRow>
__global__ void __launch_bounds__(1024) k_idx_select(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells) {
    pdl_sync();
    __shared__ float sv[IDX_BITONIC_MAX];
    __shared__ int si[IDX_BITONIC_MAX];
    const int rr = MultiRow ? blockIdx.y : 0;
    if constexpr (MultiRow) {
        score += rr * IDX_MAX_POOLS;
        cells += rr * IDX_CELL_STRIDE;
        n_cells += rr * IDX_COUNT_STRIDE;
    }
    const int t = threadIdx.x;
    const int p = pos_n[0] + rr;
    const int nv = (p + 1) / KPOOL;
    const int ntail = (p + 1) % KPOOL;
    const int ntop = nv < IDX_TOPK / KPOOL ? nv : IDX_TOPK / KPOOL;
    if (nv <= IDX_TOPK / KPOOL) {
        for (int j = t; j < nv; j += blockDim.x)
            for (int k = 0; k < KPOOL; ++k) cells[KPOOL * j + k] = KPOOL * j + k;
    } else {
        int n2 = 1; while (n2 < nv) n2 <<= 1;
        for (int i = t; i < n2; i += blockDim.x) { sv[i] = i < nv ? score[i] : -INFINITY; si[i] = i; }
        __syncthreads();
        // 降序双调排序（同分时小编号在前）
        for (int k = 2; k <= n2; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = t; i < n2; i += blockDim.x) {
                    const int l = i ^ j;
                    if (l > i) {
                        const bool desc = (i & k) == 0;
                        const bool gt = sv[i] > sv[l] || (sv[i] == sv[l] && si[i] < si[l]);
                        if (desc != gt) { const float a = sv[i]; sv[i] = sv[l]; sv[l] = a; const int b = si[i]; si[i] = si[l]; si[l] = b; }
                    }
                }
                __syncthreads();
            }
        for (int j = t; j < ntop; j += blockDim.x)
            for (int k = 0; k < KPOOL; ++k) cells[KPOOL * j + k] = KPOOL * si[j] + k;
    }
    if (t < ntail) cells[KPOOL * ntop + t] = p - t;
    if (t == 0) *n_cells = KPOOL * ntop + ntail;
}

// 选块的基数选择版（M4 长上下文，Claude）：找出"分数降序、同分小编号优先"全序下的前 ntop 个池，按池编号升序输出。
// 与双调排序版选中的集合完全相同，只是输出顺序不同（编号升序而不是分数降序）。1 个块 1024 线程，nv ≤ IDX_MAX_POOLS。
__device__ __forceinline__ unsigned idx_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
template <bool MultiRow>
__global__ void __launch_bounds__(1024) k_idx_select_rs(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells) {
    pdl_sync();
    constexpr int PER = IDX_MAX_POOLS / 1024;   // 每线程负责连续 PER 个池
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_krem;
    __shared__ int wsum[32], wsum2[32];
    const int rr = MultiRow ? blockIdx.y : 0;
    if constexpr (MultiRow) {
        score += rr * IDX_MAX_POOLS;
        cells += rr * IDX_CELL_STRIDE;
        n_cells += rr * IDX_COUNT_STRIDE;
    }
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int p = pos_n[0] + rr;
    const int nv = (p + 1) / KPOOL;
    const int ntail = (p + 1) % KPOOL;
    const int ntop = nv < IDX_TOPK / KPOOL ? nv : IDX_TOPK / KPOOL;
    if (nv <= IDX_TOPK / KPOOL) {
        for (int j = t; j < nv; j += blockDim.x)
            for (int k = 0; k < KPOOL; ++k) cells[KPOOL * j + k] = KPOOL * j + k;
    } else {
        unsigned key[PER];
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int j = t * PER + i; key[i] = j < nv ? idx_key(score[j]) : 0u; }
        // 基数选择：第 ntop 大的键
        unsigned prefix = 0, mask = 0, krem = ntop;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256) hist[t] = 0;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < PER; ++i) {   // 试过 warp 内同桶合并（__match_any_sync）与每 warp 一份直方图，都不更快
                const int j = t * PER + i;
                if (j < nv && (key[i] & mask) == prefix) atomicAdd(&hist[(key[i] >> shift) & 255], 1u);
            }
            __syncthreads();
            if (t == 0) {
                unsigned acc = 0; int b = 255;
                for (; b > 0; --b) { if (acc + hist[b] >= krem) break; acc += hist[b]; }
                s_prefix = prefix | ((unsigned) b << shift); s_krem = krem - acc;
            }
            __syncthreads();
            prefix = s_prefix; krem = s_krem; mask |= 255u << shift;
            __syncthreads();
        }
        // prefix = 阈值键 T；取全部 > T 的，以及 == T 的前 krem 个（编号小优先）
        int neq = 0;
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int j = t * PER + i; neq += (j < nv && key[i] == prefix); }
        // 块内排他前缀和（编号升序）
        auto block_scan = [&](int v, int* ws) {
            int x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
            if (lane == 31) ws[w] = x;
            __syncthreads();
            if (w == 0) {
                int z = ws[lane];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, z, o); if (lane >= o) z += y; }
                ws[lane] = z;
            }
            __syncthreads();
            return x - v + (w ? ws[w - 1] : 0);
        };
        int eqb = block_scan(neq, wsum);
        bool sel[PER]; int nsel = 0;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int j = t * PER + i;
            bool s_ = false;
            if (j < nv) {
                if (key[i] > prefix) s_ = true;
                else if (key[i] == prefix) { s_ = (unsigned) eqb < krem; ++eqb; }
            }
            sel[i] = s_; nsel += s_;
        }
        int pos = block_scan(nsel, wsum2);
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (sel[i]) {
                const int j = t * PER + i;
                for (int k = 0; k < KPOOL; ++k) cells[KPOOL * pos + k] = KPOOL * j + k;
                ++pos;
            }
    }
    if (t < ntail) cells[KPOOL * ntop + t] = p - t;
    if (t == 0) *n_cells = KPOOL * ntop + ntail;
}


// 选块的 cluster 多块版（M4 长上下文，Claude）：每行 C 个 CTA 组成一个 cluster，CTA c 负责池 [c·CHUNK, (c+1)·CHUNK)，
// 每线程连续 PER 个池。8 位基数选择，每轮各 CTA 局部直方图 → cluster.sync → 每个 CTA 经 DSM 汇总出相同的全局直方图，
// warp 级后缀和找阈值桶；阈值桶计数恰好等于剩余名额时提前结束。最后按 (CTA, 线程, 池) 顺序给被选池定位，
// 输出与 k_idx_select_rs 完全相同（集合相同，池编号升序）。
template <bool MultiRow, int C, int NT>
__global__ void __launch_bounds__(NT) k_idx_select_cl(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells) {
    pdl_sync();
    constexpr int CHUNK = IDX_MAX_POOLS / C, PER = CHUNK / NT, NW = NT / 32;
    static_assert(CHUNK % NT == 0 && NT >= 256 && NW <= 32, "idx_select_cl shape");
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int c = (int) cluster.block_rank();
    __shared__ unsigned hist[2][256];
    __shared__ unsigned ws[NW];
    __shared__ unsigned s_b, s_acc, s_cnt;
    __shared__ unsigned s_tot;        // 本 CTA 的 (n_gt << 16) | n_eq
    __shared__ unsigned s_all[C];     // 全部 CTA 的 s_tot（本地副本）
    const int rr = MultiRow ? blockIdx.y : 0;
    if constexpr (MultiRow) {
        score += rr * IDX_MAX_POOLS;
        cells += rr * IDX_CELL_STRIDE;
        n_cells += rr * IDX_COUNT_STRIDE;
    }
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int p = pos_n[0] + rr;
    const int nv = (p + 1) / KPOOL;
    const int ntail = (p + 1) % KPOOL;
    if (nv <= IDX_TOPK / KPOOL) {   // 全选：不用 DSM，各 CTA 分摊写
        for (int j = c * NT + t; j < nv; j += C * NT)
            for (int k = 0; k < KPOOL; ++k) cells[KPOOL * j + k] = KPOOL * j + k;
        if (c == 0) {
            if (t < ntail) cells[KPOOL * nv + t] = p - t;
            if (t == 0) *n_cells = KPOOL * nv + ntail;
        }
        return;
    }
    constexpr unsigned NTOP = IDX_TOPK / KPOOL;
    const int j0 = c * CHUNK + t * PER;
    unsigned key[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) { const int j = j0 + i; key[i] = j < nv ? idx_key(score[j]) : 0u; }
    // 块内包含式前缀和（warp 内 shfl + warp 合计），返回包含式值；tot 为块合计
    auto block_incl = [&](unsigned v, unsigned& tot) {
        unsigned x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) ws[w] = x;
        __syncthreads();
        unsigned off = 0, all = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) { const unsigned z = ws[i]; off += i < w ? z : 0u; all += z; }
        tot = all;
        __syncthreads();
        return x + off;
    };
    unsigned prefix = 0, mask = 0, krem = NTOP;
    int par = 0;
    for (int shift = 24; shift >= 0; shift -= 8, par ^= 1) {
        unsigned* h = hist[par];
        if (t < 256) h[t] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const bool v = j0 + i < nv && (key[i] & mask) == prefix;
            const unsigned b = (key[i] >> shift) & 255u;
            const unsigned bal = __ballot_sync(0xffffffffu, v);
            if (bal == 0) continue;
            const int src = __ffs(bal) - 1;
            const unsigned b0 = __shfl_sync(0xffffffffu, b, src);
            if (__all_sync(0xffffffffu, !v || b == b0)) { if (lane == src) atomicAdd(&h[b0], (unsigned) __popc(bal)); }
            else if (v) atomicAdd(&h[b], 1u);
        }
        cluster.sync();
        // 线程 t（< 256）对应桶 255 - t：对 t 的前缀和 = 对桶的后缀和
        unsigned g = 0;
        if (t < 256) {
#pragma unroll
            for (int r = 0; r < C; ++r) g += cluster.map_shared_rank(h, r)[255 - t];
        }
        unsigned x = g;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31 && w < 8) ws[w] = x;
        __syncthreads();
        if (t < 256) {
            unsigned off = 0;
            for (int i = 0; i < w; ++i) off += ws[i];
            const unsigned sfx = x + off, above = sfx - g;   // S(b), S(b+1)
            if (above < krem && sfx >= krem) { s_b = 255u - t; s_acc = above; s_cnt = g; }
        }
        __syncthreads();
        prefix |= s_b << shift; mask |= 255u << shift; krem -= s_acc;
        const bool done = s_cnt == krem;   // 阈值桶整桶入选：不必再细分
        // 下一轮写 s_b / ws 之前有 cluster.sync（含块屏障）；直方图双缓冲保证远端读完再清零
        if (done) break;
    }
    // 取全部 (key & mask) > prefix 的，以及 == prefix 的前 krem 个（全局编号小优先）
    unsigned ngt = 0, neq = 0;
#pragma unroll
    for (int i = 0; i < PER; ++i)
        if (j0 + i < nv) { const unsigned km = key[i] & mask; ngt += km > prefix; neq += km == prefix; }
    unsigned tot;
    const unsigned incl = block_incl((ngt << 16) | neq, tot);
    const unsigned ex = incl - ((ngt << 16) | neq);
    if (t == 0) s_tot = tot;
    cluster.sync();
    if (t < C) s_all[t] = *cluster.map_shared_rank(&s_tot, t);
    cluster.sync();   // 远端读完后才能退出；同时是块屏障
    unsigned eoff = 0, ooff = 0;
    for (int r = 0; r < c; ++r) {
        const unsigned gt_r = s_all[r] >> 16, eq_r = s_all[r] & 0xffffu;
        const unsigned take = krem > eoff ? min(krem - eoff, eq_r) : 0u;
        ooff += gt_r + take; eoff += eq_r;
    }
    unsigned geq = eoff + (ex & 0xffffu);
    unsigned pos = ooff + (ex >> 16) + (krem > eoff ? min(krem - eoff, ex & 0xffffu) : 0u);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int j = j0 + i;
        if (j >= nv) break;
        const unsigned km = key[i] & mask;
        bool sel = km > prefix;
        if (km == prefix) { sel = geq < krem; ++geq; }
        if (sel) {
            for (int k = 0; k < KPOOL; ++k) cells[KPOOL * pos + k] = KPOOL * j + k;
            ++pos;
        }
    }
    if (c == 0) {
        if (t < ntail) cells[KPOOL * NTOP + t] = p - t;
        if (t == 0) *n_cells = KPOOL * NTOP + ntail;
    }
}
}  // namespace

void idx_prep(const float* kraw, const float* qraw, const float* qnw, const float* knw, const int32_t* pos_n,
              const uint16_t* ibase, int n_base, uint16_t* itail, float* qi, cudaStream_t st, int rows) {
    q4d_launch(rows > 1 ? k_idx_prep<true> : k_idx_prep<false>, dim3(1, rows), IDX_DIM, 0,
               st, kraw, qraw, qnw, knw, pos_n, ibase, n_base, itail, qi);
}
void idx_score(const float* qi, const int32_t* pos_n, const uint16_t* ibase, int n_base, const uint16_t* itail, int max_pools,
               float* score, cudaStream_t st, int rows) {
    int blocks = (max_pools + 7) / 8;
    // 多行原来限制 64 块（全选路径时少些空块），96K 上下文时 2.4 万个池只有 64 块在扫（10 层 269 µs）。空块提前退出，代价很小。
    static const bool old = [] { const char* e = std::getenv("Q4D_IDXSCORE_OLD"); return e && e[0] == '1'; }();
    if (rows > 1 && !old) {   // 多行：一个 warp 读一次池化键为所有行打分
        constexpr int P = 8;
        static_assert(P * IDX_HEADS == 32, "transposed reduction needs 32 dots");
        const int b2 = std::min((max_pools + 8 * P - 1) / (8 * P), 170 * 6);
        q4d_launch(k_idx_score_rows<P>, dim3(b2), 256, 0, st, qi, pos_n, ibase, n_base, itail, score, rows);
        return;
    }
    q4d_launch(rows > 1 ? k_idx_score<true> : k_idx_score<false>, dim3(blocks, rows), 256, 0,
               st, qi, pos_n, ibase, n_base, itail, score);
}
void idx_select(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells, cudaStream_t st, int rows) {
    static const bool old = [] { const char* e = std::getenv("Q4D_IDXSEL_OLD"); return e && e[0] == '1'; }();
    if (old) { q4d_launch(rows > 1 ? k_idx_select<true> : k_idx_select<false>, dim3(1, rows), 1024, 0, st, score, pos_n, cells, n_cells); return; }
    static const int ncl = [] { const char* e = std::getenv("Q4D_IDXSEL_CL"); return e ? std::atoi(e) : 8; }();
    if (ncl == 4 || ncl == 8) {   // cluster 多块版（默认 8；Q4D_IDXSEL_OLD2=1 或 Q4D_IDXSEL_CL=0 回单块基数选择）
        static const bool old2 = [] { const char* e = std::getenv("Q4D_IDXSEL_OLD2"); return e && e[0] == '1'; }();
        if (!old2) {
            cudaLaunchConfig_t cfg = {};
            cfg.gridDim = dim3(ncl, rows); cfg.blockDim = dim3(512); cfg.stream = st;
            cudaLaunchAttribute at[2]{};
            at[0].id = cudaLaunchAttributeClusterDimension;
            at[0].val.clusterDim.x = ncl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
            at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[1].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = at; cfg.numAttrs = pdl_enabled() ? 2 : 1;
            auto k = ncl == 8 ? (rows > 1 ? k_idx_select_cl<true, 8, 512> : k_idx_select_cl<false, 8, 512>)
                              : (rows > 1 ? k_idx_select_cl<true, 4, 512> : k_idx_select_cl<false, 4, 512>);
            Q4D_CK(cudaLaunchKernelEx(&cfg, k, score, pos_n, cells, n_cells));
            return;
        }
    }
    q4d_launch(rows > 1 ? k_idx_select_rs<true> : k_idx_select_rs<false>, dim3(1, rows), 1024, 0, st, score, pos_n, cells, n_cells);   // 基数选择
}

}  // namespace q4d
