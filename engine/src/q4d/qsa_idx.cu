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
// 池 j 的池化键：紧凑副本（j < npb）或缓存行 4j+3 的后半
__device__ __forceinline__ const uint16_t* pooled_row(const uint16_t* pb, int npb, const uint16_t* base, int n_base, const uint16_t* tail, int j) {
    return j < npb ? pb + (size_t) j * IDX_DIM : idx_row(base, n_base, tail, KPOOL * j + KPOOL - 1) + IDX_DIM;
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
                            float* score, const uint16_t* pb, int npb) {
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
            const auto* pooled = pooled_row(pb, npb, ibase, n_base, itail, j);
            idx_score_pool(qi, pooled, score + j);
        }
    } else if (first < nv) {
        const auto* pooled = pooled_row(pb, npb, ibase, n_base, itail, first);
        idx_score_pool(qi, pooled, score + first);
    }
}

// Eight lanes per pool. Lane l computes old lanes l, l+8, l+16, l+24;
// the first two XOR stages can then run locally in exactly the old tree.
constexpr int ScoreThreads = 128, ScoreTile = 32;
static_assert(IDX_DIM == 128 && IDX_HEADS == 4);
__global__ void k_idx_score_tiled(const float* qi, const int32_t* pos_n, const uint16_t* ibase,
                                  int n_base, const uint16_t* itail, float* score, int rows, const uint16_t* pb, int npb) {
    pdl_sync();
    extern __shared__ float4 query[];
    const int t = threadIdx.x, lane = t & 7;
    const int p0 = pos_n[0], nv_last = (p0 + rows) / KPOOL;
    const int first_tile = blockIdx.x * ScoreTile;
    if (nv_last <= IDX_TOPK / KPOOL || first_tile >= nv_last) return;
    // Only rows that need selection have an initialized query (see k_idx_prep).
    const int first_row = max(0, (IDX_TOPK / KPOOL + 1) * KPOOL - 1 - p0);
    for (int i = first_row * IDX_HEADS * 32 + t; i < rows * IDX_HEADS * 32; i += ScoreThreads) {
        const float* q = qi + (i / 32) * IDX_DIM + (i & 31);
        query[i] = make_float4(q[0], q[32], q[64], q[96]);
    }
    __syncthreads();
    for (int tile = first_tile; tile < nv_last; tile += gridDim.x * ScoreTile) {
        const int j = tile + (t >> 5) * 8 + ((t >> 3) & 3);
        float pk[2][4][4];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            // Keep the full warp active for the reduction in the last tile.
            const int pool = min(j + 4 * b, nv_last - 1);
            const auto* r = pooled_row(pb, npb, ibase, n_base, itail, pool);
#pragma unroll
            for (int l = 0; l < 4; ++l)
#pragma unroll
                for (int i = 0; i < 4; ++i) pk[b][l][i] = h2f_(r[lane + 8 * l + 32 * i]);
        }
        for (int r = first_row; r < rows; ++r) {
            float sum[2] = {};
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float d[2][4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const float4 q = query[(r * IDX_HEADS + h) * 32 + lane + 8 * l];
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        float v = 0.f;
                        v += q.x * pk[b][l][0];
                        v += q.y * pk[b][l][1];
                        v += q.z * pk[b][l][2];
                        v += q.w * pk[b][l][3];
                        d[b][l] = v;
                    }
                }
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float v = (d[b][0] + d[b][2]) + (d[b][1] + d[b][3]);
#pragma unroll
                    for (int o = 4; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 8);
                    sum[b] += fmaxf(v, 0.f);
                }
            }
            const int nv = (p0 + r + 1) / KPOOL;
#pragma unroll
            for (int b = 0; b < 2; ++b)
                if (!lane && j + 4 * b < nv)
                    score[r * IDX_MAX_POOLS + j + 4 * b] = sum[b] * (1.f / sqrtf((float) IDX_DIM));
        }
    }
}

// 打分 v2（Claude）：与 k_idx_score_tiled 完全相同的算术（8 lane / 池、同样的局部加法与 xor 树），但每块先把 64 个池的池化键
// 以 uint4 合并读进共享内存（紧凑副本里相邻池连续；tail 池每池 16 个 uint4），再从共享内存取数；网格跨步、查询每块只拷一次。
// T=1 也走这里（与 idx_score_pool 逐位相同，tiled 版已对拍）。
constexpr int S2_THREADS = 256, S2_TILE = 64, S2_PAD = 136;   // 每池在共享内存占 136 个 f16（错开 bank）
__global__ void __launch_bounds__(S2_THREADS) k_idx_score_v2(const float* qi, const int32_t* pos_n, const uint16_t* ibase,
                                  int n_base, const uint16_t* itail, float* score, int rows, const uint16_t* pb, int npb) {
    pdl_sync();
    extern __shared__ float4 query[];
    __shared__ __align__(16) uint16_t pk_s[S2_TILE * S2_PAD];
    const int t = threadIdx.x, lane = t & 7;
    const int p0 = pos_n[0], nv_last = (p0 + rows) / KPOOL;
    if (nv_last <= IDX_TOPK / KPOOL || blockIdx.x * S2_TILE >= nv_last) return;
    const int first_row = max(0, (IDX_TOPK / KPOOL + 1) * KPOOL - 1 - p0);
    for (int i = first_row * IDX_HEADS * 32 + t; i < rows * IDX_HEADS * 32; i += S2_THREADS) {
        const float* q = qi + (i / 32) * IDX_DIM + (i & 31);
        query[i] = make_float4(q[0], q[32], q[64], q[96]);
    }
    for (int tile = blockIdx.x * S2_TILE; tile < nv_last; tile += gridDim.x * S2_TILE) {
        __syncthreads();   // 上一轮读完 pk_s；首轮保证 query 写完
        // 搬运：64 池 × 16 uint4
        for (int i = t; i < S2_TILE * 16; i += S2_THREADS) {
            const int pl = i >> 4, u = i & 15;
            const int pool = min(tile + pl, nv_last - 1);
            const uint16_t* r = pooled_row(pb, npb, ibase, n_base, itail, pool);
            *reinterpret_cast<uint4*>(&pk_s[pl * S2_PAD + u * 8]) = reinterpret_cast<const uint4*>(r)[u];
        }
        __syncthreads();
        // 计算：warp w 负责块内池 w*8 + ((t>>3)&3) 与 +4（同 tiled 版的 j / j+4 布局）
        const int pl0 = (t >> 5) * 8 + ((t >> 3) & 3);
        const int j = tile + pl0;
        float pk[2][4][4];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint16_t* r = &pk_s[(pl0 + 4 * b) * S2_PAD];
#pragma unroll
            for (int l = 0; l < 4; ++l)
#pragma unroll
                for (int i = 0; i < 4; ++i) pk[b][l][i] = h2f_(r[lane + 8 * l + 32 * i]);
        }
        for (int r = first_row; r < rows; ++r) {
            float sum[2] = {};
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float d[2][4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const float4 q = query[(r * IDX_HEADS + h) * 32 + lane + 8 * l];
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        float v = 0.f;
                        v += q.x * pk[b][l][0];
                        v += q.y * pk[b][l][1];
                        v += q.z * pk[b][l][2];
                        v += q.w * pk[b][l][3];
                        d[b][l] = v;
                    }
                }
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float v = (d[b][0] + d[b][2]) + (d[b][1] + d[b][3]);
#pragma unroll
                    for (int o = 4; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 8);
                    sum[b] += fmaxf(v, 0.f);
                }
            }
            const int nv = (p0 + r + 1) / KPOOL;
#pragma unroll
            for (int b = 0; b < 2; ++b)
                if (!lane && j + 4 * b < nv)
                    score[r * IDX_MAX_POOLS + j + 4 * b] = sum[b] * (1.f / sqrtf((float) IDX_DIM));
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
    constexpr int PER = IDX_SMALL_POOLS / 1024;   // 每线程负责连续 PER 个池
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

constexpr int SelectCTAs = 8, SelectThreads = 256, SelectWarps = SelectThreads / 32;
constexpr int GroupsPerCTA = (IDX_SMALL_POOLS + SelectCTAs * 32 - 1) / (SelectCTAs * 32);
static_assert(SelectWarps == SelectCTAs && SelectThreads == 256); // 32 histogram bins per rank
static_assert(GroupsPerCTA <= SelectThreads && KPOOL == 4);
static_assert(IDX_CELL_STRIDE % 4 == 0);

__device__ __forceinline__ void emit_pool(int32_t* cells, int slot, int pool) {
    const int c = pool * KPOOL;
    reinterpret_cast<int4*>(cells)[slot] = make_int4(c, c + 1, c + 2, c + 3);
}

__device__ __forceinline__ unsigned select_inclusive(unsigned x, unsigned* warp_sum) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sum[w] = x;
    __syncthreads();
    return x + __reduce_add_sync(0xffffffffu, lane < w ? warp_sum[lane] : 0u);
}

// One portable cluster per row. Rank order, then group order, then lane order
// is exactly pool ID order. Keys stay in local SMEM throughout selection.
__global__ void __cluster_dims__(SelectCTAs, 1, 1)
k_idx_select_cluster(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells) {
    pdl_sync();
    auto cluster = cooperative_groups::this_cluster();
    const int rank = cluster.block_rank(), r = blockIdx.y;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int p = pos_n[0] + r, nv = (p + 1) / KPOOL, tail = (p + 1) % KPOOL;
    const int top = min(nv, IDX_TOPK / KPOOL);
    cells += r * IDX_CELL_STRIDE;
    score += r * IDX_MAX_POOLS;
    if (rank == 0) {
        if (t < tail) cells[top * KPOOL + t] = p - t;
        if (!t) n_cells[r * IDX_COUNT_STRIDE] = top * KPOOL + tail;
    }
    if (nv <= IDX_TOPK / KPOOL) {
        if (!rank)
            for (int j = t; j < nv; j += blockDim.x)
                for (int k = 0; k < KPOOL; ++k) cells[KPOOL * j + k] = KPOOL * j + k;
        return;
    }

    __shared__ unsigned keys[32 * GroupsPerCTA], warp_sum[SelectWarps], local_diff;
    __shared__ unsigned hist[256], merged[4][32], choice, remaining, finished;
    const int groups = (nv + SelectCTAs * 32 - 1) / (SelectCTAs * 32);
    const int start = rank * groups * 32;
    const int length = max(0, min(groups * 32, nv - start));
    const unsigned anchor = idx_key(score[0]);
    if (t < 4 * 32) merged[w][lane] = 0;
    unsigned diff = 0;
    for (int i = t; i < length; i += SelectThreads) {
        unsigned key = idx_key(score[start + i]);
        keys[i] = key;
        diff |= key ^ anchor;
    }
    diff = __reduce_or_sync(0xffffffffu, diff);
    if (!lane) warp_sum[w] = diff;
    __syncthreads();
    if (!w) {
        diff = __reduce_or_sync(0xffffffffu, lane < SelectWarps ? warp_sum[lane] : 0u);
        if (!lane) local_diff = diff;
    }
    cluster.sync();
    diff = lane < SelectCTAs ? *cluster.map_shared_rank(&local_diff, lane) : 0u;
    diff = __reduce_or_sync(0xffffffffu, diff);
    if (!diff) {
        cluster.sync(); // peers have finished reading local_diff before any CTA exits
        for (int j = rank * SelectThreads + t; j < top; j += SelectCTAs * SelectThreads)
            emit_pool(cells, j, j);
        return;
    }

    // Skip all common leading bits. Rank d/32 owns bin d in DSM. A fresh
    // slice per digit lets us publish with one cluster fence and no reset race.
    unsigned mask = ~(0xffffffffu >> __clz(diff));
    unsigned prefix = anchor & mask, quota = top;
    int shift = max(0, 24 - __clz(diff));
    for (int pass = 0; ; ++pass) {
        hist[t] = 0;
        __syncthreads();
        for (int base = w * 32; base < length; base += SelectThreads) {
            const int i = base + lane;
            const unsigned key = i < length ? keys[i] : 0u;
            const unsigned live = __ballot_sync(0xffffffffu, i < length && (key & mask) == prefix);
            if (live & (1u << lane)) {
                const unsigned digit = (key >> shift) & 255;
                const unsigned peers = __match_any_sync(live, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(hist + digit, __popc(peers));
            }
        }
        __syncthreads();
        const unsigned local = hist[t];
        if (local) atomicAdd(cluster.map_shared_rank(&merged[pass][lane], w), local);
        cluster.sync();
        const int digit = 255 - t;
        const unsigned count = *cluster.map_shared_rank(&merged[pass][digit & 31], digit >> 5);
        const unsigned end = select_inclusive(count, warp_sum);
        if (end - count < quota && quota <= end) {
            choice = digit;
            remaining = quota - (end - count);
            finished = (end == quota || !shift);
        }
        __syncthreads();
        prefix |= choice << shift;
        quota = remaining;
        if (finished) break;
        mask |= 255u << shift;
        shift = max(0, shift - 8);
    }

    // For any prefix of IDs, output size = #greater + min(#equal, quota).
    // Two 16-bit counts fit through the entire exclusive scan: local sums
    // cover <=8192 pools, and at 65536 the last ID has <=65535 predecessors.
    __shared__ uint2 flags[GroupsPerCTA];
    __shared__ unsigned offsets[GroupsPerCTA], local_total, rank_base;
    const int ng = (length + 31) / 32;
    for (int g = w; g < ng; g += SelectWarps) {
        const int i = 32 * g + lane;
        const unsigned key = i < length ? keys[i] : 0u;
        const unsigned gt = __ballot_sync(0xffffffffu, i < length && key > prefix);
        const unsigned eq = __ballot_sync(0xffffffffu, i < length && key == prefix);
        if (!lane) flags[g] = make_uint2(gt, eq);
    }
    __syncthreads();
    const uint2 f = t < ng ? flags[t] : make_uint2(0, 0);
    const unsigned pair = __popc(f.x) + (unsigned(__popc(f.y)) << 16);
    const unsigned end = select_inclusive(pair, warp_sum);
    if (t < ng) offsets[t] = end - pair;
    if (t == SelectThreads - 1) local_total = end;
    cluster.sync();
    if (!w) {
        unsigned prior = lane < rank ? *cluster.map_shared_rank(&local_total, lane) : 0u;
        prior = __reduce_add_sync(0xffffffffu, prior);
        if (!lane) rank_base = prior;
    }
    cluster.sync(); // publish rank_base and finish all remote reads before exit
    for (int g = w; g < ng; g += SelectWarps) {
        const uint2 bits = flags[g];
        const unsigned bit = 1u << lane;
        const unsigned base = rank_base + offsets[g];
        const unsigned eq_before = (base >> 16) + __popc(bits.y & (bit - 1));
        if ((bits.x & bit) || ((bits.y & bit) && eq_before < quota)) {
            const unsigned gt_before = (base & 65535u) + __popc(bits.x & (bit - 1));
            emit_pool(cells, gt_before + min(eq_before, quota), start + 32 * g + lane);
        }
    }
}


// 池化键紧凑副本：池 j 的键在缓存行 4j+3 的后半（128 f16 = 16 个 uint4）
__global__ void k_idx_compact(const uint4* ibase, int npb, uint4* dst) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < npb * 16; i += gridDim.x * blockDim.x) {
        const int j = i >> 4, u = i & 15;
        dst[i] = ibase[(size_t) (KPOOL * j + KPOOL - 1) * 32 + 16 + u];
    }
}
// 选块的 cluster 多块版（M4 长上下文，Claude）：每行 C 个 CTA 组成一个 cluster，CTA c 负责池 [c·CHUNK, (c+1)·CHUNK)，
// 每线程连续 PER 个池。8 位基数选择，每轮各 CTA 局部直方图 → cluster.sync → 每个 CTA 经 DSM 汇总出相同的全局直方图，
// warp 级后缀和找阈值桶；阈值桶计数恰好等于剩余名额时提前结束。最后按 (CTA, 线程, 池) 顺序给被选池定位，
// 输出与 k_idx_select_rs 完全相同（集合相同，池编号升序）。
template <bool MultiRow, int C, int NT>
__device__ __forceinline__ void select_cl_body(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells) {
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
template <bool MultiRow, int C, int NT>
__global__ void __launch_bounds__(NT) k_idx_select_cl(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells) {
    pdl_sync();
    select_cl_body<MultiRow, C, NT>(score, pos_n, cells, n_cells);
}

// ---- 大池数选块的快速版（Claude）：抽样估阈值 -> 按编号顺序收集候选 -> 单 CTA 在候选里精确选择。
// 候选 = 全部 key >= T 的池；只要候选数 >= ntop，真正的前 ntop（分数降序、同分编号小优先）必然都在候选里，
// 候选按编号升序排列，"取 > K*，再取 == K* 的前 krem 个" 与全量算法逐位相同。候选数 < ntop 或 > SEL_CAP 时
// 整个 cluster 退回 select_cl_body（同一 kernel 内，cluster 一致）。
constexpr int SEL_CAP = 8192, SEL_SAMPLES = 2048;
__device__ int32_t g_sel_cj[2][VMAX_DEEP][SEL_CAP];   // [slot]：0 = 主模型，1 = MTP（可能并发）
__device__ unsigned g_sel_ck[2][VMAX_DEEP][SEL_CAP];

// 块内基数阈值：keys[0..n) 中按 key 降序第 need 个所在的 8 位前缀类。返回 prefix/mask 与 krem（类内还需取几个）。
template <int NT>
__device__ void block_thresh(const unsigned* keys, int n, unsigned need, unsigned& prefix, unsigned& mask, unsigned& krem,
                             unsigned* hist, unsigned* ws, unsigned* sh) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    prefix = 0; mask = 0; krem = need;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        for (int i = t; i < n; i += NT) {
            const unsigned k = keys[i];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        unsigned g = t < 256 ? hist[255 - t] : 0u, x = g;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31 && w < 8) ws[w] = x;
        __syncthreads();
        if (t < 256) {
            unsigned off = 0;
            for (int i = 0; i < w; ++i) off += ws[i];
            const unsigned sfx = x + off, above = sfx - g;
            if (above < krem && sfx >= krem) { sh[0] = 255u - t; sh[1] = above; sh[2] = g; }
        }
        __syncthreads();
        prefix |= sh[0] << shift; mask |= 255u << shift; krem -= sh[1];
        const bool done = sh[2] == krem;
        __syncthreads();
        if (done) break;
    }
}

template <bool MultiRow>
__global__ void __launch_bounds__(1024) k_idx_select_fast(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells, int slot) {
    pdl_sync();
    constexpr int C = 8, NT = 1024, NW = NT / 32;
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int c = (int) cluster.block_rank();
    const int rr = MultiRow ? blockIdx.y : 0;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int p = pos_n[0] + rr, nv = (p + 1) / KPOOL, ntail = (p + 1) % KPOOL;
    constexpr unsigned NTOP = IDX_TOPK / KPOOL;
    if (nv < 4 * SEL_SAMPLES) { select_cl_body<MultiRow, C, NT>(score, pos_n, cells, n_cells); return; }   // 小 nv：原算法（含全选）
    const float* sc = score + (MultiRow ? rr * IDX_MAX_POOLS : 0);
    __shared__ unsigned keys[SEL_CAP];   // 先放样本，再放候选（CTA 0）
    __shared__ unsigned hist[256], ws[NW], sh[3], s_cnt, s_tot, s_off;
    // 1. 抽样阈值（各 CTA 冗余算出同一个 T）：期望候选约 2.5 × NTOP
    for (int s = t; s < SEL_SAMPLES; s += NT) keys[s] = idx_key(sc[(int) ((long long) s * nv / SEL_SAMPLES)]);
    __syncthreads();
    unsigned need = (unsigned) min((long long) SEL_SAMPLES, ((long long) SEL_SAMPLES * NTOP * 5 / 2 + nv - 1) / nv);
    unsigned T, m0, k0;
    block_thresh<NT>(keys, SEL_SAMPLES, need, T, m0, k0, hist, ws, sh);
    // 2. 计数：CTA c 负责连续段 [lo, hi)，warp w 负责其中连续一段，每次合并读 32 个（ballot 保持编号顺序）
    const int per_cta = (nv + C - 1) / C, lo = c * per_cta, hi = min(nv, lo + per_cta);
    const int seg = ((per_cta + NW - 1) / NW + 31) & ~31;
    const int wlo = min(hi, lo + w * seg), whi = min(hi, wlo + seg);
    unsigned cnt = 0;
    for (int base = wlo; base < whi; base += 32) {
        const int j = base + lane;
        cnt += __popc(__ballot_sync(0xffffffffu, j < whi && idx_key(sc[j]) >= T));
    }
    if (lane == 0) ws[w] = cnt;
    __syncthreads();
    unsigned woff = 0, ctot = 0;
    for (int i = 0; i < NW; ++i) { const unsigned z = ws[i]; woff += i < w ? z : 0u; ctot += z; }
    if (t == 0) s_cnt = ctot;
    cluster.sync();
    if (t == 0) {
        unsigned off = 0, tot = 0;
        for (int r = 0; r < C; ++r) { const unsigned v = *cluster.map_shared_rank(&s_cnt, r); off += r < c ? v : 0u; tot += v; }
        s_off = off; s_tot = tot;
    }
    cluster.sync();   // 远端读完；s_off / s_tot 对本块可见
    const unsigned tot = s_tot;
    if (tot < NTOP || tot > SEL_CAP) { select_cl_body<MultiRow, C, NT>(score, pos_n, cells, n_cells); return; }   // cluster 一致
    // 3. 按编号顺序写候选
    {
        unsigned run = s_off + woff;
        const unsigned lt = (1u << lane) - 1u;
        for (int base = wlo; base < whi; base += 32) {
            const int j = base + lane;
            const unsigned k = j < whi ? idx_key(sc[j]) : 0u;
            const bool f = j < whi && k >= T;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (f) { const unsigned pos = run + __popc(bal & lt); g_sel_cj[slot][rr][pos] = j; g_sel_ck[slot][rr][pos] = k; }
            run += __popc(bal);
        }
    }
    __threadfence();
    cluster.sync();
    if (c != 0) return;
    // 4. CTA 0：候选内精确选择
    const int n = (int) tot;
    for (int i = t; i < n; i += NT) keys[i] = g_sel_ck[slot][rr][i];
    __syncthreads();
    unsigned prefix, mask, krem;
    block_thresh<NT>(keys, n, NTOP, prefix, mask, krem, hist, ws, sh);
    constexpr int PER3 = SEL_CAP / NT;
    const int i0 = t * PER3;
    unsigned ngt = 0, neq = 0;
#pragma unroll
    for (int q = 0; q < PER3; ++q) {
        const int i = i0 + q;
        if (i < n) { const unsigned km = keys[i] & mask; ngt += km > prefix; neq += km == prefix; }
    }
    const unsigned v = (ngt << 16) | neq;
    unsigned x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) ws[w] = x;
    __syncthreads();
    unsigned woff2 = 0;
    for (int i = 0; i < w; ++i) woff2 += ws[i];
    const unsigned ex = x - v + woff2;
    unsigned geq = ex & 0xffffu;
    unsigned opos = (ex >> 16) + min(krem, ex & 0xffffu);
    if constexpr (MultiRow) { cells += rr * IDX_CELL_STRIDE; n_cells += rr * IDX_COUNT_STRIDE; }
#pragma unroll
    for (int q = 0; q < PER3; ++q) {
        const int i = i0 + q;
        if (i >= n) break;
        const unsigned km = keys[i] & mask;
        bool sel = km > prefix;
        if (km == prefix) { sel = geq < krem; ++geq; }
        if (sel) {
            const int j = g_sel_cj[slot][rr][i];
            for (int k = 0; k < KPOOL; ++k) cells[KPOOL * opos + k] = KPOOL * j + k;
            ++opos;
        }
    }
    if (t < ntail) cells[KPOOL * NTOP + t] = p - t;
    if (t == 0) *n_cells = KPOOL * NTOP + ntail;
}

}  // namespace

void idx_prep(const float* kraw, const float* qraw, const float* qnw, const float* knw, const int32_t* pos_n,
              const uint16_t* ibase, int n_base, uint16_t* itail, float* qi, cudaStream_t st, int rows) {
    q4d_launch(rows > 1 ? k_idx_prep<true> : k_idx_prep<false>, dim3(1, rows), IDX_DIM, 0,
               st, kraw, qraw, qnw, knw, pos_n, ibase, n_base, itail, qi);
}
void idx_compact_pooled(const uint16_t* ibase, int npb, uint16_t* dst, cudaStream_t st) {
    if (npb <= 0) return;
    k_idx_compact<<<1024, 256, 0, st>>>((const uint4*) ibase, npb, (uint4*) dst);
    Q4D_CK(cudaGetLastError());
}
void idx_score(const float* qi, const int32_t* pos_n, const uint16_t* ibase, int n_base, const uint16_t* itail, int max_pools,
               float* score, cudaStream_t st, int rows, const uint16_t* pb, int npb) {
    static const bool v2 = [] { const char* e = std::getenv("Q4D_IDXSCORE_V2"); return !(e && e[0] == '0'); }();
    static const bool old_any = [] { const char* e = std::getenv("Q4D_IDXSCORE_OLD"); return e && e[0] == '1'; }();
    if (v2 && !old_any && rows >= 1 && rows <= VMAX_DEEP) {   // T=1 与多行都走 v2（Q4D_IDXSCORE_V2=0 回到 tiled / 逐 warp 版）
        const int tiles = (max_pools + S2_TILE - 1) / S2_TILE;
        const int blocks = std::min(tiles, 170 * 6);
        q4d_launch(k_idx_score_v2, blocks, S2_THREADS, rows * IDX_HEADS * IDX_DIM * sizeof(float),
                   st, qi, pos_n, ibase, n_base, itail, score, rows, pb, npb);
        return;
    }
    if (rows > 1 && rows <= VMAX_DEEP) {
        static const bool old = [] { const char* e = std::getenv("Q4D_IDXSCORE_OLD"); return e && e[0] == '1'; }();
        if (!old) {
            const int tiles = (max_pools + ScoreTile - 1) / ScoreTile;
            q4d_launch(k_idx_score_tiled, tiles, ScoreThreads, rows * IDX_HEADS * IDX_DIM * sizeof(float),
                       st, qi, pos_n, ibase, n_base, itail, score, rows, pb, npb);
            return;
        }
    }
    int blocks = (max_pools + 7) / 8;
    // 多行原来限制 64 块（全选路径时少些空块），96K 上下文时 2.4 万个池只有 64 块在扫（10 层 269 µs）。空块提前退出，代价很小。
    q4d_launch(rows > 1 ? k_idx_score<true> : k_idx_score<false>, dim3(blocks, rows), 256, 0,
               st, qi, pos_n, ibase, n_base, itail, score, pb, npb);
}
void idx_select(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells, cudaStream_t st, int rows, int max_pools, int slot) {
    if (max_pools > IDX_SMALL_POOLS) {   // 大池数（> 128K 上下文）：8 CTA cluster × 1024 线程，每线程 32 个池
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(8, rows); cfg.blockDim = dim3(1024); cfg.stream = st;
        cudaLaunchAttribute at[2]{};
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at; cfg.numAttrs = pdl_enabled() ? 2 : 1;
        static const bool slow = [] { const char* e = std::getenv("Q4D_IDXSEL_FAST"); return e && e[0] == '0'; }();   // 0 = 只用全量版
        if (slow) Q4D_CK(cudaLaunchKernelEx(&cfg, rows > 1 ? k_idx_select_cl<true, 8, 1024> : k_idx_select_cl<false, 8, 1024>, score, pos_n, cells, n_cells));
        else Q4D_CK(cudaLaunchKernelEx(&cfg, rows > 1 ? k_idx_select_fast<true> : k_idx_select_fast<false>, score, pos_n, cells, n_cells, slot & 1));
        return;
    }
    static const bool old = [] { const char* e = std::getenv("Q4D_IDXSEL_OLD"); return e && e[0] == '1'; }();
    if (old) { q4d_launch(rows > 1 ? k_idx_select<true> : k_idx_select<false>, dim3(1, rows), 1024, 0, st, score, pos_n, cells, n_cells); return; }
    static const bool old2 = [] { const char* e = std::getenv("Q4D_IDXSEL_OLD2"); return e && e[0] == '1'; }();
    if (old2) {
        q4d_launch(rows > 1 ? k_idx_select_rs<true> : k_idx_select_rs<false>, dim3(1, rows), 1024, 0,
                   st, score, pos_n, cells, n_cells);
        return;
    }
    q4d_launch(k_idx_select_cluster, dim3(SelectCTAs, rows), SelectThreads, 0, st, score, pos_n, cells, n_cells);
}

}  // namespace q4d
