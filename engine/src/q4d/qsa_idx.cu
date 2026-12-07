// QSA 索引器：语义见 docs/MODEL-SEMANTICS.md「索引器」。
// 缓存行布局与 llama.cpp 一致：[raw 128 | pooled 128]，F16；池化键只写在块最后一个成员的行里。
// 所有长度从设备端 pos_n 推出，便于 CUDA graph 捕获。
#include "launch.cuh"
#include "qsa_idx.cuh"
#include <cstdlib>
#include <cuda_fp16.h>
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
            for (int i = 0; i < PER; ++i) {   // warp 内同桶合并后每桶一次原子加（分数高位大多相同，直接加会严重冲突）
                const int j = t * PER + i;
                const bool act = j < nv && (key[i] & mask) == prefix;
                const unsigned bin = act ? (key[i] >> shift) & 255 : 256u;
                const unsigned peers = __match_any_sync(0xffffffffu, bin);
                if (act && (__ffs(peers) - 1) == lane) atomicAdd(&hist[bin], (unsigned) __popc(peers));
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
    q4d_launch(rows > 1 ? k_idx_score<true> : k_idx_score<false>, dim3(blocks, rows), 256, 0,
               st, qi, pos_n, ibase, n_base, itail, score);
}
void idx_select(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells, cudaStream_t st, int rows) {
    static const bool old = [] { const char* e = std::getenv("Q4D_IDXSEL_OLD"); return e && e[0] == '1'; }();
    if (old) { q4d_launch(rows > 1 ? k_idx_select<true> : k_idx_select<false>, dim3(1, rows), 1024, 0, st, score, pos_n, cells, n_cells); return; }
    q4d_launch(rows > 1 ? k_idx_select_rs<true> : k_idx_select_rs<false>, dim3(1, rows), 1024, 0, st, score, pos_n, cells, n_cells);   // 基数选择（默认）
}

}  // namespace q4d
