#include "launch.cuh"
#include "kernels.cuh"
#include "gemv.cuh"
#include <cuda/atomic>
#include <cmath>

namespace q4d {

namespace {

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// 整块求和（blockDim 为 32 的倍数，≤ 1024）；结果广播给所有线程
__device__ float block_sum(float v) {
    __shared__ float sh[32];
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
__device__ float block_max(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < nw; ++i) t = fmaxf(t, sh[i]);
    return t;
}


// 与 gemv2 的 k_quantize_q8_1 逐位一致的 warp 级量化（32 个连续元素 -> 一个 Q8_1Block）
__device__ __forceinline__ void quant_warp_q8_1(float v, Q8_1Block* out) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = __fdiv_rn(amax, 127.f);
    const int q = d == 0.f ? 0 : (int) roundf(__fdiv_rn(v, d));
    reinterpret_cast<unsigned char*>(out->qs)[lane] = (unsigned char) q;
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) { out->d = d; out->s = d * sum; }
}

// ---------------------------------------------------------------- HC
__global__ void k_hc_norm(const float* R, const float* w, float* xn) {
    pdl_sync();
    const int s = blockIdx.x;
    const float* r = R + s * N_EMBD;
    float ss = 0.f;
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) ss += r[d] * r[d];
    ss = block_sum(ss);
    const float sc = 1.f / sqrtf(ss / N_EMBD + RMS_EPS);
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) xn[s * N_EMBD + d] = r[d] * sc * w[s * N_EMBD + d];
}
__global__ void k_hc_lo(const float* v, int n_lo, float* lo, float* inj) {
    pdl_sync();
    const int i = threadIdx.x;
    if (i < n_lo) lo[i] = silu(v[i] * (1.f / HC));
    if (inj && i < HC) inj[i] = v[n_lo + i] * (1.f / HC);
}
__global__ void k_hc_lo_ss(const float* P, int rows, const float* ss, float* lo, float* v) {
    pdl_sync();
    __shared__ float sc[HC];
    if (threadIdx.x < HC) {
        float t = 0.f;
        for (int p = 0; p < 8; ++p) t += ss[threadIdx.x * 8 + p];
        sc[threadIdx.x] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        float x = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) x += sc[s] * P[s * rows + i];
        v[i] = x;
        if (i < HC_LR) lo[i] = silu(x * (1.f / HC));
    }
}
__device__ __forceinline__ void hc_prefetch_up(const uint8_t* W, size_t row_bytes, int d0) {
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const int s = i / 32, d = d0 + i % 32;
        const char* p = (const char*) (W + (size_t) (s * N_EMBD + d) * row_bytes);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 128));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
    }
}

template <bool MR> __global__ void __launch_bounds__(1024) k_hc_up_mix(const uint8_t* W, size_t row_bytes, const float* P, int rows,
                                                    const float* ss, const float* xw, float* mixed, float* v, Q8_1Block* qm,
                                                    HcRows ro) {
    if constexpr (MR) {
        const size_t y = blockIdx.y;
        P += y * ro.P; ss += y * ro.ss; xw += y * ro.xw; mixed += y * ro.mixed; v += y * ro.v;
        if (qm) qm += y * ro.qm;
    }
    const int d0 = blockIdx.x * 32;
    hc_prefetch_up(W, row_bytes, d0);
    pdl_sync();
    __shared__ float sc[HC];
    __shared__ float lo[HC_LR];
    __shared__ float mo[32];
    if (threadIdx.x < HC) {
        float t = 0.f;
        for (int p = 0; p < 8; ++p) t += ss[threadIdx.x * 8 + p];
        sc[threadIdx.x] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    if (threadIdx.x < HC_LR) {
        const int i = threadIdx.x;   // 前 256 线程算 256 个 lo
        float x = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) x += sc[s] * P[s * rows + i];
        lo[i] = silu(x * (1.f / HC));
        if (blockIdx.x == 0) { v[i] = x; if (i < rows - HC_LR) { float y = 0.f; for (int s = 0; s < HC; ++s) y += sc[s] * P[s * rows + HC_LR + i]; v[HC_LR + i] = y; } }
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int d = d0 + warp;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const uint8_t* row = W + (size_t) (s * N_EMBD + d) * row_bytes;
        float g = 0.f;
#pragma unroll
        for (int b = 0; b < HC_LR / 32; ++b) {
            const uint8_t* blk = row + b * 34;
            g += __half2float(__ushort_as_half(*(const uint16_t*) blk)) * (float) ((const int8_t*) (blk + 2))[lane] * lo[b * 32 + lane];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o);
        const int i = s * N_EMBD + d;
        m += xw[i] * sc[s] * sigm(g);
    }
    if (lane == 0) { mixed[d] = m * (1.f / HC); mo[warp] = m * (1.f / HC); }
    if (qm) {
        __syncthreads();
        if (warp == 0) quant_warp_q8_1(mo[lane], qm + blockIdx.x);
    }
}

__device__ __forceinline__ float hc_scaled_dot(const float* P, int rows, int i, const float* sc) {
    float x = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) x += sc[s] * P[s * rows + i];
    return x;
}

template <int T> __global__ void __launch_bounds__(1024)
k_hc_up_mix_rows(const uint8_t* W, size_t row_bytes, const float* P, int rows,
                 const float* ss, const float* xw, float* mixed, float* v, Q8_1Block* qm, HcRows ro) {
    const int d0 = blockIdx.x * 32;
    hc_prefetch_up(W, row_bytes, d0);
    pdl_sync();
    __shared__ float sc[T][HC], lo[T][HC_LR], mo[T][32];
    const int tid = threadIdx.x;
    if (tid < T * HC) sc[tid / HC][tid % HC] = hc_rms_scale(ss + (tid / HC) * ro.ss, tid % HC);
    __syncthreads();
    if (tid < T * HC_LR) {
        const int t = tid / HC_LR, i = tid % HC_LR;
        const float* pt = P + t * ro.P;
        const float x = hc_scaled_dot(pt, rows, i, sc[t]);
        lo[t][i] = silu(x * (1.f / HC));
        if (blockIdx.x == 0) {
            v[t * ro.v + i] = x;
            if (i < rows - HC_LR) v[t * ro.v + HC_LR + i] = hc_scaled_dot(pt, rows, HC_LR + i, sc[t]);
        }
    }
    __syncthreads();
    const int warp = tid / 32, lane = tid % 32, d = d0 + warp;
    float m[T] = {};
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int i = s * N_EMBD + d;
        const uint8_t* row = W + i * row_bytes;
        float g[T] = {};
#pragma unroll
        for (int b = 0; b < HC_LR / 32; ++b) {
            const float weight = q8_weight(row + b * 34, lane);
#pragma unroll
            for (int t = 0; t < T; ++t) g[t] += weight * lo[t][b * 32 + lane];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) m[t] += xw[t * ro.xw + i] * sc[t][s] * sigm(warp_sum(g[t]));
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) mixed[t * ro.mixed + d] = mo[t][warp] = m[t] * (1.f / HC);
    }
    if (qm) {
        __syncthreads();
        if (warp < T) quant_warp_q8_1(mo[warp][lane], qm + warp * ro.qm + blockIdx.x);
    }
}

constexpr int HC_FUSE_D = 16, HC_FUSE_THREADS = HC_FUSE_D * 32;
constexpr int HC_FUSE_TILES = N_EMBD / HC_FUSE_D, HC_FUSE_GROUP = 16;
constexpr int HC_FUSE_GROUPS = HC_FUSE_TILES / HC_FUSE_GROUP;
constexpr int HC_UP_ROW_BYTES = HC_LR / 32 * 34;
constexpr unsigned long long HC_FUSE_ARRIVE = 1ull << HC_FUSE_GROUP;
constexpr unsigned long long HC_FUSE_READY = 1ull << 32;
constexpr unsigned long long HC_FUSE_RETIRED = HC_FUSE_ARRIVE - 1;
static_assert(HC_FUSE_TILES * 2 == HC_LR && HC_FUSE_THREADS / 32 == 2 * HC * 2);
static_assert(HC_UP_ROW_BYTES % sizeof(uint4) == 0);

using HcAtomic = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
using HcGroupAtomic = cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>;

// The two warps for each (row, route) see the same even/odd Q8 blocks as split-K.
__device__ __forceinline__ void hc_fused_down(const WView& down, const float* xw, int r0,
                                              float* partial, const float* sc, float* v, float* lo) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = r0 + warp / (HC * 2), s = (warp / 2) % HC;
    const uint8_t* row = down.p + r * down.row_bytes + s * (N_EMBD / 32 * 34);
    const float acc = row_dot(row, WType::Q8_0, N_EMBD, xw + s * N_EMBD, lane, warp % 2, 2);
    if (lane == 0) partial[warp] = acc;
    __syncthreads();
    if (threadIdx.x < 2) {
        const int i = threadIdx.x;
        float x = 0.f;
#pragma unroll
        for (int route = 0; route < HC; ++route) {
            const int w = (i * HC + route) * 2;
            const float p = partial[w] + partial[w + 1];
            x += sc[route] * p;
        }
        v[r0 + i] = x;
        if (r0 < HC_LR) lo[r0 + i] = silu(x * (1.f / HC));
    }
}

// A 16-channel tile has one warp per channel. The second half to publish mixed[]
// runs the original 32-lane quantizer on both halves and clears their rendezvous bit.
template <bool Staged> __device__ __forceinline__ void hc_fused_up(
    const uint8_t* W, const uint8_t* weights, int tile, const float* sc, const float* lo,
    const float* xw, float* mixed, Q8_1Block* qm, HcFuseScratch* scratch, bool& quantize) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int d = tile * HC_FUSE_D + warp;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int i = s * N_EMBD + d;
        const uint8_t* row = Staged ? weights + (s * HC_FUSE_D + warp) * HC_UP_ROW_BYTES : W + i * HC_UP_ROW_BYTES;
        float g = 0.f;
#pragma unroll
        for (int b = 0; b < HC_LR / 32; ++b) g += q8_weight(row + b * 34, lane) * lo[b * 32 + lane];
        m += xw[i] * sc[s] * sigm(warp_sum(g));
    }
    if (lane == 0) mixed[d] = m * (1.f / HC);
    if (qm) {
        const int pair = tile / 2;
        __syncthreads();
        if (threadIdx.x == 0)
            quantize = HcAtomic(scratch->quant_pairs[pair]).fetch_xor(1, cuda::memory_order_acq_rel) != 0;
        __syncthreads();
        if (warp == 0 && quantize) quant_warp_q8_1(mixed[pair * 32 + lane], qm + pair);
        __syncthreads();  // The recovery path can immediately reuse quantize.
    }
}

__global__ void __launch_bounds__(HC_FUSE_THREADS) k_hc_mix_fused(
    WView down, const uint8_t* up, const float* ss, const float* xw, float* mixed, float* v,
    Q8_1Block* qm, HcFuseScratch* scratch) {
    constexpr int TileVecs = HC_FUSE_D * HC_UP_ROW_BYTES / sizeof(uint4);
    __shared__ __align__(16) uint8_t weights[HC * TileVecs * sizeof(uint4)];
    __shared__ float sc[HC], partial[HC_FUSE_D], inject_partial[HC_FUSE_D], lo[HC_LR];
    __shared__ unsigned retired[HC_FUSE_GROUPS];
    __shared__ bool last, active, quantize;
    const int tid = threadIdx.x, tile = blockIdx.x, group = tile / HC_FUSE_GROUP;
    // Each route's contiguous 16-row slice is 16-byte aligned. Stage only immutable
    // up weights before the PDL wait and overlap their transfer with down.
    for (int i = tid; i < HC * TileVecs; i += HC_FUSE_THREADS) {
        const int s = i / TileVecs;
        const uint8_t* src = up + (s * N_EMBD + tile * HC_FUSE_D) * HC_UP_ROW_BYTES + (i % TileVecs) * sizeof(uint4);
        const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(weights + i * sizeof(uint4)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();
    if (tid < HC) sc[tid] = hc_rms_scale(ss, tid);
    hc_fused_down(down, xw, tile * 2, partial, sc, v, scratch->lo);
    if (down.out > HC_LR && tile < HC / 2)
        hc_fused_down(down, xw, HC_LR + tile * 2, inject_partial, sc, v, scratch->lo);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    HcGroupAtomic state(scratch->groups[group].state);
    if (tid == 0) {
        const auto prior = state.fetch_add(HC_FUSE_ARRIVE, cuda::memory_order_acq_rel);
        last = ((prior >> HC_FUSE_GROUP) + 1 == HC_FUSE_GROUP) &&
               HcAtomic(scratch->arrived_groups).fetch_add(1, cuda::memory_order_acq_rel) == HC_FUSE_GROUPS - 1;
        active = true;
    }
    __syncthreads();
    if (last) {
        if (tid < HC_FUSE_GROUPS) {
            HcGroupAtomic other(scratch->groups[tid].state);
            retired[tid] = other.fetch_or(HC_FUSE_READY, cuda::memory_order_acq_rel) & HC_FUSE_RETIRED;
        }
    } else if (tid == 0) {
        unsigned long long ready = state.load(cuda::memory_order_acquire);
        for (int attempt = 0; attempt < 32 && !(ready & HC_FUSE_READY); ++attempt) {
            __nanosleep(128);
            ready = state.load(cuda::memory_order_acquire);
        }
        if (!(ready & HC_FUSE_READY)) {
            // The RMW orders retirement against READY. The last producer takes
            // this tile iff this CTA retires before READY is published.
            const auto bit = 1ull << (tile % HC_FUSE_GROUP);
            active = (state.fetch_or(bit, cuda::memory_order_acq_rel) & HC_FUSE_READY) != 0;
        }
    }
    __syncthreads();

    if (active) {
        if (tid < HC_LR) lo[tid] = scratch->lo[tid];
        __syncthreads();
        hc_fused_up<true>(up, weights, tile, sc, lo, xw, mixed, qm, scratch, quantize);
        if (last) {
            // A CTA can leave while other producers are still queued. The final
            // producer covers those up tiles, so correctness needs no residency assumption.
            for (int g = 0; g < HC_FUSE_GROUPS; ++g) {
                for (unsigned mask = retired[g]; mask; mask &= mask - 1) {
                    const int missed = g * HC_FUSE_GROUP + __ffs(mask) - 1;
                    hc_fused_up<false>(up, nullptr, missed, sc, lo, xw, mixed, qm, scratch, quantize);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0 && HcAtomic(scratch->finished).fetch_add(1, cuda::memory_order_acq_rel) == HC_FUSE_TILES - 1) {
        for (int g = 0; g < HC_FUSE_GROUPS; ++g) HcGroupAtomic(scratch->groups[g].state).store(0, cuda::memory_order_relaxed);
        HcAtomic(scratch->arrived_groups).store(0, cuda::memory_order_relaxed);
        HcAtomic(scratch->finished).store(0, cuda::memory_order_relaxed);
    }
}
__global__ void k_hc_mix_out(const float* xn, const float* gate, float* mixed) {
    pdl_sync();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N_EMBD) return;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) m += xn[s * N_EMBD + d] * sigm(gate[s * N_EMBD + d]);
    mixed[d] = m * (1.f / HC);
}
__global__ void k_hc_combine(float* R, const float* y, const float* inj) {
    pdl_sync();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HC * N_EMBD) return;
    const int s = i / N_EMBD, d = i % N_EMBD;
    R[i] += y[d] * 2.f * sigm(inj[s]);
}
__global__ void k_hc_init(float* R, const float* x0) {
    pdl_sync();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HC * N_EMBD) R[i] = x0[i % N_EMBD];
}


// ---------------------------------------------------------------- HC 融合版
// grid 32 x 256：块 b 覆盖元素 [256b, 256b+256)，属于第 b/8 路的第 b%8 片
__global__ void k_hc_init_ss(float* R, const float* x0, float* ss, const float* wn, float* xw) {
    pdl_sync();
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float v = x0[i % N_EMBD];
    R[i] = v; xw[i] = v * wn[i];
    const float t = block_sum(v * v);
    if (threadIdx.x == 0) ss[blockIdx.x] = t;
}
template <bool MR> __global__ void k_hc_combine_ss(float* R, const float* y, const float* ye, const float* shg, const float* v, float* ss,
                                const float* wn, float* xw, HcRows ro) {
    if constexpr (MR) {
        const size_t r = blockIdx.y;
        R += r * ro.R; v += r * ro.v; ss += r * ro.ss; xw += r * ro.xw;
        if (y) y += r * ro.y;
        if (ye) ye += r * ro.ye;
        if (shg) shg += r * ro.shg;
    }
    pdl_sync();
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int s = i / N_EMBD, d = i % N_EMBD;
    float yy;
    if (y) yy = y[d];
    else {
        yy = 0.f;
        if (MR && ro.umap) {   // 并集输出按行取（与先 gather 再求和逐位相同：同样的加法顺序）
            const int r = blockIdx.y;
#pragma unroll
            for (int k = 0; k < TOPK; ++k) yy += ro.yd[((size_t) ro.umap[r * 8 + k] * ro.vmax + r) * N_EMBD + d];
        } else {
#pragma unroll
            for (int k = 0; k < TOPK; ++k) yy += ye[k * N_EMBD + d];
        }
        yy += ye[TOPK * N_EMBD + d] * sigm(shg[0]);
    }
    const float r = R[i] + yy * 2.f * sigm(v[HC_LR + s] * (1.f / HC));
    R[i] = r; xw[i] = r * wn[i];
    const float t = block_sum(r * r);
    if (threadIdx.x == 0) ss[blockIdx.x] = t;
}
__global__ void k_hc_xn(const float* xw, const float* ss, float* xn) {
    pdl_sync();
    __shared__ float sc[HC];
    if (threadIdx.x < HC) {
        float t = 0.f;
        for (int p = 0; p < 8; ++p) t += ss[threadIdx.x * 8 + p];
        sc[threadIdx.x] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    xn[i] = xw[i] * sc[i / N_EMBD];
}
__global__ void k_mtp_input(const float* e, const float* h, const float* enorm, const float* hnorm, float* X) {
    pdl_sync();
    const int s = blockIdx.x;   // 4 路；每块同时算 e 的 norm（冗余，极小）
    float se = 0.f, sh = 0.f;
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) { se += e[d] * e[d]; const float v = h[s * N_EMBD + d]; sh += v * v; }
    se = block_sum(se); sh = block_sum(sh);
    const float re = 1.f / sqrtf(se / N_EMBD + RMS_EPS), rh = 1.f / sqrtf(sh / N_EMBD + RMS_EPS);
    float* x = X + (size_t) s * 2 * N_EMBD;
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) {
        x[d] = e[d] * re * enorm[d];
        x[N_EMBD + d] = h[s * N_EMBD + d] * rh * hnorm[s * N_EMBD + d];
    }
}
__global__ void k_hc_ss(const float* R, float* ss, const float* wn, float* xw) {
    pdl_sync();
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float r = R[i];
    xw[i] = r * wn[i];
    const float t = block_sum(r * r);
    if (threadIdx.x == 0) ss[blockIdx.x] = t;
}
__global__ void k_hc_mix_out_ss(const float* xw, const float* ss, const float* gate, float* mixed) {
    pdl_sync();
    __shared__ float sc[HC];
    if (threadIdx.x < HC) {
        float t = 0.f;
        for (int p = 0; p < 8; ++p) t += ss[threadIdx.x * 8 + p];
        sc[threadIdx.x] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N_EMBD) return;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) { const int i = s * N_EMBD + d; m += xw[i] * sc[s] * sigm(gate[i]); }
    mixed[d] = m * (1.f / HC);
}
// 64 个块 x 128 线程：块 0..31 为 q/k 头（conv+silu+l2norm），32..63 为 v 通道组（conv+silu）；块 0 顺带算 gates
__global__ void k_gdn_pre(const float* qkv, const float* cs, const float* w, float* c, const float* ba, const float* dt,
                          const float* a, float* beta, float* g, float* cso) {
    pdl_sync();
    const int b = blockIdx.x, t = threadIdx.x;
    const int ch = b * GDN_S + t;
    const float s0 = cs[ch * 3 + 0], s1 = cs[ch * 3 + 1], s2 = cs[ch * 3 + 2], x = qkv[ch];
    const float* ww = w + ch * GDN_CONV;
    const float o = silu(s0 * ww[0] + s1 * ww[1] + s2 * ww[2] + x * ww[3]);
    __syncthreads();   // 原地更新时（cso == cs）先让本块都读完
    cso[ch * 3 + 0] = s1; cso[ch * 3 + 1] = s2; cso[ch * 3 + 2] = x;
    if (b < 2 * GDN_HK) {
        const float ssq = block_sum(o * o);
        c[ch] = o / sqrtf(ssq + RMS_EPS);
    } else {
        c[ch] = o;
    }
    if (b == 0 && t < GDN_HV) {
        beta[t] = sigm(ba[t]);
        const float xx = ba[GDN_HV + t] + dt[t];
        const float sp = xx > 20.f ? xx : logf(1.f + expf(xx));
        g[t] = sp * a[t];
    }
}

// ---------------------------------------------------------------- GDN
__global__ void k_gdn_conv(const float* qkv, float* cs, const float* w, float* c) {
    pdl_sync();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= GDN_QKV) return;
    const float s0 = cs[ch * 3 + 0], s1 = cs[ch * 3 + 1], s2 = cs[ch * 3 + 2], x = qkv[ch];
    const float* ww = w + ch * GDN_CONV;
    const float o = s0 * ww[0] + s1 * ww[1] + s2 * ww[2] + x * ww[3];
    cs[ch * 3 + 0] = s1; cs[ch * 3 + 1] = s2; cs[ch * 3 + 2] = x;
    c[ch] = silu(o);
}
__global__ void k_l2norm_heads(float* c) {
    pdl_sync();   // 32 个头（16 q + 16 k），每头 128
    float* x = c + blockIdx.x * GDN_S;
    const float v = x[threadIdx.x];
    const float ss = block_sum(v * v);
    x[threadIdx.x] = v / sqrtf(ss + RMS_EPS);
}
__global__ void k_gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g) {
    pdl_sync();
    const int h = threadIdx.x;
    if (h >= GDN_HV) return;
    beta[h] = sigm(ba[h]);
    const float x = ba[GDN_HV + h] + dt[h];
    const float sp = x > 20.f ? x : logf(1.f + expf(x));
    g[h] = sp * a[h];
}
// 每个块处理一个 v 头的 32 行（行之间相互独立）；状态片先合并读入 smem（行距 129 避免 bank 冲突）
constexpr int GDN_ROWS = 32;
__global__ void __launch_bounds__(256) k_gdn_recur(const float* S, const float* c, const float* beta, const float* g, float* o,
                                                   float* So) {
    pdl_sync();
    const int h = blockIdx.x, j0 = blockIdx.y * GDN_ROWS, kh = h % GDN_HK, t = threadIdx.x;
    __shared__ float q[GDN_S], k[GDN_S];
    __shared__ float M[GDN_ROWS][GDN_S + 1];
    __shared__ float part[GDN_ROWS][8];
    if (t < GDN_S) { q[t] = c[kh * GDN_S + t]; k[t] = c[GDN_HK * GDN_S + kh * GDN_S + t]; }
    const float* base = S + (size_t) h * GDN_S * GDN_S + (size_t) j0 * GDN_S;
    float* obase = So + (size_t) h * GDN_S * GDN_S + (size_t) j0 * GDN_S;
    const float e = expf(g[h]);
    for (int i = t; i < GDN_ROWS * GDN_S; i += 256) M[i / GDN_S][i % GDN_S] = base[i] * e;
    __syncthreads();
    // 每行 8 个线程分担 128 列：线程 (row = t/8, part = t%8) 处理列 part, part+8, ...
    const int row = t / 8, pt = t % 8;
    float dk = 0.f;
    for (int i = pt; i < GDN_S; i += 8) dk += M[row][i] * k[i];
    dk += __shfl_xor_sync(0xffffffffu, dk, 1); dk += __shfl_xor_sync(0xffffffffu, dk, 2); dk += __shfl_xor_sync(0xffffffffu, dk, 4);
    const int j = j0 + row;
    const float d = (c[2 * GDN_HK * GDN_S + h * GDN_S + j] - dk) * beta[h];
    float acc = 0.f;
    for (int i = pt; i < GDN_S; i += 8) { const float m = M[row][i] + k[i] * d; M[row][i] = m; acc += m * q[i]; }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1); acc += __shfl_xor_sync(0xffffffffu, acc, 2); acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    if (pt == 0) o[h * GDN_S + j] = acc * (1.f / sqrtf((float) GDN_S));
    __syncthreads();
    for (int i = t; i < GDN_ROWS * GDN_S; i += 256) obase[i] = M[i / GDN_S][i % GDN_S];
    (void) part;
}
// 多行版（M3 verify）：状态片只读一次，按行顺序推进，每行都把状态写到自己的快照槽。每步运算与单行 kernel 相同 -> 逐位一致。
__global__ void __launch_bounds__(256) k_gdn_recur_rows(const float* S, GdnRows gr) {
    pdl_sync();
    const int h = blockIdx.x, j0 = blockIdx.y * GDN_ROWS, kh = h % GDN_HK, t = threadIdx.x;
    __shared__ float q[GDN_S], k[GDN_S];
    __shared__ float M[GDN_ROWS][GDN_S + 1];
    const float* base = S + (size_t) h * GDN_S * GDN_S + (size_t) j0 * GDN_S;
    for (int i = t; i < GDN_ROWS * GDN_S; i += 256) M[i / GDN_S][i % GDN_S] = base[i];
    const int row = t / 8, pt = t % 8, j = j0 + row;
    for (int r = 0; r < gr.n; ++r) {
        const float* c = gr.c + r * gr.sc;
        __syncthreads();
        if (t < GDN_S) { q[t] = c[kh * GDN_S + t]; k[t] = c[GDN_HK * GDN_S + kh * GDN_S + t]; }
        const float e = expf(gr.g[r * gr.sb + h]);
        for (int i = t; i < GDN_ROWS * GDN_S; i += 256) M[i / GDN_S][i % GDN_S] *= e;
        __syncthreads();
        float dk = 0.f;
        for (int i = pt; i < GDN_S; i += 8) dk += M[row][i] * k[i];
        dk += __shfl_xor_sync(0xffffffffu, dk, 1); dk += __shfl_xor_sync(0xffffffffu, dk, 2); dk += __shfl_xor_sync(0xffffffffu, dk, 4);
        const float d = (c[2 * GDN_HK * GDN_S + h * GDN_S + j] - dk) * gr.beta[r * gr.sb + h];
        float acc = 0.f;
        for (int i = pt; i < GDN_S; i += 8) { const float m = M[row][i] + k[i] * d; M[row][i] = m; acc += m * q[i]; }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1); acc += __shfl_xor_sync(0xffffffffu, acc, 2); acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        if (pt == 0) gr.o[r * gr.so + h * GDN_S + j] = acc * (1.f / sqrtf((float) GDN_S));
        __syncthreads();
        float* obase = gr.So[r] + (size_t) h * GDN_S * GDN_S + (size_t) j0 * GDN_S;
        for (int i = t; i < GDN_ROWS * GDN_S; i += 256) obase[i] = M[i / GDN_S][i % GDN_S];
    }
}
template <bool MR> __global__ void k_gdn_out_norm(const float* o, const float* z, const float* w, float* on, Q8_1Block* q, size_t so, size_t sz, size_t sq) {
    if constexpr (MR) { o += blockIdx.y * so; z += blockIdx.y * sz; on += blockIdx.y * so; if (q) q += blockIdx.y * sq; }
    pdl_sync();
    const int h = blockIdx.x, i = threadIdx.x;
    const float x = o[h * GDN_S + i];
    const float ss = block_sum(x * x);
    const float sc = 1.f / sqrtf(ss / GDN_S + RMS_EPS);
    const float r = x * sc * w[i] * sigm(z[h * GDN_S + i]);
    on[h * GDN_S + i] = r;
    if (q) quant_warp_q8_1(r, q + (h * GDN_S + i) / 32);
}

// ---------------------------------------------------------------- QSA
__device__ void rope_head(float* x /*smem, 256*/, int pos) {
    // IMRoPE（纯文本三段位置相同）= 前 64 维的 NEOX 旋转：(i, i+32)
    __syncthreads();
    const int t = threadIdx.x;
    float r = 0.f;
    if (t < ROPE_DIMS) {
        const int i = t < ROPE_DIMS / 2 ? t : t - ROPE_DIMS / 2;
        const float theta = (float) pos * powf(ROPE_BASE, -2.f * (float) i / (float) ROPE_DIMS);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = x[i], x1 = x[i + ROPE_DIMS / 2];
        r = t < ROPE_DIMS / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    if (t < ROPE_DIMS) x[t] = r;
    __syncthreads();
}
__global__ void k_qsa_prep(const float* qg, const float* kk, const float* vv, const float* qnw, const float* knw,
                           const int32_t* pos_n, float* qn, float* gate, uint16_t* kt, uint16_t* vt, float* kf, int rr) {
    pdl_sync();
    __shared__ float x[HEAD_DIM];
    const int pos = pos_n[0] + rr;
    uint16_t* kd = kt + (size_t) (pos_n[1] + rr) * 512;
    uint16_t* vd = vt + (size_t) (pos_n[1] + rr) * 512;
    const int b = blockIdx.x, t = threadIdx.x;
    if (b < N_HEAD) {
        const float v = qg[b * 2 * HEAD_DIM + t];
        gate[b * HEAD_DIM + t] = qg[b * 2 * HEAD_DIM + HEAD_DIM + t];
        const float ss = block_sum(v * v);
        x[t] = v / sqrtf(ss / HEAD_DIM + RMS_EPS) * qnw[t];
        rope_head(x, pos);
        qn[b * HEAD_DIM + t] = x[t];
    } else {
        const int j = b - N_HEAD;
        const float v = kk[j * HEAD_DIM + t];
        const float ss = block_sum(v * v);
        x[t] = v / sqrtf(ss / HEAD_DIM + RMS_EPS) * knw[t];
        rope_head(x, pos);
        kd[j * HEAD_DIM + t] = __half_as_ushort(__float2half(x[t]));
        if (kf) kf[j * HEAD_DIM + t] = x[t];
        vd[j * HEAD_DIM + t] = __half_as_ushort(__float2half(vv[j * HEAD_DIM + t]));
    }
}
constexpr int QSA_MAXC = IDX_TOPK + KPOOL;   // 选中的 cell 最多 2048 + 3
__global__ void __launch_bounds__(256) k_qsa_attn(const float* qn, const uint16_t* kb, const uint16_t* vb, int n_base,
                                                  const uint16_t* kt, const uint16_t* vt, const int32_t* cells,
                                                  const int32_t* n_cells, const float* gate, float* o, float* opre,
                                                  Q8_1Block* qo) {
    pdl_sync();
    __shared__ float q[HEAD_DIM];
    __shared__ float p[QSA_MAXC];
    const int h = blockIdx.x, kv = h / (N_HEAD / N_HEAD_KV), t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int n = *n_cells;
    q[t] = qn[h * HEAD_DIM + t];
    __syncthreads();
    for (int c = w; c < n; c += 8) {
        const int cc = cells[c];
        const uint16_t* kr = (cc < n_base ? kb + (size_t) cc * 512 : kt + (size_t) (cc - n_base) * 512) + kv * HEAD_DIM;
        float s = 0.f;
        for (int i = lane; i < HEAD_DIM; i += 32) s += q[i] * __half2float(__ushort_as_half(kr[i]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) p[c] = s * (1.f / 16.f);
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int c = t; c < n; c += 256) mx = fmaxf(mx, p[c]);
    mx = block_max(mx);
    float sum = 0.f;
    for (int c = t; c < n; c += 256) { const float e = expf(p[c] - mx); p[c] = e; sum += e; }
    sum = block_sum(sum);
    __syncthreads();
    float acc = 0.f;
    for (int c = 0; c < n; ++c) {
        const int cc = cells[c];
        const uint16_t* vr = (cc < n_base ? vb + (size_t) cc * 512 : vt + (size_t) (cc - n_base) * 512) + kv * HEAD_DIM;
        acc += p[c] * __half2float(__ushort_as_half(vr[t]));
    }
    if (opre) opre[h * HEAD_DIM + t] = acc / sum;
    const float ov = acc / sum * sigm(gate[h * HEAD_DIM + t]);
    o[h * HEAD_DIM + t] = ov;
    if (qo) quant_warp_q8_1(ov, qo + (h * HEAD_DIM + t) / 32);
}

// ---------------------------------------------------------------- MoE
__global__ void k_router(const float* l, int32_t* ids, float* wout) {
    l += (size_t) blockIdx.x * N_EXPERT; ids += blockIdx.x * 8; wout += blockIdx.x * 8;   // 多行：块 = 行
    pdl_sync();
    __shared__ float p[N_EXPERT];
    __shared__ int taken[N_EXPERT];
    __shared__ float bv[8]; __shared__ int bi[8];
    const int e = threadIdx.x;   // blockDim = 256
    const float mx = block_max(l[e]);
    const float ex = expf(l[e] - mx);
    const float sum = block_sum(ex);
    p[e] = ex / sum; taken[e] = 0;
    __syncthreads();
    float ws = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        float v = taken[e] ? -INFINITY : p[e]; int id = e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, off); const int oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if ((e & 31) == 0) { bv[e >> 5] = v; bi[e >> 5] = id; }
        __syncthreads();
        if (e == 0) {
            float b = bv[0]; int ib = bi[0];
            for (int i = 1; i < 8; ++i) if (bv[i] > b || (bv[i] == b && bi[i] < ib)) { b = bv[i]; ib = bi[i]; }
            ids[k] = ib; wout[k] = b; taken[ib] = 1; ws += b;
        }
        __syncthreads();
    }
    if (e == 0) {
        const float s = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) wout[k] /= s;
    }
}
// M3 MoE 并集：T 行各 8 个专家 -> 去重的并集槽（首次出现顺序）。uids[u] = 专家号（未用 -1），
// umap[r*8+k] = 槽号，uw[u*VMAX + r] = 行 r 对该专家的路由权重（没选为 0）。1 个线程串行即可（≤ 32 项）。
__global__ void k_moe_union(const int32_t* ids, const float* rw, int T, int vmax, int umax, int32_t* uids, int32_t* umap, float* uw) {
    pdl_sync();
    __shared__ int su[64], sm[64]; __shared__ float sw[64]; __shared__ int sn;
    const int t = threadIdx.x;   // 32 线程；T*8 <= 32
    const int nin = T * TOPK;
    if (t < nin) { su[t] = ids[(t / TOPK) * 8 + t % TOPK]; sw[t] = rw[(t / TOPK) * 8 + t % TOPK]; }
    __syncwarp();
    if (t == 0) {   // 首次出现顺序去重（smem 上串行，≤ 32 项）
        int n = 0; int uu[32];
        for (int i = 0; i < nin; ++i) {
            int u = 0; while (u < n && uu[u] != su[i]) ++u;
            if (u == n) uu[n++] = su[i];
            sm[i] = u;
        }
        for (int u = 0; u < n; ++u) su[32 + u] = uu[u];
        sn = n;
    }
    __syncwarp();
    for (int u = t; u < umax; u += 32) uids[u] = u < sn ? su[32 + u] : -1;
    for (int i = t; i < umax * vmax; i += 32) uw[i] = 0.f;
    __syncwarp();
    if (t < nin) { umap[(t / TOPK) * 8 + t % TOPK] = sm[t]; uw[sm[t] * vmax + t / TOPK] = sw[t]; }
}
// 路由 + 并集合一（M4 P0，省掉 moe_union 一个串行 kernel）：一个块 T 组、每组 256 线程算一行 top-8，
// 组内归约与 block_max / block_sum 的运算序列相同（warp xor 洗牌，再依次累加 8 个 warp）-> 与 k_router 逐位一致；随后同块内求并集（首次出现顺序，同 k_moe_union）。
__global__ void __launch_bounds__(1024) k_router_union(const float* l, int32_t* ids, float* wout, int T, int vmax, int umax,
                                                       int32_t* uids, int32_t* umap, float* uw) {
    pdl_sync();
    __shared__ float p[4][N_EXPERT];
    __shared__ int taken[4][N_EXPERT];
    __shared__ float shr[4][8];
    __shared__ float bv[4][8]; __shared__ int bi[4][8];
    __shared__ int sid[4][8]; __shared__ float sw[4][8];
    const int g = threadIdx.x / N_EXPERT, e = threadIdx.x % N_EXPERT, lane = e & 31, wg = e >> 5;
    const bool act = g < T;
    const float* lr = l + (size_t) (act ? g : 0) * N_EXPERT;
    // 组内 max（= block_max）
    float v = act ? lr[e] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if (lane == 0) shr[g][wg] = v;
    __syncthreads();
    float mx = -INFINITY;
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, shr[g][i]);
    const float ex = act ? expf(lr[e] - mx) : 0.f;
    // 组内 sum（= block_sum）
    float sv = ex;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    __syncthreads();
    if (lane == 0) shr[g][wg] = sv;
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < 8; ++i) sum += shr[g][i];
    p[g][e] = ex / sum; taken[g][e] = 0;
    __syncthreads();
    float ws = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        float val = taken[g][e] ? -INFINITY : p[g][e]; int id = e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, val, off); const int oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ov > val || (ov == val && oi < id)) { val = ov; id = oi; }
        }
        if (lane == 0) { bv[g][wg] = val; bi[g][wg] = id; }
        __syncthreads();
        if (e == 0) {
            float b = bv[g][0]; int ib = bi[g][0];
            for (int i = 1; i < 8; ++i) if (bv[g][i] > b || (bv[g][i] == b && bi[g][i] < ib)) { b = bv[g][i]; ib = bi[g][i]; }
            sid[g][k] = ib; sw[g][k] = b; taken[g][ib] = 1; ws += b;
        }
        __syncthreads();
    }
    if (e == 0 && act) {
        const float s = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) { sw[g][k] /= s; ids[g * 8 + k] = sid[g][k]; wout[g * 8 + k] = sw[g][k]; }
    }
    __syncthreads();
    // 并集（与 k_moe_union 相同的首次出现顺序）
    __shared__ int su[64], sm[64], sn;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int r = 0; r < T; ++r)
            for (int k = 0; k < TOPK; ++k) {
                const int ex2 = sid[r][k];
                int u = 0; while (u < n && su[u] != ex2) ++u;
                if (u == n) su[n++] = ex2;
                sm[r * TOPK + k] = u;
            }
        sn = n;
    }
    __syncthreads();
    for (int u = threadIdx.x; u < umax; u += blockDim.x) uids[u] = u < sn ? su[u] : -1;
    for (int i = threadIdx.x; i < umax * vmax; i += blockDim.x) uw[i] = 0.f;
    __syncthreads();
    if (threadIdx.x < T * TOPK) {
        const int r = threadIdx.x / TOPK, k = threadIdx.x % TOPK;
        umap[r * 8 + k] = sm[threadIdx.x]; uw[sm[threadIdx.x] * vmax + r] = sw[r][k];
    }
}
// ye[r][k] = yd[umap[r][k]][r]（逐位拷贝），块 (r, k)
__global__ void k_moe_gather(const float* yd, const int32_t* umap, int vmax, float* ye, size_t ye_stride) {
    pdl_sync();
    const int r = blockIdx.y, k = blockIdx.x;
    const float* src = yd + ((size_t) umap[r * 8 + k] * vmax + r) * N_EMBD;
    float* dst = ye + r * ye_stride + (size_t) k * N_EMBD;
    for (int i = threadIdx.x; i < N_EMBD; i += blockDim.x) dst[i] = src[i];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int n, Q8_1Block* q) {
    pdl_sync();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // n 为 32 的倍数
    if (i >= n) return;
    const float v = silu(g[i]) * u[i];
    h[i] = v;
    if (q) quant_warp_q8_1(v, q + i / 32);
}
__global__ void k_moe_combine(const float* ye, const float* ysh, const float* shg, float* y) {
    pdl_sync();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N_EMBD) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s += ye[k * N_EMBD + d];
    y[d] = s + ysh[d] * sigm(shg[0]);
}

// ---------------------------------------------------------------- PLE
__global__ void k_ple(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
                      const uint16_t* convw, const float* hist, float* ss, const float* wn, float* xw, float* histo) {
    pdl_sync();
    const int r = blockIdx.x;   // stream
    float* Rr = R + r * N_EMBD;
    const float* kr = key + r * N_EMBD;
    float sk = 0.f, sq = 0.f;
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) { sk += kr[d] * kr[d]; sq += Rr[d] * Rr[d]; }
    sk = block_sum(sk); sq = block_sum(sq);
    const float rk = 1.f / sqrtf(sk / N_EMBD + RMS_EPS), rq = 1.f / sqrtf(sq / N_EMBD + RMS_EPS);
    float dot = 0.f;
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x)
        dot += (kr[d] * rk * nk[r * N_EMBD + d]) * (Rr[d] * rq * nq[r * N_EMBD + d]);
    dot = block_sum(dot) / sqrtf((float) N_EMBD);
    const float sg = (dot > 0.f) - (dot < 0.f);
    const float gate = sigm(sg * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    float sg2 = 0.f;
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) { const float gv = value[d] * gate; sg2 += gv * gv; }
    sg2 = block_sum(sg2);
    const float rg = 1.f / sqrtf(sg2 / N_EMBD + RMS_EPS);
    float sr = 0.f;
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) {
        const int ch = r * N_EMBD + d;
        const float gv = value[d] * gate;
        const float nv = gv * rg * nc[ch];
        const float* hh = hist + (size_t) ch * 9;
        float* ho = histo + (size_t) ch * 9;
        float pad[10];
#pragma unroll
        for (int t = 0; t < 9; ++t) pad[t] = hh[t];
        pad[9] = nv;
        float y = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) y += __half2float(__ushort_as_half(convw[ch * 4 + k])) * pad[k * 3];
#pragma unroll
        for (int t = 0; t < 9; ++t) ho[t] = pad[t + 1];   // 每个元素只被本线程读写，原地安全
        const float rn = Rr[d] + gv + silu(y);
        Rr[d] = rn;
        if (xw) xw[ch] = rn * wn[ch];
        sr += rn * rn;
    }
    if (ss) {
        sr = block_sum(sr);
        if (threadIdx.x < 8) ss[r * 8 + threadIdx.x] = threadIdx.x == 0 ? sr : 0.f;
    }
}

// ---------------------------------------------------------------- misc
__global__ void k_argmax1(const float* x, int n, float* tv, int32_t* ti) {
    pdl_sync();
    float best = -INFINITY; int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (x[i] > best) { best = x[i]; bi = i; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off); const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[32]; __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = best; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        // 线程 0 自己的值已在 best/bi 中（sv[0]）
        best = sv[0]; bi = si[0];
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        tv[blockIdx.x] = best; ti[blockIdx.x] = bi;
    }
}
__global__ void k_argmax2(const float* tv, const int32_t* ti, int nb, int32_t* out) {
    pdl_sync();
    if (threadIdx.x != 0) return;
    float best = tv[0]; int bi = ti[0];
    for (int i = 1; i < nb; ++i) if (tv[i] > best || (tv[i] == best && ti[i] < bi)) { best = tv[i]; bi = ti[i]; }
    *out = bi;
}
__global__ void k_q8_qdq(const float* x, float* y, int n) {
    pdl_sync();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // blockDim 32 的倍数，每 warp 一块
    if (i >= n) return;
    const float v = x[i];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a / 127.f;
    const float q = a == 0.f ? 0.f : roundf(v / d);
    y[i] = q * d;
}
__global__ void k_scale_add(float* y, const float* x, float s, int n) {
    pdl_sync();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += s * x[i];
}

}  // namespace

void hc_norm(const float* R, const float* w, float* xn, cudaStream_t st) { q4d_launch(k_hc_norm, HC, 256, 0, st, R, w, xn); }
void hc_lo(const float* v, int n_lo, float* lo, float* inj, cudaStream_t st) { q4d_launch(k_hc_lo, 1, n_lo, 0, st, v, n_lo, lo, inj); }
void hc_lo_ss(const float* P, int rows, const float* ss, float* lo, float* v, cudaStream_t st) {
    q4d_launch(k_hc_lo_ss, 1, 288, 0, st, P, rows, ss, lo, v);
}
void hc_up_mix(const WView& up, const float* P, int rows, const float* ss, const float* xw, float* mixed, float* v, cudaStream_t st,
               Q8_1Block* qm, HcRows ro) {
    if (ro.n == 1) {
        q4d_launch(k_hc_up_mix<false>, N_EMBD / 32, 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    if (ro.n >= 2 && ro.n <= 4 && hc_shared_rows_enabled()) {
        const auto kernel = ro.n == 2 ? k_hc_up_mix_rows<2> : ro.n == 3 ? k_hc_up_mix_rows<3> : k_hc_up_mix_rows<4>;
        q4d_launch(kernel, N_EMBD / 32, 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    q4d_launch(k_hc_up_mix<true>, dim3(N_EMBD / 32, ro.n), 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
}

bool hc_fuse_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("Q4D_HC_FUSE");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool hc_mix_fused(const WView& down, const WView& up, const float* ss, const float* xw,
                  float* mixed, float* v, Q8_1Block* qm, HcFuseScratch* scratch, cudaStream_t st) {
    if (!scratch || down.type != WType::Q8_0 || down.in != HC * N_EMBD ||
        (down.out != HC_LR && down.out != HC_LR + HC) || up.type != WType::Q8_0 ||
        up.in != HC_LR || up.out != HC * N_EMBD || up.row_bytes != HC_UP_ROW_BYTES ||
        reinterpret_cast<uintptr_t>(up.p) % sizeof(uint4) != 0) return false;
    q4d_launch(k_hc_mix_fused, HC_FUSE_TILES, HC_FUSE_THREADS, 0, st, down, up.p, ss, xw, mixed, v, qm, scratch);
    return true;
}
void hc_mix_out(const float* xn, const float* gate, float* mixed, cudaStream_t st) {
    q4d_launch(k_hc_mix_out, N_EMBD / 256, 256, 0, st, xn, gate, mixed);
}
void hc_combine(float* R, const float* y, const float* inj, cudaStream_t st) {
    q4d_launch(k_hc_combine, HC * N_EMBD / 256, 256, 0, st, R, y, inj);
}
void hc_init(float* R, const float* x0, cudaStream_t st) { q4d_launch(k_hc_init, HC * N_EMBD / 256, 256, 0, st, R, x0); }
void hc_init_ss(float* R, const float* x0, float* ss, const float* wn, float* xw, cudaStream_t st) { q4d_launch(k_hc_init_ss, 32, 256, 0, st, R, x0, ss, wn, xw); }
void hc_combine_ss(float* R, const float* y, const float* ye, const float* shg, const float* v, float* ss,
                   const float* wn, float* xw, cudaStream_t st, HcRows ro) {
    q4d_launch(ro.n > 1 ? k_hc_combine_ss<true> : k_hc_combine_ss<false>, dim3(32, ro.n), 256, 0, st, R, y, ye, shg, v, ss, wn, xw, ro);
}
void hc_xn(const float* xw, const float* ss, float* xn, cudaStream_t st) { q4d_launch(k_hc_xn, HC * N_EMBD / 256, 256, 0, st, xw, ss, xn); }
void mtp_input(const float* e, const float* h, const float* enorm, const float* hnorm, float* X, cudaStream_t st) {
    q4d_launch(k_mtp_input, HC, 256, 0, st, e, h, enorm, hnorm, X);
}
void hc_ss(const float* R, float* ss, const float* wn, float* xw, cudaStream_t st) { q4d_launch(k_hc_ss, 32, 256, 0, st, R, ss, wn, xw); }
void hc_mix_out_ss(const float* xw, const float* ss, const float* gate, float* mixed, cudaStream_t st) {
    q4d_launch(k_hc_mix_out_ss, N_EMBD / 256, 256, 0, st, xw, ss, gate, mixed);
}
void gdn_pre(const float* qkv, float* cs, const float* convw, float* c, const float* ba, const float* dt, const float* a,
             float* beta, float* g, cudaStream_t st, float* cs_out) {
    q4d_launch(k_gdn_pre, GDN_QKV / GDN_S, GDN_S, 0, st, qkv, (const float*) cs, convw, c, ba, dt, a, beta, g, cs_out ? cs_out : cs);
}
void gdn_conv(const float* qkv, float* cs, const float* w, float* c, cudaStream_t st) {
    q4d_launch(k_gdn_conv, GDN_QKV / 256, 256, 0, st, qkv, cs, w, c);
    q4d_launch(k_l2norm_heads, 2 * GDN_HK, GDN_S, 0, st, c);
}
void gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g, cudaStream_t st) {
    q4d_launch(k_gdn_gates, 1, 32, 0, st, ba, dt, a, beta, g);
}
void gdn_recur(float* S, const float* c, const float* beta, const float* g, float* o, cudaStream_t st, float* S_out) {
    q4d_launch(k_gdn_recur, dim3(GDN_HV, GDN_S / GDN_ROWS), 256, 0, st, (const float*) S, c, beta, g, o, S_out ? S_out : S);
}
void gdn_out_norm(const float* o, const float* z, const float* w, float* on, cudaStream_t st, Q8_1Block* q,
                  int rows, size_t so, size_t sz, size_t sq) {
    q4d_launch(rows > 1 ? k_gdn_out_norm<true> : k_gdn_out_norm<false>, dim3(GDN_HV, rows), GDN_S, 0, st, o, z, w, on, q, so, sz, sq);
}
void gdn_recur_rows(const float* S, const GdnRows& gr, cudaStream_t st) {
    q4d_launch(k_gdn_recur_rows, dim3(GDN_HV, GDN_S / GDN_ROWS), 256, 0, st, S, gr);
}
void qsa_prep(const float* qg, const float* k, const float* v, const float* qnw, const float* knw, const int32_t* pos_n,
              float* qn, float* gate, uint16_t* kd, uint16_t* vd, cudaStream_t st, float* kf, int r) {
    q4d_launch(k_qsa_prep, N_HEAD + N_HEAD_KV, HEAD_DIM, 0, st, qg, k, v, qnw, knw, pos_n, qn, gate, kd, vd, kf, r);
}
void qsa_attn(const float* qn, const uint16_t* kb, const uint16_t* vb, int n_base, const uint16_t* kt, const uint16_t* vt,
              const int32_t* cells, const int32_t* n_cells, const float* gate, float* o, cudaStream_t st, float* opre,
              Q8_1Block* qo) {
    q4d_launch(k_qsa_attn, N_HEAD, 256, 0, st, qn, kb, vb, n_base, kt, vt, cells, n_cells, gate, o, opre, qo);
}
__global__ void k_advance(int32_t* p) {
    pdl_sync(); p[0] += 1; p[1] += 1; }
void advance_pos(int32_t* pos_n, cudaStream_t st) { q4d_launch(k_advance, 1, 1, 0, st, pos_n); }
void router_top8(const float* logits, int32_t* ids, float* w, cudaStream_t st, int rows) {
    q4d_launch(k_router, rows, N_EXPERT, 0, st, logits, ids, w);
}
void moe_union(const int32_t* ids, const float* rw, int T, int vmax, int umax, int32_t* uids, int32_t* umap, float* uw, cudaStream_t st) {
    q4d_launch(k_moe_union, 1, 32, 0, st, ids, rw, T, vmax, umax, uids, umap, uw);
}
void router_union(const float* logits, int32_t* ids, float* w, int T, int vmax, int umax, int32_t* uids, int32_t* umap, float* uw,
                  cudaStream_t st) {
    q4d_launch(k_router_union, 1, N_EXPERT * T, 0, st, logits, ids, w, T, vmax, umax, uids, umap, uw);
}
void moe_gather(const float* yd, const int32_t* umap, int T, int vmax, float* ye, size_t ye_stride, cudaStream_t st) {
    q4d_launch(k_moe_gather, dim3(TOPK, T), 256, 0, st, yd, umap, vmax, ye, ye_stride);
}
void swiglu(const float* g, const float* u, float* h, int n, cudaStream_t st, Q8_1Block* q) {
    q4d_launch(k_swiglu, (n + 255) / 256, 256, 0, st, g, u, h, n, q);
}
void moe_combine(const float* ye, const float* ysh, const float* shg, float* y, cudaStream_t st) {
    q4d_launch(k_moe_combine, N_EMBD / 256, 256, 0, st, ye, ysh, shg, y);
}
void ple_apply(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
               const uint16_t* convw, float* hist, cudaStream_t st, float* ss, const float* wn, float* xw, float* hist_out) {
    q4d_launch(k_ple, HC, 256, 0, st, R, key, value, nk, nq, nc, convw, (const float*) hist, ss, wn, xw, hist_out ? hist_out : hist);
}
namespace {
__global__ void k_gather_rows(const uint8_t* src, size_t row_bytes, const int32_t* ids, uint8_t* dst) {
    const uint8_t* a = src + (size_t) ids[blockIdx.x] * row_bytes;
    uint8_t* b = dst + (size_t) blockIdx.x * row_bytes;
    for (size_t i = threadIdx.x; i < row_bytes; i += blockDim.x) b[i] = a[i];
}
__global__ void k_remap(int32_t* v, const int32_t* table) { pdl_sync(); if (threadIdx.x == 0) *v = table[*v]; }
}  // namespace
void gather_rows(const uint8_t* src, size_t row_bytes, const int32_t* d_ids, int n, uint8_t* dst, cudaStream_t st) {
    k_gather_rows<<<n, 256, 0, st>>>(src, row_bytes, d_ids, dst);
}
void remap_index(int32_t* v, const int32_t* table, cudaStream_t st) { q4d_launch(k_remap, 1, 32, 0, st, v, table); }
void argmax(const float* x, int n, int32_t* out, float* tv, int32_t* ti, cudaStream_t st) {
    q4d_launch(k_argmax1, 256, 256, 0, st, x, n, tv, ti);
    q4d_launch(k_argmax2, 1, 32, 0, st, tv, ti, 256, out);
}
void q8_qdq(const float* x, float* y, int n, cudaStream_t st) { q4d_launch(k_q8_qdq, (n + 255) / 256, 256, 0, st, x, y, n); }
void scale_add(float* y, const float* x, float s, int n, cudaStream_t st) {
    q4d_launch(k_scale_add, (n + 255) / 256, 256, 0, st, y, x, s, n);
}

}  // namespace q4d
