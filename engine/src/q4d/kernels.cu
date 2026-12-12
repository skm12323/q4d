#include "launch.cuh"
#include <algorithm>
#include "kernels.cuh"
#include "gemv.cuh"
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace q4d {

namespace {

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }


// 转置多值 warp 归约（与 gemv.cuh 的 warp_sum_multirow 相同；每个值的加法树与 warp_sum 相同）
template <int N>
__device__ __forceinline__ int mr_index(int lane) {
    int t = -1;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        int l = 0;
#pragma unroll
        for (int k = 0, o = 16; (1 << k) < N; ++k, o >>= 1) l |= ((i >> k) & 1) * o;
        if (lane == l) t = i;
    }
    return t;
}
template <int N>
__device__ __forceinline__ float mr_sum(float (&v)[N], int lane) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32);
    int o = 16;
#pragma unroll
    for (int cnt = N; cnt > 1; cnt >>= 1, o >>= 1) {
        const bool hi = lane & o;
#pragma unroll
        for (int i = 0; i < cnt / 2; ++i) {
            const float send = hi ? v[2 * i] : v[2 * i + 1];
            const float keep = hi ? v[2 * i + 1] : v[2 * i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
#pragma unroll
    for (; o > 0; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
    return v[0];
}
template <int T> constexpr int mr_n = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : T <= 8 ? 8 : T <= 16 ? 16 : 32;

// 整块求和（blockDim 为 32 的倍数，≤ 1024）；结果广播给所有线程
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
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
// DPW = 每个 warp 负责的 d 数（块内仍是 32 个 d，块大小 1024/DPW）。T≥3 时用 DPW=2：192 个 512 线程块能在一个 wave 内驻留
// （1024 线程块每 SM 只能驻留 1 个，192 > 170 个 SM 会出现第二个 wave）。每个 d 的算术与量化分组不变 -> 逐位相同。
// ST = true（M4，Claude）：本块 128 行 up 权重（4 路 × 32 个 d，每行 272 B）在 pdl_sync 之前用 16 B cp.async 搬进共享内存，
// 计算时从共享内存读；算术与原版完全相同（逐位一致）。要求 W 与 row_bytes 16 B 对齐（由启动函数检查）。
template <bool MR, int DPW = 1, bool ST = false> __global__ void __launch_bounds__(1024 / DPW) k_hc_up_mix(const uint8_t* W, size_t row_bytes, const float* P, int rows,
                                                    const float* ss, const float* xw, float* mixed, float* v, Q8_1Block* qm,
                                                    HcRows ro) {
    if constexpr (MR) {   // 多行（M3 verify）：blockIdx.y = 行；T=1 实例不含这段
        const size_t y = blockIdx.y;
        P += y * ro.P; ss += y * ro.ss; xw += y * ro.xw; mixed += y * ro.mixed; v += y * ro.v;
        if (qm) qm += y * ro.qm;
    }
    // 权重不依赖上游：先预取（或 ST 时直接搬进共享内存）本块 128 行
    const int d0 = blockIdx.x * 32;
    constexpr int UP_RB = (HC_LR / 32) * 34;   // 272
    __shared__ __align__(16) uint8_t tile[ST ? 128 * UP_RB : 16];
    if constexpr (ST) {
        for (int i = threadIdx.x; i < 128 * (UP_RB / 16); i += blockDim.x) {
            const int row = i / (UP_RB / 16), ch = i % (UP_RB / 16), s = row / 32, d = d0 + row % 32;
            const uint8_t* src = W + (size_t) (s * N_EMBD + d) * row_bytes + ch * 16;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(tile + row * UP_RB + ch * 16);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        for (int i = threadIdx.x; i < 128; i += blockDim.x) {
            const int s = i / 32, d = d0 + i % 32;
            const char* p = (const char*) (W + (size_t) (s * N_EMBD + d) * row_bytes);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 128));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
        }
    }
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
    if constexpr (ST) asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int jd = 0; jd < DPW; ++jd) {
    const int dl = warp + jd * (32 / DPW), d = d0 + dl;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const uint8_t* row = ST ? tile + (s * 32 + dl) * UP_RB : W + (size_t) (s * N_EMBD + d) * row_bytes;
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
    if (lane == 0) { mixed[d] = m * (1.f / HC); mo[dl] = m * (1.f / HC); }
    }
    if (qm) {
        __syncthreads();
        if (warp == 0) quant_warp_q8_1(mo[lane], qm + blockIdx.x);
    }
}
// P3b（Claude）：up_mix 提前读取版。与 k_hc_up_mix 逐位相同的算术，只改读取时机：
// - 本 warp 的 up 权重（DPW 个 d × 4 路 × 8 块：int8 与 f16 尺度）在 pdl_sync 之前读进寄存器（打包），与上一个 kernel 重叠；
// - pdl_sync 之后 ss、P、xw 同时发出读取，不再串成 ss -> sc -> P -> lo -> 权重 -> xw 的依赖链。
template <bool MR, int DPW, bool PRE = true>
__global__ void __launch_bounds__(1024 / DPW) k_hc_up_mix_el(const uint8_t* W, size_t row_bytes, const float* P, int rows,
                                                             const float* ss, const float* xw, float* mixed, float* v, Q8_1Block* qm,
                                                             HcRows ro) {
    if constexpr (MR) {
        const size_t y = blockIdx.y;
        P += y * ro.P; ss += y * ro.ss; xw += y * ro.xw; mixed += y * ro.mixed; v += y * ro.v;
        if (qm) qm += y * ro.qm;
    }
    const int d0 = blockIdx.x * 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if constexpr (!PRE) {   // PRE = false：等上游之前只把权重预取进 L2（同旧版），等完之后再读进寄存器（与 ss/P/xw 同时发出）
        for (int i = threadIdx.x; i < 128; i += blockDim.x) {
            const char* p = (const char*) (W + (size_t) ((i / 32) * N_EMBD + d0 + i % 32) * row_bytes);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 128));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
        }
        pdl_sync();
    }
    uint32_t wq[DPW][HC][2];     // 8 块的 int8（每 4 块打包一个寄存器）
    uint32_t wd[DPW][HC][4];     // 8 块的 f16 尺度（每 2 个打包）
#pragma unroll
    for (int jd = 0; jd < DPW; ++jd) {
        const int d = d0 + warp + jd * (32 / DPW);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const uint8_t* row = W + (size_t) (s * N_EMBD + d) * row_bytes;
            uint32_t q0 = 0, q1 = 0, h[4] = {0, 0, 0, 0};
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint8_t* blk = row + b * 34;
                const uint32_t qb = (uint8_t) ((const int8_t*) (blk + 2))[lane];
                const uint32_t hb = *(const uint16_t*) blk;
                if (b < 4) q0 |= qb << (8 * b); else q1 |= qb << (8 * (b - 4));
                h[b / 2] |= hb << (16 * (b & 1));
            }
            wq[jd][s][0] = q0; wq[jd][s][1] = q1;
#pragma unroll
            for (int i = 0; i < 4; ++i) wd[jd][s][i] = h[i];
        }
    }
    if constexpr (PRE) pdl_sync();
    __shared__ float sc[HC];
    __shared__ float lo[HC_LR];
    __shared__ float mo[32];
    // 同时发出：ss（前 4 线程）、P（前 256 线程）、xw（每 warp 的前 4×DPW 个 lane）
    float pv[HC];
    if (threadIdx.x < HC_LR) {
#pragma unroll
        for (int s = 0; s < HC; ++s) pv[s] = P[s * rows + threadIdx.x];
    }
    float xv = 0.f;
    if (lane < HC * DPW) { const int jd = lane / HC, s = lane % HC; xv = xw[s * N_EMBD + d0 + warp + jd * (32 / DPW)]; }
    if (threadIdx.x < HC) {
        float t = 0.f;
        for (int p = 0; p < 8; ++p) t += ss[threadIdx.x * 8 + p];
        sc[threadIdx.x] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    if (threadIdx.x < HC_LR) {
        const int i = threadIdx.x;
        float x = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) x += sc[s] * pv[s];
        lo[i] = silu(x * (1.f / HC));
        if (blockIdx.x == 0) { v[i] = x; if (i < rows - HC_LR) { float y = 0.f; for (int s = 0; s < HC; ++s) y += sc[s] * P[s * rows + HC_LR + i]; v[HC_LR + i] = y; } }
    }
    __syncthreads();
#pragma unroll
    for (int jd = 0; jd < DPW; ++jd) {
        const int dl = warp + jd * (32 / DPW), d = d0 + dl;
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float g = 0.f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int8_t q = (int8_t) ((wq[jd][s][b / 4] >> (8 * (b % 4))) & 0xffu);
                const uint16_t hb = (uint16_t) (wd[jd][s][b / 2] >> (16 * (b & 1)));
                g += __half2float(__ushort_as_half(hb)) * (float) q * lo[b * 32 + lane];
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o);
            const float xs = __shfl_sync(0xffffffffu, xv, jd * HC + s);
            m += xs * sc[s] * sigm(g);
        }
        if (lane == 0) { mixed[d] = m * (1.f / HC); mo[dl] = m * (1.f / HC); }
    }
    if (qm) {
        __syncthreads();
        if (warp == 0) quant_warp_q8_1(mo[lane], qm + blockIdx.x);
    }
}
// P3c 原型（Claude）：HC split + up_mix 融合成一个 kernel（T=1）。逐位与 gemv_hc_split_kernel<1> + k_hc_up_mix<false> 相同：
// 阶段 1 = split 原样（块 (x, 路)，4 warp 各一行，权重 cp.async 先搬）；全网格屏障（计数 + 代号翻转，可重放）；
// 阶段 2 = up_mix，2048 个 d 分给 260 个块（每块 8 个 d，每 warp 2 个 d，每个 d 一个 warp、lane 分工与原版相同），
// 每块按原版公式自算 lo；每 32 个 d 的 q8_1 量化由该组最后完成的块从全局读回 mixed 后做（同一个 quant_warp_q8_1）。
__device__ unsigned g_hcf_cnt, g_hcf_gen;
__device__ int g_hcf_grp[N_EMBD / 32];
constexpr int HCF_RPB = 4, HCF_BYTES = (N_EMBD / 32) * 34;
__global__ void __launch_bounds__(128) k_hc_split_upmix(WView dn, const uint8_t* W, size_t up_rb, const float* xw, const float* ss,
                                                        float* P, float* mixed, float* v, Q8_1Block* qm) {
    const int route = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * HCF_RPB + warp;
    const int nb = gridDim.x * gridDim.y, bid = blockIdx.y * gridDim.x + blockIdx.x;
    __shared__ __align__(16) uint8_t tile[HCF_RPB][HCF_BYTES];
    if (r < dn.out) {   // 阶段 1 的权重先搬（同 hc_split_load）
        const unsigned smb = (unsigned) __cvta_generic_to_shared(tile[warp] + lane * 16);
        const uint8_t* src = dn.p + (size_t) r * dn.row_bytes + route * HCF_BYTES + lane * 16;
#pragma unroll
        for (int i = 0; i < HCF_BYTES / 512; ++i) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smb + i * 512), "l"(src + i * 512) : "memory");
        constexpr int TAIL = HCF_BYTES / 512 * 512;
        if (lane < (HCF_BYTES - TAIL) / 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smb + TAIL), "l"(src + TAIL) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    // 阶段 2 的 up 权重也预取进 L2（不依赖上游）：本块 8 个 d × 4 路
    const int dbase = bid * 8;
    if (threadIdx.x < 32 && dbase < N_EMBD) {
        const int s = threadIdx.x / 8, d = dbase + threadIdx.x % 8;
        const char* p = (const char*) (W + (size_t) (s * N_EMBD + d) * up_rb);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 128)); asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
    }
    pdl_sync();
    unsigned gen0 = 0;   // 必须在等上游之后读：上一次融合 kernel 的末块要先完成代号递增
    if (threadIdx.x == 0) gen0 = *(volatile unsigned*) &g_hcf_gen;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    if (r < dn.out) {   // = gemv_hc_split_kernel<1, false>
        const float* x = xw + route * N_EMBD + lane;
        const uint8_t* weights = tile[warp];
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 8
        for (int b = 0; b < N_EMBD / 32; b += 2) {
            const uint8_t* even = weights + b * 34; const uint8_t* odd = even + 34;
            acc0 += __half2float(__ushort_as_half(*(const uint16_t*) even)) * (float) ((const int8_t*) (even + 2))[lane] * x[b * 32];
            acc1 += __half2float(__ushort_as_half(*(const uint16_t*) odd)) * (float) ((const int8_t*) (odd + 2))[lane] * x[(b + 1) * 32];
        }
        acc0 = warp_sum(acc0); acc1 = warp_sum(acc1);
        if (lane == 0) P[route * dn.out + r] = acc0 + acc1;
    }
    // 全网格屏障
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&g_hcf_cnt, 1u) == (unsigned) nb - 1) { g_hcf_cnt = 0; __threadfence(); atomicAdd(&g_hcf_gen, 1u); }
        else while (*(volatile unsigned*) &g_hcf_gen == gen0) { __nanosleep(32); }
        __threadfence();
    }
    __syncthreads();
    if (dbase >= N_EMBD) return;
    // 阶段 2 = k_hc_up_mix<false> 的每个 d
    const int rows = dn.out;
    __shared__ float sc[HC], lo[HC_LR];
    if (threadIdx.x < HC) {
        float t = 0.f;
        for (int p = 0; p < 8; ++p) t += ss[threadIdx.x * 8 + p];
        sc[threadIdx.x] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < HC_LR; i += 128) {
        float xx = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) xx += sc[s] * __ldcg(P + s * rows + i);
        lo[i] = silu(xx * (1.f / HC));
        if (bid == 0) { v[i] = xx; if (i < rows - HC_LR) { float y = 0.f; for (int s = 0; s < HC; ++s) y += sc[s] * __ldcg(P + s * rows + HC_LR + i); v[HC_LR + i] = y; } }
    }
    __syncthreads();
#pragma unroll
    for (int jd = 0; jd < 2; ++jd) {
        const int d = dbase + warp * 2 + jd;
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const uint8_t* row = W + (size_t) (s * N_EMBD + d) * up_rb;
            float g = 0.f;
#pragma unroll
            for (int b = 0; b < HC_LR / 32; ++b) {
                const uint8_t* blk = row + b * 34;
                g += __half2float(__ushort_as_half(*(const uint16_t*) blk)) * (float) ((const int8_t*) (blk + 2))[lane] * lo[b * 32 + lane];
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o);
            m += xw[s * N_EMBD + d] * sc[s] * sigm(g);
        }
        if (lane == 0) mixed[d] = m * (1.f / HC);
    }
    if (!qm) return;
    // 每 32 个 d 一组（4 个块）：该组最后完成的块量化
    __shared__ int lastg;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int grp = dbase / 32;
        lastg = atomicAdd(&g_hcf_grp[grp], 1) == 3;
        if (lastg) g_hcf_grp[grp] = 0;
    }
    __syncthreads();
    if (lastg && warp == 0) { __threadfence(); quant_warp_q8_1(__ldcg(mixed + (dbase / 32) * 32 + lane), qm + dbase / 32); }
}
constexpr int UPMIX_GROUP = 32;
constexpr int UPMIX_BLOCK_BYTES = 34;
constexpr int UPMIX_ROW_BYTES = HC_LR / 32 * UPMIX_BLOCK_BYTES;
constexpr int UPMIX_ROUTE_BYTES = UPMIX_GROUP * UPMIX_ROW_BYTES;
static_assert(UPMIX_ROW_BYTES % 16 == 0 && N_EMBD % UPMIX_GROUP == 0);

// Each warp computes one route for several d, keeping the original 32 lanes per gate.
// Token rows have independent warps and can share the same 32-d weight tile.
template <int TOKENS, int THREADS, bool MR>
__global__ void __launch_bounds__(THREADS, THREADS == 512 ? 2 : 1)
k_hc_up_mix_async(const uint8_t* W, const float* P, int rows, const float* ss,
                  const float* xw, float* mixed, float* v, Q8_1Block* qm, HcRows ro) {
    constexpr int WARPS_PER_TOKEN = THREADS / (TOKENS * 32);
    constexpr int WARPS_PER_ROUTE = WARPS_PER_TOKEN / HC;
    constexpr int DPW = UPMIX_GROUP / WARPS_PER_ROUTE;
    constexpr int COPY_BYTES = 16;
    constexpr int CHUNKS_PER_ROUTE = UPMIX_ROUTE_BYTES / COPY_BYTES;
    constexpr int CHUNKS = HC * CHUNKS_PER_ROUTE;
    __shared__ __align__(16) uint8_t tile[HC * UPMIX_ROUTE_BYTES];
    __shared__ float sc[TOKENS][HC], lo[TOKENS][HC_LR];
    __shared__ float gate[TOKENS][HC][UPMIX_GROUP];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int d0 = blockIdx.x * UPMIX_GROUP;
    const uint8_t* src = W + d0 * UPMIX_ROW_BYTES;
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(tile));
    // Each warp copies consecutive 16 B chunks within one immutable route.
#pragma unroll
    for (int base = 0; base < CHUNKS; base += THREADS) {
        const int chunk = base + tid;
        if (base + THREADS <= CHUNKS || chunk < CHUNKS) {
            const int route = chunk / CHUNKS_PER_ROUTE;
            const int offset = (chunk % CHUNKS_PER_ROUTE) * COPY_BYTES;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst + chunk * COPY_BYTES),
                            "l"(src + route * N_EMBD * UPMIX_ROW_BYTES + offset) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();

    const int token = warp / WARPS_PER_TOKEN;
    const int local_warp = warp % WARPS_PER_TOKEN;
    const int local_tid = local_warp * 32 + lane;
    bool active = true;
    if constexpr (MR) {
        const int t = static_cast<int>(blockIdx.y) * TOKENS + token;
        if constexpr (TOKENS > 1) active = t < ro.n;
        if (active) {
            P += t * ro.P; ss += t * ro.ss; xw += t * ro.xw;
            mixed += t * ro.mixed; v += t * ro.v;
            if (qm) qm += t * ro.qm;
        }
    }
    if (active && local_tid < HC) {
        float sum = 0.f;
        for (int p = 0; p < 8; ++p) sum += ss[local_tid * 8 + p];
        sc[token][local_tid] = 1.f / sqrtf(sum / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    if (active && local_tid < HC_LR) {
        const int i = local_tid;
        float x = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) x += sc[token][s] * P[s * rows + i];
        lo[token][i] = silu(x * (1.f / HC));
        if (blockIdx.x == 0) {
            v[i] = x;
            if (i < rows - HC_LR) {
                float y = 0.f;
                for (int s = 0; s < HC; ++s) y += sc[token][s] * P[s * rows + HC_LR + i];
                v[HC_LR + i] = y;
            }
        }
    }
    // The independent lo calculation can run while the tile is in flight.
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    if (active) {
        const int s = local_warp / WARPS_PER_ROUTE;
        const int dl = local_warp % WARPS_PER_ROUTE;
        const uint8_t* weight = tile + s * UPMIX_ROUTE_BYTES + dl * UPMIX_ROW_BYTES;
        float g[DPW] = {};
#pragma unroll
        for (int b = 0; b < HC_LR / 32; ++b) {
            const float x = lo[token][b * 32 + lane];
#pragma unroll
            for (int j = 0; j < DPW; ++j) {
                const uint8_t* blk = weight + j * WARPS_PER_ROUTE * UPMIX_ROW_BYTES + b * UPMIX_BLOCK_BYTES;
                g[j] += __half2float(__ushort_as_half(*(const uint16_t*) blk)) *
                        (float) ((const int8_t*) (blk + 2))[lane] * x;
            }
        }
#pragma unroll
        for (int j = 0; j < DPW; ++j) {
            const float sum = warp_sum(g[j]);
            if (lane == 0) gate[token][s][dl + j * WARPS_PER_ROUTE] = sum;
        }
    }
    __syncthreads();

    if (active && local_warp == 0) {
        const int d = d0 + lane;
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) m += xw[s * N_EMBD + d] * sc[token][s] * sigm(gate[token][s][lane]);
        const float value = m * (1.f / HC);
        mixed[d] = value;
        if (qm) quant_warp_q8_1(value, qm + blockIdx.x);
    }
}

template <int TOKENS, int THREADS, bool MR>
void launch_up_mix_async(const WView& up, const float* P, int rows, const float* ss, const float* xw,
                         float* mixed, float* v, cudaStream_t st, Q8_1Block* qm, HcRows ro) {
    const dim3 grid(N_EMBD / UPMIX_GROUP, MR ? (ro.n + TOKENS - 1) / TOKENS : 1);
    q4d_launch(k_hc_up_mix_async<TOKENS, THREADS, MR>, grid, THREADS, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
}

#ifndef Q4D_UPMIX_MR
#define Q4D_UPMIX_MR 1   // 深验证 up_mix 的 gate 归约用转置多值归约
#endif
// P4: Deep verify (T >= 6) multi-token HC up_mix sharing one 34.8 KiB SMEM weight tile across TOKENS rows
// in a 512-thread CTA (2 CTAs/SM = 340 CTAs/wave on SM120). Exact same Q8_0 dequant and b=0..7 order as k_hc_up_mix -> bitwise identical.
template <int TOKENS>
__global__ void __launch_bounds__(512, 2)
k_hc_up_mix_deep(const uint8_t* W, const float* P, int rows, const float* ss,
                 const float* xw, float* mixed, float* v, Q8_1Block* qm, HcRows ro) {
    constexpr int THREADS = 512, WARPS = 16, WARPS_PER_ROUTE = 4, DPW = UPMIX_GROUP / WARPS_PER_ROUTE;
    constexpr int COPY_BYTES = 16;
    constexpr int CHUNKS_PER_ROUTE = UPMIX_ROUTE_BYTES / COPY_BYTES;
    constexpr int CHUNKS = HC * CHUNKS_PER_ROUTE;
    __shared__ __align__(16) uint8_t tile[HC * UPMIX_ROUTE_BYTES];
    __shared__ float sc[TOKENS][HC], lo[TOKENS][HC_LR];
    __shared__ float gate[TOKENS][HC][UPMIX_GROUP];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int d0 = blockIdx.x * UPMIX_GROUP;
    const uint8_t* src = W + (size_t) d0 * UPMIX_ROW_BYTES;
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(tile));
#pragma unroll
    for (int base = 0; base < CHUNKS; base += THREADS) {
        const int chunk = base + tid;
        if (base + THREADS <= CHUNKS || chunk < CHUNKS) {
            const int route = chunk / CHUNKS_PER_ROUTE;
            const int offset = (chunk % CHUNKS_PER_ROUTE) * COPY_BYTES;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst + chunk * COPY_BYTES),
                            "l"(src + (size_t) route * N_EMBD * UPMIX_ROW_BYTES + offset) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();

    const int t0 = static_cast<int>(blockIdx.y) * TOKENS;
    const int nt = min(TOKENS, ro.n - t0);
    if (tid < nt * HC) {
        const int k = tid / HC, s = tid % HC;
        const float* sst = ss + (size_t) (t0 + k) * ro.ss;
        float sum = 0.f;
        for (int p = 0; p < 8; ++p) sum += sst[s * 8 + p];
        sc[k][s] = 1.f / sqrtf(sum / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    for (int idx = tid; idx < nt * HC_LR; idx += THREADS) {
        const int k = idx / HC_LR, i = idx % HC_LR;
        const float* Pt = P + (size_t) (t0 + k) * ro.P;
        float x = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) x += sc[k][s] * Pt[s * rows + i];
        lo[k][i] = silu(x * (1.f / HC));
        if (blockIdx.x == 0) {
            float* vt = v + (size_t) (t0 + k) * ro.v;
            vt[i] = x;
            if (i < rows - HC_LR) {
                float y = 0.f;
                for (int s = 0; s < HC; ++s) y += sc[k][s] * Pt[s * rows + HC_LR + i];
                vt[HC_LR + i] = y;
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int s = warp / WARPS_PER_ROUTE;
    const int dl = warp % WARPS_PER_ROUTE;
    const uint8_t* weight = tile + s * UPMIX_ROUTE_BYTES + dl * UPMIX_ROW_BYTES;
    float g[TOKENS][DPW] = {};
#pragma unroll
    for (int b = 0; b < HC_LR / 32; ++b) {
        float lx[TOKENS];
#pragma unroll
        for (int k = 0; k < TOKENS; ++k) lx[k] = k < nt ? lo[k][b * 32 + lane] : 0.f;
#pragma unroll
        for (int j = 0; j < DPW; ++j) {
            const uint8_t* blk = weight + j * WARPS_PER_ROUTE * UPMIX_ROW_BYTES + b * UPMIX_BLOCK_BYTES;
            const float wv = __half2float(__ushort_as_half(*(const uint16_t*) blk)) *
                             (float) ((const int8_t*) (blk + 2))[lane];
#pragma unroll
            for (int k = 0; k < TOKENS; ++k) g[k][j] += wv * lx[k];
        }
    }
#if Q4D_UPMIX_MR
    {   // 转置多值归约：值 k*DPW + j
        constexpr int NV = TOKENS * DPW, N = mr_n<NV>;
        float pv[N];
#pragma unroll
        for (int i = 0; i < N; ++i) pv[i] = i < NV ? g[i / DPW][i % DPW] : 0.f;
        const float sum = mr_sum<N>(pv, lane);
        const int i = mr_index<N>(lane);
        if (i >= 0 && i < NV && i / DPW < nt) gate[i / DPW][s][dl + (i % DPW) * WARPS_PER_ROUTE] = sum;
    }
#else
#pragma unroll
    for (int k = 0; k < TOKENS; ++k) {
        if (k >= nt) break;
#pragma unroll
        for (int j = 0; j < DPW; ++j) {
            const float sum = warp_sum(g[k][j]);
            if (lane == 0) gate[k][s][dl + j * WARPS_PER_ROUTE] = sum;
        }
    }
#endif
    __syncthreads();

    if (warp < nt) {
        const int k = warp, t = t0 + k, d = d0 + lane;
        const float* xwk = xw + (size_t) t * ro.xw;
        float m = 0.f;
#pragma unroll
        for (int sr = 0; sr < HC; ++sr) m += xwk[sr * N_EMBD + d] * sc[k][sr] * sigm(gate[k][sr][lane]);
        const float value = m * (1.f / HC);
        mixed[(size_t) t * ro.mixed + d] = value;
        if (qm) quant_warp_q8_1(value, qm + (size_t) t * ro.qm + blockIdx.x);
    }
}

// Two token groups for the whole window. 32 warps/CTA keeps each warp
// at four output dimensions even with 6 or 7 simultaneous tokens.
template <int TOKENS>
__global__ void __launch_bounds__(1024)
k_hc_up_mix_deep2(const uint8_t* W, const float* P, int rows, const float* ss,
                  const float* xw, float* mixed, float* v, Q8_1Block* qm, HcRows ro) {
    constexpr int THREADS = 1024, WPR = THREADS / (32 * HC);
    constexpr int DPW = UPMIX_GROUP / WPR, PAIRS = (TOKENS + 1) / 2;
    constexpr int PASSES = (TOKENS * HC_LR + THREADS - 1) / THREADS;
    static_assert(DPW == 4 && THREADS == 4 * HC_LR && TOKENS >= 3 && TOKENS <= 7);
    __shared__ __align__(16) uint8_t tile[HC][UPMIX_ROUTE_BYTES];
    __shared__ float sc[TOKENS][HC], lo[TOKENS][HC_LR];
    // The two sets of four consecutive gate stores land in different banks.
    __shared__ float gate[TOKENS][HC * UPMIX_GROUP + DPW];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int route = warp / WPR, dl = (warp % WPR) * DPW;
    const int d0 = blockIdx.x * UPMIX_GROUP;
    const uint8_t* src = W + (size_t) (route * N_EMBD + d0) * UPMIX_ROW_BYTES;
    const unsigned dst = (unsigned) __cvta_generic_to_shared(tile[route]);
#pragma unroll
    for (int base = 0; base < UPMIX_ROUTE_BYTES / 16; base += WPR * 32) {
        const int chunk = base + tid % (WPR * 32);
        if (chunk < UPMIX_ROUTE_BYTES / 16) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst + chunk * 16), "l"(src + chunk * 16) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();

    const int t0 = blockIdx.y * TOKENS, nt = min(TOKENS, ro.n - t0);
    const int i = tid % HC_LR;
    // Issue P and the final mix inputs before the scale barrier. Each
    // thread owns at most two lo values. Only the first nt warps need xw.
    float p[PASSES][HC] = {}, xn[HC] = {};
#pragma unroll
    for (int j = 0; j < PASSES; ++j) {
        const int k = tid / HC_LR + 4 * j;
        if (k < nt) {
            const float* pt = P + (size_t) (t0 + k) * ro.P;
#pragma unroll
            for (int s = 0; s < HC; ++s) p[j][s] = pt[s * rows + i];
        }
    }
    if (warp < nt) {
        const float* xt = xw + (size_t) (t0 + warp) * ro.xw;
#pragma unroll
        for (int s = 0; s < HC; ++s) xn[s] = xt[s * N_EMBD + d0 + lane];
    }
    // Block zero also produces the four inject rows. Fetch them before
    // the barrier so this block need not wait for another P load afterwards.
    const int tk = tid / HC, h = tid % HC;
    const bool inject = blockIdx.x == 0 && rows == HC_LR + HC && tk < nt;
    float extra[HC] = {};
    if (inject) {
        const float* pt = P + (size_t) (t0 + tk) * ro.P;
#pragma unroll
        for (int s = 0; s < HC; ++s) extra[s] = pt[s * rows + HC_LR + h];
    }
    if (tid < nt * HC) {
        sc[tk][h] = hc_rms_scale(ss + (size_t) (t0 + tk) * ro.ss, h);
    }
    __syncthreads();
    if (inject) {
        float y = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) y += sc[tk][s] * extra[s];
        v[(size_t) (t0 + tk) * ro.v + HC_LR + h] = y;
    }
#pragma unroll
    for (int j = 0; j < PASSES; ++j) {
        const int k = tid / HC_LR + 4 * j;
        if (k < nt) {
            float x = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) x += sc[k][s] * p[j][s];
            lo[k][i] = silu(x * (1.f / HC));
            if (blockIdx.x == 0) v[(size_t) (t0 + k) * ro.v + i] = x;
        } else if (k < TOKENS) {
            lo[k][i] = 0.f;  // odd window: avoid testing nt on every gate load
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    // Keep b sequential and limit the live dequantization temporaries.
    // One scale/byte decode feeds every token in the group.
    float g[PAIRS][2 * DPW] = {};
#pragma unroll 1
    for (int b = 0; b < HC_LR / 32; ++b) {
        float lx[TOKENS];
#pragma unroll
        for (int k = 0; k < TOKENS; ++k) lx[k] = lo[k][b * 32 + lane];
#pragma unroll
        for (int j = 0; j < DPW; ++j) {
            const uint8_t* blk = tile[route] + (dl + j) * UPMIX_ROW_BYTES + b * UPMIX_BLOCK_BYTES;
            const float wv = h2f(*(const uint16_t*) blk) * (float) ((const int8_t*) (blk + 2))[lane];
#pragma unroll
            for (int k = 0; k < TOKENS; ++k) g[k / 2][k % 2 * DPW + j] += wv * lx[k];
        }
    }
    const int idx = __brev((unsigned) lane) >> 27;
#pragma unroll
    for (int pair = 0; pair < PAIRS; ++pair) {
        const float sum = warp_sum_multirow<2 * DPW>(g[pair], lane);
        const int k = 2 * pair + idx / DPW;
        if (idx < 2 * DPW && k < nt) gate[k][route * UPMIX_GROUP + dl + idx % DPW] = sum;
    }
    __syncthreads();
    if (warp < nt) {
        const int t = t0 + warp;
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) m += xn[s] * sc[warp][s] * sigm(gate[warp][s * UPMIX_GROUP + lane]);
        const float value = m * (1.f / HC);
        mixed[(size_t) t * ro.mixed + d0 + lane] = value;
        if (qm) quant_warp_q8_1(value, qm + (size_t) t * ro.qm + blockIdx.x);
    }
}

// M4 P1：T 行共享权重读的 HC 升维 + 混合。每行各自的 sc / lo / 门控 / 量化次序与 k_hc_up_mix 相同，
// up 权重每个 (s, d) 行只读一次、对 T 个 lo 做点积（g += d*q*lo 同一表达式）-> 每行逐位一致。
template <int T>
__global__ void __launch_bounds__(1024) k_hc_up_mix_rows(const uint8_t* W, size_t row_bytes, const float* P, int rows,
                                                         const float* ss, const float* xw, float* mixed, float* v, Q8_1Block* qm,
                                                         HcRows ro) {
    const int d0 = blockIdx.x * 32;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const int s = i / 32, d = d0 + i % 32;
        const char* p = (const char*) (W + (size_t) (s * N_EMBD + d) * row_bytes);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 128));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
    }
    pdl_sync();
    __shared__ float sc[T][HC];
    __shared__ float lo[T][HC_LR];
    __shared__ float mo[T][32];
    if (threadIdx.x < T * HC) {
        const int t = threadIdx.x / HC, s = threadIdx.x % HC;
        const float* sst = ss + t * ro.ss;
        float u = 0.f;
        for (int p = 0; p < 8; ++p) u += sst[s * 8 + p];
        sc[t][s] = 1.f / sqrtf(u / N_EMBD + RMS_EPS);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < T * HC_LR; idx += blockDim.x) {
        const int t = idx / HC_LR, i = idx % HC_LR;
        const float* Pt = P + t * ro.P;
        float x = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) x += sc[t][s] * Pt[s * rows + i];
        lo[t][i] = silu(x * (1.f / HC));
        if (blockIdx.x == 0) {
            float* vt = v + t * ro.v;
            vt[i] = x;
            if (i < rows - HC_LR) { float y = 0.f; for (int s = 0; s < HC; ++s) y += sc[t][s] * Pt[s * rows + HC_LR + i]; vt[HC_LR + i] = y; }
        }
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int d = d0 + warp;
    float m[T];
#pragma unroll
    for (int t = 0; t < T; ++t) m[t] = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const uint8_t* row = W + (size_t) (s * N_EMBD + d) * row_bytes;
        float g[T];
#pragma unroll
        for (int t = 0; t < T; ++t) g[t] = 0.f;
#pragma unroll
        for (int b = 0; b < HC_LR / 32; ++b) {
            const uint8_t* blk = row + b * 34;
            const float wv = __half2float(__ushort_as_half(*(const uint16_t*) blk)) * (float) ((const int8_t*) (blk + 2))[lane];
#pragma unroll
            for (int t = 0; t < T; ++t) g[t] += wv * lo[t][b * 32 + lane];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) g[t] += __shfl_xor_sync(0xffffffffu, g[t], o);
            const int i = s * N_EMBD + d;
            m[t] += xw[t * ro.xw + i] * sc[t][s] * sigm(g[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
        if (lane == 0) { mixed[t * ro.mixed + d] = m[t] * (1.f / HC); mo[t][warp] = m[t] * (1.f / HC); }
    if (qm) {
        __syncthreads();
        if (warp < T) quant_warp_q8_1(mo[warp][lane], qm + warp * ro.qm + blockIdx.x);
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
template <bool MR>
__global__ void k_hc_init_ss(float* R, const float* x0, float* ss, const float* wn, float* xw,
                             size_t sr, size_t sx0, size_t sss) {
    if constexpr (MR) {
        const size_t r = blockIdx.y;
        R += r * sr; x0 += r * sx0; ss += r * sss; xw += r * sr;
    }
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
template <bool MR> __global__ void k_mtp_input(const float* e, const float* h, const float* enorm, const float* hnorm, float* X) {
    pdl_sync();
    if constexpr (MR) {
        e += blockIdx.y * N_EMBD;
        h += blockIdx.y * HC * N_EMBD;
        X += blockIdx.y * HC * 2 * N_EMBD;
    }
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
template <bool MR> __global__ void k_hc_ss(const float* R, float* ss, const float* wn, float* xw) {
    pdl_sync();
    if constexpr (MR) {
        R += blockIdx.y * HC * N_EMBD;
        xw += blockIdx.y * HC * N_EMBD;
        ss += blockIdx.y * 32;
    }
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

constexpr int GDN_QKVZ = GDN_QKV + GDN_INNER;
constexpr int GDN_BA = 2 * GDN_HV;

struct GdnConvHistory {
    float s0, s1, s2;
};

__device__ __forceinline__ GdnConvHistory gdn_load_history(const float* cs, int ch) {
    return {cs[3 * ch], cs[3 * ch + 1], cs[3 * ch + 2]};
}

__device__ __forceinline__ float gdn_conv_step(GdnConvHistory& hist, const float* w, float x) {
    const float y = silu(hist.s0 * w[0] + hist.s1 * w[1] + hist.s2 * w[2] + x * w[3]);
    hist = {hist.s1, hist.s2, x};
    return y;
}

__device__ __forceinline__ void gdn_store_history(float* cs, int ch, GdnConvHistory hist) {
    cs[3 * ch] = hist.s0;
    cs[3 * ch + 1] = hist.s1;
    cs[3 * ch + 2] = hist.s2;
}

__device__ __forceinline__ float gdn_decay(float x, float dt, float a) {
    const float xx = x + dt;
    const float sp = xx > 20.f ? xx : logf(1.f + expf(xx));
    return sp * a;
}

template <bool MultiRow, int Slots = RECUR_SLOTS>
__global__ void k_gdn_pre_rows(const float* qkvz, float* cs, const float* w, float* c, const float* ba,
                               const float* dt, const float* a, float* beta, float* g,
                               const int32_t* current, int rows) {
    pdl_sync();
    const int b = blockIdx.x, t = threadIdx.x, ch = b * GDN_S + t;
    const int slot = *current;
    auto hist = gdn_load_history(cs + slot * GDN_CONV_HISTORY_SIZE, ch);
    const float* ww = w + ch * GDN_CONV;
    const int count = MultiRow ? rows : 1;
    for (int r = 0; r < count; ++r) {
        const float o = gdn_conv_step(hist, ww, qkvz[r * GDN_QKVZ + ch]);
        const int out = (slot + r + 1) % Slots;
        gdn_store_history(cs + out * GDN_CONV_HISTORY_SIZE, ch, hist);
        if (b < 2 * GDN_HK) {
            const float ssq = block_sum(o * o);
            c[r * GDN_QKV + ch] = o / sqrtf(ssq + RMS_EPS);
        } else {
            c[r * GDN_QKV + ch] = o;
        }
        if (b == 0 && t < GDN_HV) {
            beta[r * GDN_HV + t] = sigm(ba[r * GDN_BA + t]);
            g[r * GDN_HV + t] = gdn_decay(ba[r * GDN_BA + GDN_HV + t], dt[t], a[t]);
        }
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
template <bool MultiRow, int Slots = RECUR_SLOTS>
__global__ void __launch_bounds__(256) k_gdn_recur_rows(float* S, const float* cc, const float* beta,
                                                       const float* g, float* o, const int32_t* current, int rows) {
    pdl_sync();
    const int h = blockIdx.x, j0 = blockIdx.y * GDN_ROWS, kh = h % GDN_HK, t = threadIdx.x;
    __shared__ float q[GDN_S], k[GDN_S];
    __shared__ float M[GDN_ROWS][GDN_S + 1];
    const int slot = *current;
    float* tile = S + (h * GDN_S + j0) * GDN_S;
    const float* base = tile + slot * GDN_STATE_SIZE;
    for (int i = t; i < GDN_ROWS * GDN_S; i += 256) M[i / GDN_S][i % GDN_S] = base[i];
    const int row = t / 8, pt = t % 8, j = j0 + row;
    const int count = MultiRow ? rows : 1;
    for (int r = 0; r < count; ++r) {
        const float* c = cc + r * GDN_QKV;
        __syncthreads();
        if (t < GDN_S) { q[t] = c[kh * GDN_S + t]; k[t] = c[GDN_HK * GDN_S + kh * GDN_S + t]; }
        const float e = expf(g[r * GDN_HV + h]);
        for (int i = t; i < GDN_ROWS * GDN_S; i += 256) M[i / GDN_S][i % GDN_S] *= e;
        __syncthreads();
        float dk = 0.f;
        for (int i = pt; i < GDN_S; i += 8) dk += M[row][i] * k[i];
        dk += __shfl_xor_sync(0xffffffffu, dk, 1); dk += __shfl_xor_sync(0xffffffffu, dk, 2); dk += __shfl_xor_sync(0xffffffffu, dk, 4);
        const float d = (c[2 * GDN_HK * GDN_S + h * GDN_S + j] - dk) * beta[r * GDN_HV + h];
        float acc = 0.f;
        for (int i = pt; i < GDN_S; i += 8) { const float m = M[row][i] + k[i] * d; M[row][i] = m; acc += m * q[i]; }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1); acc += __shfl_xor_sync(0xffffffffu, acc, 2); acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        if (pt == 0) o[r * GDN_INNER + h * GDN_S + j] = acc * (1.f / sqrtf((float) GDN_S));
        __syncthreads();
        float* obase = tile + ((slot + r + 1) % Slots) * GDN_STATE_SIZE;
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

// One CTA owns the 128 output channels of a value head. S stays in registers
// across rows. Heads h and h+GDN_HK recompute q/k locally; only h owns their conv snapshots.
template <bool MultiRow, int Slots = RECUR_SLOTS>
__global__ void __launch_bounds__(GDN_S * 8) k_gdn_fused(float* S, float* cs, const float* qkvz, const float* convw,
                                                        const float* ba, const float* dt, const float* a, const float* norm,
                                                        float* o, float* on, Q8_1Block* qo, const int32_t* current, int rows) {
    pdl_sync();
    constexpr int Warps = GDN_S / 32;
    constexpr int Cols = GDN_S / 8;
    const int h = blockIdx.x, kh = h % GDN_HK, t = threadIdx.x;
    const int j = t / 8, pt = t % 8, lane = t % 32, warp = t / 32;
    const int slot = *current;
    const int count = MultiRow ? rows : 1;
    const int qch = kh * GDN_S + t, kch = (GDN_HK + kh) * GDN_S + t;
    const int vch = (2 * GDN_HK + h) * GDN_S + t;
    const float* cinit = cs + slot * GDN_CONV_HISTORY_SIZE;
    GdnConvHistory qhist{}, khist{}, vhist{};
    if (t < GDN_S) {
        qhist = gdn_load_history(cinit, qch);
        khist = gdn_load_history(cinit, kch);
        vhist = gdn_load_history(cinit, vch);
    }
    float* srow = S + (h * GDN_S + j) * GDN_S + pt;
    float m[Cols];
#pragma unroll
    for (int i = 0; i < Cols; ++i) m[i] = srow[slot * GDN_STATE_SIZE + 8 * i];

    __shared__ float q[GDN_S], k[GDN_S], v[GDN_S], out[GDN_S];
    __shared__ float qsum[Warps], ksum[Warps], osum[Warps], beta, decay;
    for (int r = 0; r < count; ++r) {
        const int dst = (slot + r + 1) % Slots;
        const float* x = qkvz + r * GDN_QKVZ;
        float* cnext = cs + dst * GDN_CONV_HISTORY_SIZE;
        float qc = 0.f, kc = 0.f;
        if (t < GDN_S) {
            qc = gdn_conv_step(qhist, convw + qch * GDN_CONV, x[qch]);
            kc = gdn_conv_step(khist, convw + kch * GDN_CONV, x[kch]);
            v[t] = gdn_conv_step(vhist, convw + vch * GDN_CONV, x[vch]);
            const float qs = warp_sum(qc * qc), ks = warp_sum(kc * kc);
            if (lane == 0) { qsum[warp] = qs; ksum[warp] = ks; }
            if (h < GDN_HK) {
                gdn_store_history(cnext, qch, qhist);
                gdn_store_history(cnext, kch, khist);
            }
            gdn_store_history(cnext, vch, vhist);
        }
        if (t == 0) {
            beta = sigm(ba[r * GDN_BA + h]);
            decay = expf(gdn_decay(ba[r * GDN_BA + GDN_HV + h], dt[h], a[h]));
        }
        __syncthreads();
        if (t < GDN_S) {
            float qs = 0.f, ks = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) { qs += qsum[w]; ks += ksum[w]; }
            q[t] = qc / sqrtf(qs + RMS_EPS);
            k[t] = kc / sqrtf(ks + RMS_EPS);
        }
        __syncthreads();
        float dk = 0.f;
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            m[i] = __fmul_rn(m[i], decay);
            dk = fmaf(m[i], k[pt + 8 * i], dk);
        }
        dk += __shfl_xor_sync(0xffffffffu, dk, 1); dk += __shfl_xor_sync(0xffffffffu, dk, 2); dk += __shfl_xor_sync(0xffffffffu, dk, 4);
        const float d = (v[j] - dk) * beta;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            m[i] = fmaf(k[pt + 8 * i], d, m[i]);
            acc = fmaf(m[i], q[pt + 8 * i], acc);
            srow[dst * GDN_STATE_SIZE + 8 * i] = m[i];
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1); acc += __shfl_xor_sync(0xffffffffu, acc, 2); acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        if (pt == 0) out[j] = acc * (1.f / sqrtf((float) GDN_S));
        __syncthreads();
        float ov = 0.f;
        if (t < GDN_S) {
            ov = out[t];
            const float s = warp_sum(ov * ov);
            if (lane == 0) osum[warp] = s;
        }
        __syncthreads();
        if (t < GDN_S) {
            float ss = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) ss += osum[w];
            const int ch = h * GDN_S + t, i = r * GDN_INNER + ch;
            const float sc = 1.f / sqrtf(ss / GDN_S + RMS_EPS);
            const float val = ov * sc * norm[t] * sigm(x[GDN_QKV + ch]);
            if (o) o[i] = ov;
            on[i] = val;
            if (qo) quant_warp_q8_1(val, qo + i / 32);
        }
    }
}

// M4 P2a（Claude）：k_gdn_fused 的 cluster 拆分版。每个头 NS 个 CTA 组成一个 cluster，CTA c 负责输出通道
// j ∈ [c*J, (c+1)*J)（J = 128/NS），对应的状态行留在寄存器。q/k 的卷积与 L2 范数各 CTA 自算（与原版同一算术、同样的
// 4 个 warp 归约）；v 只算本段。输出 RMSNorm 的 4 个 warp 分片 osum[w] 正好按 CTA 划分（每 CTA J/32 个 warp），
// 经 DSMEM 汇总、按 w=0..3 依次相加 -> 与原版逐位相同。q/k 卷积历史只由 c==0 且 h<GDN_HK 写，v 历史由本段线程写。
template <bool MultiRow, int NS, int Slots = RECUR_SLOTS>
__global__ void __launch_bounds__(GDN_S / NS * 8) k_gdn_fused_cl(float* S, float* cs, const float* qkvz, const float* convw,
                                                                const float* ba, const float* dt, const float* a, const float* norm,
                                                                float* o, float* on, Q8_1Block* qo, const int32_t* current, int rows) {
    constexpr int J = GDN_S / NS, NT = J * 8, OUTN = J < 32 ? 32 : J;   // OUTN：负责输出的 CTA 写的通道数（q8_1 组 32 通道）
    static_assert(NT >= GDN_S && (NS == 2 || NS == 4 || NS == 8), "NS must be 2, 4 or 8");
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    pdl_sync();
    constexpr int Cols = GDN_S / 8;
    const int c = (int) cluster.block_rank(), h = blockIdx.x / NS, kh = h % GDN_HK, t = threadIdx.x;
    const int jl = t / 8, pt = t % 8, lane = t % 32, warp = t / 32;
    const int j = c * J + jl;
    const bool writer = (c * J) % 32 == 0;   // 本 CTA 负责通道 [c*J, c*J+OUTN) 的输出
    const int slot = *current;
    const int count = MultiRow ? rows : 1;
    const int qch = kh * GDN_S + t, kch = (GDN_HK + kh) * GDN_S + t;
    const int vch = (2 * GDN_HK + h) * GDN_S + c * J + t;
    const float* cinit = cs + slot * GDN_CONV_HISTORY_SIZE;
    GdnConvHistory qhist{}, khist{}, vhist{};
    if (t < GDN_S) { qhist = gdn_load_history(cinit, qch); khist = gdn_load_history(cinit, kch); }
    if (t < J) vhist = gdn_load_history(cinit, vch);
    float* srow = S + (h * GDN_S + j) * GDN_S + pt;
    float m[Cols];
#pragma unroll
    for (int i = 0; i < Cols; ++i) m[i] = srow[slot * GDN_STATE_SIZE + 8 * i];

    __shared__ float q[GDN_S], k[GDN_S], v[J], allo[GDN_S];
    __shared__ float out[2][J];
    __shared__ float qsum[4], ksum[4], osum[4], beta, decay;
    for (int r = 0; r < count; ++r) {
        const int dst = (slot + r + 1) % Slots, par = r & 1;
        const float* x = qkvz + r * GDN_QKVZ;
        float* cnext = cs + dst * GDN_CONV_HISTORY_SIZE;
        float qc = 0.f, kc = 0.f;
        if (t < GDN_S) {
            qc = gdn_conv_step(qhist, convw + qch * GDN_CONV, x[qch]);
            kc = gdn_conv_step(khist, convw + kch * GDN_CONV, x[kch]);
            const float qs = warp_sum(qc * qc), ks = warp_sum(kc * kc);
            if (lane == 0) { qsum[warp] = qs; ksum[warp] = ks; }
            if (h < GDN_HK && c == 0) { gdn_store_history(cnext, qch, qhist); gdn_store_history(cnext, kch, khist); }
        }
        if (t < J) {
            v[t] = gdn_conv_step(vhist, convw + vch * GDN_CONV, x[vch]);
            gdn_store_history(cnext, vch, vhist);
        }
        if (t == 0) {
            beta = sigm(ba[r * GDN_BA + h]);
            decay = expf(gdn_decay(ba[r * GDN_BA + GDN_HV + h], dt[h], a[h]));
        }
        __syncthreads();
        if (t < GDN_S) {
            float qs = 0.f, ks = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) { qs += qsum[w]; ks += ksum[w]; }
            q[t] = qc / sqrtf(qs + RMS_EPS);
            k[t] = kc / sqrtf(ks + RMS_EPS);
        }
        __syncthreads();
        float dk = 0.f;
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            m[i] = __fmul_rn(m[i], decay);
            dk = fmaf(m[i], k[pt + 8 * i], dk);
        }
        dk += __shfl_xor_sync(0xffffffffu, dk, 1); dk += __shfl_xor_sync(0xffffffffu, dk, 2); dk += __shfl_xor_sync(0xffffffffu, dk, 4);
        const float d = (v[jl] - dk) * beta;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            m[i] = fmaf(k[pt + 8 * i], d, m[i]);
            acc = fmaf(m[i], q[pt + 8 * i], acc);
            srow[dst * GDN_STATE_SIZE + 8 * i] = m[i];
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1); acc += __shfl_xor_sync(0xffffffffu, acc, 2); acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        if (pt == 0) out[par][jl] = acc * (1.f / sqrtf((float) GDN_S));
        cluster.sync();   // 各 CTA 的 out 可见；隔行双缓冲保证上一行的 out[par] 已被读完
        // 汇集整个头的 128 个输出，按原版的 4 个 warp 求 osum（同一蝶形），再按 w=0..3 依次相加
        if (t < GDN_S) {
            const float ov = cluster.map_shared_rank(&out[par][0], t / J)[t % J];
            allo[t] = ov;
            const float sq = warp_sum(ov * ov);
            if (lane == 0) osum[warp] = sq;
        }
        __syncthreads();
        if (writer && t < OUTN) {
            float ss = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) ss += osum[w];
            const int cl = c * J + t, ch = h * GDN_S + cl, i = r * GDN_INNER + ch;
            const float ov = allo[cl];
            const float sc = 1.f / sqrtf(ss / GDN_S + RMS_EPS);
            const float val = ov * sc * norm[cl] * sigm(x[GDN_QKV + ch]);
            if (o) o[i] = ov;
            on[i] = val;
            if (qo) quant_warp_q8_1(val, qo + i / 32);
        }
    }
    cluster.sync();   // 退出前确保别的 CTA 不再读本 CTA 的共享内存
}

// Same four warp partials and ordered additions as k_gdn_fused_cl.
// The caller gives each reduction its own four words.
__device__ __forceinline__ float gdn_head_sum_squares(float v, float* partial) {
    const float sq = warp_sum(v * v);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sq;
    __syncthreads();
    float ss = 0.f;
#pragma unroll
    for (int w = 0; w < GDN_S / 32; ++w) ss += partial[w];
    return ss;
}

// Deep verify. Each (window row, Q/K/V head) has all its convolution
// inputs already, including the three samples preceding this window.
__global__ void k_gdn_deep_pre(float* cs, const float* qkvz, const float* convw, const float* ba,
                               const float* dt, const float* a, float* c, float* beta, float* decay,
                               const int32_t* current) {
    pdl_sync();
    const int r = blockIdx.y, b = blockIdx.x, t = threadIdx.x, ch = b * GDN_S + t;
    const int slot = *current, dst = (slot + r + 1) % DEEP_SLOTS;
    const float* x = qkvz + r * GDN_QKVZ + ch;
    const float* seed = cs + slot * GDN_CONV_HISTORY_SIZE + 3 * ch;
    GdnConvHistory hist = {
        r >= 3 ? x[-3 * GDN_QKVZ] : seed[r],
        r >= 2 ? x[-2 * GDN_QKVZ] : seed[r + 1],
        r >= 1 ? x[-GDN_QKVZ] : seed[2]
    };
    float v = gdn_conv_step(hist, convw + ch * GDN_CONV, *x);
    gdn_store_history(cs + dst * GDN_CONV_HISTORY_SIZE, ch, hist);
    if (b < 2 * GDN_HK) {
        __shared__ float partial[GDN_S / 32];
        const float ss = gdn_head_sum_squares(v, partial);
        v = v / sqrtf(ss + RMS_EPS);
    }
    c[r * GDN_QKV + ch] = v;
    if (b == 0 && t < GDN_HV) {
        beta[r * GDN_HV + t] = sigm(ba[r * GDN_BA + t]);
        decay[r * GDN_HV + t] = expf(gdn_decay(ba[r * GDN_BA + GDN_HV + t], dt[t], a[t]));
    }
}

constexpr int GDN_DEEP_NS = 8, GDN_TILE_ROWS = GDN_S / GDN_DEEP_NS;
constexpr int GDN_TILE_SIZE = GDN_TILE_ROWS * GDN_S;
constexpr int GDN_LANES = 8, GDN_CHECKPOINT_STRIDE = 4;
// A non-checkpoint slot holds this record at the start of each ordinary S
// tile. Save d per lane so replay needs no assumptions about an XOR sum.
constexpr int GDN_DELTA_OFFSET = GDN_S;
constexpr int GDN_DECAY_OFFSET = GDN_DELTA_OFFSET + GDN_TILE_ROWS * GDN_LANES;
static_assert(GDN_DECAY_OFFSET < GDN_TILE_SIZE);

__host__ __device__ constexpr bool gdn_checkpoint(int r, int rows) {
    return r % GDN_CHECKPOINT_STRIDE == 0 || r == rows - 1;
}

__global__ void __launch_bounds__(GDN_S) k_gdn_fused_cl_deep(float* S, const float* c, const float* beta,
        const float* decay, const float* qkvz, const float* norm, float* on, Q8_1Block* qo,
        const int32_t* current, int rows) {
    pdl_sync();
    auto cluster = cooperative_groups::this_cluster();
    const int rank = cluster.block_rank(), t = threadIdx.x;
    const int h = blockIdx.x / GDN_DEEP_NS, kh = h % GDN_HK, j0 = rank * GDN_TILE_ROWS;
    const int jl = t / GDN_LANES, pt = t % GDN_LANES;
    constexpr int Cols = GDN_S / GDN_LANES;
    static_assert(GDN_TILE_ROWS * GDN_LANES == GDN_S);
    __shared__ float q[VMAX_DEEP][GDN_S], k[VMAX_DEEP][GDN_S], v[VMAX_DEEP][GDN_TILE_ROWS];
    __shared__ float betas[VMAX_DEEP], decays[VMAX_DEEP], out[VMAX_DEEP][GDN_TILE_ROWS];
    __shared__ float osum[(VMAX_DEEP + GDN_DEEP_NS - 1) / GDN_DEEP_NS][GDN_S / 32];
    const int slot = *current;
    float* tile = S + (h * GDN_S + j0) * GDN_S;
    const int col0 = jl * GDN_S + pt;
    float m[Cols];
#pragma unroll
    for (int i = 0; i < Cols; ++i) m[i] = tile[slot * GDN_STATE_SIZE + col0 + GDN_LANES * i];
    for (int r = 0; r < rows; ++r) {
        const float* cr = c + r * GDN_QKV;
        q[r][t] = cr[kh * GDN_S + t];
        k[r][t] = cr[(GDN_HK + kh) * GDN_S + t];
        if (t < GDN_TILE_ROWS) v[r][t] = cr[(2 * GDN_HK + h) * GDN_S + j0 + t];
        if (t == 0) {
            betas[r] = beta[r * GDN_HV + h];
            decays[r] = decay[r * GDN_HV + h];
        }
    }
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        float dk = 0.f;
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            m[i] = __fmul_rn(m[i], decays[r]);
            dk = fmaf(m[i], k[r][pt + GDN_LANES * i], dk);
        }
        dk += __shfl_xor_sync(0xffffffffu, dk, 1);
        dk += __shfl_xor_sync(0xffffffffu, dk, 2);
        dk += __shfl_xor_sync(0xffffffffu, dk, 4);
        const float d = (v[r][jl] - dk) * betas[r];
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            const int col = pt + GDN_LANES * i;
            m[i] = fmaf(k[r][col], d, m[i]);
            acc = fmaf(m[i], q[r][col], acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        if (pt == 0) out[r][jl] = acc * (1.f / sqrtf((float) GDN_S));
        float* snapshot = tile + ((slot + r + 1) % DEEP_SLOTS) * GDN_STATE_SIZE;
        if (gdn_checkpoint(r, rows)) {
#pragma unroll
            for (int i = 0; i < Cols; ++i) snapshot[col0 + GDN_LANES * i] = m[i];
        } else {
            snapshot[t] = k[r][t];
            snapshot[GDN_DELTA_OFFSET + t] = d;
            if (t == 0) snapshot[GDN_DECAY_OFFSET] = decays[r];
        }
    }
    // One writer per (row, head) gathers all 128 channels. No inter-CTA
    // dependency in the recurrent loop, and all ranks keep their DSM alive.
    cluster.sync();
    for (int r = rank; r < rows; r += GDN_DEEP_NS) {
        const float ov = cluster.map_shared_rank(&out[r][0], t / GDN_TILE_ROWS)[t % GDN_TILE_ROWS];
        const float ss = gdn_head_sum_squares(ov, osum[r / GDN_DEEP_NS]);
        const float sc = 1.f / sqrtf(ss / GDN_S + RMS_EPS);
        const int ch = h * GDN_S + t, i = r * GDN_INNER + ch;
        const float val = ov * sc * norm[t] * sigm(qkvz[r * GDN_QKVZ + GDN_QKV + ch]);
        on[i] = val;
        quant_warp_q8_1(val, qo + i / 32);
    }
    cluster.sync();
}

// Every CTA owns entire tiles, including their compact records. The barrier
// before the final store protects the last record as we expand it in place.
__global__ void k_gdn_deep_commit(const __grid_constant__ GdnStateLayers layers, const int32_t* committed_slot,
                                  const int32_t* device_a, int host_a, int rows) {
    pdl_sync();
    const int a = device_a ? *device_a : host_a;
    if (gdn_checkpoint(a, rows)) return;
    const int dst = *committed_slot, steps = a % GDN_CHECKPOINT_STRIDE;
    const int src = (dst - steps + DEEP_SLOTS) % DEEP_SLOTS;
    float* S = layers.state[blockIdx.y];
    constexpr int NT = 256, N = GDN_TILE_SIZE / NT;
    static_assert(GDN_TILE_SIZE % NT == 0 && NT % GDN_S == 0);
    const int t = threadIdx.x, col = t % GDN_S;
    for (int b = blockIdx.x; b < GDN_HV * GDN_DEEP_NS; b += gridDim.x) {
        float* tile = S + b * GDN_TILE_SIZE;
        float m[N];
#pragma unroll
        for (int i = 0; i < N; ++i) m[i] = tile[src * GDN_STATE_SIZE + t + NT * i];
        for (int step = 1; step <= steps; ++step) {
            const float* record = tile + ((src + step) % DEEP_SLOTS) * GDN_STATE_SIZE;
            const float k = record[col], decay = record[GDN_DECAY_OFFSET];
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const int j = (t + NT * i) / GDN_S;
                const float d = record[GDN_DELTA_OFFSET + j * GDN_LANES + col % GDN_LANES];
                m[i] = fmaf(k, d, __fmul_rn(m[i], decay));
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < N; ++i) tile[dst * GDN_STATE_SIZE + t + NT * i] = m[i];
    }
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
template <bool MultiRow>
__global__ void k_qsa_prep(const float* qg, const float* kk, const float* vv, const float* qnw, const float* knw,
                           const int32_t* pos_n, float* qn, float* gate, uint16_t* kt, uint16_t* vt, float* kf) {
    pdl_sync();
    __shared__ float x[HEAD_DIM];
    const int rr = MultiRow ? blockIdx.y : 0;
    if constexpr (MultiRow) {
        qg += rr * (2 * N_HEAD * HEAD_DIM);
        kk += rr * (N_HEAD_KV * HEAD_DIM);
        vv += rr * (N_HEAD_KV * HEAD_DIM);
        qn += rr * (N_HEAD * HEAD_DIM);
        gate += rr * (N_HEAD * HEAD_DIM);
        if (kf) kf += rr * (N_HEAD_KV * HEAD_DIM);
    }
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
__device__ __forceinline__ const uint16_t* qsa_base(const uint16_t* p) { return p; }
__device__ __forceinline__ const uint16_t* qsa_base(const uint16_t* const* p) { return *p; }
template <bool MultiRow, typename Base>
__global__ void __launch_bounds__(256) k_qsa_attn(const float* qn, Base kbase, Base vbase, int n_base,
                                                  const uint16_t* kt, const uint16_t* vt, const int32_t* cells,
                                                  const int32_t* n_cells, const float* gate, float* o, float* opre,
                                                  Q8_1Block* qo) {
    pdl_sync();
    const uint16_t* kb = qsa_base(kbase);
    const uint16_t* vb = qsa_base(vbase);
    if constexpr (MultiRow) {
        const int rr = blockIdx.y;
        const int off = rr * (N_HEAD * HEAD_DIM);
        qn += off; gate += off; o += off;
        cells += rr * IDX_CELL_STRIDE;
        n_cells += rr * IDX_COUNT_STRIDE;
        if (opre) opre += off;
        if (qo) qo += off / 32;
    }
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

// ---- QSA 注意力 flash-decoding 版（M4 长上下文，Claude）：cell 列表按 QCH 个一段切分，块 (段, KV 头, 行) 同时算该 KV 头的
// 8 个查询头（K/V 每段只读一次），写局部 (m, l, acc[256])；合并 kernel 求 o = Σ acc·e^{m-M} / Σ l·e^{m-M} 并做门控与量化。
// 分段只取决于该行的 cell 列表 -> T=1 与验证第 r 行逐位相同（投机 == 贪心）。与旧 kernel 求和顺序不同（不逐位）。
constexpr int QCH = 32, QNCH = (QSA_MAXC + QCH - 1) / QCH, QGQ = N_HEAD / N_HEAD_KV;
constexpr int QPART = HEAD_DIM + 2;   // acc[256], m, l
__device__ float g_qsa_part[VMAX_DEEP * QNCH * N_HEAD * QPART];   // 最多 VMAX_DEEP 行（13.95 MiB）
template <bool MultiRow, typename Base>
__global__ void __launch_bounds__(256) k_qsa_part(const float* qn, Base kbase, Base vbase, int n_base,
                                                  const uint16_t* kt, const uint16_t* vt, const int32_t* cells,
                                                  const int32_t* n_cells) {
    const int rr = MultiRow ? blockIdx.z : 0;
    pdl_sync();
    const uint16_t* kb = qsa_base(kbase);
    const uint16_t* vb = qsa_base(vbase);
    if constexpr (MultiRow) {
        qn += rr * (N_HEAD * HEAD_DIM);
        cells += rr * IDX_CELL_STRIDE;
        n_cells += rr * IDX_COUNT_STRIDE;
    }
    const int ch = blockIdx.x, kv = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int n = *n_cells, c0 = ch * QCH;
    if (c0 >= n) return;
    const int cnt = min(QCH, n - c0);
    __shared__ float q[QGQ][HEAD_DIM];
    __shared__ __align__(16) uint16_t kvs[QCH][HEAD_DIM];
    __shared__ float sp[QGQ][QCH];
    __shared__ float sm[QGQ], sl[QGQ];
#pragma unroll
    for (int h = 0; h < QGQ; ++h) q[h][t] = qn[(kv * QGQ + h) * HEAD_DIM + t];
    // K 段搬进共享内存（每 cell 256 个 f16 = 32 个 uint4）
    for (int i = t; i < cnt * (HEAD_DIM / 8); i += 256) {
        const int j = i / (HEAD_DIM / 8), c = i % (HEAD_DIM / 8);
        const int cc = cells[c0 + j];
        const uint16_t* kr = (cc < n_base ? kb + (size_t) cc * 512 : kt + (size_t) (cc - n_base) * 512) + kv * HEAD_DIM;
        *(uint4*) &kvs[j][c * 8] = *(const uint4*) (kr + c * 8);
    }
    __syncthreads();
    // 打分：warp w = 查询头 w，逐 cell 整 warp 点积（与旧 kernel 同样的 lane 分工与蝶形）
    for (int j = 0; j < cnt; ++j) {
        float s = 0.f;
        for (int i = lane; i < HEAD_DIM; i += 32) s += q[w][i] * __half2float(__ushort_as_half(kvs[j][i]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) sp[w][j] = s * (1.f / 16.f);
    }
    __syncwarp();
    {   // 段内 softmax：lane j = cell j
        const float sv = lane < cnt ? sp[w][lane] : -INFINITY;
        float m = sv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        const float e = lane < cnt ? expf(sv - m) : 0.f;
        float l = e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
        sp[w][lane] = e;
        if (lane == 0) { sm[w] = m; sl[w] = l; }
    }
    __syncthreads();
    // V 段搬进共享内存（复用 K 的缓冲）
    for (int i = t; i < cnt * (HEAD_DIM / 8); i += 256) {
        const int j = i / (HEAD_DIM / 8), c = i % (HEAD_DIM / 8);
        const int cc = cells[c0 + j];
        const uint16_t* vr = (cc < n_base ? vb + (size_t) cc * 512 : vt + (size_t) (cc - n_base) * 512) + kv * HEAD_DIM;
        *(uint4*) &kvs[j][c * 8] = *(const uint4*) (vr + c * 8);
    }
    __syncthreads();
    float acc[QGQ] = {};
    for (int j = 0; j < cnt; ++j) {
        const float v = __half2float(__ushort_as_half(kvs[j][t]));
#pragma unroll
        for (int h = 0; h < QGQ; ++h) acc[h] += sp[h][j] * v;
    }
    float* part = g_qsa_part + ((size_t) (rr * QNCH + ch) * N_HEAD + kv * QGQ) * QPART;
#pragma unroll
    for (int h = 0; h < QGQ; ++h) {
        part[h * QPART + t] = acc[h];
        if (t == 0) { part[h * QPART + HEAD_DIM] = sm[h]; part[h * QPART + HEAD_DIM + 1] = sl[h]; }
    }
}
template <bool MultiRow>
__global__ void __launch_bounds__(256) k_qsa_combine(const int32_t* n_cells, const float* gate, float* o, float* opre, Q8_1Block* qo) {
    const int rr = MultiRow ? blockIdx.y : 0;
    pdl_sync();
    if constexpr (MultiRow) {
        const int off = rr * (N_HEAD * HEAD_DIM);
        gate += off; o += off;
        n_cells += rr * IDX_COUNT_STRIDE;
        if (opre) opre += off;
        if (qo) qo += off / 32;
    }
    const int h = blockIdx.x, t = threadIdx.x;
    const int nch = (*n_cells + QCH - 1) / QCH;
    const float* base = g_qsa_part + ((size_t) rr * QNCH * N_HEAD + h) * QPART;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, base[(size_t) c * N_HEAD * QPART + HEAD_DIM]);
    float L = 0.f, O = 0.f;
    for (int c = 0; c < nch; ++c) {
        const float* pc = base + (size_t) c * N_HEAD * QPART;
        const float sc = expf(pc[HEAD_DIM] - M);
        L += pc[HEAD_DIM + 1] * sc;
        O += pc[t] * sc;
    }
    const float r = O / L;
    if (opre) opre[h * HEAD_DIM + t] = r;
    const float ov = r * sigm(gate[h * HEAD_DIM + t]);
    o[h * HEAD_DIM + t] = ov;
    if (qo) quant_warp_q8_1(ov, qo + (h * HEAD_DIM + t) / 32);
}

// ---------------------------------------------------------------- MoE
// top-8（M4 P2a）：按排名一次求出。rank(e) = #{j: p[j] > p[e] 或 (p[j] == p[e] 且 j < e)}，排名 < 8 的写到第 rank 位。
// 与原来 8 轮"取最大、并列取小号"的结果完全相同（同样的全序），但只要一次同步。
__device__ __forceinline__ void top8_rank(const float* p, int e, int* sid, float* sw) {
    const float pe = p[e];
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0;   // 四路独立计数（整数加法，顺序无关），float4 广播读，无分支 -> 指令级并行
#pragma unroll 16
    for (int j = 0; j < N_EXPERT; j += 4) {
        const float4 q = *(const float4*) (p + j);
        r0 += (q.x > pe) | ((q.x == pe) & (j + 0 < e));
        r1 += (q.y > pe) | ((q.y == pe) & (j + 1 < e));
        r2 += (q.z > pe) | ((q.z == pe) & (j + 2 < e));
        r3 += (q.w > pe) | ((q.w == pe) & (j + 3 < e));
    }
    const int rank = r0 + r1 + r2 + r3;
    if (rank < TOPK) { sid[rank] = e; sw[rank] = pe; }
}
__global__ void k_router(const float* l, int32_t* ids, float* wout) {
    l += (size_t) blockIdx.x * N_EXPERT; ids += blockIdx.x * 8; wout += blockIdx.x * 8;   // 多行：块 = 行
    pdl_sync();
    __shared__ __align__(16) float p[N_EXPERT];
    __shared__ int sid[TOPK]; __shared__ float sw[TOPK];
    const int e = threadIdx.x;   // blockDim = 256
    const float mx = block_max(l[e]);
    const float ex = expf(l[e] - mx);
    const float sum = block_sum(ex);
    p[e] = ex / sum;
    __syncthreads();
    top8_rank(p, e, sid, sw);
    __syncthreads();
    if (e == 0) {
        float ws = 0.f;
        for (int k = 0; k < TOPK; ++k) ws += sw[k];
        const float s = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) { ids[k] = sid[k]; wout[k] = sw[k] / s; }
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
    __shared__ __align__(16) float p[4][N_EXPERT];
    __shared__ float shr[4][8];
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
    p[g][e] = ex / sum;
    __syncthreads();
    if (act) top8_rank(p[g], e, sid[g], sw[g]);
    __syncthreads();
    if (e == 0 && act) {
        float ws = 0.f;
        for (int k = 0; k < TOPK; ++k) ws += sw[g][k];
        const float s = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) { sw[g][k] /= s; ids[g * 8 + k] = sid[g][k]; wout[g * 8 + k] = sw[g][k]; }
    }
    __syncthreads();
    // 并集（与 k_moe_union 相同的首次出现顺序）：一个 warp 并行，第 i 项（行优先）首次出现的位置用 ballot 求
    __shared__ int su[64], sm[64], sn;
    if (threadIdx.x < 32) {
        const int i = threadIdx.x, n_in = T * TOPK;
        const int my = i < n_in ? sid[i / TOPK][i % TOPK] : -1 - i;
        int first = i;
        for (int j = 0; j < i; ++j) if (sid[j / TOPK][j % TOPK] == my) { first = j; break; }
        const unsigned fm = __ballot_sync(0xffffffffu, i < n_in && first == i);
        const int slot = __popc(fm & ((1u << first) - 1u));
        if (i < n_in) { sm[i] = slot; if (first == i) su[slot] = my; }
        if (i == 0) sn = __popc(fm);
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
// 门控 GEMV + 路由（+ T 行并集）合一（M4 P2a）。块 (x, 行)：每块 4 个专家 logit，与 gemv_kernel（F32、in=2048、wpr=2）
// 同样的 lane 分工与累加 -> logit 逐位相同。每行最后完成的块（计数器）做该行 softmax/top-8（与 k_router 同序列）；
// 多行时最后完成的行再求并集（与 k_router_union 同顺序）。计数器由最后一个块清零，可被 graph 反复重放。
__device__ unsigned long long g_union_stat[2];   // 深路由：并集大小累计、调用次数
__device__ int g_gate_dbg;   // 微基准拆分用：1 = 跳过尾部（top-8 与并集），2 = 连计数器一起跳过，3 = 只跳过并集；正常为 0
__device__ int g_gate_cnt[8];   // [0..6]：各行计数；[7]：行间计数（T ≤ 6）
// 尾部（每行最后完成的块）：NT 个线程处理 256 个专家，按"虚拟 warp"（专家 32 个一组）复现 256 线程的 block_max / block_sum
// 归约序列（组内 xor 蝶形，再按组号依次合并）-> 与 k_router 逐位相同。
template <int NT>
__device__ void gate_tail(const float* lr, int32_t* ids, float* wout) {
    constexpr int NW = NT / 32, PER = N_EXPERT / NT;
    __shared__ __align__(16) float p[N_EXPERT];
    __shared__ float sh[8];
    __shared__ int sid[TOPK]; __shared__ float sw[TOPK];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    float le[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        le[k] = __ldcg(lr + (w + k * NW) * 32 + lane);
        float v = le[k];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) sh[w + k * NW] = v;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    __syncthreads();
    float ex[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        ex[k] = expf(le[k] - mx);
        const float v = warp_sum(ex[k]);
        if (lane == 0) sh[w + k * NW] = v;
    }
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < 8; ++i) sum += sh[i];
#pragma unroll
    for (int k = 0; k < PER; ++k) p[(w + k * NW) * 32 + lane] = ex[k] / sum;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < PER; ++k) top8_rank(p, (w + k * NW) * 32 + lane, sid, sw);
    __syncthreads();
    if (threadIdx.x == 0) {
        float ws = 0.f;
        for (int k = 0; k < TOPK; ++k) ws += sw[k];
        const float sc = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) { ids[k] = sid[k]; wout[k] = sw[k] / sc; }
    }
}
// 门控 GEMV + 路由（+ T 行并集）合一（M4 P2a）。块 (x, 行)：每块 RPB 个专家 logit，每个 logit 两个 warp，与 gemv_kernel
// （F32、in=2048、wpr=2）同样的 lane 分工与累加 -> logit 逐位相同。每行最后完成的块（计数器）做该行 softmax/top-8；
// 多行时最后完成的行再求并集（与 k_router_union 同顺序）。计数器由最后一个块清零，可被 graph 反复重放。
template <bool MR, int RPB>
__global__ void __launch_bounds__(RPB * 64) k_gate_router(const uint8_t* W, size_t row_bytes, const float* x, size_t xs, float* l,
                                                          int32_t* ids, float* wout, int T, int vmax, int umax,
                                                          int32_t* uids, int32_t* umap, float* uw) {
    const int row = MR ? blockIdx.y : 0;
    x += row * xs; float* lr = l + (size_t) row * N_EXPERT;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * RPB + warp / 2, part = warp % 2;
    const float* wr = (const float*) (W + (size_t) r * row_bytes);
    for (int o = threadIdx.x * 128; o < RPB * 8192; o += RPB * 64 * 128)   // 本块 RPB 行（每行 8 KB）预取到 L2
        asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (size_t) blockIdx.x * RPB * row_bytes + o));
    pdl_sync();
    float s = 0.f;
    for (int i = 4 * (lane + 32 * part); i < N_EMBD; i += 128 * 2) {
        const float4 a = *(const float4*) (wr + i), b = *(const float4*) (x + i);
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    __shared__ float red[2 * RPB];
    __shared__ int last;
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (part == 0 && lane == 0) lr[r] = s + red[warp + 1];
    __syncthreads();
    const int dbg = g_gate_dbg;
    if (dbg == 2) return;
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&g_gate_cnt[row], 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    if (dbg == 1) { if (threadIdx.x == 0) g_gate_cnt[row] = 0; return; }
    __threadfence();
    gate_tail<RPB * 64>(lr, ids + row * 8, wout + row * 8);
    if (threadIdx.x == 0) g_gate_cnt[row] = 0;
    if constexpr (!MR) return;
    if (dbg == 3) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&g_gate_cnt[7], 1) == T - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    // 并集（首次出现顺序，同 k_moe_union）。T*8 ≤ 32 项时一个 warp 用 ballot 求（最快）；更多项（T ≤ 6）时每项一个线程顺序扫描
    __shared__ int su[64], sm[64], sn, sin_[64], sfirst[64]; __shared__ float swr[64];
    const int n_in = T * TOPK;
    if (n_in <= 32) {
        if (threadIdx.x < 32) {
            const int i = threadIdx.x;
            const int my = i < n_in ? __ldcg(ids + i) : -1 - i;
            if (i < n_in) swr[i] = __ldcg(wout + i);
            sin_[i] = my;
            __syncwarp();
            int first = i;
            for (int j = 0; j < i; ++j) if (sin_[j] == my) { first = j; break; }
            const unsigned fm = __ballot_sync(0xffffffffu, i < n_in && first == i);
            const int slot = __popc(fm & ((1u << first) - 1u));
            if (i < n_in) { sm[i] = slot; if (first == i) su[slot] = my; }
            if (i == 0) { sn = __popc(fm); g_gate_cnt[7] = 0; }
        }
    } else {
        if (threadIdx.x < 64) {
            const int i = threadIdx.x;
            sin_[i] = i < n_in ? __ldcg(ids + i) : -1 - i;
            if (i < n_in) swr[i] = __ldcg(wout + i);
        }
        __syncthreads();
        if (threadIdx.x < n_in) {
            const int i = threadIdx.x, my = sin_[i];
            int first = i;
            for (int j = 0; j < i; ++j) if (sin_[j] == my) { first = j; break; }
            sfirst[i] = first;
        }
        __syncthreads();
        if (threadIdx.x < n_in) {
            const int i = threadIdx.x, first = sfirst[i];
            int slot = 0;
            for (int j = 0; j < first; ++j) slot += sfirst[j] == j;
            sm[i] = slot;
            if (first == i) su[slot] = sin_[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int n = 0;
            for (int j = 0; j < n_in; ++j) n += sfirst[j] == j;
            sn = n; g_gate_cnt[7] = 0;
        }
    }
    __syncthreads();
    for (int u = threadIdx.x; u < umax; u += blockDim.x) uids[u] = u < sn ? su[u] : -1;
    for (int i = threadIdx.x; i < umax * vmax; i += blockDim.x) uw[i] = 0.f;
    __syncthreads();
    if (threadIdx.x < T * TOPK) {
        const int rr = threadIdx.x / TOPK;
        umap[threadIdx.x] = sm[threadIdx.x]; uw[sm[threadIdx.x] * vmax + rr] = swr[threadIdx.x];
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
// P4: MoE 并集稀疏 SwiGLU + q8_1 量化：只处理 umap 命中的 (u, r) 与共享专家槽 (umax, r)，与 k_swiglu 逐位相同。
template <bool WRITE_H>
__global__ void k_swiglu_umap(const float* g, const float* u_in, float* h, const int32_t* umap,
                              int vmax, int umax, Q8_1Block* q) {
    pdl_sync();
    const int idx = blockIdx.y;
    const int r = idx / (TOPK + 1), k = idx % (TOPK + 1);
    const int slot = k < TOPK ? umap[r * TOPK + k] : umax;
    const size_t i = ((size_t) slot * vmax + r) * FF_EXP + blockIdx.x * 256 + threadIdx.x;
    const float v = silu(g[i]) * u_in[i];
    if constexpr (WRITE_H) h[i] = v;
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
template <bool Snapshots, int Slots = RECUR_SLOTS>
__global__ void k_ple(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
                      const uint16_t* convw, float* hist_base, float* ss, const float* wn, float* xw,
                      const int32_t* current, int row) {
    pdl_sync();
    const float* hist = hist_base;
    float* histo = hist_base;
    if constexpr (Snapshots) {
        // A shallow window can follow a deep commit outside the five-slot ring.
        const int slot = row == 0 ? *current : (*current + row) % Slots;
        hist += slot * PLE_HISTORY_SIZE;
        histo += ((slot + 1) % Slots) * PLE_HISTORY_SIZE;
    }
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

// 多行 PLE（深验证 T 行一次发射，两段）：A 段 grid (HC, T) 各行独立算 gate / rg（同 k_ple 的归约次序）；
// B 段 grid HC，每线程负责与 k_ple 相同的通道，逐行推进卷积历史（行间唯一的依赖）、写 R / xw / 平方和分片 / 历史快照。
// 每个量的表达式与 k_ple 相同 -> 逐位一致。
__device__ float g_ple_gr[VMAX_DEEP * HC * 2];
__global__ void k_ple_rows_a(const float* R, const float* key, const float* value, const float* nk, const float* nq,
                             size_t rs, size_t ks, size_t vs) {
    pdl_sync();
    const int r = blockIdx.x, row = blockIdx.y;
    const float* Rr = R + row * rs + r * N_EMBD;
    const float* kr = key + row * ks + r * N_EMBD;
    const float* vr = value + row * vs;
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
    for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) { const float gv = vr[d] * gate; sg2 += gv * gv; }
    sg2 = block_sum(sg2);
    if (threadIdx.x == 0) {
        g_ple_gr[(row * HC + r) * 2] = gate;
        g_ple_gr[(row * HC + r) * 2 + 1] = 1.f / sqrtf(sg2 / N_EMBD + RMS_EPS);
    }
}
template <int Slots>
__global__ void k_ple_rows_b(float* R, const float* value, const float* nc, const uint16_t* convw, float* hist_base,
                             float* ss, const float* wn, float* xw, const int32_t* current, int rows,
                             size_t rs, size_t vs, size_t sss, size_t xs) {
    pdl_sync();
    const int r = blockIdx.x;
    for (int row = 0; row < rows; ++row) {
        const int slot = row == 0 ? *current : (*current + row) % Slots;
        const float* hist = hist_base + slot * PLE_HISTORY_SIZE;
        float* histo = hist_base + ((slot + 1) % Slots) * PLE_HISTORY_SIZE;
        float* Rr = R + row * rs + r * N_EMBD;
        const float* vr = value + row * vs;
        const float gate = g_ple_gr[(row * HC + r) * 2], rg = g_ple_gr[(row * HC + r) * 2 + 1];
        float* xwr = xw ? xw + row * xs : nullptr;
        float sr = 0.f;
        for (int d = threadIdx.x; d < N_EMBD; d += blockDim.x) {
            const int ch = r * N_EMBD + d;
            const float gv = vr[d] * gate;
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
            for (int t = 0; t < 9; ++t) ho[t] = pad[t + 1];
            const float rn = Rr[d] + gv + silu(y);
            Rr[d] = rn;
            if (xwr) xwr[ch] = rn * wn[ch];
            sr += rn * rn;
        }
        if (ss) {
            sr = block_sum(sr);
            if (threadIdx.x < 8) ss[row * sss + r * 8 + threadIdx.x] = threadIdx.x == 0 ? sr : 0.f;
        }
    }
}

// ---------------------------------------------------------------- misc
__global__ void k_argmax1(const float* x, int n, float* tv, int32_t* ti, size_t xs) {
    x += blockIdx.y * xs; tv += blockIdx.y * gridDim.x; ti += blockIdx.y * gridDim.x;   // 多行：blockIdx.y = 行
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
        best = sv[0]; bi = si[0];
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        tv[blockIdx.x] = best; ti[blockIdx.x] = bi;
    }
}
// 第二级：一个 warp 并行归约（原来是单线程串行 256 次依赖读，~12 µs）。比较规则（值大优先、并列取小下标）是全序，
// 结果与归约顺序无关 -> 与串行版相同。多行：块 = 行。
__global__ void k_argmax2(const float* tv, const int32_t* ti, int nb, int32_t* out) {
    tv += blockIdx.x * nb; ti += blockIdx.x * nb;
    pdl_sync();
    float best = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < nb; i += 32) {
        const float v = tv[i]; const int id = ti[i];
        if (v > best || (v == best && id < bi)) { best = v; bi = id; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off); const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi;
}
// MTP 草稿用（M4 P2b）：argmax + top-1 概率（在线 softmax 分母）+ 子词表映射 + 写出 token，合并成两个 kernel。
// argmax 的比较规则与 k_argmax1/2 相同 -> token 不变；概率只用于自适应深度的阈值判断。
__device__ __forceinline__ void osm_merge(float& m, float& s, float m2, float s2) {
    if (m2 > m) { s = s * expf(m - m2) + s2; m = m2; } else if (m2 != -INFINITY) s += s2 * expf(m2 - m);
}
__global__ void k_argmax1p(const float* x, int n, float* tv, int32_t* ti, float* ts) {
    pdl_sync();
    float best = -INFINITY; int bi = 0x7fffffff; float sm = 0.f;   // best 同时是在线 softmax 的运行最大值
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = x[i];
        if (v > best) { sm = sm * expf(best - v) + 1.f; best = v; bi = i; } else sm += expf(v - best);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off); const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        const float os = __shfl_xor_sync(0xffffffffu, sm, off);
        float m = best, s = sm; osm_merge(m, s, ov, os); sm = s;
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[32], ss[32]; __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = best; si[threadIdx.x >> 5] = bi; ss[threadIdx.x >> 5] = sm; }
    __syncthreads();
    if (threadIdx.x == 0) {
        best = sv[0]; bi = si[0]; float m = sv[0], s = ss[0];
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i) {
            osm_merge(m, s, sv[i], ss[i]);
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        }
        tv[blockIdx.x] = best; ti[blockIdx.x] = bi; ts[blockIdx.x] = s;
    }
}
__global__ void k_argmax2p(const float* tv, const int32_t* ti, const float* ts, int nb, const int32_t* subids, int32_t* tok,
                           int32_t* tok2, float* prob) {
    pdl_sync();
    float best = -INFINITY; int bi = 0x7fffffff; float m = -INFINITY, s = 0.f;
    for (int i = threadIdx.x; i < nb; i += 32) {
        const float v = tv[i]; const int id = ti[i];
        osm_merge(m, s, v, ts[i]);
        if (v > best || (v == best && id < bi)) { best = v; bi = id; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off); const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        const float om = __shfl_xor_sync(0xffffffffu, m, off), os = __shfl_xor_sync(0xffffffffu, s, off);
        osm_merge(m, s, om, os);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (threadIdx.x == 0) {
        const int t = subids ? subids[bi] : bi;
        *tok = t;
        if (tok2) *tok2 = t;
        if (prob) *prob = 1.f / s;   // top-1 概率 = exp(best - M) / S，best == M
    }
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
void hc_up_mix_legacy(const WView& up, const float* P, int rows, const float* ss, const float* xw,
                      float* mixed, float* v, cudaStream_t st, Q8_1Block* qm, HcRows ro) {
    if (ro.n >= 2 && ro.n <= 4 && std::getenv("Q4D_HC_ROWS")) {   // T 行共享权重读：实测无收益，默认关
        const dim3 g(N_EMBD / 32);
        switch (ro.n) {
        case 2: q4d_launch(k_hc_up_mix_rows<2>, g, 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro); return;
        case 3: q4d_launch(k_hc_up_mix_rows<3>, g, 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro); return;
        case 4: q4d_launch(k_hc_up_mix_rows<4>, g, 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro); return;
        }
    }
    static const int dpw_min_rows = [] { const char* e = std::getenv("Q4D_UPMIX_DPW2"); return e ? std::atoi(e) : 3; }();
    static const int dpw = [] { const char* e = std::getenv("Q4D_UPMIX_DPW"); return e ? std::atoi(e) : 2; }();
    static const bool st_on = [] { const char* e = std::getenv("Q4D_UPMIX_ST"); return e && e[0] == '1'; }();   // 实测更慢（T=1 448 对 406 µs），默认关
    if (st_on && !(((uintptr_t) up.p | up.row_bytes) & 15) && up.row_bytes == (HC_LR / 32) * 34) {   // 共享内存暂存版（默认）
        if (ro.n >= dpw_min_rows && ro.n > 1)
            q4d_launch(k_hc_up_mix<true, 2, true>, dim3(N_EMBD / 32, ro.n), 512, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        else if (ro.n > 1)
            q4d_launch(k_hc_up_mix<true, 1, true>, dim3(N_EMBD / 32, ro.n), 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        else
            q4d_launch(k_hc_up_mix<false, 1, true>, dim3(N_EMBD / 32, 1), 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    if (ro.n >= dpw_min_rows && ro.n > 1) {   // 一个 wave 驻留（见 kernel 注释）
        if (dpw == 4) q4d_launch(k_hc_up_mix<true, 4>, dim3(N_EMBD / 32, ro.n), 256, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        else q4d_launch(k_hc_up_mix<true, 2>, dim3(N_EMBD / 32, ro.n), 512, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
    }
    else
        q4d_launch(ro.n > 1 ? k_hc_up_mix<true> : k_hc_up_mix<false>, dim3(N_EMBD / 32, ro.n), 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
}
void hc_up_mix(const WView& up, const float* P, int rows, const float* ss, const float* xw, float* mixed, float* v, cudaStream_t st,
               Q8_1Block* qm, HcRows ro) {
    static const bool old = [] {
        const char* e = std::getenv("Q4D_UPMIX_OLD");
        return e && std::strcmp(e, "1") == 0;
    }();
    if (old || up.row_bytes != UPMIX_ROW_BYTES || (reinterpret_cast<uintptr_t>(up.p) & 15)) {
        return hc_up_mix_legacy(up, P, rows, ss, xw, mixed, v, st, qm, ro);
    }
    // 5090 实测（upmix_bench，开 PDL，µs/次，旧 → 新）：T=1 5.46 → 5.54、T=2 5.04 → 5.69（新版更慢，用旧 kernel）；
    // T≥3 用 Codex 的每行一 CTA、512 线程暂存版：T=3 8.24 → 7.62、T=4 8.39 → 7.69、T=6 14.7 → 11.0。Q4D_UPMIX_MODE=pair 试两行共享版。
    static const int tokens_per_cta = [] {
        const char* e = std::getenv("Q4D_UPMIX_MODE");
        if (e && std::strcmp(e, "pair") == 0) return 2;
        return 1;
    }();
    // P3b 提前读取版（upmix_bench，µs/次，旧 → 新）：T=1 5.45 → 3.53（DPW1），T=2 5.02 → 4.42（DPW2）；T≥3 不更快，仍用旧版。
    // 默认 T=1 用 DPW1、T=2 用 DPW2；Q4D_UPMIX_EL=0 关，=1 / =2 强制该版本用于 T ≤ 4
    static const int el_env = [] { const char* e = std::getenv("Q4D_UPMIX_EL"); return e ? std::atoi(e) : -1; }();
    const int el = el_env >= 0 ? el_env : 0;   // 循环内实测 1/2 反而更慢（提前占 SM 资源），默认关；3/4 = 不提前读权重的版本
    if (el && ro.n <= 4) {
        const dim3 g(N_EMBD / 32, ro.n);
        if (el == 2) q4d_launch(ro.n > 1 ? k_hc_up_mix_el<true, 2> : k_hc_up_mix_el<false, 2>, g, 512, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        else if (el == 3) q4d_launch(ro.n > 1 ? k_hc_up_mix_el<true, 1, false> : k_hc_up_mix_el<false, 1, false>, g, 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        else if (el == 4) q4d_launch(ro.n > 1 ? k_hc_up_mix_el<true, 2, false> : k_hc_up_mix_el<false, 2, false>, g, 512, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        else q4d_launch(ro.n > 1 ? k_hc_up_mix_el<true, 1> : k_hc_up_mix_el<false, 1>, g, 1024, 0, st, up.p, up.row_bytes, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    // 循环内实测（验证 µs，旧 → Codex）：T=3 5714 → 5730、T=4 6904 → 7037、T=6 9348 → 9251 -> T <= 4 维持原路径
    if (ro.n <= 4) return hc_up_mix_legacy(up, P, rows, ss, xw, mixed, v, st, qm, ro);
    if (deep_chunk_old()) {
        if (ro.n < 6) return hc_up_mix_legacy(up, P, rows, ss, xw, mixed, v, st, qm, ro);
        if (tokens_per_cta == 2) return launch_up_mix_async<2, 1024, true>(up, P, rows, ss, xw, mixed, v, st, qm, ro);
        return launch_up_mix_async<1, 512, true>(up, P, rows, ss, xw, mixed, v, st, qm, ro);
    }
    if (tokens_per_cta == 2) return launch_up_mix_async<2, 1024, true>(up, P, rows, ss, xw, mixed, v, st, qm, ro);
    // 12-12 组合：T ≥ 7 用 Codex deep2；T = 5..6 用多值归约后的旧 kernel（实测更快）
    if (ro.n >= 7 && ro.n <= VMAX_DEEP && (rows == HC_LR || rows == HC_LR + HC) &&
        hc_deep2_enabled() && !(ro.n == 5 && std::getenv("Q4D_UPMIX_T5_OLD"))) {
        static_assert(VMAX_DEEP == 13);
        const auto kernel = ro.n <= 6  ? k_hc_up_mix_deep2<3> :
                            ro.n <= 8  ? k_hc_up_mix_deep2<4> :
                            ro.n <= 10 ? k_hc_up_mix_deep2<5> :
                            ro.n <= 12 ? k_hc_up_mix_deep2<6> : k_hc_up_mix_deep2<7>;
        q4d_launch(kernel, dim3(N_EMBD / UPMIX_GROUP, 2), 1024, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    {   // Q4D_UPMIX_TOK=2/3/4：深验证每 CTA token 数（扫描用；未设置时按下面的实测表）
        static const int tok = [] { const char* e = std::getenv("Q4D_UPMIX_TOK"); return e ? std::atoi(e) : 0; }();
        if (tok == 2 || tok == 3 || tok == 4) {
            const dim3 g(N_EMBD / UPMIX_GROUP, (ro.n + tok - 1) / tok);
            if (tok == 2) q4d_launch(k_hc_up_mix_deep<2>, g, 512, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
            else if (tok == 3) q4d_launch(k_hc_up_mix_deep<3>, g, 512, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
            else q4d_launch(k_hc_up_mix_deep<4>, g, 512, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
            return;
        }
    }
    // 12-10 扫描（每 CTA token 数 1..7，逐位一致）：T=5 用 2（6231 → 6160 µs），T=9 用 3（9070 → 9008），其余维持
    if (ro.n == 5 && !std::getenv("Q4D_UPMIX_T5_OLD")) {
        q4d_launch(k_hc_up_mix_deep<2>, dim3(N_EMBD / UPMIX_GROUP, 3), 512, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    if (ro.n == 5) return launch_up_mix_async<1, 512, true>(up, P, rows, ss, xw, mixed, v, st, qm, ro);
    if (ro.n == 9) {
        q4d_launch(k_hc_up_mix_deep<3>, dim3(N_EMBD / UPMIX_GROUP, 3), 512, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    if (ro.n <= 10) {
        q4d_launch(k_hc_up_mix_deep<2>, dim3(N_EMBD / UPMIX_GROUP, (ro.n + 1) / 2), 512, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
        return;
    }
    q4d_launch(k_hc_up_mix_deep<3>, dim3(N_EMBD / UPMIX_GROUP, (ro.n + 2) / 3), 512, 0, st, up.p, P, rows, ss, xw, mixed, v, qm, ro);
}
void hc_split_upmix(const WView& down, const WView& up, const float* xw, const float* ss, float* P, float* mixed, float* v,
                    cudaStream_t st, Q8_1Block* qm) {
    q4d_launch(k_hc_split_upmix, dim3((down.out + HCF_RPB - 1) / HCF_RPB, HC), 128, 0, st, down, up.p, up.row_bytes, xw, ss, P, mixed, v, qm);
}
void hc_mix_out(const float* xn, const float* gate, float* mixed, cudaStream_t st) {
    q4d_launch(k_hc_mix_out, N_EMBD / 256, 256, 0, st, xn, gate, mixed);
}
void hc_combine(float* R, const float* y, const float* inj, cudaStream_t st) {
    q4d_launch(k_hc_combine, HC * N_EMBD / 256, 256, 0, st, R, y, inj);
}
void hc_init(float* R, const float* x0, cudaStream_t st) { q4d_launch(k_hc_init, HC * N_EMBD / 256, 256, 0, st, R, x0); }
void hc_init_ss(float* R, const float* x0, float* ss, const float* wn, float* xw, cudaStream_t st,
                int rows, size_t sr, size_t sx0, size_t sss) {
    if (rows > 1) q4d_launch(k_hc_init_ss<true>, dim3(32, rows), 256, 0, st, R, x0, ss, wn, xw, sr, sx0, sss);
    else q4d_launch(k_hc_init_ss<false>, 32, 256, 0, st, R, x0, ss, wn, xw, (size_t) 0, (size_t) 0, (size_t) 0);
}
void hc_combine_ss(float* R, const float* y, const float* ye, const float* shg, const float* v, float* ss,
                   const float* wn, float* xw, cudaStream_t st, HcRows ro) {
    q4d_launch(ro.n > 1 || ro.umap ? k_hc_combine_ss<true> : k_hc_combine_ss<false>, dim3(32, ro.n), 256, 0, st, R, y, ye, shg, v, ss, wn, xw, ro);
}
void hc_xn(const float* xw, const float* ss, float* xn, cudaStream_t st) { q4d_launch(k_hc_xn, HC * N_EMBD / 256, 256, 0, st, xw, ss, xn); }
void mtp_input(const float* e, const float* h, const float* enorm, const float* hnorm, float* X, cudaStream_t st, int rows) {
    q4d_launch(rows > 1 ? k_mtp_input<true> : k_mtp_input<false>, dim3(HC, rows), 256, 0, st, e, h, enorm, hnorm, X);
}
void hc_ss(const float* R, float* ss, const float* wn, float* xw, cudaStream_t st, int rows) {
    q4d_launch(rows > 1 ? k_hc_ss<true> : k_hc_ss<false>, dim3(32, rows), 256, 0, st, R, ss, wn, xw);
}
void hc_mix_out_ss(const float* xw, const float* ss, const float* gate, float* mixed, cudaStream_t st) {
    q4d_launch(k_hc_mix_out_ss, N_EMBD / 256, 256, 0, st, xw, ss, gate, mixed);
}
void gdn_pre(const float* qkv, float* cs, const float* convw, float* c, const float* ba, const float* dt, const float* a,
             float* beta, float* g, cudaStream_t st, float* cs_out) {
    q4d_launch(k_gdn_pre, GDN_QKV / GDN_S, GDN_S, 0, st, qkv, (const float*) cs, convw, c, ba, dt, a, beta, g, cs_out ? cs_out : cs);
}
// The ring modulus is a compile-time constant in each kernel.
template <typename Kernel>
static Kernel recur_kernel(int rows, Kernel single, Kernel shallow, Kernel deep) {
    if (rows == 1) return single;
    return rows < RECUR_SLOTS ? shallow : deep;
}

void gdn_pre_rows(const float* qkvz, float* cs, const float* convw, float* c, const float* ba, const float* dt,
                  const float* a, float* beta, float* g, const int32_t* current, int rows, cudaStream_t st) {
    auto kernel = recur_kernel(rows, k_gdn_pre_rows<false>, k_gdn_pre_rows<true>, k_gdn_pre_rows<true, DEEP_SLOTS>);
    q4d_launch(kernel, GDN_QKV / GDN_S, GDN_S, 0,
               st, qkvz, cs, convw, c, ba, dt, a, beta, g, current, rows);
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
void gdn_recur_rows(float* S, const float* c, const float* beta, const float* g, float* o,
                    const int32_t* current, int rows, cudaStream_t st) {
    auto kernel = recur_kernel(rows, k_gdn_recur_rows<false>, k_gdn_recur_rows<true>, k_gdn_recur_rows<true, DEEP_SLOTS>);
    q4d_launch(kernel, dim3(GDN_HV, GDN_S / GDN_ROWS), 256, 0,
               st, S, c, beta, g, o, current, rows);
}
bool gdn_fused_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("Q4D_GDN_FUSED");
        return !(v && v[0] == '0');   // 默认开（M4 P1：T=1 与验证均更快，逐位相同）；Q4D_GDN_FUSED=0 关
    }();
    return enabled;
}
static int gdn_cluster_size() {
    static const int ns = [] { const char* e = std::getenv("Q4D_GDN_CL"); return e ? std::atoi(e) : 8; }();   // 8 与 Codex 的 4 CTA 版在循环内打平，取 8
    return ns;
}
bool gdn_deep_enabled() {
    static const bool enabled = [] {
        const char* old = std::getenv("Q4D_GDN_DEEP_OLD");
        return gdn_fused_enabled() && gdn_cluster_size() == GDN_DEEP_NS && !(old && old[0] == '1');
    }();
    return enabled;
}
static cudaLaunchConfig_t gdn_cluster_config(int ns, cudaStream_t st, cudaLaunchAttribute (&at)[2]) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(GDN_HV * ns); cfg.blockDim = dim3(GDN_S / ns * 8); cfg.stream = st;
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = ns; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = pdl_enabled() ? 2 : 1;
    return cfg;
}
void gdn_fused_deep(float* S, float* cs, const float* qkvz, const float* convw, const float* ba, const float* dt,
                    const float* a, const float* norm, float* c, float* beta, float* decay, float* on,
                    Q8_1Block* qo, const int32_t* current, int rows, cudaStream_t st) {
    q4d_launch(k_gdn_deep_pre, dim3(GDN_QKV / GDN_S, rows), GDN_S, 0, st,
               cs, qkvz, convw, ba, dt, a, c, beta, decay, current);
    cudaLaunchAttribute at[2]{};
    auto cfg = gdn_cluster_config(GDN_DEEP_NS, st, at);
    Q4D_CK(cudaLaunchKernelEx(&cfg, k_gdn_fused_cl_deep, S, c, beta, decay, qkvz, norm, on, qo, current, rows));
}
void gdn_deep_commit(const GdnStateLayers& layers, int count, const int32_t* committed_slot,
                     const int32_t* device_a, int host_a, int rows, cudaStream_t st) {
    if (!device_a && gdn_checkpoint(host_a, rows)) return;
    q4d_launch(k_gdn_deep_commit, dim3(32, count), 256, 0, st, layers, committed_slot, device_a, host_a, rows);
}
void gdn_fused(float* S, float* cs, const float* qkvz, const float* convw, const float* ba, const float* dt,
               const float* a, const float* norm, float* o, float* on, Q8_1Block* q,
               const int32_t* current, int rows, cudaStream_t st) {
    const int ns = gdn_cluster_size();
    if (ns == 2 || ns == 4 || ns == 8) {   // cluster 拆分版（Q4D_GDN_CL=0 回原版）
        cudaLaunchAttribute at[2]{};
        auto cfg = gdn_cluster_config(ns, st, at);
        auto cluster_kernel = [rows]<int NS>() {
            return recur_kernel(rows, k_gdn_fused_cl<false, NS>, k_gdn_fused_cl<true, NS>,
                                k_gdn_fused_cl<true, NS, DEEP_SLOTS>);
        };
        auto kfn = ns == 8 ? cluster_kernel.operator()<8>() : ns == 4 ? cluster_kernel.operator()<4>()
                                                                       : cluster_kernel.operator()<2>();
        Q4D_CK(cudaLaunchKernelEx(&cfg, kfn, S, cs, qkvz, convw, ba, dt, a, norm, o, on, q, current, rows));
        return;
    }
    auto kernel = recur_kernel(rows, k_gdn_fused<false>, k_gdn_fused<true>, k_gdn_fused<true, DEEP_SLOTS>);
    q4d_launch(kernel, GDN_HV, GDN_S * 8, 0,
               st, S, cs, qkvz, convw, ba, dt, a, norm, o, on, q, current, rows);
}
void qsa_prep(const float* qg, const float* k, const float* v, const float* qnw, const float* knw, const int32_t* pos_n,
              float* qn, float* gate, uint16_t* kd, uint16_t* vd, cudaStream_t st, float* kf, int rows) {
    q4d_launch(rows > 1 ? k_qsa_prep<true> : k_qsa_prep<false>, dim3(N_HEAD + N_HEAD_KV, rows), HEAD_DIM, 0,
               st, qg, k, v, qnw, knw, pos_n, qn, gate, kd, vd, kf);
}
template <typename Base>
static void launch_qsa_attn(const float* qn, Base kb, Base vb, int n_base, const uint16_t* kt, const uint16_t* vt,
              const int32_t* cells, const int32_t* n_cells, const float* gate, float* o, cudaStream_t st, float* opre,
              Q8_1Block* qo, int rows) {
    static const bool old = [] { const char* e = std::getenv("Q4D_QSA_OLD"); return e && e[0] == '1'; }();
    // P4: g_qsa_part holds VMAX_DEEP rows; only chunk by 6 when Q4D_DEEP_CHUNK_OLD=1 or rows > VMAX_DEEP.
    if (!old && rows > 6 && (deep_chunk_old() || rows > VMAX_DEEP)) {
        constexpr int stride = N_HEAD * HEAD_DIM;
        for (int r = 0; r < rows; r += 6) {
            launch_qsa_attn(qn + r * stride, kb, vb, n_base, kt, vt, cells + r * IDX_CELL_STRIDE,
                     n_cells + r * IDX_COUNT_STRIDE, gate + r * stride, o + r * stride, st,
                     opre ? opre + r * stride : nullptr, qo ? qo + r * (stride / 32) : nullptr,
                     std::min(6, rows - r));
        }
        return;
    }
    if (!old) {   // flash-decoding 版（默认）
        q4d_launch(rows > 1 ? k_qsa_part<true, Base> : k_qsa_part<false, Base>, dim3(QNCH, N_HEAD_KV, rows), 256, 0,
                   st, qn, kb, vb, n_base, kt, vt, cells, n_cells);
        q4d_launch(rows > 1 ? k_qsa_combine<true> : k_qsa_combine<false>, dim3(N_HEAD, rows), 256, 0,
                   st, (const int32_t*) n_cells, gate, o, opre, qo);
        return;
    }
    q4d_launch(rows > 1 ? k_qsa_attn<true, Base> : k_qsa_attn<false, Base>, dim3(N_HEAD, rows), 256, 0,
               st, qn, kb, vb, n_base, kt, vt, cells, n_cells, gate, o, opre, qo);
}
void qsa_attn(const float* qn, const uint16_t* kb, const uint16_t* vb, int n_base, const uint16_t* kt, const uint16_t* vt,
              const int32_t* cells, const int32_t* n_cells, const float* gate, float* o, cudaStream_t st, float* opre,
              Q8_1Block* qo, int rows) {
    launch_qsa_attn(qn, kb, vb, n_base, kt, vt, cells, n_cells, gate, o, st, opre, qo, rows);
}
void qsa_attn_indirect(const float* qn, const uint16_t* const* kb, const uint16_t* const* vb,
                       int n_base, const uint16_t* kt, const uint16_t* vt, const int32_t* cells,
                       const int32_t* counts, const float* gate, float* o, cudaStream_t st,
                       float* opre, Q8_1Block* qo, int rows) {
    launch_qsa_attn(qn, kb, vb, n_base, kt, vt, cells, counts, gate, o, st, opre, qo, rows);
}
// 门控路由 v2（P3a）：与 k_gate_router 逐位相同的 logit、softmax、top-8 和并集，只改结构：
// - GEMV：每个 logit 仍是两个 warp、同样的 lane 分工和累加顺序（= gemv_kernel F32 wpr=2），但先把 8 个 float4 一次读进寄存器；
//   块为 NT 线程（NT/64 个 logit），T=1 时也有 256/(NT/64) 个块，并行度不再受尾部线程数限制。
// - 全网格只用一个计数器：最后完成的块在块内做全部 T 行的 softmax / top-8 / 并集，不再有第二轮跨块同步。
// - top-8：每组 32 个概率在 warp 内双调排序（概率降序、编号升序），每组前 8 个进候选，再在每行 64 个候选里排名。
//   全序与 top8_rank 相同，所以选中的专家和顺序完全一致；softmax 的归约序列与 gate_tail 相同（组内 xor 蝶形，再按组号依次合并）。
__device__ int g_gate2_cnt;
__device__ __forceinline__ bool gr_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
template <int NT, bool MR>
__global__ void __launch_bounds__(NT) k_gate_router2(const uint8_t* W, size_t row_bytes, const float* x, size_t xs, float* l,
                                                    int32_t* ids, float* wout, int T, int vmax, int umax,
                                                    int32_t* uids, int32_t* umap, float* uw) {
    constexpr int RPB = NT / 64, NW = NT / 32;
    const int TT = MR ? T : 1;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * RPB + warp / 2, part = warp % 2;
    const float* wr = (const float*) (W + (size_t) r * row_bytes);
    for (int o = threadIdx.x * 128; o < RPB * 8192; o += NT * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (size_t) blockIdx.x * RPB * row_bytes + o));
    pdl_sync();
    {
        // 权重只读一次（寄存器），依次与 T 行输入做点积；每行的表达式与单行完全相同 -> 与 T=1 逐位一致
        float4 a[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = *(const float4*) (wr + 4 * (lane + 32 * part) + k * 256);
        __shared__ float red[6][NW];
        extern __shared__ __align__(16) float xsm[];   // TT 行输入，一次性搬入（读取同时在途）
        for (int i = threadIdx.x * 4; i < TT * N_EMBD; i += NT * 4) {
            const int rr = i / N_EMBD, c = i % N_EMBD;
            *(float4*) (xsm + i) = *(const float4*) (x + rr * xs + c);
        }
        __syncthreads();
        for (int rr = 0; rr < TT; ++rr) {
            const float* xr = xsm + rr * N_EMBD;
            float4 b[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) b[k] = *(const float4*) (xr + 4 * (lane + 32 * part) + k * 256);
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) s += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
            s = warp_sum(s);
            if (lane == 0) red[rr][warp] = s;
        }
        __syncthreads();
        if (part == 0 && lane == 0)
            for (int rr = 0; rr < TT; ++rr) l[(size_t) rr * N_EXPERT + r] = red[rr][warp] + red[rr][warp + 1];
    }
    if (g_gate_dbg == 2) return;
    __shared__ int last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&g_gate2_cnt, 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    if (g_gate_dbg == 1) { if (threadIdx.x == 0) g_gate2_cnt = 0; return; }
    __threadfence();
    // 尾部：每行一个 warp（T ≤ 6 ≤ NW）。lane 持有 8 组各一个值，8 条 shuffle 链互相独立（指令级并行），不需要块级同步。
    // 归约序列与 gate_tail 相同：组内 xor 蝶形 -> 按组号 0..7 依次合并。
    __shared__ float cpv[6][64]; __shared__ int cpi[6][64];
    __shared__ int sid[6][TOPK]; __shared__ float sw[6][TOPK];
    if (MR && warp >= TT)   // 不做尾部的 warp 先清零并集权重表（与尾部并行）
        for (int i = (warp - TT) * 32 + lane; i < umax * vmax; i += (NW - TT) * 32) uw[i] = 0.f;
    if (warp < TT) {
        const int rr = warp;
        float v[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) v[g] = __ldcg(l + (size_t) rr * N_EXPERT + g * 32 + lane);
        float gm[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) gm[g] = v[g];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int g = 0; g < 8; ++g) gm[g] = fmaxf(gm[g], __shfl_xor_sync(0xffffffffu, gm[g], o));
        float mx = -INFINITY;
#pragma unroll
        for (int g = 0; g < 8; ++g) mx = fmaxf(mx, gm[g]);
        float ex[8], gs[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) { ex[g] = expf(v[g] - mx); gs[g] = ex[g]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int g = 0; g < 8; ++g) gs[g] += __shfl_xor_sync(0xffffffffu, gs[g], o);
        float sum = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g) sum += gs[g];
        float pv[8]; int pi[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) { pv[g] = ex[g] / sum; pi[g] = g * 32 + lane; }
        // 8 组各自在 warp 内双调排序（概率降序、编号升序）
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const bool keep_better = ((lane & j) == 0) == ((lane & k) == 0);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float o = __shfl_xor_sync(0xffffffffu, pv[g], j); const int oi = __shfl_xor_sync(0xffffffffu, pi[g], j);
                    if (keep_better == gr_better(o, oi, pv[g], pi[g])) { pv[g] = o; pi[g] = oi; }
                }
            }
        }
        if (lane < 8) {
#pragma unroll
            for (int g = 0; g < 8; ++g) { cpv[rr][g * 8 + lane] = pv[g]; cpi[rr][g * 8 + lane] = pi[g]; }
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = lane + 32 * h;
            const float pe = cpv[rr][c]; const int e = cpi[rr][c];
            int rank = 0;
#pragma unroll 16
            for (int j = 0; j < 64; ++j) rank += gr_better(cpv[rr][j], cpi[rr][j], pe, e);
            if (rank < TOPK) { sid[rr][rank] = e; sw[rr][rank] = pe; }
        }
    }
    __syncthreads();
    // 5) 归一化（同 gate_tail）
    __shared__ float swn[48];
    if (threadIdx.x < TT * TOPK) {   // 每个 (行, k) 一个线程；和按同样顺序累加 -> 与单线程版逐位相同
        const int rr = threadIdx.x / TOPK, k = threadIdx.x % TOPK;
        float ws = 0.f;
        for (int j = 0; j < TOPK; ++j) ws += sw[rr][j];
        const float sc = fmaxf(ws, 6.103515625e-05f);
        const float wn = sw[rr][k] / sc;
        ids[rr * 8 + k] = sid[rr][k]; wout[rr * 8 + k] = wn; swn[rr * 8 + k] = wn;
    }
    if (threadIdx.x == 0) g_gate2_cnt = 0;
    if constexpr (!MR) return;
    if (g_gate_dbg == 3) return;
    __syncthreads();
    // 6) 并集（首次出现顺序，同 k_gate_router）。T*8 ≤ 32 时一个 warp 用 match_any 求首次出现（O(1)）；更多项时逐项扫描
    const int n_in = T * TOPK;
    if (n_in <= 32 && NW > TT) {
        if (warp == 0) {
            const int i = lane;
            const int my = i < n_in ? sid[i / TOPK][i % TOPK] : -1 - i;
            const unsigned m = __match_any_sync(0xffffffffu, my);
            const int first = __ffs(m) - 1;
            const unsigned fm = __ballot_sync(0xffffffffu, i < n_in && first == i);
            const int slot = __popc(fm & ((1u << first) - 1u));
            const int sn = __popc(fm);
            for (int u = lane; u < umax; u += 32) uids[u] = -1;
            __syncwarp();
            if (i < n_in) {
                if (first == i) uids[slot] = my;
                umap[i] = slot; uw[slot * vmax + i / TOPK] = swn[i];
            }
            (void) sn;
        }
        return;
    }
    __shared__ int sfirst[48], sm[48], su[48], sn;
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x, my = sid[i / TOPK][i % TOPK];
        int first = i;
        for (int j = 0; j < i; ++j) if (sid[j / TOPK][j % TOPK] == my) { first = j; break; }
        sfirst[i] = first;
    }
    __syncthreads();
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x, first = sfirst[i];
        int slot = 0;
        for (int j = 0; j < first; ++j) slot += sfirst[j] == j;
        sm[i] = slot;
        if (first == i) su[slot] = sid[i / TOPK][i % TOPK];
    }
    if (threadIdx.x == 0) { int n = 0; for (int j = 0; j < n_in; ++j) n += sfirst[j] == j; sn = n; }
    __syncthreads();
    for (int u = threadIdx.x; u < umax; u += NT) uids[u] = u < sn ? su[u] : -1;
    if (NW <= TT) for (int i = threadIdx.x; i < umax * vmax; i += NT) uw[i] = 0.f;
    __syncthreads();
    for (int i = threadIdx.x; i < n_in; i += NT) { umap[i] = sm[i]; uw[sm[i] * vmax + i / TOPK] = swn[i]; }
}

// P4: Deep verify gate_router v2 (T = 5..16). Preserves bitwise identical logits/softmax/top-8/union vs k_gate_router2,
// stages x in <= 4-row chunks (32 KiB dyn SMEM), keeps 64 blocks (NT=256), loops tail warps over rows, and uses 4-warp ballot union.
__global__ void __launch_bounds__(256)
k_gate_router2_deep(const uint8_t* W, size_t row_bytes, const float* x, size_t xs, float* l,
                    int32_t* ids, float* wout, int T, int vmax, int umax,
                    int32_t* uids, int32_t* umap, float* uw) {
    constexpr int NT = 256, RPB = NT / 64, NW = NT / 32;
    constexpr int XCHUNK = 4, MAX_T = 16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * RPB + warp / 2, part = warp % 2;
    const float* wr = (const float*) (W + (size_t) r * row_bytes);
    for (int o = threadIdx.x * 128; o < RPB * 8192; o += NT * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (size_t) blockIdx.x * RPB * row_bytes + o));
    pdl_sync();
    {
        float4 a[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = *(const float4*) (wr + 4 * (lane + 32 * part) + k * 256);
        __shared__ float red[XCHUNK][NW];
        extern __shared__ __align__(16) float xsm[];
        for (int r0 = 0; r0 < T; r0 += XCHUNK) {
            const int nr = min(XCHUNK, T - r0);
            for (int i = threadIdx.x * 4; i < nr * N_EMBD; i += NT * 4) {
                const int dr = i / N_EMBD, c = i % N_EMBD;
                *(float4*) (xsm + i) = *(const float4*) (x + (size_t) (r0 + dr) * xs + c);
            }
            __syncthreads();
            for (int dr = 0; dr < nr; ++dr) {
                const float* xr = xsm + dr * N_EMBD;
                float4 b[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) b[k] = *(const float4*) (xr + 4 * (lane + 32 * part) + k * 256);
                float s = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) s += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
                s = warp_sum(s);
                if (lane == 0) red[dr][warp] = s;
            }
            __syncthreads();
            if (part == 0 && lane == 0) {
                for (int dr = 0; dr < nr; ++dr) l[(size_t) (r0 + dr) * N_EXPERT + r] = red[dr][warp] + red[dr][warp + 1];
            }
            if (r0 + XCHUNK < T) __syncthreads();
        }
    }
    if (g_gate_dbg == 2) return;
    __shared__ int last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&g_gate2_cnt, 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    if (g_gate_dbg == 1) { if (threadIdx.x == 0) g_gate2_cnt = 0; return; }
    __threadfence();

    __shared__ float cpv[NW][64]; __shared__ int cpi[NW][64];
    __shared__ int sid[MAX_T][TOPK]; __shared__ float sw[MAX_T][TOPK];
    if (warp >= T) {
        for (int i = (warp - T) * 32 + lane; i < umax * vmax; i += (NW - T) * 32) uw[i] = 0.f;
    }
    for (int rr = warp; rr < T; rr += NW) {
        float v[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) v[g] = __ldcg(l + (size_t) rr * N_EXPERT + g * 32 + lane);
        float gm[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) gm[g] = v[g];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int g = 0; g < 8; ++g) gm[g] = fmaxf(gm[g], __shfl_xor_sync(0xffffffffu, gm[g], o));
        float mx = -INFINITY;
#pragma unroll
        for (int g = 0; g < 8; ++g) mx = fmaxf(mx, gm[g]);
        float ex[8], gs[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) { ex[g] = expf(v[g] - mx); gs[g] = ex[g]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int g = 0; g < 8; ++g) gs[g] += __shfl_xor_sync(0xffffffffu, gs[g], o);
        float sum = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g) sum += gs[g];
        float pv[8]; int pi[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) { pv[g] = ex[g] / sum; pi[g] = g * 32 + lane; }
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const bool keep_better = ((lane & j) == 0) == ((lane & k) == 0);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float o = __shfl_xor_sync(0xffffffffu, pv[g], j);
                    const int oi = __shfl_xor_sync(0xffffffffu, pi[g], j);
                    if (keep_better == gr_better(o, oi, pv[g], pi[g])) { pv[g] = o; pi[g] = oi; }
                }
            }
        }
        if (lane < 8) {
#pragma unroll
            for (int g = 0; g < 8; ++g) { cpv[warp][g * 8 + lane] = pv[g]; cpi[warp][g * 8 + lane] = pi[g]; }
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = lane + 32 * h;
            const float pe = cpv[warp][c]; const int e = cpi[warp][c];
            int rank = 0;
#pragma unroll 16
            for (int j = 0; j < 64; ++j) rank += gr_better(cpv[warp][j], cpi[warp][j], pe, e);
            if (rank < TOPK) { sid[rr][rank] = e; sw[rr][rank] = pe; }
        }
        __syncwarp();
    }
    __syncthreads();
    __shared__ float swn[MAX_T * TOPK];
    const int n_in = T * TOPK;
    if (threadIdx.x < n_in) {
        const int rr = threadIdx.x / TOPK, k = threadIdx.x % TOPK;
        float ws = 0.f;
        for (int j = 0; j < TOPK; ++j) ws += sw[rr][j];
        const float sc = fmaxf(ws, 6.103515625e-05f);
        const float wn = sw[rr][k] / sc;
        ids[rr * 8 + k] = sid[rr][k];
        wout[rr * 8 + k] = wn;
        swn[rr * 8 + k] = wn;
    }
    if (threadIdx.x == 0) g_gate2_cnt = 0;
    if (g_gate_dbg == 3) return;
    __syncthreads();
    __shared__ int sfirst[MAX_T * TOPK], sm[MAX_T * TOPK], su[MAX_T * TOPK];
    __shared__ unsigned wfm[4];
    __shared__ int woff[4], sn;
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x, my = sid[i / TOPK][i % TOPK];
        int first = i;
        for (int j = 0; j < i; ++j) {
            if (sid[j / TOPK][j % TOPK] == my) { first = j; break; }
        }
        sfirst[i] = first;
    }
    __syncthreads();
    if (warp < 4) {
        const int i = threadIdx.x;
        const unsigned fm = __ballot_sync(0xffffffffu, i < n_in && sfirst[i] == i);
        if (lane == 0) wfm[warp] = fm;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < 4; ++w) { woff[w] = acc; acc += __popc(wfm[w]); }
        sn = acc;
        atomicAdd(&g_union_stat[0], (unsigned long long) acc); atomicAdd(&g_union_stat[1], 1ull);   // 深路由并集大小统计（调试读）
    }
    __syncthreads();
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x, first = sfirst[i];
        const int fw = first >> 5, fl = first & 31;
        const int slot = woff[fw] + __popc(wfm[fw] & ((1u << fl) - 1u));
        sm[i] = slot;
        if (first == i) su[slot] = sid[i / TOPK][i % TOPK];
    }
    __syncthreads();
    for (int u = threadIdx.x; u < umax; u += NT) uids[u] = u < sn ? su[u] : -1;
    if (NW <= T) {
        for (int i = threadIdx.x; i < umax * vmax; i += NT) uw[i] = 0.f;
    }
    __syncthreads();
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x;
        umap[i] = sm[i];
        uw[sm[i] * vmax + i / TOPK] = swn[i];
    }
}

// V3 and V4 use the same two-warp F32 dot, visibility fence and last-CTA
// protocol. V4 trades a little extra L2 traffic for shorter token chunks.
__device__ int g_gate3_cnt;
template <int XCHUNK>
__device__ __forceinline__ bool gate_deep_logits(const uint8_t* W, size_t row_bytes, const float* x, size_t xs,
                                                 float* l, int T) {
    constexpr int NT = 512, RPB = NT / 64, NW = NT / 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * RPB + warp / 2, part = warp % 2;
    const float* wr = (const float*) (W + (size_t) r * row_bytes);
    for (int o = threadIdx.x * 128; o < RPB * 8192; o += NT * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (size_t) blockIdx.x * RPB * row_bytes + o));
    pdl_sync();
    {
        float4 a[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = *(const float4*) (wr + 4 * (lane + 32 * part) + k * 256);
        __shared__ float red[XCHUNK][NW];
        extern __shared__ __align__(16) float xsm[];
        for (int r0 = blockIdx.y * XCHUNK; r0 < T && r0 < (int) (blockIdx.y + 1) * XCHUNK; r0 += XCHUNK) {
            const int nr = min(XCHUNK, T - r0);
            for (int i = threadIdx.x * 4; i < nr * N_EMBD; i += NT * 4) {
                const int dr = i / N_EMBD, c = i % N_EMBD;
                *(float4*) (xsm + i) = *(const float4*) (x + (size_t) (r0 + dr) * xs + c);
            }
            __syncthreads();
            for (int dr = 0; dr < nr; ++dr) {
                const float* xr = xsm + dr * N_EMBD;
                float4 b[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) b[k] = *(const float4*) (xr + 4 * (lane + 32 * part) + k * 256);
                float s = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) s += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
                s = warp_sum(s);
                if (lane == 0) red[dr][warp] = s;
            }
            __syncthreads();
            if (part == 0 && lane == 0) {
                for (int dr = 0; dr < nr; ++dr) l[(size_t) (r0 + dr) * N_EXPERT + r] = red[dr][warp] + red[dr][warp + 1];
            }
            if (r0 + XCHUNK < T) __syncthreads();
        }
    }
    if (g_gate_dbg == 2) return false;
    __shared__ int last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&g_gate3_cnt, 1) == (int) (gridDim.x * gridDim.y) - 1;
    }
    __syncthreads();
    if (!last) return false;
    if (g_gate_dbg == 1) { if (threadIdx.x == 0) g_gate3_cnt = 0; return false; }
    __threadfence();
    return true;
}

// All eight virtual warps keep the original XOR butterflies and the final
// left-to-right additions. Selection must see rounded probabilities.
__device__ __forceinline__ void gate_deep_softmax(const float* l, int rr, int lane, float (&pv)[8]) {
    float v[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) v[g] = __ldcg(l + (size_t) rr * N_EXPERT + g * 32 + lane);
    float gm[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) gm[g] = v[g];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int g = 0; g < 8; ++g) gm[g] = fmaxf(gm[g], __shfl_xor_sync(0xffffffffu, gm[g], o));
    float mx = -INFINITY;
#pragma unroll
    for (int g = 0; g < 8; ++g) mx = fmaxf(mx, gm[g]);
    float ex[8], gs[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) { ex[g] = expf(v[g] - mx); gs[g] = ex[g]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int g = 0; g < 8; ++g) gs[g] += __shfl_xor_sync(0xffffffffu, gs[g], o);
    float sum = 0.f;
#pragma unroll
    for (int g = 0; g < 8; ++g) sum += gs[g];
#pragma unroll
    for (int g = 0; g < 8; ++g) pv[g] = ex[g] / sum;
}

__global__ void __launch_bounds__(512)
k_gate_router3_deep(const uint8_t* W, size_t row_bytes, const float* x, size_t xs, float* l,
                    int32_t* ids, float* wout, int T, int vmax, int umax,
                    int32_t* uids, int32_t* umap, float* uw, DeepExpertTasks* tasks, bool whole_slots) {
    constexpr int NT = 512, NW = NT / 32, MAX_T = 16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!gate_deep_logits<4>(W, row_bytes, x, xs, l, T)) return;

    __shared__ float cpv[NW][64]; __shared__ int cpi[NW][64];
    __shared__ int sid[MAX_T][TOPK]; __shared__ float sw[MAX_T][TOPK];
    if (warp >= T) {
        for (int i = (warp - T) * 32 + lane; i < umax * vmax; i += (NW - T) * 32) uw[i] = 0.f;
    }
    for (int rr = warp; rr < T; rr += NW) {
        float pv[8]; int pi[8];
        gate_deep_softmax(l, rr, lane, pv);
#pragma unroll
        for (int g = 0; g < 8; ++g) pi[g] = g * 32 + lane;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const bool keep_better = ((lane & j) == 0) == ((lane & k) == 0);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float o = __shfl_xor_sync(0xffffffffu, pv[g], j);
                    const int oi = __shfl_xor_sync(0xffffffffu, pi[g], j);
                    if (keep_better == gr_better(o, oi, pv[g], pi[g])) { pv[g] = o; pi[g] = oi; }
                }
            }
        }
        if (lane < 8) {
#pragma unroll
            for (int g = 0; g < 8; ++g) { cpv[warp][g * 8 + lane] = pv[g]; cpi[warp][g * 8 + lane] = pi[g]; }
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = lane + 32 * h;
            const float pe = cpv[warp][c]; const int e = cpi[warp][c];
            int rank = 0;
#pragma unroll 16
            for (int j = 0; j < 64; ++j) rank += gr_better(cpv[warp][j], cpi[warp][j], pe, e);
            if (rank < TOPK) { sid[rr][rank] = e; sw[rr][rank] = pe; }
        }
        __syncwarp();
    }
    __syncthreads();
    __shared__ float swn[MAX_T * TOPK];
    const int n_in = T * TOPK;
    if (threadIdx.x < n_in) {
        const int rr = threadIdx.x / TOPK, k = threadIdx.x % TOPK;
        float ws = 0.f;
        for (int j = 0; j < TOPK; ++j) ws += sw[rr][j];
        const float sc = fmaxf(ws, 6.103515625e-05f);
        const float wn = sw[rr][k] / sc;
        ids[rr * 8 + k] = sid[rr][k];
        wout[rr * 8 + k] = wn;
        swn[rr * 8 + k] = wn;
    }
    if (threadIdx.x == 0) g_gate3_cnt = 0;
    if (g_gate_dbg == 3) return;
    __syncthreads();
    __shared__ int sfirst[MAX_T * TOPK], sm[MAX_T * TOPK], su[MAX_T * TOPK];
    __shared__ unsigned wfm[4];
    __shared__ int woff[4], sn, task_count;
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x, my = sid[i / TOPK][i % TOPK];
        int first = i;
        for (int j = 0; j < i; ++j) {
            if (sid[j / TOPK][j % TOPK] == my) { first = j; break; }
        }
        sfirst[i] = first;
    }
    __syncthreads();
    if (warp < 4) {
        const int i = threadIdx.x;
        const unsigned fm = __ballot_sync(0xffffffffu, i < n_in && sfirst[i] == i);
        if (lane == 0) wfm[warp] = fm;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < 4; ++w) { woff[w] = acc; acc += __popc(wfm[w]); }
        sn = acc;
        task_count = 0;
        atomicAdd(&g_union_stat[0], (unsigned long long) acc); atomicAdd(&g_union_stat[1], 1ull);   // 深路由并集大小统计（调试读）
    }
    __syncthreads();
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x, first = sfirst[i];
        const int fw = first >> 5, fl = first & 31;
        const int slot = woff[fw] + __popc(wfm[fw] & ((1u << fl) - 1u));
        sm[i] = slot;
        if (tasks) sfirst[i] = 0;  // reuse after each thread consumed its own first index
        if (first == i) su[slot] = sid[i / TOPK][i % TOPK];
    }
    __syncthreads();
    for (int u = threadIdx.x; u < umax; u += NT) uids[u] = u < sn ? su[u] : -1;
    if (NW <= T) {
        for (int i = threadIdx.x; i < umax * vmax; i += NT) uw[i] = 0.f;
    }
    __syncthreads();
    if (threadIdx.x < n_in) {
        const int i = threadIdx.x;
        umap[i] = sm[i];
        uw[sm[i] * vmax + i / TOPK] = swn[i];
    }
    if (tasks) {
        if (threadIdx.x < n_in) atomicOr(sfirst + sm[threadIdx.x], 1 << (threadIdx.x / TOPK));
        __syncthreads();
        if (whole_slots) {
            if (threadIdx.x < sn) tasks->masks[threadIdx.x] = uint16_t(sfirst[threadIdx.x]);
            if (!threadIdx.x) tasks->count = sn;
            return;
        }
        // Slot order in the work queue only affects scheduling. Every record owns
        // up to four ascending token rows of one slot. Capacity is n_in records.
        const int slot = threadIdx.x;
        if (slot < sn) {
            unsigned mask = sfirst[slot];
            int dst = atomicAdd(&task_count, (__popc(mask) + 3) / 4);
            while (mask) {
                const int nh = min(__popc(mask), 4);
                unsigned rows = 0;
                for (int h = 0; h < nh; ++h) {
                    rows |= (__ffs(mask) - 1) << (4 * h);
                    mask &= mask - 1;
                }
                tasks->groups[dst++] = {uint16_t(rows), uint8_t(nh), uint8_t(slot)};
            }
        }
        __syncthreads();
        if (!threadIdx.x) tasks->count = task_count;
    }
}

// One warp per token. Softmax returns nonnegative FP32 values, so their
// signed integer bits are ordered like the floats, including underflow to
// +0. A removed expert gets -1. Keep all 32 bits: ties AFTER division
// must choose the smallest expert id (gr_better), even across groups.
__device__ __forceinline__ void gate_deep_select(const float (&pv)[8], int lane, int& id, float& weight) {
    int p[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) p[g] = __float_as_int(pv[g]);
    float ws = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int a = max(p[0], p[1]), b = max(p[2], p[3]);
        const int c = max(p[4], p[5]), d = max(p[6], p[7]);
        const int lo = max(a, b), hi = max(c, d), local = max(lo, hi);
        const int best = __reduce_max_sync(0xffffffffu, local);
        // Resolve the local tie in parallel with the warp max. At each
        // level the left subtree contains the smaller expert indices.
        const int gl = a >= b ? (p[0] >= p[1] ? 0 : 1) : (p[2] >= p[3] ? 2 : 3);
        const int gh = c >= d ? (p[4] >= p[5] ? 4 : 5) : (p[6] >= p[7] ? 6 : 7);
        const int candidate = (lo >= hi ? gl : gh) * 32 + lane;
        const int winner = __reduce_min_sync(0xffffffffu, local == best ? candidate : N_EXPERT);
        const float prob = __int_as_float(best);
        ws += prob;
        if (lane == k) { id = winner; weight = prob; }
#pragma unroll
        for (int g = 0; g < 8; ++g)
            if (winner == g * 32 + lane) p[g] = -1;
    }
    weight /= fmaxf(ws, 6.103515625e-05f);
}

constexpr int GATE4_CHUNK = 3;
__global__ void __launch_bounds__(512)
k_gate_router4_deep(const uint8_t* W, size_t row_bytes, const float* x, size_t xs, float* l,
                    int32_t* ids, float* wout, int T, int vmax, int umax,
                    int32_t* uids, int32_t* umap, float* uw, DeepExpertTasks* tasks, bool whole_slots) {
    constexpr int NW = 16, MAX_HITS = VMAX_DEEP * TOPK;
    static_assert(N_EXPERT == 256 && TOPK == 8 && VMAX_DEEP < NW && MAX_HITS <= 128);
    if (!gate_deep_logits<GATE4_CHUNK>(W, row_bytes, x, xs, l, T)) return;

    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    __shared__ unsigned hits[N_EXPERT], leaders[4];
    __shared__ int sid[MAX_HITS], slot_of[N_EXPERT], task_count;
    __shared__ float sw[MAX_HITS];
    if (i < N_EXPERT) hits[i] = 0;
    if (!i) { task_count = 0; g_gate3_cnt = 0; }
    __syncthreads();
    if (warp < T) {
        float pv[8], weight = 0.f;
        int id = 0;
        gate_deep_softmax(l, warp, lane, pv);
        gate_deep_select(pv, lane, id, weight);
        if (lane < TOPK) {
            const int j = warp * TOPK + lane;
            ids[j] = sid[j] = id;
            wout[j] = sw[j] = weight;
            atomicOr(hits + id, 1u << warp);
        }
    } else {
        for (int j = (warp - T) * 32 + lane; j < umax * vmax; j += (NW - T) * 32) uw[j] = 0.f;
    }
    if (g_gate_dbg == 3) return;
    __syncthreads();

    // An expert occurs at most once per row. Its lowest hit bit therefore
    // identifies the first (row, rank) in the original row-major scan.
    const bool live = i < T * TOPK;
    const int e = live ? sid[i] : 0;
    const unsigned mask = live ? hits[e] : 0;
    const bool first = live && __ffs(mask) == i / TOPK + 1;
    if (warp < 4) {
        const unsigned fm = __ballot_sync(0xffffffffu, first);
        if (!lane) leaders[warp] = fm;
    }
    __syncthreads();
    if (warp < 4) {
        const int n0 = __popc(leaders[0]), n1 = __popc(leaders[1]);
        const int n2 = __popc(leaders[2]), n3 = __popc(leaders[3]);
        const int count = n0 + n1 + n2 + n3;
        if (!i) {
            atomicAdd(&g_union_stat[0], (unsigned long long) count);
            atomicAdd(&g_union_stat[1], 1ull);
            if (tasks && whole_slots) tasks->count = count;
        }
        for (int u = count + i; u < umax; u += 128) uids[u] = -1;
        if (first) {
            const int off = (warp > 0 ? n0 : 0) + (warp > 1 ? n1 : 0) + (warp > 2 ? n2 : 0);
            const int slot = off + __popc(leaders[warp] & ((1u << lane) - 1u));
            slot_of[e] = slot;
            uids[slot] = e;
            if (tasks && whole_slots) tasks->masks[slot] = uint16_t(mask);
            if (tasks && !whole_slots) {
                unsigned bits = mask;
                int dst = atomicAdd(&task_count, (__popc(bits) + 3) / 4);
                while (bits) {
                    const int nh = min(__popc(bits), 4);
                    unsigned rows = 0;
                    for (int h = 0; h < nh; ++h) {
                        rows |= (__ffs(bits) - 1) << (4 * h);
                        bits &= bits - 1;
                    }
                    tasks->groups[dst++] = {uint16_t(rows), uint8_t(nh), uint8_t(slot)};
                }
            }
        }
    }
    __syncthreads();
    if (live) {
        const int slot = slot_of[e];
        umap[i] = slot;
        uw[slot * vmax + i / TOPK] = sw[i];
    }
    if (!i && tasks && !whole_slots) tasks->count = task_count;
}

template <bool CommitState> __global__ void k_advance(int32_t* p, int rows) {
    pdl_sync();
    p[0] += rows; p[1] += rows;
    if constexpr (CommitState) p[2] = (p[2] + rows) % RECUR_SLOTS;
}
void advance_pos(int32_t* pos_n, cudaStream_t st, bool commit_state, int rows) {
    q4d_launch(commit_state ? k_advance<true> : k_advance<false>, 1, 1, 0, st, pos_n, rows);
}
void router_top8(const float* logits, int32_t* ids, float* w, cudaStream_t st, int rows) {
    q4d_launch(k_router, rows, N_EXPERT, 0, st, logits, ids, w);
}
void moe_union(const int32_t* ids, const float* rw, int T, int vmax, int umax, int32_t* uids, int32_t* umap, float* uw, cudaStream_t st) {
    q4d_launch(k_moe_union, 1, 32, 0, st, ids, rw, T, vmax, umax, uids, umap, uw);
}
void router_union(const float* logits, int32_t* ids, float* w, int T, int vmax, int umax, int32_t* uids, int32_t* umap, float* uw,
                  cudaStream_t st) {
    if (T > 4) { std::fprintf(stderr, "q4d: router_union supports T <= 4 (use gate_router)\n"); std::abort(); }
    q4d_launch(k_router_union, 1, N_EXPERT * T, 0, st, logits, ids, w, T, vmax, umax, uids, umap, uw);
}
double deep_union_avg_reset() {
    unsigned long long h[2] = {0, 0};
    Q4D_CK(cudaMemcpyFromSymbol(h, g_union_stat, sizeof h));
    const unsigned long long z[2] = {0, 0};
    Q4D_CK(cudaMemcpyToSymbol(g_union_stat, z, sizeof z));
    return h[1] ? (double) h[0] / (double) h[1] : 0.0;
}

void gate_router(const WView& w, const float* x, size_t xs, float* logits, int32_t* ids, float* rw, int T, int vmax, int umax,
                 int32_t* uids, int32_t* umap, float* uw, cudaStream_t st, DeepExpertTasks* tasks) {
    static const int rpb = [] { const char* v = std::getenv("Q4D_GATE_RPB"); return v ? std::atoi(v) : 4; }();
    static const int dbg_v = [] { const char* v = std::getenv("Q4D_GATE_DBG"); return v ? std::atoi(v) : 0; }();
    static bool dbg_done = false;   // 只在第一次未捕获的调用时写入（调用方先做一次不捕获的预热）
    if (dbg_v && !dbg_done) { cudaStreamCaptureStatus cs; Q4D_CK(cudaStreamIsCapturing(st, &cs)); if (cs == cudaStreamCaptureStatusNone) { Q4D_CK(cudaMemcpyToSymbolAsync(g_gate_dbg, &dbg_v, sizeof dbg_v, 0, cudaMemcpyHostToDevice, st)); dbg_done = true; } }
#define Q4D_GR(R)     if (T == 1) q4d_launch(k_gate_router<false, R>, dim3(N_EXPERT / R, 1), R * 64, 0, st, w.p, w.row_bytes, x, xs, logits, ids, rw,                            1, vmax, umax, uids, umap, uw);     else q4d_launch(k_gate_router<true, R>, dim3(N_EXPERT / R, T), R * 64, 0, st, w.p, w.row_bytes, x, xs, logits, ids, rw,                     T, vmax, umax, uids, umap, uw);
    static const bool use_old = std::getenv("Q4D_GATE_OLD") != nullptr;   // 回退 M4 P2a 版
    static const int nt = [] { const char* v = std::getenv("Q4D_GATE_NT"); return v ? std::atoi(v) : 256; }();   // 尾部每行一个 warp：需 NT/32 ≥ T
    if (!use_old) {
        if (T > 4) {
            if (T > VMAX_DEEP) { std::fprintf(stderr, "q4d: gate_router deep path supports T <= %d, got %d\n", VMAX_DEEP, T); std::abort(); }
            static const bool deep_old = std::getenv("Q4D_GATE_DEEP_OLD") != nullptr;   // 回退 Gemini 版（64 CTA、尾部 8 warp）
            static const bool deep4 = [] {
                const char* e = std::getenv("Q4D_ROUTER_DEEP4");
                return !e || e[0] != '0';
            }();
            if (!deep_old && deep4)
                q4d_launch(k_gate_router4_deep, dim3(N_EXPERT / 8, (T + GATE4_CHUNK - 1) / GATE4_CHUNK),
                           512, GATE4_CHUNK * N_EMBD * sizeof(float), st,
                           w.p, w.row_bytes, x, xs, logits, ids, rw, T, vmax, umax, uids, umap, uw, tasks,
                           tasks && expert_deep2_enabled());
            else if (!deep_old)
                q4d_launch(k_gate_router3_deep, dim3(N_EXPERT / 8, (T + 3) / 4), 512, (size_t) std::min(T, 4) * N_EMBD * 4, st,
                           w.p, w.row_bytes, x, xs, logits, ids, rw, T, vmax, umax, uids, umap, uw, tasks,
                           tasks && expert_deep2_enabled());
            else
                q4d_launch(k_gate_router2_deep, dim3(N_EXPERT / 4, 1), 256, (size_t) std::min(T, 4) * N_EMBD * 4, st,
                           w.p, w.row_bytes, x, xs, logits, ids, rw, T, vmax, umax, uids, umap, uw);
            return;
        }
#define Q4D_GR2(N)     if (T == 1) q4d_launch(k_gate_router2<N, false>, dim3(N_EXPERT / (N / 64), 1), N, N_EMBD * 4, st, w.p, w.row_bytes, x, xs, logits, ids, rw, 1, vmax, umax, uids, umap, uw);     else q4d_launch(k_gate_router2<N, true>, dim3(N_EXPERT / (N / 64), 1), N, (size_t) T * N_EMBD * 4, st, w.p, w.row_bytes, x, xs, logits, ids, rw, T, vmax, umax, uids, umap, uw);
        if (nt == 128 && T <= 4) { Q4D_GR2(128) } else if (nt == 512) { Q4D_GR2(512) } else { Q4D_GR2(256) }
#undef Q4D_GR2
        return;
    }
    switch (rpb) {
    case 1: Q4D_GR(1) break;
    case 2: Q4D_GR(2) break;
    default: Q4D_GR(4) break;   // 实测最快（T=3 331 µs/40 层，对比 gemv + router_union 404）
    }
#undef Q4D_GR
}
void moe_gather(const float* yd, const int32_t* umap, int T, int vmax, float* ye, size_t ye_stride, cudaStream_t st) {
    q4d_launch(k_moe_gather, dim3(TOPK, T), 256, 0, st, yd, umap, vmax, ye, ye_stride);
}
void swiglu(const float* g, const float* u, float* h, int n, cudaStream_t st, Q8_1Block* q) {
    q4d_launch(k_swiglu, (n + 255) / 256, 256, 0, st, g, u, h, n, q);
}
void swiglu_umap(const float* g, const float* u, float* h, const int32_t* umap, int T, int vmax, int umax, cudaStream_t st, Q8_1Block* q) {
    q4d_launch(h ? k_swiglu_umap<true> : k_swiglu_umap<false>, dim3(FF_EXP / 256, T * (TOPK + 1)), 256, 0, st,
               g, u, h, umap, vmax, umax, q);
}
void moe_combine(const float* ye, const float* ysh, const float* shg, float* y, cudaStream_t st) {
    q4d_launch(k_moe_combine, N_EMBD / 256, 256, 0, st, ye, ysh, shg, y);
}
void ple_apply_rows(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
                    const uint16_t* convw, float* hist, cudaStream_t st, float* ss, const float* wn, float* xw,
                    const int32_t* current, int rows, size_t rs, size_t ks, size_t vs, size_t sss, size_t xs) {
    q4d_launch(k_ple_rows_a, dim3(HC, rows), 256, 0, st, (const float*) R, key, value, nk, nq, rs, ks, vs);
    q4d_launch(k_ple_rows_b<DEEP_SLOTS>, HC, 256, 0, st, R, value, nc, convw, hist, ss, wn, xw, current, rows, rs, vs, sss, xs);
}
void ple_apply(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
               const uint16_t* convw, float* hist, cudaStream_t st, float* ss, const float* wn, float* xw,
               const int32_t* current, int row, bool deep) {
    q4d_launch(deep ? k_ple<true, DEEP_SLOTS> : current ? k_ple<true> : k_ple<false>, HC, 256, 0, st, R, key, value, nk, nq, nc, convw,
               hist, ss, wn, xw, current, row);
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
    q4d_launch(k_argmax1, 256, 256, 0, st, x, n, tv, ti, (size_t) 0);
    q4d_launch(k_argmax2, 1, 32, 0, st, tv, ti, 256, out);
}
void argmax_prob(const float* x, int n, float* tv, int32_t* ti, float* ts, const int32_t* subids, int32_t* tok, int32_t* tok2,
                 float* prob, cudaStream_t st) {
    q4d_launch(k_argmax1p, 256, 256, 0, st, x, n, tv, ti, ts);
    q4d_launch(k_argmax2p, 1, 32, 0, st, tv, ti, ts, 256, subids, tok, tok2, prob);
}
void argmax_rows(const float* x, int n, size_t xs, int rows, int32_t* out, float* tv, int32_t* ti, cudaStream_t st) {
    q4d_launch(k_argmax1, dim3(256, rows), 256, 0, st, x, n, tv, ti, xs);
    q4d_launch(k_argmax2, rows, 32, 0, st, tv, ti, 256, out);
}
void q8_qdq(const float* x, float* y, int n, cudaStream_t st) { q4d_launch(k_q8_qdq, (n + 255) / 256, 256, 0, st, x, y, n); }
void scale_add(float* y, const float* x, float s, int n, cudaStream_t st) {
    q4d_launch(k_scale_add, (n + 255) / 256, 256, 0, st, y, x, s, n);
}

}  // namespace q4d
