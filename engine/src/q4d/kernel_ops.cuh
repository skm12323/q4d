#pragma once
#include "gemv.hpp"
#include <cmath>

namespace q4d {

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// 整块求和（blockDim 为 32 的倍数，≤ 1024）；结果广播给所有线程
__device__ inline float block_sum(float v) {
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
__device__ inline float block_max(float v) {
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

// global/smem 共用同一套 32 元素 q8_1 量化。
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

__device__ __forceinline__ float swiglu_value(float g, float u) { return silu(g) * u; }

// 256 线程，各算一个 softmax 分量；每轮按 warp 再按 warp 编号选专家，同分取较小编号。
// slot >= 0 时返回本 CTA 所需的专家；只有传入 ids/wout 的 CTA 写全局路由结果。
__device__ __forceinline__ int router_top8_block(const float* l, int slot, int32_t* ids, float* wout) {
    static_assert(N_EXPERT == 256 && TOPK == 8);
    __shared__ float p[N_EXPERT];
    __shared__ int taken[N_EXPERT];
    __shared__ float bv[8]; __shared__ int bi[8];
    __shared__ float weights[TOPK]; __shared__ int selected[TOPK];
    const int e = threadIdx.x;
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
            selected[k] = ib; weights[k] = b; taken[ib] = 1; ws += b;
        }
        __syncthreads();
    }
    if (e == 0 && ids) {
        const float s = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) { ids[k] = selected[k]; wout[k] = weights[k] / s; }
    }
    return slot < 0 ? -1 : selected[slot];
}

}  // namespace q4d
