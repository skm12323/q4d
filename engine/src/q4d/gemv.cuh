#pragma once
// M1 朴素 GEMV：一个 warp 算一行，块内 32 个 lane 各解 8 个（K-quant）或 1 个（Q8_0）元素，激活是 FP32。
// 反量化与 ggml 的 dequantize_row_* 逐元素一致（同样的公式和运算顺序；累加顺序不同）。
#include "gemv.hpp"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace q4d {

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t) b) << 16); }

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// 一个 256 元素超块与 x[0..255] 的点积，本 lane 的部分和
__device__ __forceinline__ float dot_q4_K(const uint8_t* b, const float* x, int lane) {
    const float d = h2f(*(const uint16_t*) b), dmin = h2f(*(const uint16_t*) (b + 2));
    const uint8_t* sc = b + 4; const uint8_t* qs = b + 16;
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int s1, m1, s2, m2; scale_min_k4(2 * c, sc, s1, m1); scale_min_k4(2 * c + 1, sc, s2, m2);
        const uint8_t q = qs[c * 32 + lane];
        s += (d * s1 * (q & 0xF) - dmin * m1) * x[c * 64 + lane];
        s += (d * s2 * (q >> 4) - dmin * m2) * x[c * 64 + 32 + lane];
    }
    return s;
}
__device__ __forceinline__ float dot_q5_K(const uint8_t* b, const float* x, int lane) {
    const float d = h2f(*(const uint16_t*) b), dmin = h2f(*(const uint16_t*) (b + 2));
    const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* qs = b + 48;
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int s1, m1, s2, m2; scale_min_k4(2 * c, sc, s1, m1); scale_min_k4(2 * c + 1, sc, s2, m2);
        const uint8_t q = qs[c * 32 + lane], h = qh[lane];
        const int lo = (q & 0xF) + ((h >> (2 * c)) & 1 ? 16 : 0);
        const int hi = (q >> 4) + ((h >> (2 * c + 1)) & 1 ? 16 : 0);
        s += (d * s1 * lo - dmin * m1) * x[c * 64 + lane];
        s += (d * s2 * hi - dmin * m2) * x[c * 64 + 32 + lane];
    }
    return s;
}
__device__ __forceinline__ float dot_q6_K(const uint8_t* b, const float* x, int lane) {
    const uint8_t* ql = b; const uint8_t* qh = b + 128; const int8_t* sc = (const int8_t*) (b + 192);
    const float d = h2f(*(const uint16_t*) (b + 208));
    float s = 0.f;
    const int is = lane / 16;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t* l8 = ql + n * 64; const uint8_t* h8 = qh + n * 32; const int8_t* s8 = sc + n * 8;
        const float* xx = x + n * 128;
        const int q1 = (int) ((l8[lane] & 0xF) | (((h8[lane] >> 0) & 3) << 4)) - 32;
        const int q2 = (int) ((l8[lane + 32] & 0xF) | (((h8[lane] >> 2) & 3) << 4)) - 32;
        const int q3 = (int) ((l8[lane] >> 4) | (((h8[lane] >> 4) & 3) << 4)) - 32;
        const int q4 = (int) ((l8[lane + 32] >> 4) | (((h8[lane] >> 6) & 3) << 4)) - 32;
        s += d * s8[is + 0] * q1 * xx[lane];
        s += d * s8[is + 2] * q2 * xx[lane + 32];
        s += d * s8[is + 4] * q3 * xx[lane + 64];
        s += d * s8[is + 6] * q4 * xx[lane + 96];
    }
    return s;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 一行与 x 的点积（整 warp 参与）；按块把一行分给 nparts 个 warp，本 warp 处理第 part 份
__device__ __forceinline__ float row_dot(const uint8_t* row, WType t, int n, const float* x, int lane,
                                         int part = 0, int nparts = 1) {
    float s = 0.f;
    switch (t) {
    case WType::Q4_K: {
        const int nb = n / 256;
#pragma unroll 4
        for (int b = part; b < nb; b += nparts) s += dot_q4_K(row + b * 144, x + b * 256, lane);
        break; }
    case WType::Q5_K: {
        const int nb = n / 256;
#pragma unroll 4
        for (int b = part; b < nb; b += nparts) s += dot_q5_K(row + b * 176, x + b * 256, lane);
        break; }
    case WType::Q6_K: {
        const int nb = n / 256;
#pragma unroll 4
        for (int b = part; b < nb; b += nparts) s += dot_q6_K(row + b * 210, x + b * 256, lane);
        break; }
    case WType::Q8_0: {
        const int nb = n / 32;
        if (nb / nparts >= 32) {
            // 长行：每个 lane 负责整块（34 字节），块按 lane 交错
            for (int b = part * 32 + lane; b < nb; b += 32 * nparts) {
                const uint8_t* blk = row + (size_t) b * 34;
                const float d = h2f(*(const uint16_t*) blk);
                const uint16_t* q2 = (const uint16_t*) (blk + 2);
                const float4* xv = (const float4*) (x + b * 32);
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t a = q2[2 * i], c = q2[2 * i + 1];
                    const float4 xx = xv[i];
                    acc += (float) (int8_t) (a & 0xFF) * xx.x + (float) (int8_t) (a >> 8) * xx.y
                         + (float) (int8_t) (c & 0xFF) * xx.z + (float) (int8_t) (c >> 8) * xx.w;
                }
                s += d * acc;
            }
        } else {
            for (int b = part; b < nb; b += nparts) {
                const uint8_t* blk = row + b * 34;
                s += h2f(*(const uint16_t*) blk) * (float) ((const int8_t*) (blk + 2))[lane] * x[b * 32 + lane];
            }
        }
        break; }
    case WType::F32: for (int i = lane + 32 * part; i < n; i += 32 * nparts) s += ((const float*) row)[i] * x[i]; break;
    case WType::BF16: for (int i = lane + 32 * part; i < n; i += 32 * nparts) s += bf2f(((const uint16_t*) row)[i]) * x[i]; break;
    case WType::F16: for (int i = lane + 32 * part; i < n; i += 32 * nparts) s += h2f(((const uint16_t*) row)[i]) * x[i]; break;
    default: break;
    }
    return warp_sum(s);
}

}  // namespace q4d
