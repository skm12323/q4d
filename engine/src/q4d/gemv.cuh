#pragma once
// M1 朴素 GEMV：一个 warp 算一行，块内 32 个 lane 各解 8 个（K-quant）或 1 个（Q8_0）元素，激活是 FP32。
// 反量化与 ggml 的 dequantize_row_* 逐元素一致（同样的公式和运算顺序；累加顺序不同）。
#include "common.hpp"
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

// 一行与 x 的点积（整 warp 参与，结果在所有 lane 上）
__device__ __forceinline__ float row_dot(const uint8_t* row, WType t, int n, const float* x, int lane) {
    float s = 0.f;
    switch (t) {
    case WType::Q4_K: for (int b = 0; b < n / 256; ++b) s += dot_q4_K(row + b * 144, x + b * 256, lane); break;
    case WType::Q5_K: for (int b = 0; b < n / 256; ++b) s += dot_q5_K(row + b * 176, x + b * 256, lane); break;
    case WType::Q6_K: for (int b = 0; b < n / 256; ++b) s += dot_q6_K(row + b * 210, x + b * 256, lane); break;
    case WType::Q8_0:
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t* blk = row + b * 34;
            s += h2f(*(const uint16_t*) blk) * (float) ((const int8_t*) (blk + 2))[lane] * x[b * 32 + lane];
        }
        break;
    case WType::F32: for (int i = lane; i < n; i += 32) s += ((const float*) row)[i] * x[i]; break;
    case WType::BF16: for (int i = lane; i < n; i += 32) s += bf2f(((const uint16_t*) row)[i]) * x[i]; break;
    case WType::F16: for (int i = lane; i < n; i += 32) s += h2f(((const uint16_t*) row)[i]) * x[i]; break;
    default: break;
    }
    return warp_sum(s);
}

// y[r0 + r] (*= / +=) 规则：mode 0 写入，1 累加
// mat: 专家下标；mat_ids != nullptr 时从设备数组 mat_ids[mat_slot] 读
struct GemvArgs {
    WView w; const float* x; float* y; int r0 = 0; int nrows = -1; int mode = 0;
    const int32_t* mat_ids = nullptr; int mat_slot = 0; int mat = 0;
    const float* y_scale = nullptr; int y_scale_idx = 0;   // 输出乘以 y_scale[idx]（专家路由权重）
};

void gemv(const GemvArgs& a, cudaStream_t st);

}  // namespace q4d
