#pragma once
// M1 朴素 GEMV：一个 warp 算一行，块内 32 个 lane 各解 8 个（K-quant）或 1 个（Q8_0）元素，激活是 FP32。
// 反量化与 ggml 的 dequantize_row_* 逐元素一致（同样的公式和运算顺序；累加顺序不同）。
#include "gemv.hpp"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace q4d {

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t) b) << 16); }

__device__ __forceinline__ float hc_rms_scale(const float* x3, int route) {
    float t = 0.f;
    for (int p = 0; p < 8; ++p) t += x3[route * 8 + p];
    return 1.f / sqrtf(t / N_EMBD + RMS_EPS);
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// 一个 256 元素超块与 x[0..255] 的点积，本 lane 的部分和。
// lane l 负责 qs 的第 4l..4l+3 字节：都落在同一个 64 元素分组 c = l/8 里，对应低半 4 个 + 高半 4 个元素，
// 量化值一次 32 位读取，激活用两个 float4 读取。
__device__ __forceinline__ float dot_q4_K(const uint8_t* b, const float* x, int lane) {
    const float d = h2f(*(const uint16_t*) b), dmin = h2f(*(const uint16_t*) (b + 2));
    const uint8_t* sc = b + 4;
    const int c = lane >> 3, o = 4 * (lane & 7);
    int s1, m1, s2, m2; scale_min_k4(2 * c, sc, s1, m1); scale_min_k4(2 * c + 1, sc, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint32_t q = ((const uint32_t*) (b + 16))[lane];
    const float4 xl = *(const float4*) (x + c * 64 + o), xh = *(const float4*) (x + c * 64 + 32 + o);
    float s = 0.f;
    s += (d1 * (float) ((q >> 0) & 0xF) - mm1) * xl.x + (d2 * (float) ((q >> 4) & 0xF) - mm2) * xh.x;
    s += (d1 * (float) ((q >> 8) & 0xF) - mm1) * xl.y + (d2 * (float) ((q >> 12) & 0xF) - mm2) * xh.y;
    s += (d1 * (float) ((q >> 16) & 0xF) - mm1) * xl.z + (d2 * (float) ((q >> 20) & 0xF) - mm2) * xh.z;
    s += (d1 * (float) ((q >> 24) & 0xF) - mm1) * xl.w + (d2 * (float) ((q >> 28) & 0xF) - mm2) * xh.w;
    return s;
}
__device__ __forceinline__ float dot_q5_K(const uint8_t* b, const float* x, int lane) {
    const float d = h2f(*(const uint16_t*) b), dmin = h2f(*(const uint16_t*) (b + 2));
    const uint8_t* sc = b + 4;
    const int c = lane >> 3, o = 4 * (lane & 7);
    int s1, m1, s2, m2; scale_min_k4(2 * c, sc, s1, m1); scale_min_k4(2 * c + 1, sc, s2, m2);
    const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
    const uint32_t q = ((const uint32_t*) (b + 48))[lane];
    const uint32_t h = ((const uint32_t*) (b + 16))[lane & 7];
    const float4 xl = *(const float4*) (x + c * 64 + o), xh = *(const float4*) (x + c * 64 + 32 + o);
    const int bl = 2 * c, bh = 2 * c + 1;
    float s = 0.f;
#define Q5(i, xa, xb) { const uint32_t qb = (q >> (8 * i)) & 0xFF, hb = (h >> (8 * i)) & 0xFF;         s += (d1 * (float) ((qb & 0xF) + (((hb >> bl) & 1) << 4)) - mm1) * xa            + (d2 * (float) ((qb >> 4) + (((hb >> bh) & 1) << 4)) - mm2) * xb; }
    Q5(0, xl.x, xh.x) Q5(1, xl.y, xh.y) Q5(2, xl.z, xh.z) Q5(3, xl.w, xh.w)
#undef Q5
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

// 多行 warp 归约（转置蝶形）：N 个值（N = 2^k ≤ 16），前 k 步每步把值对半分到两半 warp（低半留偶数、高半留奇数），
// 每个 lane 都算 keep_L + x_{L^o}，与 warp_sum 的 v_L + v_{L^o} 是同一对操作数（IEEE 加法可交换）→ 每个值与单独 warp_sum 逐位相同。
// 结束后第 t 个值在 lane multirow_lane<N>(t)（N=4 共 6 次 shuffle，逐个做 20 次；N=16 共 16 次，逐个做 80 次）。
template <int N>
__device__ __forceinline__ int multirow_lane(int t) {
    int l = 0;
#pragma unroll
    for (int k = 0, o = 16; (1 << k) < N; ++k, o >>= 1) l |= ((t >> k) & 1) * o;
    return l;
}
// lane 持有的值下标（不持有返回 -1）
template <int N>
__device__ __forceinline__ int multirow_index(int lane) {
    int t = -1;
#pragma unroll
    for (int i = 0; i < N; ++i) if (lane == multirow_lane<N>(i)) t = i;
    return t;
}
template <int N>
__device__ __forceinline__ float warp_sum_multirow(float (&v)[N], int lane) {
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
template <int T> constexpr int multirow_n = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : T <= 8 ? 8 : T <= 16 ? 16 : 32;

__device__ __forceinline__ float row_dot_float(const uint8_t* row, WType t, int n, const float* x, int lane,
                                               int part, int nparts) {
    float s = 0.f;
    switch (t) {
    case WType::F32:
        for (int i = 4 * (lane + 32 * part); i < n; i += 128 * nparts) {
            const float4 a = *(const float4*) ((const float*) row + i), b = *(const float4*) (x + i);
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        break;
    case WType::BF16:
        for (int i = 4 * (lane + 32 * part); i < n; i += 128 * nparts) {
            const uint2 a = *(const uint2*) ((const uint16_t*) row + i);
            const float4 b = *(const float4*) (x + i);
            s += bf2f(a.x & 0xFFFF) * b.x + bf2f(a.x >> 16) * b.y + bf2f(a.y & 0xFFFF) * b.z + bf2f(a.y >> 16) * b.w;
        }
        break;
    case WType::F16: for (int i = lane + 32 * part; i < n; i += 32 * nparts) s += h2f(((const uint16_t*) row)[i]) * x[i]; break;
    default: break;   // 不支持的类型返回 0；load_model_views 加载时已拒绝 F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K 以外的类型
    }
    return s;
}

// 一行与 x 的点积（整 warp 参与）；按块把一行分给 nparts 个 warp，本 warp 处理第 part 份
__device__ __forceinline__ float row_dot(const uint8_t* row, WType t, int n, const float* x, int lane,
                                         int part = 0, int nparts = 1, const float* sc4 = nullptr) {
    float s = 0.f;
    switch (t) {
    case WType::Q4_K: for (int b = part; b < n / 256; b += nparts) s += dot_q4_K(row + b * 144, x + b * 256, lane); break;
    case WType::Q5_K: for (int b = part; b < n / 256; b += nparts) s += dot_q5_K(row + b * 176, x + b * 256, lane); break;
    case WType::Q6_K: for (int b = part; b < n / 256; b += nparts) s += dot_q6_K(row + b * 210, x + b * 256, lane); break;
    case WType::Q8_0:
        if (sc4) {   // HC：每 64 块（2048 元素）一路，乘该路 RMS 缩放
            for (int b = part; b < n / 32; b += nparts) {
                const uint8_t* blk = row + b * 34;
                s += sc4[b >> 6] * h2f(*(const uint16_t*) blk) * (float) ((const int8_t*) (blk + 2))[lane] * x[b * 32 + lane];
            }
        } else {
            for (int b = part; b < n / 32; b += nparts) {
                const uint8_t* blk = row + b * 34;
                s += h2f(*(const uint16_t*) blk) * (float) ((const int8_t*) (blk + 2))[lane] * x[b * 32 + lane];
            }
        }
        break;
    default: s = row_dot_float(row, t, n, x, lane, part, nparts); break;
    }
    return warp_sum(s);
}

}  // namespace q4d
