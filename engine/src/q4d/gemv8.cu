// M2：int8 GEMV（Claude 版，与 Codex 版双实现对比）。
// 激活 q8_1：每 32 个一块，int8 qs、float d = amax/127、float s = d·Σq（与 llama.cpp quantize_q8_1 一致）。
// 权重按格式解码成 int8，与激活 __dp4a 整数点积；K-quant 的子块尺度/最小值在整数结果上施加（最小值项用 s）。
// T 列（≤ 8）共享一次权重解码；每列的运算顺序与 T 无关 → 批不变。
#include "gemv8.hpp"
#include "launch.cuh"
#include <cuda_fp16.h>

namespace q4d {

namespace {

__device__ __forceinline__ float h2f8(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ int ld_i32(const int8_t* p) { return *(const int*) p; }
__device__ __forceinline__ uint32_t ld_u32_2(const uint8_t* p) {   // 2 字节对齐的 32 位读取
    return (uint32_t) *(const uint16_t*) p | ((uint32_t) *(const uint16_t*) (p + 2) << 16);
}
__device__ __forceinline__ uint32_t ld_u32_1(const uint8_t* p) {   // 1 字节对齐
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
__device__ __forceinline__ void scale_min8(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

__global__ void k_quant_q8(const float* x, int n, int T, int ldx, int8_t* q, float* d, float* s) {
    pdl_sync();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // 元素（每 warp 一块 32 个）
    const int t = blockIdx.y;
    if (i >= n) return;
    const float v = x[(size_t) t * ldx + i];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float dd = a / 127.f;
    const int qi = a == 0.f ? 0 : (int) roundf(v / dd);
    q[(size_t) t * n + i] = (int8_t) qi;
    int sq = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) { d[(size_t) t * (n / 32) + i / 32] = dd; s[(size_t) t * (n / 32) + i / 32] = dd * (float) sq; }
}

// 一行与 T 列激活的点积（本 lane 的部分和，累加到 acc[t]）
template <int T>
__device__ __forceinline__ void row_dot8(const uint8_t* row, WType ty, int n, const int8_t* xq, const float* xd,
                                         const float* xs, int lane, int part, int nparts, float* acc) {
    const int nb32 = n / 32;
    if (ty == WType::Q8_0) {
        // 每次迭代一个 warp 处理 4 个块：lane -> 块 l/8，块内第 (l%8) 个 4 字节
        const int sub = lane & 7;
        for (int it = part; it * 4 < nb32; it += nparts) {
            const int b = it * 4 + (lane >> 3);
            if (b >= nb32) break;
            const uint8_t* blk = row + (size_t) b * 34;
            const float dw = h2f8(*(const uint16_t*) blk);
            const int w = (int) ld_u32_2(blk + 2 + 4 * sub);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int a = ld_i32(xq + (size_t) t * n + b * 32 + 4 * sub);
                acc[t] += dw * xd[t * nb32 + b] * (float) __dp4a(w, a, 0);
            }
        }
    } else if (ty == WType::Q4_K || ty == WType::Q5_K) {
        const bool q5 = ty == WType::Q5_K;
        const int bsz = q5 ? 176 : 144;
        const int c = lane >> 3, sub = lane & 7;
        for (int sb = part; sb < n / 256; sb += nparts) {
            const uint8_t* b = row + (size_t) sb * bsz;
            const float d = h2f8(*(const uint16_t*) b), dmin = h2f8(*(const uint16_t*) (b + 2));
            int s1, m1, s2, m2; scale_min8(2 * c, b + 4, s1, m1); scale_min8(2 * c + 1, b + 4, s2, m2);
            const uint32_t q = *(const uint32_t*) (b + (q5 ? 48 : 16) + 4 * lane);
            int wl = (int) (q & 0x0F0F0F0F), wh = (int) ((q >> 4) & 0x0F0F0F0F);
            if (q5) {
                const uint32_t h = *(const uint32_t*) (b + 16 + 4 * sub);
                wl |= (int) (((h >> (2 * c)) & 0x01010101u) << 4);
                wh |= (int) (((h >> (2 * c + 1)) & 0x01010101u) << 4);
            }
            const int bl = sb * 8 + 2 * c, bh = bl + 1;   // q8_1 块号
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int8_t* xt = xq + (size_t) t * n + sb * 256 + c * 64 + 4 * sub;
                const int sl = __dp4a(wl, ld_i32(xt), 0), sh = __dp4a(wh, ld_i32(xt + 32), 0);
                float v = d * (float) s1 * xd[t * nb32 + bl] * (float) sl + d * (float) s2 * xd[t * nb32 + bh] * (float) sh;
                if (sub == 0) v -= dmin * (float) m1 * xs[t * nb32 + bl] + dmin * (float) m2 * xs[t * nb32 + bh];
                acc[t] += v;
            }
        }
    } else if (ty == WType::Q6_K) {
        // lane -> 半块 hn = l/16，组对 kp = (l/8)&1（kp 0: q1,q2；1: q3,q4），位置 p = 4*(l%8)
        const int hn = lane >> 4, kp = (lane >> 3) & 1, p = 4 * (lane & 7);
        for (int sb = part; sb < n / 256; sb += nparts) {
            const uint8_t* b = row + (size_t) sb * 210;
            const uint8_t* ql = b + hn * 64; const uint8_t* qh = b + 128 + hn * 32;
            const int8_t* sc = (const int8_t*) (b + 192) + hn * 8;
            const float d = h2f8((uint16_t) (b[208] | (b[209] << 8)));
            const uint32_t qhw = ld_u32_2(qh + p);   // 块起点总是 2 字节对齐
            uint32_t w0, w1; int g0, g1;
            if (kp == 0) {
                w0 = (ld_u32_2(ql + p) & 0x0F0F0F0F) | ((qhw & 0x03030303u) << 4);
                w1 = (ld_u32_2(ql + 32 + p) & 0x0F0F0F0F) | (((qhw >> 2) & 0x03030303u) << 4);
                g0 = 0; g1 = 1;
            } else {
                w0 = ((ld_u32_2(ql + p) >> 4) & 0x0F0F0F0F) | (((qhw >> 4) & 0x03030303u) << 4);
                w1 = ((ld_u32_2(ql + 32 + p) >> 4) & 0x0F0F0F0F) | (((qhw >> 6) & 0x03030303u) << 4);
                g0 = 2; g1 = 3;
            }
            const int is = p / 16;
            const float f0 = d * (float) sc[is + 2 * g0], f1 = d * (float) sc[is + 2 * g1];
            const int e0 = sb * 256 + hn * 128 + g0 * 32 + p, e1 = sb * 256 + hn * 128 + g1 * 32 + p;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int a0 = ld_i32(xq + (size_t) t * n + e0), a1 = ld_i32(xq + (size_t) t * n + e1);
                // (w - 32)·a = w·a - 32·Σa
                const int s0 = __dp4a((int) w0, a0, 0) - 32 * __dp4a(0x01010101, a0, 0);
                const int s1 = __dp4a((int) w1, a1, 0) - 32 * __dp4a(0x01010101, a1, 0);
                acc[t] += f0 * xd[t * nb32 + e0 / 32] * (float) s0 + f1 * xd[t * nb32 + e1 / 32] * (float) s1;
            }
        }
    }
}

constexpr int W8 = 8;   // 每块 warp 数

template <int T>
__global__ void __launch_bounds__(32 * W8) k_gemv8(const G8Job* jobs) {
    const G8Job& a = jobs[blockIdx.y];
    pdl_sync();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wpr = a.wpr, rpb = W8 / wpr;
    const int r = blockIdx.x * rpb + warp / wpr, part = warp % wpr;
    __shared__ float red[W8][8];
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    if (r < a.out) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : 0;
        const uint8_t* row = a.w + (size_t) mat * a.mat_bytes + (size_t) r * a.row_bytes;
        row_dot8<T>(row, a.type, a.in, a.xq, a.xd, a.xs, lane, part, wpr, acc);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[t] = v;
    }
    if (wpr > 1) {
        if (lane == 0) for (int t = 0; t < T; ++t) red[warp][t] = acc[t];
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < wpr; ++i) for (int t = 0; t < T; ++t) acc[t] += red[warp + i][t];   // 固定顺序
    }
    if (r >= a.out || lane != 0) return;
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        if (a.y_scale) v *= a.y_scale[t * a.y_scale_ld + a.y_scale_idx];
        float* y = a.y + (size_t) t * a.ldy + r;
        if (a.mode == 0) *y = v; else *y += v;
    }
}

}  // namespace

void quant_q8(const float* x, int n, int T, int ldx, int8_t* q, float* d, float* s, cudaStream_t st) {
    q4d_launch(k_quant_q8, dim3((n + 255) / 256, T), 256, 0, st, x, n, T, ldx, q, d, s);
}

void gemv8_batch(const G8Job* d_jobs, int n_jobs, int max_blocks, int T, cudaStream_t st) {
    const dim3 g(max_blocks, n_jobs);
    switch (T) {
    case 1: q4d_launch(k_gemv8<1>, g, 32 * W8, 0, st, d_jobs); break;
    case 2: q4d_launch(k_gemv8<2>, g, 32 * W8, 0, st, d_jobs); break;
    case 3: q4d_launch(k_gemv8<3>, g, 32 * W8, 0, st, d_jobs); break;
    case 4: q4d_launch(k_gemv8<4>, g, 32 * W8, 0, st, d_jobs); break;
    default: q4d_launch(k_gemv8<8>, g, 32 * W8, 0, st, d_jobs); break;
    }
}

}  // namespace q4d
