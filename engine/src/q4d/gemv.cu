#include <algorithm>
#include <cstdlib>
#include "launch.cuh"
#include "gemv.cuh"
#include "kernels.cuh"

namespace q4d {

constexpr int GEMV_WARPS = 8;

// 在等上游之前把本块要读的权重行预取进 L2（稠密矩阵；专家矩阵要等路由结果）
__device__ __forceinline__ void prefetch_rows(const GemvArgs& a) {
    if (a.mat_ids) return;
    const int wpr = gemv_wpr(a.w.in), rpb = GEMV_WARPS / wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int r0 = blockIdx.x * rpb;
    if (r0 >= nrows) return;
    const int nr = min(rpb, nrows - r0);
    const char* p = (const char*) (a.w.p + (size_t) a.mat * a.w.mat_bytes + (size_t) (a.r0 + r0) * a.w.row_bytes);
    const size_t bytes = (size_t) nr * a.w.row_bytes;
    for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += (size_t) blockDim.x * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
}

template <bool MR> __global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_kernel(GemvArgs a, size_t xs, size_t ys) {
    if constexpr (MR) { a.x += blockIdx.y * xs; a.y += blockIdx.y * ys; }   // 多行（M3 verify）：每行独立，结果与单行逐位相同
    prefetch_rows(a);
    pdl_sync();
    float sc4[HC];
    const float* scp = nullptr;
    if (a.xmode == XM_HCNORM) {
#pragma unroll
        for (int s = 0; s < HC; ++s) sc4[s] = hc_rms_scale(a.x3, s);
        scp = sc4;
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wpr = gemv_wpr(a.w.in), rpb = GEMV_WARPS / wpr;
    const int r = blockIdx.x * rpb + warp / wpr, part = warp % wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    __shared__ float red[GEMV_WARPS];
    float s = 0.f;
    if (r < nrows) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
        s = row_dot(row, a.w.type, a.w.in, a.x, lane, part, wpr, scp);
    }
    if (wpr > 1) {
        if (lane == 0) red[warp] = s;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < wpr; ++i) s += red[warp + i];
    }
    if (r >= nrows) return;
    if (lane == 0) {
        if (a.y_scale) s *= a.y_scale[a.y_scale_idx];
        if (a.mode == 0) a.y[r] = s; else a.y[r] += s;
    }
}

__global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_batch_kernel(const GemvArgs* jobs) {
    const GemvArgs& a = jobs[blockIdx.y];   // job 表是静态的，可在等待前读
    prefetch_rows(a);
    pdl_sync();
    float sc4[HC];
    const float* scp = nullptr;
    if (a.xmode == XM_HCNORM) {
#pragma unroll
        for (int s = 0; s < HC; ++s) sc4[s] = hc_rms_scale(a.x3, s);
        scp = sc4;
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wpr = gemv_wpr(a.w.in), rpb = GEMV_WARPS / wpr;
    const int r = blockIdx.x * rpb + warp / wpr, part = warp % wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    __shared__ float red[GEMV_WARPS];
    float s = 0.f;
    if (r < nrows) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
        s = row_dot(row, a.w.type, a.w.in, a.x, lane, part, wpr, scp);
    }
    if (wpr > 1) {
        if (lane == 0) red[warp] = s;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < wpr; ++i) s += red[warp + i];
    }
    if (r >= nrows) return;
    if (lane == 0) {
        if (a.y_scale) s *= a.y_scale[a.y_scale_idx];
        if (a.mode == 0) a.y[r] = s; else a.y[r] += s;
    }
}

// 原版标量访存，供非对齐权重回退及微基准对照。
template <bool MR> __global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_hc_split_legacy_kernel(GemvArgs a, float* P, size_t xs, size_t ps) {
    if constexpr (MR) { a.x += blockIdx.z * xs; P += blockIdx.z * ps; }   // 多行：blockIdx.z = 行
    prefetch_rows(a);
    pdl_sync();
    const int s = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    constexpr int WPR = 2, RPB = GEMV_WARPS / WPR;
    const int r = blockIdx.x * RPB + warp / WPR, part = warp % WPR;
    __shared__ float red[GEMV_WARPS];
    float acc = 0.f;
    if (r < a.w.out) {
        const uint8_t* row = a.w.p + (size_t) r * a.w.row_bytes + (size_t) s * (N_EMBD / 32) * 34;
        acc = row_dot(row, WType::Q8_0, N_EMBD, a.x + s * N_EMBD, lane, part, WPR);
    }
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (part != 0 || r >= a.w.out) return;
    if (lane == 0) P[s * a.w.out + r] = acc + red[warp + 1];
}

void gemv_hc_split_legacy(const GemvArgs& a, float* P, cudaStream_t st, int rows, size_t x_stride, size_t p_stride) {
    q4d_launch(rows > 1 ? gemv_hc_split_legacy_kernel<true> : gemv_hc_split_legacy_kernel<false>,
               dim3((a.w.out + 3) / 4, HC, rows), 32 * GEMV_WARPS, 0, st, a, P, x_stride, p_stride);
}

constexpr int HC_Q8_BLOCK_BYTES = 34;
constexpr int HC_ROUTE_BLOCKS = N_EMBD / 32;
constexpr int HC_ROUTE_BYTES = HC_ROUTE_BLOCKS * HC_Q8_BLOCK_BYTES;
static_assert(HC_ROUTE_BLOCKS % 2 == 0 && HC_ROUTE_BYTES % 16 == 0);

template <int T> constexpr int hc_split_rpb = T == 1 ? 4 : 2;

// 每个 warp 搬一路的 64 个 Q8_0 块，保留 GGUF 布局（包括交错的偶数、奇数块）。
__device__ __forceinline__ void hc_split_load(uint8_t* dst, const uint8_t* src, int lane) {
    constexpr int COPY_BYTES = 16;
    constexpr int WARP_BYTES = 32 * COPY_BYTES;
    const unsigned sm = (unsigned) __cvta_generic_to_shared(dst + lane * COPY_BYTES);
    src += lane * COPY_BYTES;
#pragma unroll
    for (int i = 0; i < HC_ROUTE_BYTES / WARP_BYTES; ++i) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(sm + i * WARP_BYTES), "l"(src + i * WARP_BYTES) : "memory");
    }
    constexpr int TAIL = HC_ROUTE_BYTES / WARP_BYTES * WARP_BYTES;
    if (lane < (HC_ROUTE_BYTES - TAIL) / COPY_BYTES) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(sm + TAIL), "l"(src + TAIL) : "memory");
    }
}

template <int T, bool ROW_PER_BLOCK_Z>
__global__ void __launch_bounds__(32 * hc_split_rpb<T> * T)
gemv_hc_split_kernel(WView w, const float* x, float* P, size_t xs, size_t ps) {
    constexpr int RPB = hc_split_rpb<T>;
    const int route = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = warp % RPB;
    const int r = blockIdx.x * RPB + row;
    __shared__ __align__(16) uint8_t tile[RPB][HC_ROUTE_BYTES];
    // 先搬不可变权重。各 warp 等自己的异步拷贝完成后，才能跨 warp 读 tile。
    if ((T == 1 || warp < RPB) && r < w.out) {
        const uint8_t* src = w.p + (size_t) r * w.row_bytes + route * HC_ROUTE_BYTES;
        hc_split_load(tile[row], src, lane);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (T == 1) __syncwarp();
    else __syncthreads();
    if (r >= w.out) return;

    // 各 token 行用独立的 warp 读同一个权重 tile。T=1 时没有行距计算。
    if constexpr (T > 1 || ROW_PER_BLOCK_Z) {
        const size_t t = ROW_PER_BLOCK_Z ? blockIdx.z : warp / RPB;
        x += t * xs;
        P += t * ps;
    }
    x += route * N_EMBD + lane;
    const uint8_t* weights = tile[row];
    // 同一个 lane 保留原来两个 warp 的独立累加链，最后仍按 part0 + part1 合并。
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 8
    for (int b = 0; b < HC_ROUTE_BLOCKS; b += 2) {
        const uint8_t* even = weights + b * HC_Q8_BLOCK_BYTES;
        const uint8_t* odd = even + HC_Q8_BLOCK_BYTES;
        acc0 += h2f(*(const uint16_t*) even) * (float) ((const int8_t*) (even + 2))[lane] * x[b * 32];
        acc1 += h2f(*(const uint16_t*) odd) * (float) ((const int8_t*) (odd + 2))[lane] * x[(b + 1) * 32];
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) P[route * w.out + r] = acc0 + acc1;
}

template <int T, bool ROW_PER_BLOCK_Z = false>
static void launch_hc_split(const GemvArgs& a, float* P, cudaStream_t st, size_t xs, size_t ps, int z = 1) {
    constexpr int RPB = hc_split_rpb<T>;
    q4d_launch(gemv_hc_split_kernel<T, ROW_PER_BLOCK_Z>, dim3((a.w.out + RPB - 1) / RPB, HC, z),
               32 * RPB * T, 0, st, a.w, a.x, P, xs, ps);
}

// Codex astra 版（attempt/hcsplit-astra）的共享权重多行 kernel：每块 2 个输出行，每个 token 一对 warp 共用 cp.async 搬入的权重。
// 在 5090 的 GPU 循环里 T=4 时比 sol 版快（验证 T=4 6996 对 7108 µs），T≤3 时 sol 版更快 -> 只用于 T=4。逐位与旧 kernel 相同。
namespace hca {
constexpr int TILE_ROWS = 2;
constexpr int ROUTE_BYTES = (N_EMBD / 32) * 34;
template <int T>
__global__ void __launch_bounds__(TILE_ROWS * 64 * T) split_kernel(GemvArgs a, float* P, size_t xs, size_t ps) {
    constexpr int THREADS_PER_ROW = T * 64;
    __shared__ __align__(16) uint8_t tile[TILE_ROWS][ROUTE_BYTES];
    __shared__ float odd[TILE_ROWS][T];
    const int local_row = threadIdx.x / THREADS_PER_ROW;
    const int u = threadIdx.x % THREADS_PER_ROW;
    const int row = blockIdx.x * TILE_ROWS + local_row;
    const int route = blockIdx.y;
    if (row < a.w.out) {
        const uint8_t* src = a.w.p + size_t(row) * a.w.row_bytes + route * ROUTE_BYTES;
        for (int i = u; i < ROUTE_BYTES / 16; i += THREADS_PER_ROW) {
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&tile[local_row][16 * i]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src + 16 * i) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int lane = u % 32, part = (u / 32) & 1, token = u / 64;
    const float* x = a.x + route * N_EMBD + token * xs;
    P += token * ps;
    float acc = 0.f;
    if (row < a.w.out) {
#pragma unroll 8
        for (int k = 0; k < N_EMBD / 64; ++k) {
            const int b = 2 * k + part;
            const uint8_t* blk = tile[local_row] + b * 34;
            acc += h2f(*reinterpret_cast<const uint16_t*>(blk)) * float(reinterpret_cast<const int8_t*>(blk + 2)[lane]) * x[b * 32 + lane];
        }
        acc = warp_sum(acc);
        if (part == 1 && lane == 0) odd[local_row][token] = acc;
    }
    __syncthreads();
    if (row < a.w.out && part == 0 && lane == 0) P[route * a.w.out + row] = acc + odd[local_row][token];
}
}  // namespace hca

#ifndef Q4D_HC_MR
#define Q4D_HC_MR 1   // 深验证 HC split 用转置多值归约（0 = 逐个 warp_sum）
#endif
// Deep verify (T = 5..16): 1 output row x 1 route per CTA, T warps share one cp.async weight tile.
// Preserves the exact lane assignment and even/odd accumulation of gemv_hc_split_kernel<1> -> bitwise identical.
__global__ void __launch_bounds__(512)
gemv_hc_split_shared(WView w, const float* x, float* P, size_t xs, size_t ps) {
    const int r = blockIdx.x, route = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ __align__(16) uint8_t tile[HC_ROUTE_BYTES];
    const uint8_t* src = w.p + (size_t) r * w.row_bytes + route * HC_ROUTE_BYTES;
    const unsigned dst = (unsigned) __cvta_generic_to_shared(tile);
    constexpr int CHUNKS = HC_ROUTE_BYTES / 16;   // 136
    for (int i = threadIdx.x; i < CHUNKS; i += blockDim.x) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const size_t t = (size_t) warp;
    x += t * xs + route * N_EMBD + lane;
    P += t * ps;
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 8
    for (int b = 0; b < HC_ROUTE_BLOCKS; b += 2) {
        const uint8_t* even = tile + b * HC_Q8_BLOCK_BYTES;
        const uint8_t* odd = even + HC_Q8_BLOCK_BYTES;
        acc0 += h2f(*(const uint16_t*) even) * (float) ((const int8_t*) (even + 2))[lane] * x[b * 32];
        acc1 += h2f(*(const uint16_t*) odd) * (float) ((const int8_t*) (odd + 2))[lane] * x[(b + 1) * 32];
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) P[route * w.out + r] = acc0 + acc1;
}

// Deep verify v2: R output rows x 1 route per CTA, T warps (one per token). Each warp loads its x pair once per block pair
// and reuses it for all R rows (x L2 traffic / R; v1 re-read x per output row and was L2-bound). Per row the even/odd
// accumulation, the h2f(d) * q * x expression and the warp_sum order are those of gemv_hc_split_kernel<1> -> bitwise identical.
template <int R>
__global__ void __launch_bounds__(512)
gemv_hc_split_rows(WView w, const float* x, float* P, size_t xs, size_t ps) {
    const int r0 = blockIdx.x * R, route = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ __align__(16) uint8_t tile[R][HC_ROUTE_BYTES];
    constexpr int CHUNKS = HC_ROUTE_BYTES / 16;   // 136
    for (int i = threadIdx.x; i < R * CHUNKS; i += blockDim.x) {
        const int rr = i / CHUNKS, c = i % CHUNKS;
        if (r0 + rr < w.out) {
            const uint8_t* src = w.p + (size_t) (r0 + rr) * w.row_bytes + route * HC_ROUTE_BYTES + c * 16;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(&tile[rr][c * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const size_t t = (size_t) warp;
    x += t * xs + route * N_EMBD + lane;
    P += t * ps;
    float acc0[R], acc1[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) acc0[rr] = acc1[rr] = 0.f;
#pragma unroll 4
    for (int b = 0; b < HC_ROUTE_BLOCKS; b += 2) {
        const float xe = x[b * 32], xo = x[(b + 1) * 32];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const uint8_t* even = tile[rr] + b * HC_Q8_BLOCK_BYTES;
            const uint8_t* odd = even + HC_Q8_BLOCK_BYTES;
            acc0[rr] += h2f(*(const uint16_t*) even) * (float) ((const int8_t*) (even + 2))[lane] * xe;
            acc1[rr] += h2f(*(const uint16_t*) odd) * (float) ((const int8_t*) (odd + 2))[lane] * xo;
        }
    }
    if constexpr (Q4D_HC_MR) {
        // 转置多值归约：值 2rr = acc0[rr]、2rr+1 = acc1[rr]（每个值的加法树与 warp_sum 相同）；a1 所在 lane = a0 的 lane ^ 16
        constexpr int N = multirow_n<2 * R>;
        float pv[N];
#pragma unroll
        for (int i = 0; i < N; ++i) pv[i] = i < 2 * R ? ((i & 1) ? acc1[i / 2] : acc0[i / 2]) : 0.f;
        const float a = warp_sum_multirow<N>(pv, lane);
        const float a1 = __shfl_xor_sync(0xffffffffu, a, 16);
        const int idx = multirow_index<N>(lane);
        if (idx >= 0 && idx < 2 * R && !(idx & 1) && r0 + idx / 2 < w.out) P[route * w.out + r0 + idx / 2] = a + a1;
        return;
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const float a0 = warp_sum(acc0[rr]), a1 = warp_sum(acc1[rr]);
        if (lane == 0 && r0 + rr < w.out) P[route * w.out + r0 + rr] = a0 + a1;
    }
}

// v3: like v2 but two warps per token, one per parity chain (even blocks -> acc0, odd -> acc1), combined as
// warp_sum(acc0) + warp_sum(acc1) exactly like gemv_hc_split_kernel<1>. Halves each warp's serial chain, doubles warps.
template <int R>
__global__ void __launch_bounds__(1024)
gemv_hc_split_rows2(WView w, const float* x, float* P, size_t xs, size_t ps) {
    const int r0 = blockIdx.x * R, route = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int token = warp >> 1, part = warp & 1;
    __shared__ __align__(16) uint8_t tile[R][HC_ROUTE_BYTES];
    __shared__ float odd[R][VMAX_DEEP + 3];
    constexpr int CHUNKS = HC_ROUTE_BYTES / 16;   // 136
    for (int i = threadIdx.x; i < R * CHUNKS; i += blockDim.x) {
        const int rr = i / CHUNKS, c = i % CHUNKS;
        if (r0 + rr < w.out) {
            const uint8_t* src = w.p + (size_t) (r0 + rr) * w.row_bytes + route * HC_ROUTE_BYTES + c * 16;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(&tile[rr][c * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    x += (size_t) token * xs + route * N_EMBD + lane;
    P += (size_t) token * ps;
    float acc[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) acc[rr] = 0.f;
#pragma unroll 8
    for (int b = part; b < HC_ROUTE_BLOCKS; b += 2) {
        const float xv = x[b * 32];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const uint8_t* blk = tile[rr] + b * HC_Q8_BLOCK_BYTES;
            acc[rr] += h2f(*(const uint16_t*) blk) * (float) ((const int8_t*) (blk + 2))[lane] * xv;
        }
    }
    if constexpr (Q4D_HC_MR && R >= 2) {
        constexpr int N = multirow_n<R>;
        float pv[N];
#pragma unroll
        for (int i = 0; i < N; ++i) pv[i] = i < R ? acc[i] : 0.f;
        const float a = warp_sum_multirow<N>(pv, lane);
        const int rr = multirow_index<N>(lane);
        const bool mine = rr >= 0 && rr < R;
        if (part == 1 && mine) odd[rr][token] = a;
        __syncthreads();
        if (part == 0 && mine && r0 + rr < w.out) P[route * w.out + r0 + rr] = a + odd[rr][token];
        return;
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        acc[rr] = warp_sum(acc[rr]);
        if (part == 1 && lane == 0) odd[rr][token] = acc[rr];
    }
    __syncthreads();
    if (part == 0 && lane == 0) {
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
            if (r0 + rr < w.out) P[route * w.out + r0 + rr] = acc[rr] + odd[rr][token];
    }
}

// Two warps per token pair. A warp owns one parity, reuses each dequantized
// weight twice and each x across R rows. Only a short window of x is live.
template <int R>
__global__ void __launch_bounds__(448, 2)
gemv_hc_split_deep2(WView w, const float* x, float* P, size_t xs, size_t ps, int n) {
    constexpr int PAIRS = (VMAX_DEEP + 1) / 2;
    static_assert(R == 4 || R == 8);
    __shared__ __align__(16) uint8_t tile[R][HC_ROUTE_BYTES];
    __shared__ float odd[PAIRS][2][R];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int pair = warp / 2, part = warp % 2, t = pair * 2;
    const int r0 = blockIdx.x * R, route = blockIdx.y;

    // At least 6 warps for R=4, 10 for R=8. The last inject tile has
    // only four rows: give unused slots a valid source and mask stores.
    if (warp < R) {
        const int r = r0 + warp < w.out ? r0 + warp : r0;
        hc_split_load(tile[warp], w.p + (size_t) r * w.row_bytes + route * HC_ROUTE_BYTES, lane);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_sync();

    const float* x0 = x + (size_t) t * xs + route * N_EMBD + part * 32 + lane;
    const bool two = t + 1 < n;
    const float* x1 = two ? x0 + xs : x0;
    // Keep 16 weight decodes (32 FMAs) between x refills in both shapes.
    // Issue the first x loads while the weight tile is in flight.
    constexpr int STEP = 16 / R;  // block pairs per window
    static_assert(HC_ROUTE_BLOCKS % (2 * STEP) == 0);
    float a[STEP], b[STEP];
#pragma unroll
    for (int i = 0; i < STEP; ++i) {
        a[i] = x0[i * 64];
        b[i] = two ? x1[i * 64] : 0.f;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float acc0[R] = {}, acc1[R] = {};  // tokens t and t+1, both on 'part'
#pragma unroll 1
    for (int k = 0; k < HC_ROUTE_BLOCKS; k += 2 * STEP) {
        const int next = k + 2 * STEP;
        float next0[STEP], next1[STEP];
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            const int off = (next + 2 * i) * 32;
            next0[i] = next < HC_ROUTE_BLOCKS ? x0[off] : 0.f;
            next1[i] = two && next < HC_ROUTE_BLOCKS ? x1[off] : 0.f;
        }
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            const int block = k + 2 * i + part;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = tile[r] + block * HC_Q8_BLOCK_BYTES;
                const float wv = h2f(*(const uint16_t*) blk) * (float) ((const int8_t*) (blk + 2))[lane];
                acc0[r] += wv * a[i];
                acc1[r] += wv * b[i];
            }
            a[i] = next0[i];
            b[i] = next1[i];
        }
    }
    const float sum0 = warp_sum_multirow<R>(acc0, lane);
    const float sum1 = warp_sum_multirow<R>(acc1, lane);
    const int r = __brev((unsigned) lane) >> 27;  // inverse multirow_lane
    if (part && r < R) {
        odd[pair][0][r] = sum0;
        odd[pair][1][r] = sum1;
    }
    __syncthreads();
    if (!part && r < R && r0 + r < w.out) {
        float* out = P + (size_t) t * ps + route * w.out + r0 + r;
        out[0] = sum0 + odd[pair][0][r];
        if (two) out[ps] = sum1 + odd[pair][1][r];
    }
}

void gemv_hc_split(const GemvArgs& a, float* P, cudaStream_t st, int rows, size_t x_stride, size_t p_stride) {
    if ((reinterpret_cast<uintptr_t>(a.w.p) | a.w.row_bytes) & 15) {
        return gemv_hc_split_legacy(a, P, st, rows, x_stride, p_stride);
    }
    switch (rows) {
    case 1: return launch_hc_split<1>(a, P, st, x_stride, p_stride);
    case 2: return launch_hc_split<2>(a, P, st, x_stride, p_stride);
    case 3: return launch_hc_split<3>(a, P, st, x_stride, p_stride);
    case 4: {   // T=4 的共享权重版在 5090 上反而慢（7.3 对 6.7 µs），默认另选；Q4D_HCS4=3 astra 共享版（默认）、1 sol 共享版、2 逐行 T=1 版、0 旧 kernel
        static const int m = [] { const char* e = std::getenv("Q4D_HCS4"); return e ? std::atoi(e) : 3; }();
        if (m == 3) {   // astra 版（默认）
            q4d_launch(hca::split_kernel<4>, dim3((a.w.out + hca::TILE_ROWS - 1) / hca::TILE_ROWS, HC), hca::TILE_ROWS * 4 * 64, 0, st,
                       a, P, x_stride, p_stride);
            return;
        }
        if (m == 1) return launch_hc_split<4>(a, P, st, x_stride, p_stride);
        if (m == 2) return launch_hc_split<1, true>(a, P, st, x_stride, p_stride, rows);
        return gemv_hc_split_legacy(a, P, st, rows, x_stride, p_stride);
    }
    default:
        if (!deep_chunk_old() && rows >= 5 && rows <= 16) {
            // 显式 Q4D_HCS_R 仍选择原 kernel：0 = v1，x = 单 warp/token，1x = 双 warp/token，每 CTA x 行。
            static const int Renv = [] { const char* e = std::getenv("Q4D_HCS_R"); return e ? std::atoi(e) : -1; }();
            if (Renv < 0 && rows >= 7 && rows <= VMAX_DEEP && hc_deep2_enabled()) {   // 12-12 组合：T = 5..6 用多值归约后的旧 kernel
                const int threads = 64 * ((rows + 1) / 2);
                if (rows <= 8)
                    q4d_launch(gemv_hc_split_deep2<4>, dim3((a.w.out + 3) / 4, HC), threads, 0, st,
                               a.w, a.x, P, x_stride, p_stride, rows);
                else
                    q4d_launch(gemv_hc_split_deep2<8>, dim3((a.w.out + 7) / 8, HC), threads, 0, st,
                               a.w, a.x, P, x_stride, p_stride, rows);
                return;
            }
            const int R = Renv >= 0 ? Renv : (rows <= 5 ? 12 : rows <= 8 ? 14 : 2);   // 12-12 多值归约后重扫：T=6..8 用 14
            switch (R) {
            case 11: q4d_launch(gemv_hc_split_rows2<1>, dim3(a.w.out, HC), 64 * rows, 0, st, a.w, a.x, P, x_stride, p_stride); return;
            case 12: q4d_launch(gemv_hc_split_rows2<2>, dim3((a.w.out + 1) / 2, HC), 64 * rows, 0, st, a.w, a.x, P, x_stride, p_stride); return;
            case 14: q4d_launch(gemv_hc_split_rows2<4>, dim3((a.w.out + 3) / 4, HC), 64 * rows, 0, st, a.w, a.x, P, x_stride, p_stride); return;
            case 2: q4d_launch(gemv_hc_split_rows<2>, dim3((a.w.out + 1) / 2, HC), 32 * rows, 0, st, a.w, a.x, P, x_stride, p_stride); return;
            case 4: q4d_launch(gemv_hc_split_rows<4>, dim3((a.w.out + 3) / 4, HC), 32 * rows, 0, st, a.w, a.x, P, x_stride, p_stride); return;
            case 8: q4d_launch(gemv_hc_split_rows<8>, dim3((a.w.out + 7) / 8, HC), 32 * rows, 0, st, a.w, a.x, P, x_stride, p_stride); return;
            default: break;
            }
            q4d_launch(gemv_hc_split_shared, dim3(a.w.out, HC), 32 * rows, 0, st, a.w, a.x, P, x_stride, p_stride);
            return;
        }
        return launch_hc_split<1, true>(a, P, st, x_stride, p_stride, rows);
    }
}

void gemv_batch(const GemvArgs* d_jobs, int n_jobs, int max_blocks, cudaStream_t st, int smem_floats) {
    dim3 grid(max_blocks, n_jobs);
    (void) smem_floats;
    q4d_launch(gemv_batch_kernel, grid, 32 * GEMV_WARPS, 0, st, d_jobs);
}

__global__ void k_xform(GemvArgs a, float* out) {
    pdl_sync();
    const int n = a.w.in;
    __shared__ float sc[HC];
    if (threadIdx.x < HC) sc[threadIdx.x] = hc_rms_scale(a.x3, threadIdx.x);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = a.x[i] * sc[i / N_EMBD];
}
static void xform_x(const GemvArgs& a, float* out, cudaStream_t st) { q4d_launch(k_xform, 1, 1024, 0, st, a, out); }

static bool g_emulate_q8 = false;
static float* g_qdq = nullptr;
void gemv_set_emulate_q8(bool on) {
    g_emulate_q8 = on;
    if (on && !g_qdq) Q4D_CK(cudaMalloc(&g_qdq, 32768 * sizeof(float)));
}

bool gemv_emulate_q8() { return g_emulate_q8; }

void gemv(const GemvArgs& a0, cudaStream_t st) {
    GemvArgs a = a0;
    const bool quant = a.w.type == WType::Q8_0 || a.w.type == WType::Q4_K || a.w.type == WType::Q5_K || a.w.type == WType::Q6_K;
    if (g_emulate_q8 && quant) {
        if (a.xmode != XM_PLAIN) {   // 先把变换后的 x 物化，再量化
            xform_x(a, g_qdq + 8192, st);
            a.x = g_qdq + 8192; a.xmode = XM_PLAIN;
        }
        q8_qdq(a.x, g_qdq, a.w.in, st); a.x = g_qdq;
    }
    q4d_launch(gemv_kernel<false>, gemv_blocks(a), 32 * GEMV_WARPS, 0, st, a, (size_t) 0, (size_t) 0);
}

void gemv_rows(const GemvArgs& a, int rows, size_t x_stride, size_t y_stride, cudaStream_t st) {
    q4d_launch(gemv_kernel<true>, dim3(gemv_blocks(a), rows), 32 * GEMV_WARPS, 0, st, a, x_stride, y_stride);
}

namespace {

constexpr unsigned FULL_WARP = 0xffffffffu;

__global__ void k_quantize_q8_1(const float* x, Q8_1Block* qx, int blocks) {
    pdl_sync();
    const int b = blockIdx.x * GEMV_WARPS + threadIdx.x / 32;
    if (b >= blocks) return;
    const int lane = threadIdx.x % 32;
    const size_t i = (size_t) blockIdx.y * blocks + b;
    const float v = x[i * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(FULL_WARP, amax, o));
    const float d = __fdiv_rn(amax, 127.f);
    const int q = d == 0.f ? 0 : (int) roundf(__fdiv_rn(v, d));

    Q8_1Block& out = qx[i];
    reinterpret_cast<unsigned char*>(out.qs)[lane] = (unsigned char) q;
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(FULL_WARP, sum, o);
    if (lane == 0) {
        out.d = d;
        out.s = d * sum;
    }
}

__host__ __device__ int gemv2_wpr(WType type, int in) {
    switch (type) {
    case WType::Q4_K:
    case WType::Q5_K:
    case WType::Q6_K: return gemv_wpr(in / 2);
    default: return gemv_wpr(in);
    }
}

// 每个 warp 处理几行（只对 wpr == 1 的 Q4_K/Q5_K：专家 gate/up in=2048、down in=512）。
// 多行时每个超块迭代同时发出 R 行的读，提高在途字节；每行内累加顺序与单行完全相同 -> 结果逐位不变。
__host__ __device__ int gemv2_rpw(WType type, int in) {
#ifndef Q4D_RPW
#define Q4D_RPW 4   // 专家形状每 warp 逐行循环 4 行（in=2048 时 2 行），摊薄序言；结果与单行逐位相同
#endif
    if (Q4D_RPW > 1 && (type == WType::Q4_K || type == WType::Q5_K) && gemv2_wpr(type, in) == 1) return in <= 512 ? Q4D_RPW : (Q4D_RPW > 2 ? 2 : Q4D_RPW);
    return 1;
}

// Q8_0 和 Q6_K 的 GGUF 块仅保证 2B 对齐。两次 16 位读，不跨块。
__device__ __forceinline__ uint32_t load_word_u16(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}

template <int T, bool HCNORM>
__device__ __forceinline__ void dp_q8_0(const uint8_t* row, const Q8_1Block* x, int nx,
                                       int lane, int part, int wpr, const float* hc, float (&sum)[T]) {
    // 每 8 lane 读一个 34B 块，每 lane 做连续 4 个元素。
    for (int b = 4 * part + lane / 8; b < nx; b += 4 * wpr) {
        const uint8_t* blk = row + b * 34;
        const float d = h2f(*(const uint16_t*) blk);
        const int w = (int) load_word_u16(blk + 2 + 4 * (lane & 7));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block& a = x[t * nx + b];
            float dw = d;
            if constexpr (HCNORM) dw *= hc[t * HC + b / (N_EMBD / 32)];
            sum[t] = __fmaf_rn(dw * a.d, (float) __dp4a(w, a.qs[lane & 7], 0), sum[t]);
        }
    }
}

// 相邻两个子块的 scale/min 各占一个字节，按对解包；共享内存只需读 2 或 3 个半字。
__device__ __forceinline__ void expert_scale_pair(int group, const uint8_t* sc, int& s0, int& m0, int& s1, int& m1) {
    const uint16_t* pair = reinterpret_cast<const uint16_t*>(sc + (group & 2));
    unsigned s = pair[0], m = pair[2];
    if (group < 4) {
        s &= 0x3f3f; m &= 0x3f3f;
    } else {
        const unsigned hi = pair[4];
        s = ((s >> 2) & 0x3030) | (hi & 0x0f0f);
        m = ((m >> 2) & 0x3030) | ((hi >> 4) & 0x0f0f);
    }
    s0 = s & 255; s1 = s >> 8;
    m0 = m & 255; m1 = m >> 8;
}

template <int T, bool Q5, bool PAIRED = false>
__device__ __forceinline__ void dp_q45_K(const uint8_t* row, const Q8_1Block* x, int nx,
                                        int lane, int part, int wpr, float (&sum)[T]) {
    // lane 的 4 个量化字节分别覆盖同一 64 元素组的低/高半部。
    const int group = 2 * (lane / 8), word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    for (int b = part; b < nx / 8; b += wpr) {
        const uint8_t* blk = row + b * (Q5 ? 176 : 144);
        const float d = h2f(*(const uint16_t*) blk);
        // 每个子块的 min 修正均分给负责它的 8 个 lane。
        const float dm = h2f(*(const uint16_t*) (blk + 2)) * 0.125f;
        int s0, m0, s1, m1;
        if constexpr (PAIRED) expert_scale_pair(group, blk + 4, s0, m0, s1, m1);
        else {
            scale_min_k4(group, blk + 4, s0, m0);
            scale_min_k4(group + 1, blk + 4, s1, m1);
        }
        const uint32_t q = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
        uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
        if constexpr (Q5) {
            const uint32_t h = ((const uint32_t*) (blk + 16))[word];
            // 移到对应字节的 bit 4，再去掉其他位。
            const uint32_t hi = (h >> group) << 4;
            w0 |= hi & HI1;
            w1 |= (hi >> 1) & HI1;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            const int i0 = s0 * __dp4a((int) w0, a[0].qs[word], 0);
            const int i1 = s1 * __dp4a((int) w1, a[1].qs[word], 0);
            const float dot = __fmaf_rn(a[1].d, (float) i1, a[0].d * i0);
            const float mins = __fmaf_rn(a[1].s, (float) m1, a[0].s * m0);
            sum[t] += __fmaf_rn(-dm, mins, d * dot);
        }
    }
}

// R 行版 dp_q45_K（part = 0, wpr = 1）：外层超块、内层行，读彼此独立；sum[rr][t] 的累加顺序与单行版一致。
template <int T, bool Q5, int R>
__device__ __forceinline__ void dp_q45_K_rows(const uint8_t* const (&rows)[R], const Q8_1Block* x, int nx, int lane,
                                             float (&sum)[R][T]) {
    const int group = 2 * (lane / 8), word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    constexpr int BB = Q5 ? 176 : 144;
#pragma unroll 2
    for (int b = 0; b < nx / 8; ++b) {
        uint32_t qv[R], hv[R]; uint16_t dv[R], mv[R]; uint32_t sc0[R], sc1[R], sc2[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {   // 先把 R 行的原始字节全部读进寄存器
            const uint8_t* blk = rows[rr] + b * BB;
            const uint4 hdr = *(const uint4*) blk;   // d, dmin, scales[12]（块 16B 对齐）
            dv[rr] = (uint16_t) (hdr.x & 0xffff); mv[rr] = (uint16_t) (hdr.x >> 16);
            sc0[rr] = hdr.y; sc1[rr] = hdr.z; sc2[rr] = hdr.w;
            qv[rr] = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
            if constexpr (Q5) hv[rr] = ((const uint32_t*) (blk + 16))[word];
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            uint8_t sc[12];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = (uint8_t) (sc0[rr] >> (8 * i)); sc[4 + i] = (uint8_t) (sc1[rr] >> (8 * i)); sc[8 + i] = (uint8_t) (sc2[rr] >> (8 * i));
            }
            const float d = h2f(dv[rr]);
            const float dm = h2f(mv[rr]) * 0.125f;
            int s0, m0, s1, m1;
            scale_min_k4(group, sc, s0, m0);
            scale_min_k4(group + 1, sc, s1, m1);
            const uint32_t q = qv[rr];
            uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
            if constexpr (Q5) {
                const uint32_t hi = (hv[rr] >> group) << 4;
                w0 |= hi & HI1;
                w1 |= (hi >> 1) & HI1;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const Q8_1Block* a = x + t * nx + b * 8 + group;
                const int i0 = s0 * __dp4a((int) w0, a[0].qs[word], 0);
                const int i1 = s1 * __dp4a((int) w1, a[1].qs[word], 0);
                const float dot = __fmaf_rn(a[1].d, (float) i1, a[0].d * i0);
                const float mins = __fmaf_rn(a[1].s, (float) m1, a[0].s * m0);
                sum[rr][t] += __fmaf_rn(-dm, mins, d * dot);
            }
        }
    }
}

// 多行 K-quant job：本 warp 负责 rbase..rbase+R-1 行，自己做归约与写出（与单行版尾部相同的运算）
template <int T, bool Q5, int R>
__device__ __forceinline__ void kq_rows(const Gemv2Args& j, int rbase, int nrows, int lane) {
    const GemvArgs& a = j.a;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
    const uint8_t* rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) rows[rr] = base + (size_t) (rbase + rr < nrows ? rbase + rr : rbase) * a.w.row_bytes;
    float sum[R][T] = {};
    dp_q45_K_rows<T, Q5, R>(rows, j.qx, a.w.in / 32, lane, sum);
    const size_t stride = j.y_stride ? j.y_stride : nrows;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = warp_sum(sum[rr][t]);
            if (lane != 0 || rbase + rr >= nrows) continue;
            if (a.y_scale) s = __fmul_rn(s, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[t * stride + rbase + rr];
            if (a.mode == 0) y = s; else y += s;
        }
    }
}

// 超块在外、行在内（ncu：停顿主因是 L1TEX 读等待，激活每行重读、超块头 3–4 次标量读）：
// 本 lane 的激活每个超块只读一次进寄存器，在 R 行间复用；超块头一次 16B 读。每行累加顺序与 dp_q45_K 相同 -> 逐位一致。
template <int T, bool Q5, int R>
__device__ __forceinline__ void kq_bouter(const Gemv2Args& j, int rbase, int nr, int lane) {
    const GemvArgs& a = j.a;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
    const int nx = a.w.in / 32, nsb = nx / 8;
    const int group = 2 * (lane / 8), word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    constexpr int BB = Q5 ? 176 : 144;
    const int nrow = min(R, nr - rbase);
    const uint8_t* rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) rows[rr] = base + (size_t) (rbase + min(rr, nrow - 1)) * a.w.row_bytes;
#ifdef Q4D_KQ_PREFETCH   // 实测更慢（22 -> 25 µs），默认关
    {   // ncu：DRAM 只用了 ~27%，停顿在等权重读（每轮只在途一个超块）。先把本 warp 的 R 行整段预取进 L2（不占寄存器）
        const char* p0 = (const char*) rows[0];
        const int lines = (int) ((size_t) nrow * a.w.row_bytes + 127) / 128;
        for (int i = lane; i < lines; i += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + (size_t) i * 128));
    }
#endif
    float sum[R][T] = {};
#pragma unroll 1
    for (int b = 0; b < nsb; ++b) {
        int xq0[T], xq1[T]; float xd0[T], xd1[T], xs0[T], xs1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* x = j.qx + t * nx + b * 8 + group;
            xq0[t] = x[0].qs[word]; xq1[t] = x[1].qs[word];
            xd0[t] = x[0].d; xd1[t] = x[1].d; xs0[t] = x[0].s; xs1[t] = x[1].s;
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const uint8_t* blk = rows[rr] + b * BB;
            const uint4 hdr = *(const uint4*) blk;
            const uint32_t q = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
            uint32_t hq = 0;
            if constexpr (Q5) hq = ((const uint32_t*) (blk + 16))[word];
            uint8_t sc[12];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = (uint8_t) (hdr.y >> (8 * i)); sc[4 + i] = (uint8_t) (hdr.z >> (8 * i)); sc[8 + i] = (uint8_t) (hdr.w >> (8 * i));
            }
            const float d = h2f((uint16_t) (hdr.x & 0xffff));
            const float dm = h2f((uint16_t) (hdr.x >> 16)) * 0.125f;
            int s0, m0, s1, m1;
            scale_min_k4(group, sc, s0, m0);
            scale_min_k4(group + 1, sc, s1, m1);
            uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
            if constexpr (Q5) {
                const uint32_t hi = (hq >> group) << 4;
                w0 |= hi & HI1;
                w1 |= (hi >> 1) & HI1;
            }
#ifdef Q4D_KQ_LOADONLY   // 上界实验：只读不算
            sum[rr][0] += __int_as_float((int) (q ^ hq ^ hdr.x ^ hdr.y)) * 1e-30f;
            (void) w0; (void) w1; (void) s0; (void) s1; (void) m0; (void) m1; (void) d; (void) dm;
#else
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int i0 = s0 * __dp4a((int) w0, xq0[t], 0);
                const int i1 = s1 * __dp4a((int) w1, xq1[t], 0);
                const float dot = __fmaf_rn(xd1[t], (float) i1, xd0[t] * i0);
                const float mins = __fmaf_rn(xs1[t], (float) m1, xs0[t] * m0);
                sum[rr][t] += __fmaf_rn(-dm, mins, d * dot);
            }
#endif
        }
    }
    const size_t stride = j.y_stride ? j.y_stride : nr;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = warp_sum(sum[rr][t]);
            if (lane != 0 || rr >= nrow) continue;
            if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[t * stride + rbase + rr];
            if (a.mode == 0) y = v; else y += v;
        }
    }
}

template <int T>
__device__ __forceinline__ void dp_q6_K(const uint8_t* row, const Q8_1Block* x, int nx,
                                       int lane, int part, int wpr, float (&sum)[T]) {
    // 每 warp 一个 256 元素超块。每 lane 读 4 个 ql 字节，算 4 低 + 4 高。
    const int word = lane & 7, half = lane / 16, pair = (lane / 8) & 1;
    const int group = 4 * half + pair;
    const int scale = 8 * half + 2 * pair + word / 4;  // 每 16 元素一个有符号 scale
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    for (int b = part; b < nx / 8; b += wpr) {
        const uint8_t* blk = row + b * 210;
        const uint32_t ql = load_word_u16(blk + 4 * lane);
        const uint32_t qh = load_word_u16(blk + 128 + half * 32 + 4 * word) >> (2 * pair);
        const int w0 = (int) __vsub4((ql & LO4) | ((qh << 4) & HI2), 0x20202020u);
        const int w1 = (int) __vsub4(((ql >> 4) & LO4) | (qh & HI2), 0x20202020u);
        const int8_t* sc = (const int8_t*) (blk + 192);
        const int s0 = sc[scale], s1 = sc[scale + 4];
        const float d = h2f(*(const uint16_t*) (blk + 208));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            const int i0 = s0 * __dp4a(w0, a[0].qs[word], 0);
            const int i1 = s1 * __dp4a(w1, a[2].qs[word], 0);
            const float dot = __fmaf_rn(a[2].d, (float) i1, a[0].d * i0);
            sum[t] = __fmaf_rn(d, dot, sum[t]);
        }
    }
}

#ifndef Q4D_GEMV2_MINB
#define Q4D_GEMV2_MINB 8   // 压寄存器提高驻留 warp 数（sm_120 上实测 56–64 寄存器）；实测比不加快 2–4%
#endif
#ifndef Q4D_GEMV2_MR
#define Q4D_GEMV2_MR 1   // k_gemv2 的 T ≥ 2 用转置多行归约（-DQ4D_GEMV2_MR=0 关闭）
#endif
#ifndef Q4D_GEMV2_MINB_DEEP
#define Q4D_GEMV2_MINB_DEEP 3   // T ≥ 9：4 块 / SM 时寄存器上限 64 会溢出 32–64 B，改 3 块（约 85 寄存器）
#endif
template <int T>
__global__ void __launch_bounds__(32 * GEMV_WARPS, T <= 8 ? Q4D_GEMV2_MINB : Q4D_GEMV2_MINB_DEEP) k_gemv2(const __grid_constant__ Gemv2Args single,
                                                         const Gemv2Args* jobs, int n_jobs) {
    int block = blockIdx.x;
    int job = 0;
    // 用 job 的块前缀定位 CTA，大小相差很大时也没有空网格。
    // job 不多时先并行把各 job 的 block0 读进 smem 再二分，避免一串相互依赖的全局读。
    constexpr int SJ = 128;
    __shared__ int sb0[SJ];
    if (jobs && n_jobs <= SJ) {
        for (int i = threadIdx.x; i < n_jobs; i += blockDim.x) sb0[i] = jobs[i].block0;
        __syncthreads();
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if (sb0[mid] <= block) job = mid;
            else end = mid;
        }
    } else {
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if (jobs[mid].block0 <= block) job = mid;
            else end = mid;
        }
    }
    const Gemv2Args& j = jobs ? jobs[job] : single;
    if (jobs) block -= j.block0;
    const GemvArgs& a = j.a;
    // PDL：job 表与稠密权重是静态的，等上游之前先把本块要读的权重行预取进 L2；mat_ids / qx / y / y_scale 都在 wait 之后读
    if (!a.mat_ids) {
        const int wpr0 = gemv2_wpr(a.w.type, a.w.in), rpw0 = gemv2_rpw(a.w.type, a.w.in);
        const int rows_pb = GEMV_WARPS / wpr0 * rpw0;
        const int nr0 = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        const int r0 = block * rows_pb;
        if (r0 < nr0) {
            const int n = min(rows_pb, nr0 - r0);
            const char* p = (const char*) (a.w.p + (size_t) a.mat * a.w.mat_bytes + (size_t) (a.r0 + r0) * a.w.row_bytes);
            const size_t bytes = (size_t) n * a.w.row_bytes;
            for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += (size_t) blockDim.x * 128)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
        }
    }
    pdl_sync();
    if (j.skip_neg && a.mat_ids[a.mat_slot] < 0) return;   // 未用的专家槽（M3 并集表），整块退出
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wpr = gemv2_wpr(a.w.type, a.w.in), rpb = GEMV_WARPS / wpr;
#if Q4D_RPW > 1
    if (const int R = gemv2_rpw(a.w.type, a.w.in); R > 1) {   // 多行 K-quant（wpr == 1）
        const int nr = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        const int rbase = (block * GEMV_WARPS + warp) * R;
        if (rbase >= nr) return;
        const bool q5 = a.w.type == WType::Q5_K;
#ifdef Q4D_KQ_BOUTER   // 超块在外版：逐位相同但实测不更快（ncu 分析见 docs/attempts/expert-gemv-ncu.md），默认不用
        if (R == 4) { if (q5) kq_bouter<T, true, 4>(j, rbase, nr, lane); else kq_bouter<T, false, 4>(j, rbase, nr, lane); }
        else { if (q5) kq_bouter<T, true, 2>(j, rbase, nr, lane); else kq_bouter<T, false, 2>(j, rbase, nr, lane); }
#elif defined(Q4D_RPW_UNROLL)
        if (R == 4) { if (q5) kq_rows<T, true, 4>(j, rbase, nr, lane); else kq_rows<T, false, 4>(j, rbase, nr, lane); }
        else { if (q5) kq_rows<T, true, 2>(j, rbase, nr, lane); else kq_rows<T, false, 2>(j, rbase, nr, lane); }
#else
        // 逐行循环（不展开）：寄存器与单行版相同，序言（定位 job、读 mat_ids）摊到 R 行上
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
        const size_t stride = j.y_stride ? j.y_stride : nr;
        const int nx = a.w.in / 32;
#pragma unroll 1
        for (int rr = 0; rr < R && rbase + rr < nr; ++rr) {
            float sum[T] = {};
            const uint8_t* row = base + (size_t) (rbase + rr) * a.w.row_bytes;
            if (q5) dp_q45_K<T, true>(row, j.qx, nx, lane, 0, 1, sum);
            else dp_q45_K<T, false>(row, j.qx, nx, lane, 0, 1, sum);
            if constexpr (T >= 2 && Q4D_GEMV2_MR) {   // 转置多行归约（逐位相同，shuffle 数约 1/4）
                constexpr int N = multirow_n<T>;
                float pv[N];
#pragma unroll
                for (int t = 0; t < N; ++t) pv[t] = t < T ? sum[t] : 0.f;
                float v = warp_sum_multirow<N>(pv, lane);
                const int t = multirow_index<N>(lane);
                if (t >= 0 && t < T) {
                    if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                    float& y = a.y[t * stride + rbase + rr];
                    if (a.mode == 0) y = v; else y += v;
                }
                continue;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = warp_sum(sum[t]);
                if (lane != 0) continue;
                if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                float& y = a.y[t * stride + rbase + rr];
                if (a.mode == 0) y = v; else y += v;
            }
        }
#endif
        return;
    }
#endif
    const int r = block * rpb + warp / wpr, part = warp % wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int nx = a.w.in / 32;
    __shared__ float red[T][GEMV_WARPS], hc[T * HC];

    const bool hcnorm = a.w.type == WType::Q8_0 && a.xmode == XM_HCNORM;
    if (hcnorm) {
        if (threadIdx.x < T * HC) {
            const int t = threadIdx.x / HC, route = threadIdx.x % HC;
            hc[threadIdx.x] = hc_rms_scale(a.x3 + t * j.x3_stride, route);
        }
        __syncthreads();
    }

    float sum[T] = {};
    if (r < nrows) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
        switch (a.w.type) {
        case WType::Q8_0:
            if (hcnorm) dp_q8_0<T, true>(row, j.qx, nx, lane, part, wpr, hc, sum);
            else dp_q8_0<T, false>(row, j.qx, nx, lane, part, wpr, hc, sum);
            break;
        case WType::Q4_K: dp_q45_K<T, false>(row, j.qx, nx, lane, part, wpr, sum); break;
        case WType::Q5_K: dp_q45_K<T, true>(row, j.qx, nx, lane, part, wpr, sum); break;
        case WType::Q6_K: dp_q6_K(row, j.qx, nx, lane, part, wpr, sum); break;
        default:
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = row_dot_float(row, a.w.type, a.w.in, a.x + (size_t) t * a.w.in, lane, part, wpr);
            }
            break;
        }
        // T 只控制列循环，列内的 block 划分和 FP32 归约顺序固定。
        if constexpr (!(T >= 2 && Q4D_GEMV2_MR)) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = warp_sum(sum[t]);
            }
        }
    }
    if constexpr (T >= 2 && Q4D_GEMV2_MR) {
        // 转置多行归约：第 t 行的和落在 lane multirow_lane(t)，归约树与 warp_sum 相同
        constexpr int N = multirow_n<T>;
        float v = 0.f;
        if (r < nrows) {
            float pv[N];
#pragma unroll
            for (int t = 0; t < N; ++t) pv[t] = t < T ? sum[t] : 0.f;
            v = warp_sum_multirow<N>(pv, lane);
        }
        const int mt = multirow_index<N>(lane);
        const bool mine = mt >= 0 && mt < T;
        if (wpr > 1) {
            if (mine) red[mt][warp] = v;
            __syncthreads();
        }
        if (r >= nrows || part != 0 || !mine) return;
        const size_t stride = j.y_stride ? j.y_stride : nrows;
        float s = v;
        for (int p = 1; p < wpr; ++p) s += red[mt][warp + p];
        if (a.y_scale) s = __fmul_rn(s, a.y_scale[mt * j.y_scale_stride + a.y_scale_idx]);
        float& y = a.y[mt * stride + r];
        if (a.mode == 0) y = s; else y += s;
        return;
    }
    if (wpr > 1) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) red[t][warp] = sum[t];
        }
        __syncthreads();
    }
    if (r >= nrows || lane != 0 || part != 0) return;
    const size_t stride = j.y_stride ? j.y_stride : nrows;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = sum[t];
        for (int p = 1; p < wpr; ++p) s += red[t][warp + p];
        if (a.y_scale) s = __fmul_rn(s, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
        float& y = a.y[t * stride + r];
        if (a.mode == 0) y = s; else y += s;
    }
}

// Deep verify attention projections only. The small, immutable batch travels
// in the graph node's kernel parameters. No device-side job-table search or
// change to the block prefixes used by k_gemv2 / the expert kernels.
constexpr int DENSE_WARPS = 4;
struct DenseJob {
    const uint8_t* w;
    float* y;
    size_t stride;
    WType type;
    int block0, rows, bytes;
};
struct DenseBatch {
    const Q8_1Block* qx;
    const float* x;
    DenseJob jobs[5];
    int count;
};

template <int T, int R, int WPR>
__device__ __forceinline__ void dense_store(float (&sum)[R][T], float* red, float* y, size_t stride) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    constexpr int N = multirow_n<T>, ROWS = R * DENSE_WARPS / WPR;
    // Invert multirow_lane. Any unused lane has a reversed index >= N.
    const int mt = __brev((unsigned) lane) >> 27;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v[N];
#pragma unroll
        for (int t = 0; t < N; ++t) v[t] = t < T ? sum[r][t] : 0.f;
        const float s = warp_sum_multirow<N>(v, lane);
        if (mt < T) {
            if constexpr (WPR == 1) y[mt * stride + warp * R + r] = s;
            else red[((warp % WPR) * ROWS + (warp / WPR) * R + r) * T + mt] = s;
        }
    }
    if constexpr (WPR > 1) {
        static_assert(ROWS * T <= 32 * DENSE_WARPS);
        __syncthreads();
        const int i = threadIdx.x;
        if (i < ROWS * T) {
            float s = red[i];
#pragma unroll
            for (int p = 1; p < WPR; ++p) s += red[p * ROWS * T + i];
            y[(i % T) * stride + i / T] = s;
        }
    }
}

// Same four blocks per warp step as dp_q8_0. Keep the eight steps
// rolled, and consume a single (q,d) across all R rows before advancing t.
template <int IN, int T, int R>
__device__ __forceinline__ void dense_q8(const uint8_t* w, const Q8_1Block* x, float (&sum)[R][T]) {
    constexpr int NX = IN / 32, WPR = IN / 1024;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int word = lane & 7;
    w += (warp / WPR) * R * NX * 34;
#pragma unroll 1
    for (int b = 4 * (warp % WPR) + lane / 8; b < NX; b += 4 * WPR) {
        float d[R];
        int q[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = w + (r * NX + b) * 34;
            d[r] = h2f(*(const uint16_t*) blk);
            q[r] = (int) load_word_u16(blk + 2 + 4 * word);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block& a = x[t * NX + b];
            const int xq = a.qs[word];
            const float xd = a.d;
#pragma unroll
            for (int r = 0; r < R; ++r)
                sum[r][t] = __fmaf_rn(d[r] * xd, (float) __dp4a(q[r], xq, 0), sum[r][t]);
        }
    }
}

// K formats visit b = part, part + WPR, ... as in dp_q45_K / dp_q6_K.
// Q6 uses the (group, group + 2) pair. Q4/5 use adjacent blocks and
// round the corrected product before adding it to the running sum.
template <int IN, int KT, int T, int R>
__device__ __forceinline__ void dense_k(const uint8_t* w, const Q8_1Block* x, float (&sum)[R][T]) {
    constexpr int NX = IN / 32, WPR = IN / 2048, BB = KT == 6 ? 210 : KT == 5 ? 176 : 144;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int word = lane & 7, half = lane / 16, pair = (lane / 8) & 1;
    const int group = KT == 6 ? 4 * half + pair : 2 * (lane / 8);
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u, HI2 = 0x30303030u;
    w += (warp / WPR) * R * (NX / 8) * BB;
#pragma unroll 1
    for (int b = warp % WPR; b < NX / 8; b += WPR) {
        int w0[R], w1[R], s0[R], s1[R];
        float d[R], dm[R], m0[R], m1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = w + (r * (NX / 8) + b) * BB;
            if constexpr (KT == 6) {
                const uint32_t ql = load_word_u16(blk + 4 * lane);
                const uint32_t qh = load_word_u16(blk + 128 + half * 32 + 4 * word) >> (2 * pair);
                w0[r] = (int) __vsub4((ql & LO4) | ((qh << 4) & HI2), 0x20202020u);
                w1[r] = (int) __vsub4(((ql >> 4) & LO4) | (qh & HI2), 0x20202020u);
                const int scale = 8 * half + 2 * pair + word / 4;
                const int8_t* sc = (const int8_t*) (blk + 192);
                s0[r] = sc[scale]; s1[r] = sc[scale + 4];
                d[r] = h2f(*(const uint16_t*) (blk + 208));
            } else {
                int a, c;
                expert_scale_pair(group, blk + 4, s0[r], a, s1[r], c);
                m0[r] = (float) a; m1[r] = (float) c;
                d[r] = h2f(*(const uint16_t*) blk);
                dm[r] = h2f(*(const uint16_t*) (blk + 2)) * 0.125f;
                const uint32_t q = ((const uint32_t*) (blk + BB - 128))[lane];
                w0[r] = q & LO4; w1[r] = (q >> 4) & LO4;
                if constexpr (KT == 5) {
                    const uint32_t hi = (((const uint32_t*) (blk + 16))[word] >> group) << 4;
                    w0[r] |= hi & HI1;
                    w1[r] |= (hi >> 1) & HI1;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + t * NX + b * 8 + group;
            const Q8_1Block& hi = a[KT == 6 ? 2 : 1];
            const int q0 = a->qs[word], q1 = hi.qs[word];
            const float d0 = a->d, d1 = hi.d;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int i0 = s0[r] * __dp4a(w0[r], q0, 0);
                const int i1 = s1[r] * __dp4a(w1[r], q1, 0);
                const float dot = __fmaf_rn(d1, (float) i1, d0 * i0);
                if constexpr (KT == 6) sum[r][t] = __fmaf_rn(d[r], dot, sum[r][t]);
                else {
                    const float mins = __fmaf_rn(hi.s, m1[r], a->s * m0[r]);
                    sum[r][t] += __fmaf_rn(-dm[r], mins, d[r] * dot);
                }
            }
        }
    }
}

// The BF16 indexer jobs share the QSA launch but consume the original FP32
// input. Keep their float4 expression identical to row_dot_float.
template <int IN, int T>
__device__ __forceinline__ void dense_index(const uint8_t* w, const float* x, float (&sum)[1][T]) {
    constexpr int WPR = IN / 1024;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto* row = (const uint16_t*) w + (warp / WPR) * IN;
#pragma unroll 1
    for (int i = 4 * (lane + 32 * (warp % WPR)); i < IN; i += 128 * WPR) {
        const uint2 a = *(const uint2*) (row + i);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 b = *(const float4*) (x + t * IN + i);
            sum[0][t] += bf2f(a.x & 0xFFFF) * b.x + bf2f(a.x >> 16) * b.y
                       + bf2f(a.y & 0xFFFF) * b.z + bf2f(a.y >> 16) * b.w;
        }
    }
}

// Separate the common Q8_0 (+ BF16 indexer) path from the heavier mixed-K
// register budget. Use more independent warps for the small output matrix.
template <int IN, bool MIXED>
constexpr int dense_r = IN == 2048 && !MIXED ? 4 : 2;

template <int T, int IN, bool MIXED>
__global__ void __launch_bounds__(128, MIXED ? 3 : (T <= 8 ? 6 : 4))
k_gemv2_dense_deep(const __grid_constant__ DenseBatch batch) {
    constexpr int R = dense_r<IN, MIXED>, WPR = IN / 1024;
    __shared__ float red[DENSE_WARPS * R * T];
    int idx = 0;
#pragma unroll
    for (int i = 1; i < 5; ++i)
        if (i < batch.count && (int) blockIdx.x >= batch.jobs[i].block0) idx = i;
    const DenseJob& j = batch.jobs[idx];
    const bool bf = j.type == WType::BF16;
    const bool k = MIXED && !bf && j.type != WType::Q8_0;
    const int block = (int) blockIdx.x - j.block0;
    const uint8_t* w = j.w + (size_t) block * j.bytes;
    for (int o = threadIdx.x * 128; o < j.bytes; o += DENSE_WARPS * 32 * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + o));
    pdl_sync();

    float* y = j.y + block * j.rows;
    if (bf) {
        float sum[1][T] = {};
        dense_index<IN>(w, batch.x, sum);
        dense_store<T, 1, WPR>(sum, red, y, j.stride);
        return;
    }
    float sum[R][T] = {};
    if constexpr (MIXED) {
        if (k) {
            if (j.type == WType::Q6_K) dense_k<IN, 6>(w, batch.qx, sum);
            else if (j.type == WType::Q5_K) dense_k<IN, 5>(w, batch.qx, sum);
            else dense_k<IN, 4>(w, batch.qx, sum);
            dense_store<T, R, WPR / 2>(sum, red, y, j.stride);
            return;
        }
    }
    dense_q8<IN>(w, batch.qx, sum);
    dense_store<T, R, WPR>(sum, red, y, j.stride);
}

template <int IN, bool MIXED>
bool launch_dense(const Gemv2Args* jobs, int n, int tokens, cudaStream_t st) {
    DenseBatch batch{};
    batch.count = n;
    batch.qx = jobs[0].qx;
    batch.x = jobs[0].a.x;
    int blocks = 0;
    for (int i = 0; i < n; ++i) {
        const auto& j = jobs[i];
        const auto& a = j.a;
        const auto& w = a.w;
        if (w.in != IN || w.out <= 0 || a.mat || a.mat_ids || a.r0 || a.nrows >= 0 || a.mode || a.y_scale ||
            a.xmode != XM_PLAIN || j.sg || j.su || j.skip_neg || j.qx != batch.qx || a.x != batch.x) return false;
        int bytes;
        switch (w.type) {
        case WType::BF16: bytes = IN * 2; break;
        case WType::Q8_0: bytes = IN / 32 * 34; break;
        case WType::Q4_K: bytes = IN / 256 * 144; break;
        case WType::Q5_K: bytes = IN / 256 * 176; break;
        case WType::Q6_K: bytes = IN / 256 * 210; break;
        default: return false;
        }
        const bool bf = w.type == WType::BF16;
        const int rows = DENSE_WARPS / gemv2_wpr(w.type, IN) * (bf ? 1 : dense_r<IN, MIXED>);
        if (w.row_bytes != (size_t) bytes || w.out % rows || (bf ? !batch.x : !batch.qx)) return false;
        batch.jobs[i] = {w.p, a.y, j.y_stride ? j.y_stride : (size_t) w.out, w.type, blocks, rows, rows * bytes};
        blocks += w.out / rows;
    }
#define Q4D_DENSE_CASE(T) case T: q4d_launch(k_gemv2_dense_deep<T, IN, MIXED>, blocks, 128, 0, st, batch); return true
    switch (tokens) {
        Q4D_DENSE_CASE(5);
        Q4D_DENSE_CASE(6);
        Q4D_DENSE_CASE(7);
        Q4D_DENSE_CASE(8);
        Q4D_DENSE_CASE(9);
        Q4D_DENSE_CASE(10);
        Q4D_DENSE_CASE(11);
        Q4D_DENSE_CASE(12);
        Q4D_DENSE_CASE(13);
        default: return false;
    }
#undef Q4D_DENSE_CASE
}

// ---- Deep verify LM head (Q6_K, in = 2048, T = 5..13): each warp handles R rows and reuses every activation load for
// all R rows (k_gemv2 reloads the T activations from L1 for every row; at T = 13 that is ~18x the weight bytes).
// Per row: the same lane split, superblock order b = 0..7, dp4a / scale / fmaf sequence as dp_q6_K and the same
// warp_sum -> bitwise identical to k_gemv2<T> (and thus to T = 1).
template <int T, int R>
__global__ void __launch_bounds__(256)
k_head_q6k(const __grid_constant__ Gemv2Args j) {
    const GemvArgs& a = j.a;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int nrows = a.w.out;
    const int r0 = (blockIdx.x * 8 + warp) * R;
    {   // PDL: weights are static -> prefetch this CTA's rows into L2 before waiting for the producer of qx
        const int cr0 = blockIdx.x * 8 * R, n = min(8 * R, nrows - cr0);
        if (n > 0) {
            const char* p = (const char*) (a.w.p + (size_t) cr0 * a.w.row_bytes);
            const size_t bytes = (size_t) n * a.w.row_bytes;
            for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += 256 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
        }
    }
    pdl_sync();
    if (r0 >= nrows) return;
    constexpr int NX = 2048 / 32;
    const int word = lane & 7, half = lane / 16, pair = (lane / 8) & 1;
    const int group = 4 * half + pair;
    const int scale = 8 * half + 2 * pair + word / 4;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    const uint8_t* rowp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rowp[r] = a.w.p + (size_t) min(r0 + r, nrows - 1) * a.w.row_bytes;
    float sum[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
#pragma unroll 1
    for (int b = 0; b < NX / 8; ++b) {
        int w0[R], w1[R], s0[R], s1[R]; float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = rowp[r] + b * 210;
            const uint32_t ql = load_word_u16(blk + 4 * lane);
            const uint32_t qh = load_word_u16(blk + 128 + half * 32 + 4 * word) >> (2 * pair);
            w0[r] = (int) __vsub4((ql & LO4) | ((qh << 4) & HI2), 0x20202020u);
            w1[r] = (int) __vsub4(((ql >> 4) & LO4) | (qh & HI2), 0x20202020u);
            const int8_t* sc = (const int8_t*) (blk + 192);
            s0[r] = sc[scale]; s1[r] = sc[scale + 4];
            d[r] = h2f(*(const uint16_t*) (blk + 208));
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* x = j.qx + t * NX + b * 8 + group;
            const int q0 = x[0].qs[word], q2 = x[2].qs[word];
            const float d0 = x[0].d, d2 = x[2].d;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int i0 = s0[r] * __dp4a(w0[r], q0, 0);
                const int i1 = s1[r] * __dp4a(w1[r], q2, 0);
                const float dot = __fmaf_rn(d2, (float) i1, d0 * i0);
                sum[r][t] = __fmaf_rn(d[r], dot, sum[r][t]);
            }
        }
    }
    const size_t stride = j.y_stride ? j.y_stride : nrows;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = warp_sum(sum[r][t]);
            if (lane == 0 && r0 + r < nrows) a.y[t * stride + r0 + r] = v;
        }
    }
}

template <int R>
static bool launch_head_q6k_r(const Gemv2Args& j, int T, cudaStream_t st) {
    const int blocks = (j.a.w.out + 8 * R - 1) / (8 * R);
    switch (T) {
    case 5: q4d_launch(k_head_q6k<5, R>, blocks, 256, 0, st, j); return true;
    case 6: q4d_launch(k_head_q6k<6, R>, blocks, 256, 0, st, j); return true;
    case 7: q4d_launch(k_head_q6k<7, R>, blocks, 256, 0, st, j); return true;
    case 8: q4d_launch(k_head_q6k<8, R>, blocks, 256, 0, st, j); return true;
    case 9: q4d_launch(k_head_q6k<9, R>, blocks, 256, 0, st, j); return true;
    case 10: q4d_launch(k_head_q6k<10, R>, blocks, 256, 0, st, j); return true;
    case 11: q4d_launch(k_head_q6k<11, R>, blocks, 256, 0, st, j); return true;
    case 12: q4d_launch(k_head_q6k<12, R>, blocks, 256, 0, st, j); return true;
    case 13: q4d_launch(k_head_q6k<13, R>, blocks, 256, 0, st, j); return true;
    default: return false;
    }
}


// 一个 CTA 只解一次路由，随后在同一矩阵上流水处理连续的整行。
__device__ __forceinline__ unsigned sm_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void expert_copy(void* dst, const void* src, int bytes, uint64_t* bar) {
    // 目的地必须写 shared::cta：写 shared::cluster 时驱动在首次发射把设备栈上限自动抬到 14608 B，
    // 按全部常驻线程预留约 3.4 GB 显存（microbench/stack_repro.cu 复现）。非 cluster 发射下两者语义相同。
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sm_addr(dst)), "l"(src), "r"(bytes), "r"(sm_addr(bar)) : "memory");
}

template <int STAGES>
__device__ __forceinline__ void expert_init_barriers(uint64_t* bar) {
    if (threadIdx.x < STAGES) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(bar + threadIdx.x)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
}

__device__ __forceinline__ void expert_fill(uint8_t* dst, const uint8_t* src, int bytes, uint64_t* bar,
                                            Q8_1Block* x, const Q8_1Block* qx, int xb) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(sm_addr(bar)), "r"(bytes + xb) : "memory");
    expert_copy(dst, src, bytes, bar);
    if (xb) expert_copy(x, qx, xb, bar);
}

// ---- 融合用：与 kernels.cu 的 silu / block_sum / block_max / quant_warp_q8_1 / k_router 运算序列完全相同的副本
__device__ __forceinline__ float fu_silu(float x) { return x / (1.f + expf(-x)); }
__device__ float fu_block_sum(float v) {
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
__device__ float fu_block_max(float v) {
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
__device__ __forceinline__ void fu_quant_warp_q8_1(float v, Q8_1Block* out) {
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
// 块内路由（blockDim = 256 = N_EXPERT），结果放 smem：sid[8]、sw[8]（已归一化）
__device__ void fu_router(const float* l, int* sid, float* sw) {
    __shared__ float p[N_EXPERT];
    __shared__ int taken[N_EXPERT];
    __shared__ float bv[8]; __shared__ int bi[8];
    const int e = threadIdx.x;
    const float mx = fu_block_max(l[e]);
    const float ex = expf(l[e] - mx);
    const float sum = fu_block_sum(ex);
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
            sid[k] = ib; sw[k] = b; taken[ib] = 1; ws += b;
        }
        __syncthreads();
    }
    if (e == 0) {
        const float s = fmaxf(ws, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) sw[k] /= s;
    }
    __syncthreads();
}

// KT：路由专家的权重格式（4 = Q4_K，5 = Q5_K，6 = Q6_K）。UD 量化各层不同：gate/up 有 Q4_K/Q5_K，down 有 Q5_K/Q6_K
__host__ __device__ constexpr int expert_rb(bool down, int kt) {
    return down ? (kt == 6 ? 420 : 352) : (kt == 5 ? 1408 : 1152);
}

constexpr int EXPERT_PIPE_STAGES = 4, EXPERT_PIPE_WARPS = 4;

__host__ __device__ constexpr int expert_tile_rows(bool down, bool shared, bool pipe) {
    if (pipe) return down ? 8 : (shared ? 2 : 4);
    return shared ? (down ? 8 : 4) : (down ? 16 : 8);
}

__host__ __device__ constexpr int expert_tile_bytes(bool down, bool shared, int kt, bool pipe) {
    const int rb = shared ? (down ? 16 : 64) * 34 : expert_rb(down, kt);
    return expert_tile_rows(down, shared, pipe) * rb;
}

struct alignas(16) ExpertUpX {
    int2 q[32];   // one pair of DP4A inputs per lane
    float4 ds[4]; // d0, d1, s0, s1, broadcast to each group of eight lanes
};
static_assert(sizeof(ExpertUpX) == 8 * sizeof(Q8_1Block));

template <int T>
__device__ __forceinline__ void expert_pack_up(const Q8_1Block* src, ExpertUpX* dst, int warp, int lane, int nh, const int (&rmap)[T]) {
    const int group = lane / 8, word = lane & 7;
#pragma unroll
    for (int t = 0; t < T; ++t) {   // 只打包命中的行，压缩到 0..nh-1
        if (t >= nh) break;
        const Q8_1Block* x = src + rmap[t] * 64 + warp * 8;
        ExpertUpX& a = dst[t * 8 + warp];
        a.q[lane] = make_int2(x[2 * group].qs[word], x[2 * group + 1].qs[word]);
        if (lane < 4) {
            const Q8_1Block* pair = x + 2 * lane;
            a.ds[lane] = make_float4(pair[0].d, pair[1].d, pair[0].s, pair[1].s);
        }
    }
}

struct ExpertLaneX {
    int2 q;
    float4 ds;
};

template <int T, int KT>
__device__ __forceinline__ void expert_cache_down(const Q8_1Block* x, int lane, ExpertLaneX (&cache)[2][T], const int (&rmap)[T]) {
    constexpr int NEXT = KT == 6 ? 2 : 1;
    const int group = KT == 6 ? 4 * (lane / 16) + ((lane / 8) & 1) : 2 * (lane / 8);
    const int word = lane & 7;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + rmap[t] * 16 + b * 8 + group;   // 第 t 个命中行（未命中的槽位缓存不会被读）
            cache[b][t].q = make_int2(a[0].qs[word], a[NEXT].qs[word]);
            if constexpr (KT == 6) {
                cache[b][t].ds = make_float4(a[0].d, a[NEXT].d, 0.f, 0.f);
            } else {
                cache[b][t].ds = make_float4(a[0].d, a[NEXT].d, a[0].s, a[NEXT].s);
            }
        }
    }
}

template <int T, bool DOWN, int KT>
__device__ __forceinline__ void dp_expert_v3(const uint8_t* row, const ExpertUpX* packed, int lane,
                                             const ExpertLaneX (&cache)[2][T], float (&sum)[T], int nh = T) {
    constexpr int BLOCK_BYTES = KT == 6 ? 210 : (KT == 5 ? 176 : 144);
    constexpr uint32_t LO4 = 0x0f0f0f0fu;
    const int word = lane & 7, group = lane / 8;
    // Select two scale bytes and two min bytes from the 16-byte weight header.
    const unsigned pair_sel = 0x5410 + 0x2222 * (group & 1);
#pragma unroll 2
    for (int b = 0; b < (DOWN ? 2 : 8); ++b) {
        const uint8_t* blk = row + b * BLOCK_BYTES;
        int w0, w1, s0, s1, m0, m1;
        float d, dm;
        if constexpr (KT == 6) {
            const int half = lane / 16, pair = group & 1;
            const int scale = 8 * half + 2 * pair + word / 4;
            const uint8_t* lo = blk + 4 * lane;
            const uint8_t* hi = blk + 128 + half * 32 + 4 * word;
            // The first superblock of a down row is 4-byte aligned; the second is 2-byte aligned.
            const uint32_t ql = b == 0 ? *reinterpret_cast<const uint32_t*>(lo) : load_word_u16(lo);
            const uint32_t qh = (b == 0 ? *reinterpret_cast<const uint32_t*>(hi) : load_word_u16(hi)) >> (2 * pair);
            const uint32_t q0 = (ql & LO4) | ((qh << 4) & 0x30303030u);
            const uint32_t q1 = ((ql >> 4) & LO4) | (qh & 0x30303030u);
            // The guard bit prevents byte-to-byte borrows when subtracting 32.
            w0 = (int) (((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w1 = (int) (((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            s0 = sc[scale]; s1 = sc[scale + 4];
            d = h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
        } else {
            const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
            const uint32_t low = __byte_perm(hdr.y, hdr.z, pair_sel);
            // Reuse the selector for hdr.w, including the copy in the high halfword.
            const uint32_t high = __byte_perm(hdr.w, hdr.w, pair_sel);
            const uint32_t upper = ((low >> 2) & 0x30303030u)
                                 | (high & 0x00000f0fu) | ((high >> 4) & 0x0f0f0000u);
            const uint32_t sm = group < 2 ? low & 0x3f3f3f3fu : upper;
            s0 = sm & 255; s1 = (sm >> 8) & 255;
            m0 = (sm >> 16) & 255; m1 = sm >> 24;
            d = h2f((uint16_t) hdr.x);
            dm = h2f((uint16_t) (hdr.x >> 16)) * 0.125f;
            const uint32_t q = reinterpret_cast<const uint32_t*>(blk + (KT == 5 ? 48 : 16))[lane];
            uint32_t q0 = q & LO4, q1 = (q >> 4) & LO4;
            if constexpr (KT == 5) {
                const uint32_t h = reinterpret_cast<const uint32_t*>(blk + 16)[word];
                const uint32_t hi = (h >> (2 * group)) << 4;
                q0 |= hi & 0x10101010u;
                q1 |= (hi >> 1) & 0x10101010u;
            }
            w0 = (int) q0; w1 = (int) q1;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;   // 只算命中的行（nh 对整个 warp 相同，无分歧）
            ExpertLaneX a;
            if constexpr (DOWN) a = cache[b][t];
            else {
                const ExpertUpX& x = packed[t * 8 + b];
                a.q = x.q[lane];   // LDS.64
                a.ds = x.ds[group]; // LDS.128, broadcast within each group
            }
            const int i0 = s0 * __dp4a(w0, a.q.x, 0);
            const int i1 = s1 * __dp4a(w1, a.q.y, 0);
            const float dot = __fmaf_rn(a.ds.y, (float) i1, a.ds.x * i0);
            if constexpr (KT == 6) sum[t] = __fmaf_rn(d, dot, sum[t]);
            else {
                const float mins = __fmaf_rn(a.ds.w, (float) m1, a.ds.z * m0);
                sum[t] += __fmaf_rn(-dm, mins, d * dot);
            }
        }
    }
}

template <int T, bool DOWN, bool SHARED, int KT, bool V3 = false, bool PIPE = false>
__device__ __forceinline__ void expert_stripe(const Gemv2Args& j, int stripe, int stripes,
                                            uint8_t* buf, uint64_t* bar, float* red, int mat_override = -2) {
    constexpr int NX = DOWN ? 16 : 64;
    constexpr int ROWS = DOWN ? 2048 : 512;
    constexpr int WARPS = PIPE ? EXPERT_PIPE_WARPS : 8;
    constexpr int STAGES = PIPE ? EXPERT_PIPE_STAGES : 2;
    constexpr int WPR = SHARED && !DOWN ? 2 : 1;
    constexpr int RB = SHARED ? NX * 34 : expert_rb(DOWN, KT);
    constexpr int TILE = expert_tile_rows(DOWN, SHARED, PIPE);
    constexpr int BYTES = expert_tile_bytes(DOWN, SHARED, KT, PIPE);
    static_assert(BYTES % 16 == 0 && TILE % (WARPS / WPR) == 0);
    constexpr bool PACK_UP = V3 && !SHARED && !DOWN;
    constexpr bool CACHE_DOWN = V3 && !SHARED && DOWN;
    const GemvArgs& a = j.a;
    const int mat = mat_override != -2 ? mat_override : (a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat);
    if (j.skip_neg && mat < 0) return;
    int nh = T, rmap[T];
#pragma unroll
    for (int t = 0; t < T; ++t) rmap[t] = t;
    if constexpr (V3 && !SHARED) {
        if (j.umap) {   // 命中掩码：umap 的 T*8 项里等于本槽的行（ballot，每个 warp 各算一遍，无需同步）
            const int ln = threadIdx.x % 32;
            const unsigned hit = __ballot_sync(0xffffffffu, ln < T * 8 && j.umap[ln < T * 8 ? ln : 0] == a.mat_slot);
            unsigned rm = 0;
#pragma unroll
            for (int t = 0; t < T; ++t) rm |= (((hit >> (8 * t)) & 0xffu) != 0u) << t;
            nh = __popc(rm);
#pragma unroll
            for (int t = 0; t < T; ++t) rmap[t] = t < nh ? (int) __fns(rm, 0, t + 1) : t;   // 第 t 个命中行（静态下标，留在寄存器）
        }
    }
    const int first = stripe * (ROWS / TILE) / stripes;
    const int count = (stripe + 1) * (ROWS / TILE) / stripes - first;
    const uint8_t* src = a.w.p + (size_t) mat * a.w.mat_bytes + first * BYTES;
    auto* x = reinterpret_cast<Q8_1Block*>(buf + STAGES * BYTES);
    auto* packed = reinterpret_cast<ExpertUpX*>(x);
    ExpertLaneX cache[2][T];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // 融合 swiglu：在 smem 里直接生成 q8_1 输入（与 k_swiglu + quant_warp_q8_1 逐位相同），不再从全局搬 qx
    const bool fused = DOWN && j.sg;
    const int xb = (!PACK_UP && !fused) ? T * NX * sizeof(Q8_1Block) : 0;
    if constexpr (PIPE) {
        if (!nh) return;
        expert_init_barriers<STAGES>(bar);
        const int s = threadIdx.x;
        if (s < STAGES && s < count) {
            expert_fill(buf + s * BYTES, src + s * BYTES, BYTES, bar + s, x, j.qx, s == 0 ? xb : 0);
        }
        if constexpr (PACK_UP) {
            // Four warps pack the same eight activation superblocks as the old CTA.
            expert_pack_up<T>(j.qx, packed, warp, lane, nh, rmap);
            expert_pack_up<T>(j.qx, packed, warp + WARPS, lane, nh, rmap);
            __syncthreads();
        }
    }
    if (DOWN && fused) {
        for (int idx = warp; idx < T * NX; idx += WARPS) {
            const int t = idx / NX, b = idx % NX;
            const int i = t * (NX * 32) + b * 32 + lane;
            const float v = fu_silu(j.sg[i]) * j.su[i];
            fu_quant_warp_q8_1(v, &x[t * NX + b]);
        }
        __syncthreads();
    }
    // 输出地址与缩放在循环外取好（T ≥ 2）：逐行从全局 job 结构重读 y / y_stride / y_scale 会让写出的 lane 卡在长记分板上（ncu 12-12）
    float* const yb = a.y + first * TILE;
    const int ys = j.y_stride ? j.y_stride : ROWS;
    const bool has_sc = a.y_scale != nullptr;
    float sc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sc[t] = T >= 2 && has_sc && t < nh ? a.y_scale[rmap[t] * j.y_scale_stride + a.y_scale_idx] : 0.f;
    // The old path issues one tile ahead. The new path starts with all four slots in flight.
    for (int tile = PIPE ? 0 : -1; tile < count; ++tile) {
        if constexpr (!PIPE) {
            const int next = tile + 1, s = next & 1;
            if (next < count && threadIdx.x == 0) {
                expert_fill(buf + s * BYTES, src + next * BYTES, BYTES, bar + s, x, j.qx, next == 0 ? xb : 0);
            }
            if (tile < 0) {
                if constexpr (PACK_UP) {
                    expert_pack_up<T>(j.qx, packed, warp, lane, nh, rmap);
                    __syncthreads();
                }
                continue;
            }
        }
        const int slot = tile % STAGES;
        asm volatile("{ .reg .pred p; Lwait: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                     " @!p bra Lwait; }" :: "r"(sm_addr(bar + slot)), "r"((tile / STAGES) & 1) : "memory");
        if constexpr (CACHE_DOWN) {
            if (tile == 0) expert_cache_down<T, KT>(x, lane, cache, rmap);
        }
        float* tile_red = red + (PIPE ? slot * T * WARPS : 0);
#pragma unroll 1
        for (int base = 0; base < TILE; base += WARPS / WPR) {
            const int r = base + warp / WPR;
            const uint8_t* row = buf + slot * BYTES + r * RB;
            float sum[T] = {};
            if constexpr (SHARED) dp_q8_0<T, false>(row, x, NX, lane, warp % WPR, WPR, nullptr, sum);
            else if constexpr (V3) dp_expert_v3<T, DOWN, KT>(row, packed, lane, cache, sum, nh);
            else if constexpr (KT == 6) dp_q6_K<T>(row, x, NX, lane, 0, 1, sum);
            else dp_q45_K<T, KT == 5, true>(row, x, NX, lane, 0, 1, sum);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = warp_sum(sum[t]);
                if constexpr (WPR == 2) {
                    if (lane == 0) tile_red[t * WARPS + warp] = sum[t];
                }
            }
            if constexpr (WPR == 2) __syncthreads();
            if (lane == 0 && warp % WPR == 0) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (t >= nh) break;
                    const int tr = rmap[t];   // 压缩下标 -> 原行号
                    float v = sum[t];
                    if constexpr (WPR == 2) v += tile_red[t * WARPS + warp + 1];
                    if constexpr (T >= 2) {   // T=1 用原写法（实测提前取反而慢约 10 µs）
                        if (has_sc) v = __fmul_rn(v, sc[t]);
                        yb[tr * ys + tile * TILE + r] = v;
                    } else {
                        if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                        a.y[tr * (j.y_stride ? j.y_stride : ROWS) + (first + tile) * TILE + r] = v;
                    }
                }
            }
        }
        const int next = tile + (PIPE ? STAGES : 1);
        if (next < count) {
            // All consumers must leave a slot before the async proxy can overwrite it.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if constexpr (PIPE) {
                if (threadIdx.x == 0) expert_fill(buf + slot * BYTES, src + next * BYTES, BYTES, bar + slot, x, j.qx, 0);
            }
        }
    }
}

// Q5_K down keeps 12 activation registers per token live across tile iterations.
#ifndef Q4D_EXPERT_DOWN_MINB
#define Q4D_EXPERT_DOWN_MINB 3   // T=2..4 v3 down：4 块 / SM（64 寄存器）溢出 16–72 B；原来只有 T=4 Q5 用 3
#endif
template <int T, bool DOWN, int KT, bool V3 = false, bool PIPE = false>
__global__ void __launch_bounds__(PIPE ? 32 * EXPERT_PIPE_WARPS : 256,
                                 PIPE ? (DOWN ? 5 : 4) : (V3 && DOWN && T >= 2 ? Q4D_EXPERT_DOWN_MINB : 4))
k_expert_gemv(ExpertGemvPlan p, const Gemv2Args* jobs) {
    constexpr int WARPS = PIPE ? EXPERT_PIPE_WARPS : 8;
    constexpr int STAGES = PIPE ? EXPERT_PIPE_STAGES : 2;
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[STAGES];
    __shared__ float red[(PIPE ? STAGES : 1) * T * WARPS];
    const int kblocks = p.routed * p.stripes, dense_stripes = (PIPE && DOWN ? 1 : 2) * p.stripes;
    const int dense_blocks = p.shared * dense_stripes;
    const int block = blockIdx.x;
    // Put the scalar and shared jobs ahead of the union's potentially empty tail.
    const int dense_block = PIPE ? block - p.scalar : block - kblocks;
    const int routed_block = PIPE ? dense_block - dense_blocks : block;
    const bool routed = (unsigned) routed_block < (unsigned) kblocks;
    const bool dense = (unsigned) dense_block < (unsigned) dense_blocks;
    const int job = routed ? routed_block / p.stripes : p.routed + (dense ? dense_block / dense_stripes : p.shared);
    if constexpr (!PIPE) expert_init_barriers<STAGES>(bar);
    // P3b：共享专家的权重不依赖路由结果 -> 在等上游之前把本块条带预取进 L2（只发请求，不占资源）。
    // 实测只对 T=1 gate/up 有利（11.9 -> 11.3 µs/层），T≥2 与 down 略慢；流水线路径不用
    if constexpr (!PIPE && !DOWN && T == 1) {
        if (dense && job < p.routed + p.shared && p.pf_shared) {
            const Gemv2Args& jp = jobs[job];   // 任务表是静态的，可在等待前读
            constexpr int NXs = 64, ROWSs = 512, TILEs = 4, BYTESs = TILEs * NXs * 34;
            const int stripe = dense_block % dense_stripes;
            const int first = stripe * (ROWSs / TILEs) / dense_stripes, count = (stripe + 1) * (ROWSs / TILEs) / dense_stripes - first;
            const char* src = (const char*) (jp.a.w.p + (size_t) jp.a.mat * jp.a.w.mat_bytes) + (size_t) first * BYTESs;
            for (int o = threadIdx.x * 128; o < count * BYTESs; o += blockDim.x * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(src + o));
        }
    }
    pdl_sync();
    const Gemv2Args& j = jobs[job];
    if constexpr (!PIPE && !DOWN && T == 1) {
        if (p.rl && routed) {   // 融合路由：每个路由 CTA 自算 top-8；块 0 写回供 down / combine 用
            __shared__ int sid[8]; __shared__ float sw[8];
            fu_router(p.rl, sid, sw);
            if (block == 0 && threadIdx.x < TOPK) { p.ids_out[threadIdx.x] = sid[threadIdx.x]; p.rw_out[threadIdx.x] = sw[threadIdx.x]; }
            expert_stripe<T, DOWN, false, KT>(j, block % p.stripes, p.stripes, buf, bar, red, sid[j.a.mat_slot]);
            return;
        }
    }
    if (routed) {
        expert_stripe<T, DOWN, false, KT, V3, PIPE>(j, routed_block % p.stripes, p.stripes, buf, bar, red);
    } else if (dense) {
        expert_stripe<T, DOWN, true, KT, false, PIPE>(j, dense_block % dense_stripes, dense_stripes, buf, bar, red);
    } else {
        // gate_inp_sh：沿用两个 warp 的 FP32 点积和归约。
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp < 2) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = row_dot_float(j.a.w.p, WType::F32, 2048, j.a.x + t * 2048, lane, warp, 2);
                v = warp_sum(v);
                if (!lane) red[t * WARPS + warp] = v;
            }
        }
        __syncthreads();
        if (!threadIdx.x) {
#pragma unroll
            for (int t = 0; t < T; ++t) j.a.y[t * (j.y_stride ? j.y_stride : 1)] = red[t * WARPS] + red[t * WARPS + 1];
        }
    }
}

// ---- Deep verify expert kernel (T = 5..VMAX_DEEP): two compile-time buckets (MAX_T = 8 and 13).
// Keeps down activations in packed SMEM (0 cache registers -> 4 CTAs/SM), caps gate/up SMEM packing at 8 hit rows
// (total dyn SMEM <= 43 KiB -> 2 CTAs/SM, rare nh > 8 reads L1/L2-hot qx directly), and skips mbarrier init on empty slots.
template <int MAX_T, int SMEM_CAP>
__device__ __forceinline__ void dp_q8_0_deep(const uint8_t* row, const Q8_1Block* x_smem, const Q8_1Block* x_glob,
                                             int nx, int lane, int part, int wpr, int tokens, float (&sum)[MAX_T]) {
    for (int b = 4 * part + lane / 8; b < nx; b += 4 * wpr) {
        const uint8_t* blk = row + b * 34;
        const float d = h2f(*(const uint16_t*) blk);
        const int w = (int) load_word_u16(blk + 2 + 4 * (lane & 7));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= tokens) break;
            const Q8_1Block& a = (t < SMEM_CAP ? x_smem : x_glob)[t * nx + b];
            sum[t] = __fmaf_rn(d * a.d, (float) __dp4a(w, a.qs[lane & 7], 0), sum[t]);
        }
    }
}

template <int PACK_CAP>
__device__ __forceinline__ void expert_pack_up_deep(const Q8_1Block* src, ExpertUpX* dst,
                                                    int warp, int lane, int nh, uint64_t rmap_bits) {
    const int group = lane / 8, word = lane & 7;
    const int np = nh < PACK_CAP ? nh : PACK_CAP;
    for (int t = 0; t < np; ++t) {
        const int tr = (int) ((rmap_bits >> (4 * t)) & 15ull);
        const Q8_1Block* sb = src + tr * 64 + warp * 8;
        ExpertUpX& a = dst[t * 8 + warp];
        a.q[lane] = make_int2(sb[2 * group].qs[word], sb[2 * group + 1].qs[word]);
        if (lane < 4) {
            const Q8_1Block* pair = sb + 2 * lane;
            a.ds[lane] = make_float4(pair[0].d, pair[1].d, pair[0].s, pair[1].s);
        }
    }
}

template <int KT>
__device__ __forceinline__ void expert_pack_down_deep(const Q8_1Block* src, ExpertUpX* dst,
                                                      int warp, int lane, int nh, uint64_t rmap_bits) {
    const int word = lane & 7;
    const int group = KT == 6 ? (4 * (lane / 16) + ((lane / 8) & 1)) : (2 * (lane / 8));
    constexpr int NEXT = KT == 6 ? 2 : 1;
    for (int idx = warp; idx < nh * 2; idx += 8) {
        const int t = idx >> 1, b = idx & 1;
        const int tr = (int) ((rmap_bits >> (4 * t)) & 15ull);
        const Q8_1Block* sb = src + tr * 16 + b * 8;
        ExpertUpX& a = dst[t * 2 + b];
        a.q[lane] = make_int2(sb[group].qs[word], sb[group + NEXT].qs[word]);
        if (lane < 4) {
            const int g = KT == 6 ? (4 * (lane / 2) + (lane & 1)) : (2 * lane);
            if constexpr (KT == 6) a.ds[lane] = make_float4(sb[g].d, sb[g + 2].d, 0.f, 0.f);
            else a.ds[lane] = make_float4(sb[g].d, sb[g + 1].d, sb[g].s, sb[g + 1].s);
        }
    }
}

template <int MAX_T, bool DOWN, int KT, int PACK_CAP>
__device__ __forceinline__ void dp_expert_v3_deep(const uint8_t* row, const ExpertUpX* packed, const Q8_1Block* x_smem,
                                                  const Q8_1Block* qx_glob, bool fused, int lane, int nh,
                                                  uint64_t rmap_bits, float (&sum)[MAX_T]) {
    constexpr int BLOCK_BYTES = KT == 6 ? 210 : (KT == 5 ? 176 : 144);
    constexpr uint32_t LO4 = 0x0f0f0f0fu;
    const int word = lane & 7, group = lane / 8;
    const unsigned pair_sel = 0x5410 + 0x2222 * (group & 1);
#pragma unroll 2
    for (int b = 0; b < (DOWN ? 2 : 8); ++b) {
        const uint8_t* blk = row + b * BLOCK_BYTES;
        int w0, w1, s0, s1, m0, m1;
        float d, dm;
        if constexpr (KT == 6) {
            const int half = lane / 16, pair = group & 1;
            const int scale = 8 * half + 2 * pair + word / 4;
            const uint8_t* lo = blk + 4 * lane;
            const uint8_t* hi = blk + 128 + half * 32 + 4 * word;
            const uint32_t ql = b == 0 ? *reinterpret_cast<const uint32_t*>(lo) : load_word_u16(lo);
            const uint32_t qh = (b == 0 ? *reinterpret_cast<const uint32_t*>(hi) : load_word_u16(hi)) >> (2 * pair);
            const uint32_t q0 = (ql & LO4) | ((qh << 4) & 0x30303030u);
            const uint32_t q1 = ((ql >> 4) & LO4) | (qh & 0x30303030u);
            w0 = (int) (((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w1 = (int) (((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            s0 = sc[scale]; s1 = sc[scale + 4];
            d = h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
        } else {
            const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
            const uint32_t low = __byte_perm(hdr.y, hdr.z, pair_sel);
            const uint32_t high = __byte_perm(hdr.w, hdr.w, pair_sel);
            const uint32_t upper = ((low >> 2) & 0x30303030u)
                                 | (high & 0x00000f0fu) | ((high >> 4) & 0x0f0f0000u);
            const uint32_t sm = group < 2 ? low & 0x3f3f3f3fu : upper;
            s0 = sm & 255; s1 = (sm >> 8) & 255;
            m0 = (sm >> 16) & 255; m1 = sm >> 24;
            d = h2f((uint16_t) hdr.x);
            dm = h2f((uint16_t) (hdr.x >> 16)) * 0.125f;
            const uint32_t q = reinterpret_cast<const uint32_t*>(blk + (KT == 5 ? 48 : 16))[lane];
            uint32_t q0 = q & LO4, q1 = (q >> 4) & LO4;
            if constexpr (KT == 5) {
                const uint32_t h = reinterpret_cast<const uint32_t*>(blk + 16)[word];
                const uint32_t hi = (h >> (2 * group)) << 4;
                q0 |= hi & 0x10101010u;
                q1 |= (hi >> 1) & 0x10101010u;
            }
            w0 = (int) q0; w1 = (int) q1;
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= nh) break;
            ExpertLaneX a;
            if constexpr (DOWN) {
                if (!fused) {
                    const ExpertUpX& px = packed[t * 2 + b];
                    a.q = px.q[lane];
                    a.ds = px.ds[group];
                } else {
                    constexpr int NEXT = KT == 6 ? 2 : 1;
                    const int g = KT == 6 ? (4 * (lane / 16) + ((lane / 8) & 1)) : (2 * group);
                    const Q8_1Block* sb = x_smem + t * 16 + b * 8 + g;
                    a.q = make_int2(sb[0].qs[word], sb[NEXT].qs[word]);
                    if constexpr (KT == 6) a.ds = make_float4(sb[0].d, sb[NEXT].d, 0.f, 0.f);
                    else a.ds = make_float4(sb[0].d, sb[NEXT].d, sb[0].s, sb[NEXT].s);
                }
            } else {
                if (t < PACK_CAP) {
                    const ExpertUpX& px = packed[t * 8 + b];
                    a.q = px.q[lane];
                    a.ds = px.ds[group];
                } else {
                    const int tr = (int) ((rmap_bits >> (4 * t)) & 15ull);
                    const Q8_1Block* sb = qx_glob + tr * 64 + b * 8 + 2 * group;
                    a.q = make_int2(sb[0].qs[word], sb[1].qs[word]);
                    a.ds = make_float4(sb[0].d, sb[1].d, sb[0].s, sb[1].s);
                }
            }
            const int i0 = s0 * __dp4a(w0, a.q.x, 0);
            const int i1 = s1 * __dp4a(w1, a.q.y, 0);
            const float dot = __fmaf_rn(a.ds.y, (float) i1, a.ds.x * i0);
            if constexpr (KT == 6) sum[t] = __fmaf_rn(d, dot, sum[t]);
            else {
                const float mins = __fmaf_rn(a.ds.w, (float) m1, a.ds.z * m0);
                sum[t] += __fmaf_rn(-dm, mins, d * dot);
            }
        }
    }
}

template <int MAX_T, bool DOWN, bool SHARED, int KT, int GROUP = 0>
__device__ __forceinline__ void expert_stripe_deep(const Gemv2Args& j, int stripe, int stripes, int tokens,
                                                   uint8_t* buf, uint64_t* bar, float* red, uint64_t rmap_bits = 0, int row0 = 0) {
    constexpr int NX = DOWN ? 16 : 64;
    constexpr int ROWS = DOWN ? 2048 : 512;
    constexpr int WARPS = 8, STAGES = 2;
    constexpr int WPR = SHARED && !DOWN ? 2 : 1;
    constexpr int RB = SHARED ? NX * 34 : expert_rb(DOWN, KT);
    constexpr int TILE = expert_tile_rows(DOWN, SHARED, false);
    constexpr int BYTES = expert_tile_bytes(DOWN, SHARED, KT, false);
    constexpr int PACK_CAP = DOWN ? MAX_T : (MAX_T < 8 ? MAX_T : 8);
    static_assert(BYTES % 16 == 0 && TILE % (WARPS / WPR) == 0);

    const GemvArgs& a = j.a;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    if (j.skip_neg && mat < 0) return;

    int nh = tokens;
    if constexpr (!SHARED && !GROUP) {
        if (j.umap) {
            const int ln = threadIdx.x % 32;
            unsigned rm = 0;
            constexpr int CHUNKS = (MAX_T + 3) / 4;
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int idx = c * 32 + ln;
                const unsigned hit = __ballot_sync(0xffffffffu, idx < tokens * 8 && j.umap[idx < tokens * 8 ? idx : 0] == a.mat_slot);
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int t = c * 4 + dt;
                    if (t < MAX_T) rm |= (((hit >> (8 * dt)) & 0xffu) != 0u) << t;
                }
            }
            nh = __popc(rm);
            if (!nh) return;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                const uint64_t tr = t < nh ? (uint64_t) __fns(rm, 0, t + 1) : (uint64_t) t;
                rmap_bits |= (tr & 15ull) << (4 * t);
            }
        } else {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) rmap_bits |= ((uint64_t) t & 15ull) << (4 * t);
        }
    }

    expert_init_barriers<STAGES>(bar);
    const int first = stripe * (ROWS / TILE) / stripes;
    const int count = (stripe + 1) * (ROWS / TILE) / stripes - first;
    const uint8_t* src = a.w.p + (size_t) mat * a.w.mat_bytes + first * BYTES;
    auto* x = reinterpret_cast<Q8_1Block*>(buf + STAGES * BYTES);
    auto* packed = reinterpret_cast<ExpertUpX*>(x);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool fused = DOWN && j.sg;
    const int smem_toks = tokens < PACK_CAP ? tokens : PACK_CAP;
    const int xb = (SHARED && !fused) ? smem_toks * NX * (int) sizeof(Q8_1Block) : 0;

    const Q8_1Block* qx = j.qx;
    if constexpr (GROUP && SHARED) qx += row0 * NX;
    constexpr bool CACHE_DOWN = GROUP == 1 && DOWN && !SHARED && MAX_T <= 2;
    ExpertLaneX cache[2][CACHE_DOWN ? MAX_T : 1];
    if (DOWN && fused) {
        for (int idx = warp; idx < nh * NX; idx += WARPS) {
            const int t = idx / NX, b = idx % NX;
            const int tr = SHARED ? row0 + t : (int) ((rmap_bits >> (4 * t)) & 15ull);
            const int i = tr * (NX * 32) + b * 32 + lane;
            const float v = fu_silu(j.sg[i]) * j.su[i];
            fu_quant_warp_q8_1(v, &x[t * NX + b]);
        }
        __syncthreads();
    }

    for (int tile = -1; tile < count; ++tile) {
        const int next = tile + 1, s = next & 1;
        if (next < count && threadIdx.x == 0) {
            expert_fill(buf + s * BYTES, src + next * BYTES, BYTES, bar + s, x, qx, next == 0 ? xb : 0);
        }
        if (tile < 0) {
            if constexpr (!SHARED) {
                if constexpr (!DOWN) {
                    expert_pack_up_deep<PACK_CAP>(j.qx, packed, warp, lane, nh, rmap_bits);
                    __syncthreads();
                } else if constexpr (CACHE_DOWN) {
                    int rows[MAX_T];
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) rows[t] = fused ? t : int((rmap_bits >> (4 * t)) & 15);
                    expert_cache_down<MAX_T, KT>(fused ? x : qx, lane, cache, rows);
                } else if (!fused) {
                    expert_pack_down_deep<KT>(j.qx, packed, warp, lane, nh, rmap_bits);
                    __syncthreads();
                }
            }
            continue;
        }
        const int slot = tile & 1;
        asm volatile("{ .reg .pred p; Lwait: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                     " @!p bra Lwait; }" :: "r"(sm_addr(bar + slot)), "r"((tile >> 1) & 1) : "memory");
#pragma unroll 1
        for (int base = 0; base < TILE; base += WARPS / WPR) {
            const int r = base + warp / WPR;
            const uint8_t* row = buf + slot * BYTES + r * RB;
            float sum[MAX_T] = {};
            if constexpr (SHARED) dp_q8_0_deep<MAX_T, PACK_CAP>(row, x, qx, NX, lane, warp % WPR, WPR, nh, sum);
            else if constexpr (CACHE_DOWN) dp_expert_v3<MAX_T, true, KT>(row, packed, lane, cache, sum);
            else dp_expert_v3_deep<MAX_T, DOWN, KT, PACK_CAP>(row, packed, x, j.qx, fused, lane, nh, rmap_bits, sum);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= nh) break;
                sum[t] = warp_sum(sum[t]);
                if constexpr (WPR == 2) {
                    if (lane == 0) red[t * WARPS + warp] = sum[t];
                }
            }
            if constexpr (WPR == 2) __syncthreads();
            if (lane == 0 && warp % WPR == 0) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t >= nh) break;
                    const int tr = SHARED ? row0 + t : (int) ((rmap_bits >> (4 * t)) & 15ull);
                    float v = sum[t];
                    if constexpr (WPR == 2) v += red[t * WARPS + warp + 1];
                    if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                    a.y[tr * (j.y_stride ? j.y_stride : ROWS) + (first + tile) * TILE + r] = v;
                }
            }
        }
        if (tile + 1 < count) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
    }
}

template <int MAX_T, bool DOWN, int KT>
__global__ void __launch_bounds__(256, 4)
k_expert_gemv_deep(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens) {
    constexpr int WARPS = 8, STAGES = 2;
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[STAGES];
    __shared__ float red[MAX_T * WARPS];
    const int kblocks = p.routed * p.stripes, dense_stripes = 2 * p.stripes;
    const int dense_blocks = p.shared * dense_stripes;
    const int block = blockIdx.x;
    // Put scalar and shared jobs ahead of the union's empty tail slots.
    const int dense_block = block - p.scalar;
    const int routed_block = dense_block - dense_blocks;
    const bool routed = (unsigned) routed_block < (unsigned) kblocks;
    const bool dense = (unsigned) dense_block < (unsigned) dense_blocks;
    const int job = routed ? routed_block / p.stripes : p.routed + (dense ? dense_block / dense_stripes : p.shared);
    pdl_sync();
    const Gemv2Args& j = jobs[job];
    if (routed) {
        expert_stripe_deep<MAX_T, DOWN, false, KT>(j, routed_block % p.stripes, p.stripes, tokens, buf, bar, red);
    } else if (dense) {
        expert_stripe_deep<MAX_T, DOWN, true, KT>(j, dense_block % dense_stripes, dense_stripes, tokens, buf, bar, red);
    } else {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp < 2) {
            for (int t = 0; t < tokens; ++t) {
                float v = row_dot_float(j.a.w.p, WType::F32, 2048, j.a.x + (size_t) t * 2048, lane, warp, 2);
                v = warp_sum(v);
                if (!lane) red[t * WARPS + warp] = v;
            }
        }
        __syncthreads();
        if (!threadIdx.x) {
            for (int t = 0; t < tokens; ++t) j.a.y[t * (j.y_stride ? j.y_stride : 1)] = red[t * WARPS] + red[t * WARPS + 1];
        }
    }
}

__device__ __forceinline__ void deep_scalar_gate(const Gemv2Args& j, int tokens, float* red) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // A warp pair computes each token, using the original two partitions.
    const int pair = warp / 2;
    for (int first = 0; first < tokens; first += 4) {
        const int t = first + pair;
        if (t < tokens) {
            float v = row_dot_float(j.a.w.p, WType::F32, N_EMBD, j.a.x + t * N_EMBD, lane, warp % 2, 2);
            v = warp_sum(v);
            if (!lane) red[warp] = v;
        }
        __syncthreads();
        if (t < tokens && !(warp & 1) && !lane)
            j.a.y[t * (j.y_stride ? j.y_stride : 1)] = red[warp] + red[warp + 1];
        __syncthreads();
    }
}

// Redistribute the fixed graph grid across the actual groups on each replay.
// SHT = shared-expert token chunk (4: Codex original; 8 / 13: one pass over up to 8 / 13 rows, same per-row arithmetic).
// VAR（实验）：bit0 = 路由只用 4 行实例；bit1 = 按任务连续排 CTA（同一专家的条带相邻）；bit2 = down 不用寄存器缓存
template <bool DOWN, int KT, int SHT = 4, int VAR = 0>
__global__ void __launch_bounds__(256, 4)
k_expert_gemv_deep_groups(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens, const DeepExpertTasks* tasks) {
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[2];
    __shared__ float red[(SHT > 4 ? SHT : 4) * 8];   // 共享 gate/up 的双 warp 合并按 t * 8 + warp 存
    constexpr int JOBS_PER_SLOT = DOWN ? 1 : 2;
    const int chunks = (tokens + SHT - 1) / SHT;
    const int dense_stripes = 2 * p.stripes;
    const int dense_blocks = p.shared * chunks * dense_stripes;
    const int block = blockIdx.x;
    pdl_sync();
    if (block < p.scalar) {
        deep_scalar_gate(jobs[p.routed + p.shared], tokens, red);
        return;
    }
    const int dense = block - p.scalar;
    if (dense < dense_blocks) {
        const int group = dense / dense_stripes;
        const int first = (group % chunks) * SHT;
        expert_stripe_deep<SHT, DOWN, true, KT, 1>(jobs[p.routed + group / chunks], dense % dense_stripes,
            dense_stripes, min(SHT, tokens - first), buf, bar, red, 0, first);
        return;
    }

    const int workers = gridDim.x - p.scalar - dense_blocks;
    const int worker = dense - dense_blocks;
    const int jobs_now = tasks->count * JOBS_PER_SLOT;
    if (!jobs_now) return;
    constexpr int tiles = (DOWN ? 2048 : 512) / expert_tile_rows(DOWN, false, false);
    int group_job, stripe, stripes;
    if constexpr (VAR & 2) {
        stripes = min(tiles, max(1, workers / jobs_now));
        group_job = worker / stripes; stripe = worker % stripes;
        if (group_job >= jobs_now) return;
    } else {
        group_job = worker % jobs_now; stripe = worker / jobs_now;
        stripes = min(tiles, (workers - 1 - group_job) / jobs_now + 1);
        if (stripe >= stripes) return;
    }
    const DeepExpertGroup group = tasks->groups[group_job / JOBS_PER_SLOT];
    const int nh = group.hits; const unsigned rows = group.rows;
    const Gemv2Args& j = jobs[group.slot * JOBS_PER_SLOT + group_job % JOBS_PER_SLOT];
    constexpr int G = (VAR & 4) ? 2 : 1;
    if constexpr (VAR & 1) {
        expert_stripe_deep<4, DOWN, false, KT, G>(j, stripe, stripes, nh, buf, bar, red, rows);
    } else {
        if (nh == 1)
            expert_stripe_deep<1, DOWN, false, KT, G>(j, stripe, stripes, 1, buf, bar, red, rows);
        else if (nh == 2)
            expert_stripe_deep<2, DOWN, false, KT, G>(j, stripe, stripes, 2, buf, bar, red, rows);
        else
            expert_stripe_deep<4, DOWN, false, KT, G>(j, stripe, stripes, nh, buf, bar, red, rows);
    }
}

// One contiguous bulk copy per output stripe. Keep it resident across all hit batches.
__host__ __device__ constexpr int deep2_rows(bool down, bool shared) {
    return down ? (shared ? 16 : 32) : (shared ? 8 : 16);
}

__device__ __forceinline__ void deep2_wait(uint64_t* bar, int phase) {
    asm volatile("{ .reg .pred p; wait_tile: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                 " @!p bra wait_tile; }" :: "r"(sm_addr(bar)), "r"(phase) : "memory");
}

// Compute a's lower subtree in the low half and b's in the high half.
// In both halves the lower-index operand is the *left* operand, as on the
// path to lane zero in warp_sum. No assumption about reordering FP adds.
template <int OFFSET>
__device__ __forceinline__ float deep2_fold(float a, float b, int lane) {
    const bool high = (lane & OFFSET) != 0;
    const float peer = __shfl_xor_sync(0xffffffffu, high ? a : b, OFFSET);
    return __fadd_rn(high ? peer : a, high ? b : peer);
}

template <int R>
__device__ __forceinline__ float deep2_reduce_rows(const float (&v)[R], int lane) {
    static_assert(R == 2 || R == 4);
    float s;
    if constexpr (R == 4) {
        const float even = deep2_fold<16>(v[0], v[2], lane);
        const float odd  = deep2_fold<16>(v[1], v[3], lane);
        s = deep2_fold<8>(even, odd, lane);
    } else {
        s = deep2_fold<16>(v[0], v[1], lane);
    }
#pragma unroll
    for (int off = 16 / R; off; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    return s;  // row k's root is in lane k * (32 / R)
}

__device__ __forceinline__ void deep2_quant_hits(const Gemv2Args& j, unsigned rows, int nh,
                                                 Q8_1Block* x, int warp, int lane) {
    for (int i = warp; i < nh * 16; i += 8) {
        const int tr = (rows >> (4 * (i / 16))) & 15;
        const int elem = tr * FF_EXP + (i % 16) * 32 + lane;
        fu_quant_warp_q8_1(fu_silu(j.sg[elem]) * j.su[elem], x + i);
    }
    __syncthreads();
}

template <bool DOWN, int KT, int N>
__device__ __forceinline__ void deep2_routed_batch(const Gemv2Args& j, const uint8_t* weights,
        Q8_1Block* x, float* out, uint64_t* bar, int phase, int first, unsigned rows, int nh) {
    constexpr int TILE = deep2_rows(DOWN, false), R = TILE / 8;
    constexpr bool CACHE = DOWN && N <= 2;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto* packed = reinterpret_cast<ExpertUpX*>(x);
    ExpertLaneX cache[2][CACHE ? N : 1];
    const bool fused = DOWN && j.sg;
    if (fused) deep2_quant_hits(j, rows, nh, x, warp, lane);
    if constexpr (CACHE) {
        int tr[N];
#pragma unroll
        for (int t = 0; t < N; ++t) tr[t] = fused ? t : int((rows >> (4 * t)) & 15);
        expert_cache_down<N, KT>(fused ? x : j.qx, lane, cache, tr);
    } else if constexpr (DOWN) {
        if (!fused) {
            expert_pack_down_deep<KT>(j.qx, packed, warp, lane, nh, rows);
            __syncthreads();
        }
    } else {
        expert_pack_up_deep<N>(j.qx, packed, warp, lane, nh, rows);
        __syncthreads();
    }
    // 写回地址与缩放提前取（与点积重叠），避免同步后再等全局读
    const int wi = threadIdx.x;
    float* wy = nullptr;
    float wsc = 1.f;
    const bool wsc_on = j.a.y_scale != nullptr;
    if (wi < nh * TILE) {
        const int tr = (rows >> (4 * (wi / TILE))) & 15;
        wy = j.a.y + tr * (j.y_stride ? j.y_stride : (DOWN ? N_EMBD : FF_EXP)) + first + wi % TILE;
        if (wsc_on) wsc = j.a.y_scale[tr * j.y_scale_stride + j.a.y_scale_idx];
    }
    if (phase >= 0) deep2_wait(bar, phase);

    float partial[N][R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t* row = weights + (8 * r + warp) * expert_rb(DOWN, KT);
        float sum[N] = {};
        if constexpr (CACHE) dp_expert_v3<N, true, KT>(row, packed, lane, cache, sum);
        else dp_expert_v3_deep<N, DOWN, KT, N>(row, packed, x, j.qx, fused, lane, nh, rows, sum);
#pragma unroll
        for (int t = 0; t < N; ++t) partial[t][r] = sum[t];
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        if (t >= nh) break;
        const float v = deep2_reduce_rows(partial[t], lane);
        if (lane % (32 / R) == 0) out[t * TILE + lane / (32 / R) * 8 + warp] = v;
    }
    __syncthreads();
    // Regroup the roots so a warp writes contiguous output features.
    if (wy) {
        float v = out[wi];
        if (wsc_on) v = __fmul_rn(v, wsc);
        *wy = v;
    }
}

template <bool DOWN>
__device__ __forceinline__ void deep2_shared_batch(const Gemv2Args& j, const uint8_t* weights,
        Q8_1Block* x, float* red, uint64_t* bar, int phase, int first, int row0, int nh) {
    constexpr int NX = DOWN ? 16 : 64, TILE = deep2_rows(DOWN, true);
    constexpr int WPR = DOWN ? 1 : 2, STEP = 8 / WPR;
    static_assert(TILE / STEP * 4 * 8 <= 4 * deep2_rows(DOWN, false));  // space for both sets of warp roots
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (DOWN && j.sg) {
        // Four ascending source-row nibbles. Only the first nh are consumed.
        deep2_quant_hits(j, 0x3210u + row0 * 0x1111u, nh, x, warp, lane);
    } else {
        const auto* src = reinterpret_cast<const uint4*>(j.qx + row0 * NX);
        auto* dst = reinterpret_cast<uint4*>(x);
        const int vectors = nh * NX * int(sizeof(Q8_1Block)) / int(sizeof(uint4));
        for (int i = threadIdx.x; i < vectors; i += 256) dst[i] = src[i];
        __syncthreads();
    }
    const int wi = threadIdx.x;
    float* wy = nullptr;
    float wsc = 1.f;
    const bool wsc_on = j.a.y_scale != nullptr;
    if (wi < nh * TILE) {
        const int t = wi / TILE;
        wy = j.a.y + (row0 + t) * (j.y_stride ? j.y_stride : (DOWN ? N_EMBD : FF_EXP)) + first + wi % TILE;
        if (wsc_on) wsc = j.a.y_scale[(row0 + t) * j.y_scale_stride + j.a.y_scale_idx];
    }
    if (phase >= 0) deep2_wait(bar, phase);
#pragma unroll
    for (int r = 0; r < TILE / STEP; ++r) {
        const uint8_t* row = weights + (r * STEP + warp / WPR) * NX * 34;
        float sum[4] = {};
        dp_q8_0_deep<4, 4>(row, x, x, NX, lane, warp % WPR, WPR, nh, sum);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t >= nh) break;
            const float v = warp_sum(sum[t]);
            if (!lane) red[r * 32 + t * 8 + warp] = v;
        }
    }
    __syncthreads();
    if (wy) {
        const int t = wi / TILE, r = wi % TILE;
        const float* pair = red + (r / STEP) * 32 + t * 8 + (r % STEP) * WPR;
        float v = pair[0];
        if constexpr (WPR == 2) v += pair[1];
        if (wsc_on) v = __fmul_rn(v, wsc);
        *wy = v;
    }
}

template <bool DOWN, int KT>
__global__ void __launch_bounds__(256, DOWN ? 4 : 3)
k_expert_gemv_deep_groups2(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens, const DeepExpertTasks* tasks) {
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar;
    __shared__ float out[4 * deep2_rows(DOWN, false)];
    constexpr int ROWS = DOWN ? N_EMBD : FF_EXP, JOBS = DOWN ? 1 : 2;
    constexpr int TILE = deep2_rows(DOWN, false), DENSE_TILE = deep2_rows(DOWN, true);
    constexpr int BYTES = TILE * expert_rb(DOWN, KT), DENSE_BYTES = DENSE_TILE * (DOWN ? 16 : 64) * 34;
    static_assert(ROWS % TILE == 0 && ROWS % DENSE_TILE == 0 && BYTES % 16 == 0 && DENSE_BYTES % 16 == 0);
    constexpr int STRIPES = ROWS / TILE, DENSE_STRIPES = ROWS / DENSE_TILE;
    auto* x = reinterpret_cast<Q8_1Block*>(buf + (BYTES > DENSE_BYTES ? BYTES : DENSE_BYTES));
    pdl_sync();
    const int dense = int(blockIdx.x) - p.scalar;
    if (dense < 0) {
        deep_scalar_gate(jobs[p.routed + p.shared], tokens, out);
        return;
    }
    const int worker = dense - p.shared * DENSE_STRIPES;
    if (worker < 0) {
        const Gemv2Args& j = jobs[p.routed + dense / DENSE_STRIPES];
        const int stripe = dense % DENSE_STRIPES;
        expert_init_barriers<1>(&bar);
        if (!threadIdx.x) expert_fill(buf, j.a.w.p + size_t(j.a.mat) * j.a.w.mat_bytes + stripe * DENSE_BYTES,
                                      DENSE_BYTES, &bar, x, j.qx, 0);
        for (int t = 0; t < tokens; t += 4) {
            deep2_shared_batch<DOWN>(j, buf, x, out, &bar, t ? -1 : 0, stripe * DENSE_TILE, t, min(4, tokens - t));
            if (t + 4 < tokens) __syncthreads();
        }
        return;
    }

    const int workers = gridDim.x - p.scalar - p.shared * DENSE_STRIPES;
    const int work = tasks->count * JOBS * STRIPES;
    if (worker >= work) return;
    expert_init_barriers<1>(&bar);
    int phase = 0;
    for (int idx = worker; idx < work; idx += workers) {
        const int job = idx / STRIPES, stripe = idx % STRIPES;
        const Gemv2Args& j = jobs[job];
        const int mat = j.a.mat_ids[j.a.mat_slot];
        if (!threadIdx.x) expert_fill(buf, j.a.w.p + size_t(mat) * j.a.w.mat_bytes + stripe * BYTES,
                                      BYTES, &bar, x, j.qx, 0);
        unsigned mask = tasks->masks[job / JOBS];
        int wait = phase;
        while (mask) {
            const int nh = min(4, __popc(mask));
            unsigned rows = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t >= nh) break;
                rows |= unsigned(__ffs(mask) - 1) << (4 * t);
                mask &= mask - 1;
            }
            if (nh == 1) deep2_routed_batch<DOWN, KT, 1>(j, buf, x, out, &bar, wait, stripe * TILE, rows, 1);
            else if (nh == 2) deep2_routed_batch<DOWN, KT, 2>(j, buf, x, out, &bar, wait, stripe * TILE, rows, 2);
            else deep2_routed_batch<DOWN, KT, 4>(j, buf, x, out, &bar, wait, stripe * TILE, rows, nh);
            wait = -1;
            if (mask) __syncthreads();  // scratch and output roots can now be reused
        }
        if (idx + workers < work) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
        phase ^= 1;
    }
}

void launch_gemv2(const Gemv2Args& single, const Gemv2Args* jobs, int n_jobs, int blocks,
                  int tokens, cudaStream_t st) {
    if (blocks <= 0) return;
    const int threads = 32 * GEMV_WARPS;
    switch (tokens) {
    case 1: q4d_launch(k_gemv2<1>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 2: q4d_launch(k_gemv2<2>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 3: q4d_launch(k_gemv2<3>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 4: q4d_launch(k_gemv2<4>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 5: q4d_launch(k_gemv2<5>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 6: q4d_launch(k_gemv2<6>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 7: q4d_launch(k_gemv2<7>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 8: q4d_launch(k_gemv2<8>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 9: q4d_launch(k_gemv2<9>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 10: q4d_launch(k_gemv2<10>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 11: q4d_launch(k_gemv2<11>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 12: q4d_launch(k_gemv2<12>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 13: q4d_launch(k_gemv2<13>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    default: std::fprintf(stderr, "q4d: gemv2 supports 1..13 tokens, got %d\n", tokens); std::abort();
    }
}

}  // namespace

static float expert_smul() {
    static const float smul = [] { const char* e = std::getenv("Q4D_EXPERT_SMUL"); return e ? (float) std::atof(e) : 0.f; }();
    return smul;
}

ExpertGemvPlan make_expert_gemv_plan(const Gemv2Args* jobs, int n_jobs) {
    // 默认开启（2026-12-05 实测逐位相同且更快）；Q4D_EXPERT_GEMV=0 退回旧 gemv2_batch
    const char* enabled = std::getenv("Q4D_EXPERT_GEMV");
    if ((enabled && enabled[0] == '0') || n_jobs <= 0 || n_jobs > 2 * (VMAX_DEEP * TOPK + 1) + 1) return {};   // gate/up：2×(UMAX+1)+1，UMAX = VMAX_DEEP × 8
    ExpertGemvPlan p;
    p.down = jobs[0].a.w.in == 512;
    const int in = p.down ? 512 : 2048, out = p.down ? 2048 : 512;
    for (int i = 0; i < n_jobs; ++i) {
        const auto& j = jobs[i];
        const auto& a = j.a;
        const auto& w = a.w;
        if (!w.valid() || (uintptr_t(w.p) & 31) || (w.mat_bytes & 15) ||
            w.in != in || !a.y || a.xmode != XM_PLAIN || a.mode || a.r0 ||
            (a.nrows >= 0 && a.nrows != w.out)) return {};
        if (!p.down && w.type == WType::F32 && w.out == 1 && i == n_jobs - 1) {
            if (w.row_bytes != 8192 || a.mat_ids || a.mat || a.y_scale || j.skip_neg || !a.x) return {};
            p.scalar = 1;
        } else {
            if (w.out != out || !j.qx || (uintptr_t(j.qx) & 15)) return {};
            if (w.type == WType::Q8_0) {
                if (w.row_bytes & 15) return {};
                if (a.mat_ids || j.skip_neg || w.row_bytes != size_t(in / 32 * 34)) return {};
                ++p.shared;
            } else {
                const int kt = w.type == WType::Q4_K ? 4 : w.type == WType::Q5_K ? 5 : w.type == WType::Q6_K ? 6 : 0;
                const bool ok_t = p.down ? (kt == 5 || kt == 6) : (kt == 4 || kt == 5);
                if (p.shared || !a.mat_ids || !ok_t || (p.kt && p.kt != kt) || w.row_bytes != size_t(expert_rb(p.down, kt))) return {};
                p.kt = kt;
                ++p.routed;
            }
        }
    }
    if (!p.routed) return {};
    static const bool v3 = [] { const char* e = std::getenv("Q4D_EXPERT_V3"); return !e || e[0] != '0'; }();
    p.v3 = v3;
    static const bool pf = [] { const char* e = std::getenv("Q4D_EXPERT_PF"); return !e || e[0] != '0'; }();
    p.pf_shared = pf;
    if (p.down) {
        p.fuse_swiglu = moe_fuse_enabled();
        for (int i = 0; i < n_jobs; ++i) if (!jobs[i].sg || !jobs[i].su) p.fuse_swiglu = false;
    }
    int device, sms;
    Q4D_CK(cudaGetDevice(&device));
    Q4D_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    static const bool pipe = [] { const char* e = std::getenv("Q4D_EXPERT_PIPE"); return !e || e[0] != '0'; }();
    if (pipe) p.pipe_sms = sms;
    // 并集常有空槽，按至多 16 个活跃专家估算网格；每槽至少留一条流水。
    const int n_slots = p.down ? p.routed : p.routed / 2;
    const float smul_env = expert_smul();
    int stripes = 1;
    if (n_slots > 32) {
        // Deep verify (T = 5..13, n_slots = 8*T): scale active-expert estimate so stripes stay around 6-12 (gate/up) / 16-28 (down),
        // keeping 2-3 active waves per SM and avoiding excessive empty-slot CTAs. T <= 4 (n_slots <= 32) keeps the exact original formula.
        const int est_active = 24 + (n_slots - 32) * 3 / 8;
        const int units = (p.down ? est_active : 2 * est_active) + 2 * p.shared;
        const int target_blocks = (p.down ? 5 : 4) * sms;
        const int base = (target_blocks + units / 2) / units;
        stripes = smul_env > 0.f ? (int) (smul_env * base) : base;
    } else {
        const int cap = p.down ? 16 : 32;
        // 验证（并集表 ≥ 16 槽）按上限估算，保持按 T 裁剪任务表之前的条带数（实测更多更小的条带在 T=2 时慢约 60 µs）
        const int units = (p.routed >= 16 ? cap : (p.routed < cap ? p.routed : cap)) + 2 * p.shared;
        // 验证（并集表 ≥ 16 槽）条带数加倍：每个 SM 更多块、更多在途读取。实测验证 T=2/3/4 分别 −83/−150/−240 µs；T=1 解码无变化，保持 1 倍。
        const float smul = smul_env > 0.f ? smul_env : (p.routed >= 16 ? 2.f : 1.f);
        stripes = (int) (smul * ((2 * sms + units / 2) / units));
    }
    const int tiles = p.down ? 128 : 64;
    p.stripes = stripes < 1 ? 1 : (stripes > tiles ? tiles : stripes);
    return p;
}

bool moe_fuse_enabled() { const char* e = std::getenv("Q4D_FUSE"); return e && e[0] == '1'; }

void expert_plan_set_router(ExpertGemvPlan& p, const float* rl, int32_t* ids, float* rw) {
    if (!p.stripes || p.down || !moe_fuse_enabled()) return;
    p.rl = rl; p.ids_out = ids; p.rw_out = rw;
}

template <int T, bool PIPE>
static void launch_expert_impl(ExpertGemvPlan p, const Gemv2Args* jobs, cudaStream_t st) {
    constexpr int stages = PIPE ? EXPERT_PIPE_STAGES : 2;
    const int dense_multiplier = PIPE && p.down ? 1 : 2;
    const int routed_bytes = expert_tile_bytes(p.down, false, p.kt, PIPE);
    const int tile_bytes = p.shared ? std::max(routed_bytes, expert_tile_bytes(p.down, true, p.kt, PIPE)) : routed_bytes;
    const int bytes = stages * tile_bytes + T * (p.down ? 16 : 64) * sizeof(Q8_1Block);
    if constexpr (PIPE) {
        // Allow for empty union slots. Start near a resident wave on SM120 (100 KiB/SM),
        // leaving room for static shared memory and allocation rounding.
        const int units = std::min(p.routed, (p.down ? 1 : 2) * TOPK * std::min(T, 2)) + dense_multiplier * p.shared;
        const int resident = std::min(4, (100 * 1024) / (bytes + 1024));
        const int tiles = (p.down ? 2048 : 512) / expert_tile_rows(p.down, false, true);
        const float smul = expert_smul();
        const int stripes = (p.pipe_sms * resident - p.scalar) / units;
        p.stripes = std::clamp(smul > 0.f ? (int) (smul * stripes) : stripes, 1, tiles);
    }
    const int blocks = p.stripes * (p.routed + dense_multiplier * p.shared) + p.scalar;
    auto k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6, false, PIPE> : k_expert_gemv<T, true, 5, false, PIPE>)
                    : (p.kt == 5 ? k_expert_gemv<T, false, 5, false, PIPE> : k_expert_gemv<T, false, 4, false, PIPE>);
    if constexpr (T >= 2 && T <= 4) {
        if (p.v3) {
            k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6, true, PIPE> : k_expert_gemv<T, true, 5, true, PIPE>)
                       : (p.kt == 5 ? k_expert_gemv<T, false, 5, true, PIPE> : k_expert_gemv<T, false, 4, true, PIPE>);
        }
    }
    q4d_launch(k, blocks, PIPE ? 32 * EXPERT_PIPE_WARPS : 256, bytes, st, p, jobs);
}

template <int T>
static void launch_expert(ExpertGemvPlan p, const Gemv2Args* jobs, cudaStream_t st) {
    if constexpr (T <= 4) {
        // The fused router uses one thread per expert and needs the 256-thread CTA.
        // 实测（expert_bench，µs/层）只有 T=2 明显变快（gate/up Q4_K 19.5 -> 15.8），T=1 变慢、T=3/4 持平 -> 默认只对 T=2 启用。
        // Q4D_EXPERT_PIPE_T = 启用的 T 列表（如 "2" 或 "1234"）
        static const unsigned tmask = [] { const char* e = std::getenv("Q4D_EXPERT_PIPE_T"); unsigned m = 0; if (!e) return 1u << 2; for (; *e; ++e) if (*e >= '1' && *e <= '6') m |= 1u << (*e - '0'); return m; }();
        if (p.pipe_sms && !p.rl && ((tmask >> T) & 1u)) return launch_expert_impl<T, true>(p, jobs, st);
    }
    launch_expert_impl<T, false>(p, jobs, st);
}

template <int MAX_T>
static void launch_expert_deep(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens, cudaStream_t st) {
    const int routed_bytes = expert_tile_bytes(p.down, false, p.kt, false);
    const int tile_bytes = p.shared ? std::max(routed_bytes, expert_tile_bytes(p.down, true, p.kt, false)) : routed_bytes;
    const int act_toks = p.down ? tokens : std::min(tokens, 8);
    const int bytes = 2 * tile_bytes + act_toks * (p.down ? 16 : 64) * (int) sizeof(Q8_1Block);
    const int blocks = p.stripes * (p.routed + 2 * p.shared) + p.scalar;
    auto k = p.down ? (p.kt == 6 ? k_expert_gemv_deep<MAX_T, true, 6> : k_expert_gemv_deep<MAX_T, true, 5>)
                    : (p.kt == 5 ? k_expert_gemv_deep<MAX_T, false, 5> : k_expert_gemv_deep<MAX_T, false, 4>);
    q4d_launch(k, blocks, 256, bytes, st, p, jobs, tokens);
}

bool expert_deep2_enabled() {
    static const bool enabled = [] {
        const char* e = std::getenv("Q4D_EXPERT_DEEP2");
        // Explicit tuning of the legacy stripes/groups selects the implementation it tunes.
        return (!e || e[0] != '0') && !std::getenv("Q4D_EXPERT_GVAR") && !std::getenv("Q4D_EXPERT_SHT")
            && !std::getenv("Q4D_EXPERT_GWMUL") && !std::getenv("Q4D_EXPERT_SMUL");
    }();
    return enabled;
}

static void launch_expert_deep2(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens,
                                const DeepExpertTasks* tasks, cudaStream_t st) {
    const int rows = p.down ? N_EMBD : FF_EXP, nx = p.down ? 16 : 64;
    const int tile = deep2_rows(p.down, false), dense_tile = deep2_rows(p.down, true);
    const int bytes = std::max(tile * expert_rb(p.down, p.kt), dense_tile * nx * 34) + 4 * nx * sizeof(Q8_1Block);
    // A graph fixes only the worker budget. A larger replay union is covered
    // by the grid-stride loop, including the all-distinct (8*T) case.
    const int estimated_slots = 14 + 2 * tokens;  // code prompts: mean unions 25.6 / 32.6 / 36.6 at T=6/9/12
    const int workers = estimated_slots * (p.down ? 1 : 2) * (rows / tile);
    const int blocks = p.scalar + p.shared * (rows / dense_tile) + workers;
    auto k = p.down ? (p.kt == 6 ? k_expert_gemv_deep_groups2<true, 6> : k_expert_gemv_deep_groups2<true, 5>)
                    : (p.kt == 5 ? k_expert_gemv_deep_groups2<false, 5> : k_expert_gemv_deep_groups2<false, 4>);
    q4d_launch(k, blocks, 256, bytes, st, p, jobs, tokens, tasks);
}

static void launch_expert_deep_groups(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens,
                                      const DeepExpertTasks* tasks, cudaStream_t st) {
    const int tile = std::max(expert_tile_bytes(p.down, false, p.kt, false),
                              expert_tile_bytes(p.down, true, p.kt, false));
    // Q4D_EXPERT_SHT：共享专家每块行数（4 = Codex 原版；8 = 默认，T=13 实测最快；0 = 整窗：T ≤ 8 用 8，否则 13，13 行实例反而慢）
    static const int sht_env = [] { const char* e = std::getenv("Q4D_EXPERT_SHT"); return e ? std::atoi(e) : 8; }();
    const int sht = sht_env == 4 ? 4 : sht_env == 8 ? 8 : (tokens <= 8 ? 8 : VMAX_DEEP);
    const int act_rows = std::max(4, p.down ? sht : std::min(sht, 8));   // 与 expert_stripe_deep 的 PACK_CAP 一致
    const int bytes = 2 * tile + act_rows * (p.down ? 16 : 64) * sizeof(Q8_1Block);
    // p.routed is also an upper bound on group jobs (one group per hit).
    // Keep at least that many workers even with a small Q4D_EXPERT_SMUL.
    const int slots = tokens * TOPK;
    const int estimated_groups = 24 + (slots - 32) * 3 / 8;
    // 工作 CTA 数倍率（实测：T ≤ 8 取 1.25、T ≥ 9 取 2 最快）；Q4D_EXPERT_GWMUL 覆盖
    static const float wenv = [] { const char* e = std::getenv("Q4D_EXPERT_GWMUL"); return e ? (float) std::atof(e) : 0.f; }();
    const float wmul = wenv > 0.f ? wenv : (tokens <= 8 ? 1.25f : 2.f);
    const int workers = std::max(p.routed, (int) (wmul * estimated_groups * (p.down ? 1 : 2) * p.stripes));
    const int blocks = workers + p.shared * ((tokens + sht - 1) / sht) * 2 * p.stripes + p.scalar;
    // 默认 VAR=2：同一任务的条带排在相邻 CTA（Codex 原版跨专家交错排，T=5..10 比旧深窗 kernel 慢约 10%，实测是 DRAM 局部性）
    static const int var = [] { const char* e = std::getenv("Q4D_EXPERT_GVAR"); return e ? std::atoi(e) : 2; }();
#define Q4D_KG(S, V) (p.down ? (p.kt == 6 ? k_expert_gemv_deep_groups<true, 6, S, V> : k_expert_gemv_deep_groups<true, 5, S, V>)                              : (p.kt == 5 ? k_expert_gemv_deep_groups<false, 5, S, V> : k_expert_gemv_deep_groups<false, 4, S, V>))
    auto k = sht == 4 ? Q4D_KG(4, 0) : sht != 8 ? Q4D_KG(VMAX_DEEP, 0)
           : var == 1 ? Q4D_KG(8, 1) : var == 2 ? Q4D_KG(8, 2) : var == 4 ? Q4D_KG(8, 4) : var == 7 ? Q4D_KG(8, 7) : Q4D_KG(8, 0);
#undef Q4D_KG
    q4d_launch(k, blocks, 256, bytes, st, p, jobs, tokens, tasks);
}

void gemv2_expert_batch(ExpertGemvPlan plan, const Gemv2Args* jobs, int n_jobs, int blocks,
                        int tokens, cudaStream_t st, const DeepExpertTasks* tasks) {
    if (plan.stripes && tokens >= 1 && tokens <= VMAX_DEEP) {
        switch (tokens) {
        case 1: return launch_expert<1>(plan, jobs, st);
        case 2: return launch_expert<2>(plan, jobs, st);
        case 3: return launch_expert<3>(plan, jobs, st);
        case 4: return launch_expert<4>(plan, jobs, st);
        default:
            if (plan.v3) {
                if (tasks) {
                    if (expert_deep2_enabled()) return launch_expert_deep2(plan, jobs, tokens, tasks, st);
                    return launch_expert_deep_groups(plan, jobs, tokens, tasks, st);
                }
                if (tokens <= 8) return launch_expert_deep<8>(plan, jobs, tokens, st);
                return launch_expert_deep<VMAX_DEEP>(plan, jobs, tokens, st);
            }
            break;
        }
    }
    gemv2_batch(jobs, n_jobs, blocks, tokens, st);
}

void gemv2_quantize(const float* x, Q8_1Block* qx, int in, int tokens, cudaStream_t st) {
    if (in <= 0 || in % 32 || tokens <= 0 || tokens > VMAX_DEEP) return;
    const int blocks = in / 32;
    const dim3 grid((blocks + GEMV_WARPS - 1) / GEMV_WARPS, tokens);
    q4d_launch(k_quantize_q8_1, grid, 32 * GEMV_WARPS, 0, st, x, qx, blocks);
}

int gemv2_blocks(const Gemv2Args& j) {
    const GemvArgs& a = j.a;
    const int rows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int rpb = GEMV_WARPS / gemv2_wpr(a.w.type, a.w.in) * gemv2_rpw(a.w.type, a.w.in);
    return rows > 0 ? (rows + rpb - 1) / rpb : 0;
}

void gemv2(const Gemv2Args& j, int tokens, cudaStream_t st) {
    launch_gemv2(j, nullptr, 0, gemv2_blocks(j), tokens, st);
}

void gemv2_batch(const Gemv2Args* d_jobs, int n_jobs, int total_blocks, int tokens, cudaStream_t st) {
    if (n_jobs > 0) launch_gemv2({}, d_jobs, n_jobs, total_blocks, tokens, st);
}

bool gemv2_dense_deep(const Gemv2Args* jobs, int n, int tokens, cudaStream_t st) {
    static const bool enabled = [] {
        const char* e = std::getenv("Q4D_DENSE_DEEP");
        return !e || e[0] != '0';
    }();
    if (!enabled || tokens < 5 || tokens > VMAX_DEEP || n < 1 || n > 5) return false;
    bool mixed = false;
    for (int i = 0; i < n; ++i) {
        const WType type = jobs[i].a.w.type;
        mixed |= type == WType::Q4_K || type == WType::Q5_K || type == WType::Q6_K;
    }
    switch (jobs[0].a.w.in) {
    case 2048: return mixed ? launch_dense<2048, true>(jobs, n, tokens, st) : launch_dense<2048, false>(jobs, n, tokens, st);
    case 4096: return mixed ? launch_dense<4096, true>(jobs, n, tokens, st) : launch_dense<4096, false>(jobs, n, tokens, st);
    default: return false;
    }
}

bool gemv2_head_q6k(const Gemv2Args& j, int T, cudaStream_t st) {
    // Q4D_HEAD_R：每 warp 行数（默认 4，实测略优于 2；0 = 关闭，走 k_gemv2）
    static const int R = [] { const char* e = std::getenv("Q4D_HEAD_R"); return e ? std::atoi(e) : 4; }();
    const GemvArgs& a = j.a;
    if (!R || a.w.type != WType::Q6_K || a.w.in != 2048 || a.mode != 0 || a.y_scale || a.mat_ids || a.r0 != 0 || a.nrows >= 0
        || a.mat != 0 || !j.qx || T < 5 || T > VMAX_DEEP)
        return false;
    if (R == 1) return launch_head_q6k_r<1>(j, T, st);
    if (R == 4) return launch_head_q6k_r<4>(j, T, st);
    return launch_head_q6k_r<2>(j, T, st);
}

}  // namespace q4d
