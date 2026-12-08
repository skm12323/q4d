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
__device__ __forceinline__ uint32_t load_word_opt(const uint8_t* p, bool align4) {
    return align4 ? *reinterpret_cast<const uint32_t*>(p) : load_word_u16(p);
}

// 统一整块精确整数点积算术（P4 MMA）共用辅助：
// warp_sum_g8: 8 组（lane = 0,4,8,12,16,20,24,28）归约，对应 2 超块 x 4 组
// warp_sum_g4: 4 组（lane = 0,8,16,24）归约，对应 Q8_0 或一般 K-quant
__device__ __forceinline__ float warp_sum_g8(float v) {
    v += __shfl_xor_sync(FULL_WARP, v, 16);
    v += __shfl_xor_sync(FULL_WARP, v, 8);
    v += __shfl_xor_sync(FULL_WARP, v, 4);
    return v;
}
__device__ __forceinline__ float warp_sum_g4(float v) {
    v += __shfl_xor_sync(FULL_WARP, v, 16);
    v += __shfl_xor_sync(FULL_WARP, v, 8);
    return v;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void decode_k45_hdr(const uint8_t* blk, int g,
                                               float& d, float& dmin,
                                               int& s0, int& s1, int& m0, int& m1) {
    const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
    const unsigned pair_sel = 0x5410u + 0x2222u * (unsigned) (g & 1);
    const uint32_t low = __byte_perm(hdr.y, hdr.z, pair_sel);
    const uint32_t high = __byte_perm(hdr.w, hdr.w, pair_sel);
    const uint32_t upper = ((low >> 2) & 0x30303030u)
                         | (high & 0x00000f0fu) | ((high >> 4) & 0x0f0f0000u);
    const uint32_t sm = g < 2 ? (low & 0x3f3f3f3fu) : upper;
    s0 = (int) (sm & 255u); s1 = (int) ((sm >> 8) & 255u);
    m0 = (int) ((sm >> 16) & 255u); m1 = (int) (sm >> 24);
    d = h2f((uint16_t) hdr.x);
    dmin = h2f((uint16_t) (hdr.x >> 16));
}

__device__ __forceinline__ float k45_pair_term(float d, float dmin, int s0, int s1, int m0, int m1,
                                               int q0, int q1, float a0d, float a1d, float a0s, float a1s) {
    const int i0 = s0 * q0;
    const int i1 = s1 * q1;
    const float dot = __fmaf_rn(a1d, (float) i1, __fmul_rn(a0d, (float) i0));
    const float mins = __fmaf_rn(a1s, (float) m1, __fmul_rn(a0s, (float) m0));
    return __fmaf_rn(-dmin, mins, __fmul_rn(d, dot));
}

__device__ __forceinline__ float q6k_pair_term(float d, int i0, int i1, float a0d, float a1d) {
    const float dot = __fmaf_rn(a1d, (float) i1, __fmul_rn(a0d, (float) i0));
    return __fmul_rn(d, dot);
}

__device__ __forceinline__ uint32_t sub32_u8x4(uint32_t q) {
    return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

template <int T, bool HCNORM>
__device__ __forceinline__ void dp_q8_0_blk(const uint8_t* row, const Q8_1Block* x, int nx,
                                            int lane, int part, int wpr, const float* hc,
                                            float (&sum)[T], int tokens = T) {
    const int sub = lane & 7, grp = lane >> 3;
    for (int b0 = 4 * part; b0 < nx; b0 += 4 * wpr) {
        const int b = b0 + grp;
        const bool valid = b < nx;
        const uint8_t* blk = valid ? (row + b * 34) : row;
        const float d = (valid && sub == 0) ? h2f(*(const uint16_t*) blk) : 0.f;
        const int w = valid ? (int) load_word_u16(blk + 2 + 4 * sub) : 0;
        int qv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= tokens) break;
            qv[t] = valid ? __dp4a(w, x[t * nx + b].qs[sub], 0) : 0;
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= tokens) break;
                qv[t] += __shfl_xor_sync(FULL_WARP, qv[t], o);
            }
        }
        if (valid && sub == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= tokens) break;
                float dw = d;
                if constexpr (HCNORM) dw = __fmul_rn(dw, hc[t * HC + b / (N_EMBD / 32)]);
                sum[t] = __fmaf_rn(__fmul_rn(dw, x[t * nx + b].d), (float) qv[t], sum[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= tokens) break;
        sum[t] = warp_sum_g4(sum[t]);
    }
}

template <int T, bool Q5>
__device__ __forceinline__ void dp_q45_K_1lane(const uint8_t* row, const Q8_1Block* x, int lane,
                                               float (&sum)[T], int nh = T, uint64_t rmap_bits = 0,
                                               bool use_rmap = false) {
    constexpr int BB = Q5 ? 176 : 144, QS_OFF = Q5 ? 48 : 16;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    const int b = lane >> 2, g = lane & 3;
    const uint8_t* blk = row + b * BB;
    float d, dmin; int s0, s1, m0, m1;
    decode_k45_hdr(blk, g, d, dmin, s0, s1, m0, m1);
    const uint4* qp = reinterpret_cast<const uint4*>(blk + QS_OFF + g * 32);
    const uint4* hp = reinterpret_cast<const uint4*>(blk + 16);
    int q0[T] = {}, q1[T] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 qv = qp[half];
        uint32_t q_arr[4] = {qv.x, qv.y, qv.z, qv.w};
        uint32_t h_arr[4];
        if constexpr (Q5) {
            const uint4 hv = hp[half];
            h_arr[0] = hv.x; h_arr[1] = hv.y; h_arr[2] = hv.z; h_arr[3] = hv.w;
        }
        int w0[4], w1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t u0 = q_arr[k] & LO4, u1 = (q_arr[k] >> 4) & LO4;
            if constexpr (Q5) {
                const uint32_t hi = (h_arr[k] >> (2 * g)) << 4;
                u0 |= hi & HI1;
                u1 |= (hi >> 1) & HI1;
            }
            w0[k] = (int) u0; w1[k] = (int) u1;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            const int tr = use_rmap ? (int) ((rmap_bits >> (4 * t)) & 15ull) : t;
            const Q8_1Block* a = x + tr * 64 + 2 * lane;
            const int2 a0a = reinterpret_cast<const int2*>(a[0].qs)[half * 2 + 0];
            const int2 a0b = reinterpret_cast<const int2*>(a[0].qs)[half * 2 + 1];
            const int2 a1a = reinterpret_cast<const int2*>(a[1].qs)[half * 2 + 0];
            const int2 a1b = reinterpret_cast<const int2*>(a[1].qs)[half * 2 + 1];
            int r0 = q0[t], r1 = q1[t];
            r0 = __dp4a(w0[0], a0a.x, r0); r0 = __dp4a(w0[1], a0a.y, r0);
            r0 = __dp4a(w0[2], a0b.x, r0); r0 = __dp4a(w0[3], a0b.y, r0);
            r1 = __dp4a(w1[0], a1a.x, r1); r1 = __dp4a(w1[1], a1a.y, r1);
            r1 = __dp4a(w1[2], a1b.x, r1); r1 = __dp4a(w1[3], a1b.y, r1);
            q0[t] = r0; q1[t] = r1;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        const int tr = use_rmap ? (int) ((rmap_bits >> (4 * t)) & 15ull) : t;
        const Q8_1Block* a = x + tr * 64 + 2 * lane;
        sum[t] = warp_sum(k45_pair_term(d, dmin, s0, s1, m0, m1, q0[t], q1[t], a[0].d, a[1].d, a[0].s, a[1].s));
    }
}

template <int T, bool Q5>
__device__ __forceinline__ void dp_q45_K_4lane(const uint8_t* row, const Q8_1Block* x, int lane,
                                               float (&sum)[T], int nh = T, int tok_stride_bytes = 16 * (int) sizeof(Q8_1Block)) {
    constexpr int BB = Q5 ? 176 : 144, QS_OFF = Q5 ? 48 : 16;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    const int b = lane >> 4, g = (lane >> 2) & 3, sub = lane & 3;
    const uint8_t* blk = row + b * BB;
    float d = 0.f, dmin = 0.f; int s0 = 0, s1 = 0, m0 = 0, m1 = 0;
    if (sub == 0) decode_k45_hdr(blk, g, d, dmin, s0, s1, m0, m1);
    const uint2 qv = reinterpret_cast<const uint2*>(blk + QS_OFF + g * 32)[sub];
    uint32_t w0a = qv.x & LO4, w1a = (qv.x >> 4) & LO4;
    uint32_t w0b = qv.y & LO4, w1b = (qv.y >> 4) & LO4;
    if constexpr (Q5) {
        const uint2 hv = reinterpret_cast<const uint2*>(blk + 16)[sub];
        const uint32_t ha = (hv.x >> (2 * g)) << 4, hb = (hv.y >> (2 * g)) << 4;
        w0a |= ha & HI1; w1a |= (ha >> 1) & HI1;
        w0b |= hb & HI1; w1b |= (hb >> 1) & HI1;
    }
    const uint8_t* xbase = reinterpret_cast<const uint8_t*>(x);
    int q0[T], q1[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        const Q8_1Block* a = reinterpret_cast<const Q8_1Block*>(xbase + t * tok_stride_bytes) + b * 8 + 2 * g;
        const int2 a0 = reinterpret_cast<const int2*>(a[0].qs)[sub];
        const int2 a1 = reinterpret_cast<const int2*>(a[1].qs)[sub];
        q0[t] = __dp4a((int) w0b, a0.y, __dp4a((int) w0a, a0.x, 0));
        q1[t] = __dp4a((int) w1b, a1.y, __dp4a((int) w1a, a1.x, 0));
    }
#pragma unroll
    for (int o = 2; o > 0; o >>= 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            q0[t] += __shfl_xor_sync(FULL_WARP, q0[t], o);
            q1[t] += __shfl_xor_sync(FULL_WARP, q1[t], o);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        float term = 0.f;
        if (sub == 0) {
            const Q8_1Block* a = reinterpret_cast<const Q8_1Block*>(xbase + t * tok_stride_bytes) + b * 8 + 2 * g;
            term = k45_pair_term(d, dmin, s0, s1, m0, m1, q0[t], q1[t], a[0].d, a[1].d, a[0].s, a[1].s);
        }
        sum[t] = warp_sum_g8(term);
    }
}

template <int T, bool Q5>
__device__ __forceinline__ void dp_q45_K_blk(const uint8_t* row, const Q8_1Block* x, int nx,
                                             int lane, int part, int wpr, float (&sum)[T], int tokens = T) {
    if (nx == 64 && wpr == 1) {
        dp_q45_K_1lane<T, Q5>(row, x, lane, sum, tokens);
        return;
    }
    if (nx == 16 && wpr == 1) {
        dp_q45_K_4lane<T, Q5>(row, x, lane, sum, tokens);
        return;
    }
    const int g = lane >> 3, group = 2 * g, word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    for (int b = part; b < nx / 8; b += wpr) {
        const uint8_t* blk = row + b * (Q5 ? 176 : 144);
        float d = 0.f, dmin = 0.f; int s0 = 0, s1 = 0, m0 = 0, m1 = 0;
        if (word == 0) decode_k45_hdr(blk, g, d, dmin, s0, s1, m0, m1);
        const uint32_t q = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
        uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
        if constexpr (Q5) {
            const uint32_t h = ((const uint32_t*) (blk + 16))[word];
            const uint32_t hi = (h >> group) << 4;
            w0 |= hi & HI1;
            w1 |= (hi >> 1) & HI1;
        }
        int q0[T], q1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= tokens) break;
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            q0[t] = __dp4a((int) w0, a[0].qs[word], 0);
            q1[t] = __dp4a((int) w1, a[1].qs[word], 0);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= tokens) break;
                q0[t] += __shfl_xor_sync(FULL_WARP, q0[t], o);
                q1[t] += __shfl_xor_sync(FULL_WARP, q1[t], o);
            }
        }
        if (word == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= tokens) break;
                const Q8_1Block* a = x + t * nx + b * 8 + group;
                sum[t] += k45_pair_term(d, dmin, s0, s1, m0, m1, q0[t], q1[t], a[0].d, a[1].d, a[0].s, a[1].s);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= tokens) break;
        sum[t] = warp_sum_g4(sum[t]);
    }
}

template <int T>
__device__ __forceinline__ void dp_q6_K_1lane(const uint8_t* row, const Q8_1Block* x, int lane,
                                              float (&sum)[T], int tokens = T) {
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    const int b = lane >> 2, grp = lane & 3, half = grp >> 1, pair = grp & 1;
    const int g0 = 4 * half + pair;
    const uint8_t* blk = row + b * 210;
    const bool align4 = (((uintptr_t) blk) & 3) == 0;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const int s0_lo = sc[2 * g0],     s0_hi = sc[2 * g0 + 1];
    const int s1_lo = sc[2 * g0 + 4], s1_hi = sc[2 * g0 + 5];
    const float d = h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
    const uint8_t* qlp = blk + half * 64 + pair * 32;
    const uint8_t* qhp = blk + 128 + half * 32;
    int i0[T] = {}, i1[T] = {};
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        int w0[4], w1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ql = load_word_opt(qlp + kh * 16 + 4 * k, align4);
            const uint32_t qh = load_word_opt(qhp + kh * 16 + 4 * k, align4) >> (2 * pair);
            w0[k] = (int) sub32_u8x4((ql & LO4) | ((qh << 4) & HI2));
            w1[k] = (int) sub32_u8x4(((ql >> 4) & LO4) | (qh & HI2));
        }
        const int s0 = kh == 0 ? s0_lo : s0_hi;
        const int s1 = kh == 0 ? s1_lo : s1_hi;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= tokens) break;
            const Q8_1Block* a = x + t * 64 + b * 8 + g0;
            const int2 a0a = reinterpret_cast<const int2*>(a[0].qs)[kh * 2 + 0];
            const int2 a0b = reinterpret_cast<const int2*>(a[0].qs)[kh * 2 + 1];
            const int2 a1a = reinterpret_cast<const int2*>(a[2].qs)[kh * 2 + 0];
            const int2 a1b = reinterpret_cast<const int2*>(a[2].qs)[kh * 2 + 1];
            int r0 = __dp4a(w0[0], a0a.x, 0);
            r0 = __dp4a(w0[1], a0a.y, r0);
            r0 = __dp4a(w0[2], a0b.x, r0);
            r0 = __dp4a(w0[3], a0b.y, r0);
            int r1 = __dp4a(w1[0], a1a.x, 0);
            r1 = __dp4a(w1[1], a1a.y, r1);
            r1 = __dp4a(w1[2], a1b.x, r1);
            r1 = __dp4a(w1[3], a1b.y, r1);
            if (kh == 0) { i0[t] = s0 * r0; i1[t] = s1 * r1; }
            else         { i0[t] += s0 * r0; i1[t] += s1 * r1; }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= tokens) break;
        const Q8_1Block* a = x + t * 64 + b * 8 + g0;
        sum[t] = warp_sum(q6k_pair_term(d, i0[t], i1[t], a[0].d, a[2].d));
    }
}

template <int T>
__device__ __forceinline__ void dp_q6_K_4lane(const uint8_t* row, const Q8_1Block* x, int lane,
                                              float (&sum)[T], int nh = T, int tok_stride_bytes = 16 * (int) sizeof(Q8_1Block)) {
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    const int b = lane >> 4, grp = (lane >> 2) & 3, sub = lane & 3;
    const int half = grp >> 1, pair = grp & 1, g0 = 4 * half + pair;
    const uint8_t* blk = row + b * 210;
    const bool align4 = (((uintptr_t) blk) & 3) == 0;
    const uint8_t* qlp = blk + half * 64 + pair * 32 + 8 * sub;
    const uint8_t* qhp = blk + 128 + half * 32 + 8 * sub;
    const uint32_t qla = load_word_opt(qlp, align4), qlb = load_word_opt(qlp + 4, align4);
    const uint32_t qha = load_word_opt(qhp, align4) >> (2 * pair);
    const uint32_t qhb = load_word_opt(qhp + 4, align4) >> (2 * pair);
    const int w0a = (int) sub32_u8x4((qla & LO4) | ((qha << 4) & HI2));
    const int w0b = (int) sub32_u8x4((qlb & LO4) | ((qhb << 4) & HI2));
    const int w1a = (int) sub32_u8x4(((qla >> 4) & LO4) | (qha & HI2));
    const int w1b = (int) sub32_u8x4(((qlb >> 4) & LO4) | (qhb & HI2));
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const int is = sub >> 1;
    const int s0 = sc[2 * g0 + is], s1 = sc[2 * g0 + 4 + is];
    const float d = sub == 0 ? h2f(*reinterpret_cast<const uint16_t*>(blk + 208)) : 0.f;
    const uint8_t* xbase = reinterpret_cast<const uint8_t*>(x);
    int i0[T], i1[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        const Q8_1Block* a = reinterpret_cast<const Q8_1Block*>(xbase + t * tok_stride_bytes) + b * 8 + g0;
        const int2 a0 = reinterpret_cast<const int2*>(a[0].qs)[sub];
        const int2 a1 = reinterpret_cast<const int2*>(a[2].qs)[sub];
        i0[t] = s0 * __dp4a(w0b, a0.y, __dp4a(w0a, a0.x, 0));
        i1[t] = s1 * __dp4a(w1b, a1.y, __dp4a(w1a, a1.x, 0));
    }
#pragma unroll
    for (int o = 2; o > 0; o >>= 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            i0[t] += __shfl_xor_sync(FULL_WARP, i0[t], o);
            i1[t] += __shfl_xor_sync(FULL_WARP, i1[t], o);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        float term = 0.f;
        if (sub == 0) {
            const Q8_1Block* a = reinterpret_cast<const Q8_1Block*>(xbase + t * tok_stride_bytes) + b * 8 + g0;
            term = q6k_pair_term(d, i0[t], i1[t], a[0].d, a[2].d);
        }
        sum[t] = warp_sum_g8(term);
    }
}

template <int T>
__device__ __forceinline__ void dp_q6_K_blk(const uint8_t* row, const Q8_1Block* x, int nx,
                                            int lane, int part, int wpr, float (&sum)[T], int tokens = T) {
    if (nx == 64 && wpr == 1) {
        dp_q6_K_1lane<T>(row, x, lane, sum, tokens);
        return;
    }
    if (nx == 16 && wpr == 1) {
        dp_q6_K_4lane<T>(row, x, lane, sum, tokens);
        return;
    }
    const int word = lane & 7, half = lane >> 4, pair = (lane >> 3) & 1;
    const int group = 4 * half + pair;
    const int scale = 8 * half + 2 * pair + (word >> 2);
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    for (int b = part; b < nx / 8; b += wpr) {
        const uint8_t* blk = row + b * 210;
        const uint32_t ql = load_word_u16(blk + 4 * lane);
        const uint32_t qh = load_word_u16(blk + 128 + half * 32 + 4 * word) >> (2 * pair);
        const int w0 = (int) sub32_u8x4((ql & LO4) | ((qh << 4) & HI2));
        const int w1 = (int) sub32_u8x4(((ql >> 4) & LO4) | (qh & HI2));
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const int s0 = sc[scale], s1 = sc[scale + 4];
        const float d = word == 0 ? h2f(*reinterpret_cast<const uint16_t*>(blk + 208)) : 0.f;
        int i0[T], i1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= tokens) break;
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            i0[t] = s0 * __dp4a(w0, a[0].qs[word], 0);
            i1[t] = s1 * __dp4a(w1, a[2].qs[word], 0);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= tokens) break;
                i0[t] += __shfl_xor_sync(FULL_WARP, i0[t], o);
                i1[t] += __shfl_xor_sync(FULL_WARP, i1[t], o);
            }
        }
        if (word == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= tokens) break;
                const Q8_1Block* a = x + t * nx + b * 8 + group;
                sum[t] += q6k_pair_term(d, i0[t], i1[t], a[0].d, a[2].d);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= tokens) break;
        sum[t] = warp_sum_g4(sum[t]);
    }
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

__device__ __forceinline__ int gemv2_find_job(const Gemv2Args* jobs, int n_jobs, int block, int (&sb0)[128]) {
    int job = 0;
    if (jobs && n_jobs <= 128) {
        for (int i = threadIdx.x; i < n_jobs; i += blockDim.x) sb0[i] = jobs[i].block0;
        __syncthreads();
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if (sb0[mid] <= block) job = mid;
            else end = mid;
        }
    } else if (jobs) {
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if (jobs[mid].block0 <= block) job = mid;
            else end = mid;
        }
    }
    return job;
}

template <int T, bool BLK_DOT>
__device__ __forceinline__ void gemv2_exec(const Gemv2Args& j, int block,
                                           float (&red)[T][GEMV_WARPS], float (&hc)[T * HC]) {
    const GemvArgs& a = j.a;
    if (j.skip_neg && a.mat_ids[a.mat_slot] < 0) return;   // 未用的专家槽（M3 并集表），整块退出
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wpr = gemv2_wpr(a.w.type, a.w.in), rpb = GEMV_WARPS / wpr;
#if Q4D_RPW > 1
    if (const int R = gemv2_rpw(a.w.type, a.w.in); R > 1) {   // 多行 K-quant（wpr == 1）
        const int nr = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        const int rbase = (block * GEMV_WARPS + warp) * R;
        if (rbase >= nr) return;
        const bool q5 = a.w.type == WType::Q5_K;
        if constexpr (!BLK_DOT) {
#ifdef Q4D_KQ_BOUTER   // 超块在外版：逐位相同但实测不更快（ncu 分析见 docs/attempts/expert-gemv-ncu.md），默认不用
            if (R == 4) { if (q5) kq_bouter<T, true, 4>(j, rbase, nr, lane); else kq_bouter<T, false, 4>(j, rbase, nr, lane); }
            else { if (q5) kq_bouter<T, true, 2>(j, rbase, nr, lane); else kq_bouter<T, false, 2>(j, rbase, nr, lane); }
            return;
#elif defined(Q4D_RPW_UNROLL)
            if (R == 4) { if (q5) kq_rows<T, true, 4>(j, rbase, nr, lane); else kq_rows<T, false, 4>(j, rbase, nr, lane); }
            else { if (q5) kq_rows<T, true, 2>(j, rbase, nr, lane); else kq_rows<T, false, 2>(j, rbase, nr, lane); }
            return;
#endif
        }
        // 逐行循环（不展开）：寄存器与单行版相同，序言（定位 job、读 mat_ids）摊到 R 行上
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
        const size_t stride = j.y_stride ? j.y_stride : nr;
        const int nx = a.w.in / 32;
#pragma unroll 1
        for (int rr = 0; rr < R && rbase + rr < nr; ++rr) {
            float sum[T] = {};
            const uint8_t* row = base + (size_t) (rbase + rr) * a.w.row_bytes;
            if constexpr (BLK_DOT) {
                if (q5) dp_q45_K_blk<T, true>(row, j.qx, nx, lane, 0, 1, sum);
                else dp_q45_K_blk<T, false>(row, j.qx, nx, lane, 0, 1, sum);
            } else {
                if (q5) dp_q45_K<T, true>(row, j.qx, nx, lane, 0, 1, sum);
                else dp_q45_K<T, false>(row, j.qx, nx, lane, 0, 1, sum);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = BLK_DOT ? sum[t] : warp_sum(sum[t]);
                if (lane != 0) continue;
                if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                float& y = a.y[t * stride + rbase + rr];
                if (a.mode == 0) y = v; else y += v;
            }
        }
        return;
    }
#endif
    const int r = block * rpb + warp / wpr, part = warp % wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int nx = a.w.in / 32;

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
        if constexpr (BLK_DOT) {
            switch (a.w.type) {
            case WType::Q8_0:
                if (hcnorm) dp_q8_0_blk<T, true>(row, j.qx, nx, lane, part, wpr, hc, sum);
                else dp_q8_0_blk<T, false>(row, j.qx, nx, lane, part, wpr, hc, sum);
                break;
            case WType::Q4_K: dp_q45_K_blk<T, false>(row, j.qx, nx, lane, part, wpr, sum); break;
            case WType::Q5_K: dp_q45_K_blk<T, true>(row, j.qx, nx, lane, part, wpr, sum); break;
            case WType::Q6_K: dp_q6_K_blk<T>(row, j.qx, nx, lane, part, wpr, sum); break;
            default:
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    sum[t] = warp_sum(row_dot_float(row, a.w.type, a.w.in, a.x + (size_t) t * a.w.in, lane, part, wpr));
                }
                break;
            }
        } else {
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
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = warp_sum(sum[t]);
            }
        }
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

__device__ __forceinline__ void gemv2_prefetch(const GemvArgs& a, int block) {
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
}

template <int T, bool BLK_DOT>
__global__ void __launch_bounds__(32 * GEMV_WARPS, Q4D_GEMV2_MINB)
k_gemv2(const __grid_constant__ Gemv2Args single, const Gemv2Args* jobs, int n_jobs) {
    __shared__ int sb0[128];
    __shared__ float red[T][GEMV_WARPS], hc[T * HC];
    int block = blockIdx.x;
    const int job = gemv2_find_job(jobs, n_jobs, block, sb0);
    const Gemv2Args& j = jobs ? jobs[job] : single;
    if (jobs) block -= j.block0;
    gemv2_prefetch(j.a, block);
    pdl_sync();
    gemv2_exec<T, BLK_DOT>(j, block, red, hc);
}

template <int T>
__global__ void __launch_bounds__(32 * GEMV_WARPS, T <= 8 ? Q4D_GEMV2_MINB : 4)
k_gemv2_deep(const __grid_constant__ Gemv2Args single, const Gemv2Args* jobs, int n_jobs, bool blk_dot) {
    __shared__ int sb0[128];
    __shared__ float red[T][GEMV_WARPS], hc[T * HC];
    int block = blockIdx.x;
    const int job = gemv2_find_job(jobs, n_jobs, block, sb0);
    const Gemv2Args& j = jobs ? jobs[job] : single;
    if (jobs) block -= j.block0;
    gemv2_prefetch(j.a, block);
    pdl_sync();
    if (blk_dot) gemv2_exec<T, true>(j, block, red, hc);
    else gemv2_exec<T, false>(j, block, red, hc);
}

// 一个 CTA 只解一次路由，随后在同一矩阵上流水处理连续的整行。
__device__ __forceinline__ unsigned sm_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void expert_copy(void* dst, const void* src, int bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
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

struct alignas(16) ExpertPairX {
    int4 q0[2], q1[2];
    float4 ds;   // d0, d1, s0, s1
};
static_assert(sizeof(ExpertPairX) == 2 * sizeof(Q8_1Block));

template <int T>
__device__ __forceinline__ void expert_pack_up_blk(const Q8_1Block* src, ExpertPairX* dst,
                                                   int nh, const int (&rmap)[T]) {
    const int sub = threadIdx.x & 7;
    const int stride_p = (int) blockDim.x >> 3;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        const Q8_1Block* xbase = src + rmap[t] * 64;
        for (int p = threadIdx.x >> 3; p < 32; p += stride_p) {
            const Q8_1Block* s = xbase + 2 * p;
            ExpertPairX& d = dst[t * 32 + p];
            reinterpret_cast<int*>(d.q0)[sub] = s[0].qs[sub];
            reinterpret_cast<int*>(d.q1)[sub] = s[1].qs[sub];
            if (sub == 0) d.ds = make_float4(s[0].d, s[1].d, s[0].s, s[1].s);
        }
    }
}

struct alignas(16) ExpertDownBlkX {
    int4 q;      // a0.qs[2*sub], a0.qs[2*sub+1], a1.qs[2*sub], a1.qs[2*sub+1]
    float4 ds;   // a0.d, a1.d, a0.s, a1.s
};

template <int T, int KT>
__device__ __forceinline__ void expert_cache_down_blk(const Q8_1Block* x, int lane,
                                                      ExpertDownBlkX (&cache)[T],
                                                      const int (&rmap)[T], int nh) {
    constexpr int NEXT = KT == 6 ? 2 : 1;
    const int b = lane >> 4, grp = (lane >> 2) & 3, sub = lane & 3;
    const int g0 = KT == 6 ? (4 * (grp >> 1) + (grp & 1)) : (2 * grp);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        const Q8_1Block* a = x + rmap[t] * 16 + b * 8 + g0;
        const int2 a0 = reinterpret_cast<const int2*>(a[0].qs)[sub];
        const int2 a1 = reinterpret_cast<const int2*>(a[NEXT].qs)[sub];
        cache[t].q = make_int4(a0.x, a0.y, a1.x, a1.y);
        if constexpr (KT == 6) {
            cache[t].ds = make_float4(a[0].d, a[NEXT].d, 0.f, 0.f);
        } else {
            cache[t].ds = make_float4(a[0].d, a[NEXT].d, a[0].s, a[NEXT].s);
        }
    }
}

template <int T, bool DOWN, int KT>
__device__ __forceinline__ void dp_expert_v3_blk(const uint8_t* row, const ExpertPairX* packed, int lane,
                                                 const ExpertDownBlkX (&cache)[T], float (&sum)[T], int nh = T) {
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u, HI2 = 0x30303030u;
    if constexpr (!DOWN) {
        constexpr int BB = KT == 5 ? 176 : 144, QS_OFF = KT == 5 ? 48 : 16;
        const int b = lane >> 2, g = lane & 3;
        const uint8_t* blk = row + b * BB;
        float d, dmin; int s0, s1, m0, m1;
        decode_k45_hdr(blk, g, d, dmin, s0, s1, m0, m1);
        const uint4* qp = reinterpret_cast<const uint4*>(blk + QS_OFF + g * 32);
        const uint4* hp = reinterpret_cast<const uint4*>(blk + 16);
        int q0[T] = {}, q1[T] = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 qv = qp[half];
            uint32_t q_arr[4] = {qv.x, qv.y, qv.z, qv.w};
            uint32_t h_arr[4];
            if constexpr (KT == 5) {
                const uint4 hv = hp[half];
                h_arr[0] = hv.x; h_arr[1] = hv.y; h_arr[2] = hv.z; h_arr[3] = hv.w;
            }
            int w0[4], w1[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t u0 = q_arr[k] & LO4, u1 = (q_arr[k] >> 4) & LO4;
                if constexpr (KT == 5) {
                    const uint32_t hi = (h_arr[k] >> (2 * g)) << 4;
                    u0 |= hi & HI1;
                    u1 |= (hi >> 1) & HI1;
                }
                w0[k] = (int) u0; w1[k] = (int) u1;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= nh) break;
                const ExpertPairX& px = packed[t * 32 + lane];
                const int4 a0 = px.q0[half], a1 = px.q1[half];
                int r0 = q0[t], r1 = q1[t];
                r0 = __dp4a(w0[0], a0.x, r0); r0 = __dp4a(w0[1], a0.y, r0);
                r0 = __dp4a(w0[2], a0.z, r0); r0 = __dp4a(w0[3], a0.w, r0);
                r1 = __dp4a(w1[0], a1.x, r1); r1 = __dp4a(w1[1], a1.y, r1);
                r1 = __dp4a(w1[2], a1.z, r1); r1 = __dp4a(w1[3], a1.w, r1);
                q0[t] = r0; q1[t] = r1;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            const float4 ds = packed[t * 32 + lane].ds;
            sum[t] = warp_sum(k45_pair_term(d, dmin, s0, s1, m0, m1, q0[t], q1[t], ds.x, ds.y, ds.z, ds.w));
        }
    } else if constexpr (KT == 6) {
        const int b = lane >> 4, grp = (lane >> 2) & 3, sub = lane & 3;
        const int half = grp >> 1, pair = grp & 1, g0 = 4 * half + pair;
        const uint8_t* blk = row + b * 210;
        const bool align4 = b == 0;
        const uint8_t* qlp = blk + half * 64 + pair * 32 + 8 * sub;
        const uint8_t* qhp = blk + 128 + half * 32 + 8 * sub;
        const uint32_t qla = load_word_opt(qlp, align4), qlb = load_word_opt(qlp + 4, align4);
        const uint32_t qha = load_word_opt(qhp, align4) >> (2 * pair);
        const uint32_t qhb = load_word_opt(qhp + 4, align4) >> (2 * pair);
        const int w0a = (int) sub32_u8x4((qla & LO4) | ((qha << 4) & HI2));
        const int w0b = (int) sub32_u8x4((qlb & LO4) | ((qhb << 4) & HI2));
        const int w1a = (int) sub32_u8x4(((qla >> 4) & LO4) | (qha & HI2));
        const int w1b = (int) sub32_u8x4(((qlb >> 4) & LO4) | (qhb & HI2));
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const int is = sub >> 1;
        const int s0 = sc[2 * g0 + is], s1 = sc[2 * g0 + 4 + is];
        const float d = sub == 0 ? h2f(*reinterpret_cast<const uint16_t*>(blk + 208)) : 0.f;
        int i0[T], i1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            const int4 q = cache[t].q;
            i0[t] = s0 * __dp4a(w0b, q.y, __dp4a(w0a, q.x, 0));
            i1[t] = s1 * __dp4a(w1b, q.w, __dp4a(w1a, q.z, 0));
        }
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= nh) break;
                i0[t] += __shfl_xor_sync(FULL_WARP, i0[t], o);
                i1[t] += __shfl_xor_sync(FULL_WARP, i1[t], o);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            const float term = sub == 0 ? q6k_pair_term(d, i0[t], i1[t], cache[t].ds.x, cache[t].ds.y) : 0.f;
            sum[t] = warp_sum_g8(term);
        }
    } else {
        constexpr int BB = KT == 5 ? 176 : 144, QS_OFF = KT == 5 ? 48 : 16;
        const int b = lane >> 4, g = (lane >> 2) & 3, sub = lane & 3;
        const uint8_t* blk = row + b * BB;
        float d = 0.f, dmin = 0.f; int s0 = 0, s1 = 0, m0 = 0, m1 = 0;
        if (sub == 0) decode_k45_hdr(blk, g, d, dmin, s0, s1, m0, m1);
        const uint2 qv = reinterpret_cast<const uint2*>(blk + QS_OFF + g * 32)[sub];
        uint32_t w0a = qv.x & LO4, w1a = (qv.x >> 4) & LO4;
        uint32_t w0b = qv.y & LO4, w1b = (qv.y >> 4) & LO4;
        if constexpr (KT == 5) {
            const uint2 hv = reinterpret_cast<const uint2*>(blk + 16)[sub];
            const uint32_t ha = (hv.x >> (2 * g)) << 4, hb = (hv.y >> (2 * g)) << 4;
            w0a |= ha & HI1; w1a |= (ha >> 1) & HI1;
            w0b |= hb & HI1; w1b |= (hb >> 1) & HI1;
        }
        int q0[T], q1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            const int4 q = cache[t].q;
            q0[t] = __dp4a((int) w0b, q.y, __dp4a((int) w0a, q.x, 0));
            q1[t] = __dp4a((int) w1b, q.w, __dp4a((int) w1a, q.z, 0));
        }
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= nh) break;
                q0[t] += __shfl_xor_sync(FULL_WARP, q0[t], o);
                q1[t] += __shfl_xor_sync(FULL_WARP, q1[t], o);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= nh) break;
            const float4 ds = cache[t].ds;
            const float term = sub == 0 ? k45_pair_term(d, dmin, s0, s1, m0, m1, q0[t], q1[t], ds.x, ds.y, ds.z, ds.w) : 0.f;
            sum[t] = warp_sum_g8(term);
        }
    }
}

template <int T, bool BLK_DOT> struct ExpertDownCache { ExpertLaneX v3[2][T]; };
template <int T> struct ExpertDownCache<T, true> { ExpertDownBlkX blk[T]; };

template <int T, bool DOWN, bool SHARED, int KT, bool V3 = false, bool PIPE = false, bool BLK_DOT = false>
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
    auto* packed_pair = reinterpret_cast<ExpertPairX*>(x);
    ExpertDownCache<T, BLK_DOT> cache;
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
            if constexpr (BLK_DOT) {
                expert_pack_up_blk<T>(j.qx, packed_pair, nh, rmap);
            } else {
                // Four warps pack the same eight activation superblocks as the old CTA.
                expert_pack_up<T>(j.qx, packed, warp, lane, nh, rmap);
                expert_pack_up<T>(j.qx, packed, warp + WARPS, lane, nh, rmap);
            }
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
    // The old path issues one tile ahead. The new path starts with all four slots in flight.
    for (int tile = PIPE ? 0 : -1; tile < count; ++tile) {
        if constexpr (!PIPE) {
            const int next = tile + 1, s = next & 1;
            if (next < count && threadIdx.x == 0) {
                expert_fill(buf + s * BYTES, src + next * BYTES, BYTES, bar + s, x, j.qx, next == 0 ? xb : 0);
            }
            if (tile < 0) {
                if constexpr (PACK_UP) {
                    if constexpr (BLK_DOT) expert_pack_up_blk<T>(j.qx, packed_pair, nh, rmap);
                    else expert_pack_up<T>(j.qx, packed, warp, lane, nh, rmap);
                    __syncthreads();
                }
                continue;
            }
        }
        const int slot = tile % STAGES;
        asm volatile("{ .reg .pred p; Lwait: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                     " @!p bra Lwait; }" :: "r"(sm_addr(bar + slot)), "r"((tile / STAGES) & 1) : "memory");
        if constexpr (CACHE_DOWN) {
            if (tile == 0) {
                if constexpr (BLK_DOT) expert_cache_down_blk<T, KT>(x, lane, cache.blk, rmap, nh);
                else expert_cache_down<T, KT>(x, lane, cache.v3, rmap);
            }
        }
        float* tile_red = red + (PIPE ? slot * T * WARPS : 0);
#pragma unroll 1
        for (int base = 0; base < TILE; base += WARPS / WPR) {
            const int r = base + warp / WPR;
            const uint8_t* row = buf + slot * BYTES + r * RB;
            float sum[T] = {};
            if constexpr (BLK_DOT) {
                if constexpr (SHARED) dp_q8_0_blk<T, false>(row, x, NX, lane, warp % WPR, WPR, nullptr, sum);
                else if constexpr (V3) dp_expert_v3_blk<T, DOWN, KT>(row, packed_pair, lane, cache.blk, sum, nh);
                else if constexpr (KT == 6) dp_q6_K_blk<T>(row, x, NX, lane, 0, 1, sum);
                else dp_q45_K_blk<T, KT == 5>(row, x, NX, lane, 0, 1, sum);
                if constexpr (WPR == 2) {
                    if (lane == 0) {
#pragma unroll
                        for (int t = 0; t < T; ++t) tile_red[t * WARPS + warp] = sum[t];
                    }
                }
            } else {
                if constexpr (SHARED) dp_q8_0<T, false>(row, x, NX, lane, warp % WPR, WPR, nullptr, sum);
                else if constexpr (V3) dp_expert_v3<T, DOWN, KT>(row, packed, lane, cache.v3, sum, nh);
                else if constexpr (KT == 6) dp_q6_K<T>(row, x, NX, lane, 0, 1, sum);
                else dp_q45_K<T, KT == 5, true>(row, x, NX, lane, 0, 1, sum);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    sum[t] = warp_sum(sum[t]);
                    if constexpr (WPR == 2) {
                        if (lane == 0) tile_red[t * WARPS + warp] = sum[t];
                    }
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
                    if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                    a.y[tr * (j.y_stride ? j.y_stride : ROWS) + (first + tile) * TILE + r] = v;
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

// Q5_K down keeps 12 activation registers per token live across tile iterations (8 in BLK_DOT).
template <int T, bool DOWN, int KT, bool V3 = false, bool PIPE = false, bool BLK_DOT = false>
__global__ void __launch_bounds__(PIPE ? 32 * EXPERT_PIPE_WARPS : 256,
                                 PIPE ? (DOWN ? 5 : 4) : (V3 && DOWN && KT == 5 && T == 4 ? 3 : 4))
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
            expert_stripe<T, DOWN, false, KT, false, false, BLK_DOT>(j, block % p.stripes, p.stripes, buf, bar, red, sid[j.a.mat_slot]);
            return;
        }
    }
    if (routed) {
        expert_stripe<T, DOWN, false, KT, V3, PIPE, BLK_DOT>(j, routed_block % p.stripes, p.stripes, buf, bar, red);
    } else if (dense) {
        expert_stripe<T, DOWN, true, KT, false, PIPE, BLK_DOT>(j, dense_block % dense_stripes, dense_stripes, buf, bar, red);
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

template <int MAX_T, bool DOWN, bool SHARED, int KT>
__device__ __forceinline__ void expert_stripe_deep(const Gemv2Args& j, int stripe, int stripes, int tokens,
                                                   uint8_t* buf, uint64_t* bar, float* red) {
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
    uint64_t rmap_bits = 0;
    if constexpr (!SHARED) {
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

    if (DOWN && fused) {
        for (int idx = warp; idx < nh * NX; idx += WARPS) {
            const int t = idx / NX, b = idx % NX;
            const int tr = SHARED ? t : (int) ((rmap_bits >> (4 * t)) & 15ull);
            const int i = tr * (NX * 32) + b * 32 + lane;
            const float v = fu_silu(j.sg[i]) * j.su[i];
            fu_quant_warp_q8_1(v, &x[t * NX + b]);
        }
        __syncthreads();
    }

    for (int tile = -1; tile < count; ++tile) {
        const int next = tile + 1, s = next & 1;
        if (next < count && threadIdx.x == 0) {
            expert_fill(buf + s * BYTES, src + next * BYTES, BYTES, bar + s, x, j.qx, next == 0 ? xb : 0);
        }
        if (tile < 0) {
            if constexpr (!SHARED) {
                if constexpr (!DOWN) {
                    expert_pack_up_deep<PACK_CAP>(j.qx, packed, warp, lane, nh, rmap_bits);
                    __syncthreads();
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
            if constexpr (SHARED) dp_q8_0_deep<MAX_T, PACK_CAP>(row, x, j.qx, NX, lane, warp % WPR, WPR, nh, sum);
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
                    const int tr = SHARED ? t : (int) ((rmap_bits >> (4 * t)) & 15ull);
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

// ---- P4: Dense GEMV int8 MMA kernels (T = 5..VMAX_DEEP, N_TILES = 1 for T<=8, 2 for T<=13)
// Exact same canonical block-dot arithmetic and summation order as dp_q8_0_blk / dp_q6_K_blk.

template <int N_TILES>
__device__ __forceinline__ void mma_q8_0_2048(const Gemv2Args& j, int r_start, int nr_tile,
                                              int nrows, int tokens, float* red_flat) {
    constexpr int NCOLS = 8 * N_TILES;
    const GemvArgs& a = j.a;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int rm0 = gid, rm1 = gid + 8;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r_start) * a.w.row_bytes;
    const uint8_t* row0 = base + (size_t) (rm0 < nr_tile ? rm0 : 0) * a.w.row_bytes;
    const uint8_t* row1 = base + (size_t) (rm1 < nr_tile ? rm1 : 0) * a.w.row_bytes;
    const bool align4_0 = (((uintptr_t) (row0 + warp * 34 + 2)) & 3) == 0;
    const bool align4_1 = (((uintptr_t) (row1 + warp * 34 + 2)) & 3) == 0;

    float acc0[2 * N_TILES] = {}, acc1[2 * N_TILES] = {};
#pragma unroll 2
    for (int b = warp; b < 64; b += 8) {
        const uint8_t* blk0 = row0 + b * 34;
        const uint8_t* blk1 = row1 + b * 34;
        const float dw0 = h2f(*reinterpret_cast<const uint16_t*>(blk0));
        const float dw1 = h2f(*reinterpret_cast<const uint16_t*>(blk1));
        const uint32_t a0 = load_word_opt(blk0 + 2 + 4 * tid, align4_0);
        const uint32_t a2 = load_word_opt(blk0 + 18 + 4 * tid, align4_0);
        const uint32_t a1 = load_word_opt(blk1 + 2 + 4 * tid, align4_1);
        const uint32_t a3 = load_word_opt(blk1 + 18 + 4 * tid, align4_1);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tb = nt * 8 + gid;
            uint32_t b0 = 0u, b1 = 0u;
            if (tb < tokens) {
                const Q8_1Block& xb = j.qx[tb * 64 + b];
                b0 = (uint32_t) xb.qs[tid];
                b1 = (uint32_t) xb.qs[tid + 4];
            }
            int d0, d1, d2, d3;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            const int td0 = nt * 8 + 2 * tid, td1 = td0 + 1;
            const float dx0 = td0 < tokens ? j.qx[td0 * 64 + b].d : 0.f;
            const float dx1 = td1 < tokens ? j.qx[td1 * 64 + b].d : 0.f;
            acc0[2 * nt + 0] = __fmaf_rn(__fmul_rn(dw0, dx0), (float) d0, acc0[2 * nt + 0]);
            acc0[2 * nt + 1] = __fmaf_rn(__fmul_rn(dw0, dx1), (float) d1, acc0[2 * nt + 1]);
            acc1[2 * nt + 0] = __fmaf_rn(__fmul_rn(dw1, dx0), (float) d2, acc1[2 * nt + 0]);
            acc1[2 * nt + 1] = __fmaf_rn(__fmul_rn(dw1, dx1), (float) d3, acc1[2 * nt + 1]);
        }
    }

    auto red = reinterpret_cast<float (*)[NCOLS][8]>(red_flat);
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int c0 = nt * 8 + 2 * tid;
        red[rm0][c0][warp]     = acc0[2 * nt + 0];
        red[rm0][c0 + 1][warp] = acc0[2 * nt + 1];
        red[rm1][c0][warp]     = acc1[2 * nt + 0];
        red[rm1][c0 + 1][warp] = acc1[2 * nt + 1];
    }
    __syncthreads();
    const size_t stride = j.y_stride ? j.y_stride : (size_t) nrows;
    constexpr int SHIFT = N_TILES == 1 ? 3 : 4;
    if (threadIdx.x < 16 * NCOLS) {
        const int r = threadIdx.x >> SHIFT, t = threadIdx.x & (NCOLS - 1);
        if (r < nr_tile && t < tokens) {
            const float* s = red[r][t];
            float v = ((s[0] + s[2]) + (s[1] + s[3])) + ((s[4] + s[6]) + (s[5] + s[7]));
            if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[(size_t) t * stride + r_start + r];
            if (a.mode == 0) y = v; else y += v;
        }
    }
    __syncthreads();
}

template <int N_TILES>
__device__ __forceinline__ void mma_q8_0_4096(const Gemv2Args& j, int r_start, int nr_tile,
                                              int nrows, int tokens, float* red_flat) {
    constexpr int NCOLS = 8 * N_TILES;
    const GemvArgs& a = j.a;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int part = warp >> 1, odd = warp & 1;
    const int rm0 = gid;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r_start) * a.w.row_bytes;
    const uint8_t* row0 = base + (size_t) (rm0 < nr_tile ? rm0 : 0) * a.w.row_bytes;
    const bool align4_0 = (((uintptr_t) (row0 + (4 * part + odd) * 34 + 2)) & 3) == 0;

    float acc_sum[2 * N_TILES] = {};
#pragma unroll
    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        float acc[2 * N_TILES] = {};
        const int b_start = 4 * part + odd + 2 * s_idx;
#pragma unroll 2
        for (int b = b_start; b < 128; b += 16) {
            const uint8_t* blk0 = row0 + b * 34;
            const float dw0 = h2f(*reinterpret_cast<const uint16_t*>(blk0));
            const uint32_t a0 = load_word_opt(blk0 + 2 + 4 * tid, align4_0);
            const uint32_t a2 = load_word_opt(blk0 + 18 + 4 * tid, align4_0);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tb = nt * 8 + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (tb < tokens) {
                    const Q8_1Block& xb = j.qx[tb * 128 + b];
                    b0 = (uint32_t) xb.qs[tid];
                    b1 = (uint32_t) xb.qs[tid + 4];
                }
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, 0, 0, 0, 0);
                const int td0 = nt * 8 + 2 * tid, td1 = td0 + 1;
                const float dx0 = td0 < tokens ? j.qx[td0 * 128 + b].d : 0.f;
                const float dx1 = td1 < tokens ? j.qx[td1 * 128 + b].d : 0.f;
                acc[2 * nt + 0] = __fmaf_rn(__fmul_rn(dw0, dx0), (float) d0, acc[2 * nt + 0]);
                acc[2 * nt + 1] = __fmaf_rn(__fmul_rn(dw0, dx1), (float) d1, acc[2 * nt + 1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * N_TILES; ++i) {
            acc_sum[i] = s_idx == 0 ? acc[i] : (acc_sum[i] + acc[i]);
        }
    }

    auto red = reinterpret_cast<float (*)[NCOLS][8]>(red_flat);
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int c0 = nt * 8 + 2 * tid;
        red[rm0][c0][warp]     = acc_sum[2 * nt + 0];
        red[rm0][c0 + 1][warp] = acc_sum[2 * nt + 1];
    }
    __syncthreads();
    const size_t stride = j.y_stride ? j.y_stride : (size_t) nrows;
    constexpr int SHIFT = N_TILES == 1 ? 3 : 4;
    if (threadIdx.x < 8 * NCOLS) {
        const int r = threadIdx.x >> SHIFT, t = threadIdx.x & (NCOLS - 1);
        if (r < nr_tile && t < tokens) {
            const float* s = red[r][t];
            const float p0 = s[0] + s[1];
            const float p1 = s[2] + s[3];
            const float p2 = s[4] + s[5];
            const float p3 = s[6] + s[7];
            float v = ((p0 + p1) + p2) + p3;
            if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[(size_t) t * stride + r_start + r];
            if (a.mode == 0) y = v; else y += v;
        }
    }
    __syncthreads();
}

template <int N_TILES>
__device__ __forceinline__ void mma_q8_0_512(const Gemv2Args& j, int r_start, int nr_tile,
                                             int nrows, int tokens, float* red_flat) {
    constexpr int NCOLS = 8 * N_TILES;
    const GemvArgs& a = j.a;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int row_tile = warp >> 2, k = warp & 3;
    const int rm0 = row_tile * 16 + gid, rm1 = rm0 + 8;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r_start) * a.w.row_bytes;
    const uint8_t* row0 = base + (size_t) (rm0 < nr_tile ? rm0 : 0) * a.w.row_bytes;
    const uint8_t* row1 = base + (size_t) (rm1 < nr_tile ? rm1 : 0) * a.w.row_bytes;
    const bool align4_0 = (((uintptr_t) (row0 + k * 34 + 2)) & 3) == 0;
    const bool align4_1 = (((uintptr_t) (row1 + k * 34 + 2)) & 3) == 0;

    float acc0[2 * N_TILES] = {}, acc1[2 * N_TILES] = {};
#pragma unroll
    for (int b = k; b < 16; b += 4) {
        const uint8_t* blk0 = row0 + b * 34;
        const uint8_t* blk1 = row1 + b * 34;
        const float dw0 = h2f(*reinterpret_cast<const uint16_t*>(blk0));
        const float dw1 = h2f(*reinterpret_cast<const uint16_t*>(blk1));
        const uint32_t a0 = load_word_opt(blk0 + 2 + 4 * tid, align4_0);
        const uint32_t a2 = load_word_opt(blk0 + 18 + 4 * tid, align4_0);
        const uint32_t a1 = load_word_opt(blk1 + 2 + 4 * tid, align4_1);
        const uint32_t a3 = load_word_opt(blk1 + 18 + 4 * tid, align4_1);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tb = nt * 8 + gid;
            uint32_t b0 = 0u, b1 = 0u;
            if (tb < tokens) {
                const Q8_1Block& xb = j.qx[tb * 16 + b];
                b0 = (uint32_t) xb.qs[tid];
                b1 = (uint32_t) xb.qs[tid + 4];
            }
            int d0, d1, d2, d3;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            const int td0 = nt * 8 + 2 * tid, td1 = td0 + 1;
            const float dx0 = td0 < tokens ? j.qx[td0 * 16 + b].d : 0.f;
            const float dx1 = td1 < tokens ? j.qx[td1 * 16 + b].d : 0.f;
            acc0[2 * nt + 0] = __fmaf_rn(__fmul_rn(dw0, dx0), (float) d0, acc0[2 * nt + 0]);
            acc0[2 * nt + 1] = __fmaf_rn(__fmul_rn(dw0, dx1), (float) d1, acc0[2 * nt + 1]);
            acc1[2 * nt + 0] = __fmaf_rn(__fmul_rn(dw1, dx0), (float) d2, acc1[2 * nt + 0]);
            acc1[2 * nt + 1] = __fmaf_rn(__fmul_rn(dw1, dx1), (float) d3, acc1[2 * nt + 1]);
        }
    }

    auto red = reinterpret_cast<float (*)[NCOLS][4]>(red_flat);
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int c0 = nt * 8 + 2 * tid;
        red[rm0][c0][k]     = acc0[2 * nt + 0];
        red[rm0][c0 + 1][k] = acc0[2 * nt + 1];
        red[rm1][c0][k]     = acc1[2 * nt + 0];
        red[rm1][c0 + 1][k] = acc1[2 * nt + 1];
    }
    __syncthreads();
    const size_t stride = j.y_stride ? j.y_stride : (size_t) nrows;
    constexpr int SHIFT = N_TILES == 1 ? 3 : 4;
    for (int idx = threadIdx.x; idx < 32 * NCOLS; idx += 256) {
        const int r = idx >> SHIFT, t = idx & (NCOLS - 1);
        if (r < nr_tile && t < tokens) {
            const float* s = red[r][t];
            float v = (s[0] + s[2]) + (s[1] + s[3]);
            if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[(size_t) t * stride + r_start + r];
            if (a.mode == 0) y = v; else y += v;
        }
    }
    __syncthreads();
}

// Block-diagonal m16n8k32 for Q6_K: A = diag(W_lo[8x16], W_hi[8x16]) splits the two 16-element sub-blocks
// into d0/d1 (k=0..15) and d2/d3 (k=16..31) for the SAME row groupID, then combines sc_lo*d0 + sc_hi*d2 in int32.
template <int N_TILES>
__device__ __forceinline__ void q6k_mma_sb_glob(const uint8_t* blk, const Q8_1Block* qx_sb,
                                                int nx, int tokens, int half, int pair, int g0,
                                                int gid, int tid, float (&out)[2 * N_TILES]) {
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    const bool align4 = (((uintptr_t) blk) & 3) == 0;
    const uint8_t* qlp = blk + half * 64 + pair * 32;
    const uint8_t* qhp = blk + 128 + half * 32;
    const uint32_t ql_lo = load_word_opt(qlp + 4 * tid, align4);
    const uint32_t ql_hi = load_word_opt(qlp + 16 + 4 * tid, align4);
    const uint32_t qh_lo = load_word_opt(qhp + 4 * tid, align4) >> (2 * pair);
    const uint32_t qh_hi = load_word_opt(qhp + 16 + 4 * tid, align4) >> (2 * pair);
    const uint32_t w0_lo = sub32_u8x4((ql_lo & LO4) | ((qh_lo << 4) & HI2));
    const uint32_t w0_hi = sub32_u8x4((ql_hi & LO4) | ((qh_hi << 4) & HI2));
    const uint32_t w1_lo = sub32_u8x4(((ql_lo >> 4) & LO4) | (qh_lo & HI2));
    const uint32_t w1_hi = sub32_u8x4(((ql_hi >> 4) & LO4) | (qh_hi & HI2));
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const int s0_lo = sc[2 * g0],     s0_hi = sc[2 * g0 + 1];
    const int s1_lo = sc[2 * g0 + 4], s1_hi = sc[2 * g0 + 5];
    const float d = h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tb = nt * 8 + gid;
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (tb < tokens) {
            const Q8_1Block* xb = qx_sb + tb * nx + g0;
            b0_0 = (uint32_t) xb[0].qs[tid];
            b1_0 = (uint32_t) xb[0].qs[tid + 4];
            b0_1 = (uint32_t) xb[2].qs[tid];
            b1_1 = (uint32_t) xb[2].qs[tid + 4];
        }
        int p0, p1, q0, q1;
        mma_m16n8k32_s8(p0, p1, q0, q1, w0_lo, 0u, 0u, w0_hi, b0_0, b1_0, 0, 0, 0, 0);
        const int i0_0 = s0_lo * p0 + s0_hi * q0;
        const int i0_1 = s0_lo * p1 + s0_hi * q1;
        mma_m16n8k32_s8(p0, p1, q0, q1, w1_lo, 0u, 0u, w1_hi, b0_1, b1_1, 0, 0, 0, 0);
        const int i1_0 = s1_lo * p0 + s1_hi * q0;
        const int i1_1 = s1_lo * p1 + s1_hi * q1;
        const int td0 = nt * 8 + 2 * tid, td1 = td0 + 1;
        if (td0 < tokens) {
            const Q8_1Block* xd0 = qx_sb + td0 * nx + g0;
            out[2 * nt + 0] = q6k_pair_term(d, i0_0, i1_0, xd0[0].d, xd0[2].d);
        } else {
            out[2 * nt + 0] = 0.f;
        }
        if (td1 < tokens) {
            const Q8_1Block* xd1 = qx_sb + td1 * nx + g0;
            out[2 * nt + 1] = q6k_pair_term(d, i0_1, i1_1, xd1[0].d, xd1[2].d);
        } else {
            out[2 * nt + 1] = 0.f;
        }
    }
}

template <int N_TILES>
__device__ __forceinline__ void mma_q6_k_2048(const Gemv2Args& j, int r_start, int nr_tile,
                                              int nrows, int tokens, float* red_flat) {
    constexpr int NCOLS = 8 * N_TILES;
    const GemvArgs& a = j.a;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int row_half = warp >> 2, grp = warp & 3;
    const int half = grp >> 1, pair = grp & 1, g0 = 4 * half + pair;
    const int rm = row_half * 8 + gid;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r_start) * a.w.row_bytes;
    const uint8_t* row_ptr = base + (size_t) (rm < nr_tile ? rm : 0) * a.w.row_bytes;

    // Exact binary tree matching dp_q6_K_1lane + warp_sum: ((t0+t4)+(t2+t6)) + ((t1+t5)+(t3+t7))
    float branch[2][2 * N_TILES];
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        float acc_h[2 * N_TILES];
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int b0 = h + 2 * p, b1 = b0 + 4;
            float ta[2 * N_TILES], tb[2 * N_TILES];
            q6k_mma_sb_glob<N_TILES>(row_ptr + b0 * 210, j.qx + b0 * 8, 64, tokens, half, pair, g0, gid, tid, ta);
            q6k_mma_sb_glob<N_TILES>(row_ptr + b1 * 210, j.qx + b1 * 8, 64, tokens, half, pair, g0, gid, tid, tb);
#pragma unroll
            for (int i = 0; i < 2 * N_TILES; ++i) {
                const float sp = ta[i] + tb[i];
                acc_h[i] = p == 0 ? sp : (acc_h[i] + sp);
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * N_TILES; ++i) branch[h][i] = acc_h[i];
    }

    auto red = reinterpret_cast<float (*)[NCOLS][4]>(red_flat);
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int c0 = nt * 8 + 2 * tid;
        red[rm][c0][grp]     = branch[0][2 * nt + 0] + branch[1][2 * nt + 0];
        red[rm][c0 + 1][grp] = branch[0][2 * nt + 1] + branch[1][2 * nt + 1];
    }
    __syncthreads();
    const size_t stride = j.y_stride ? j.y_stride : (size_t) nrows;
    constexpr int SHIFT = N_TILES == 1 ? 3 : 4;
    if (threadIdx.x < 16 * NCOLS) {
        const int r = threadIdx.x >> SHIFT, t = threadIdx.x & (NCOLS - 1);
        if (r < nr_tile && t < tokens) {
            const float* s = red[r][t];
            float v = (s[0] + s[2]) + (s[1] + s[3]);
            if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[(size_t) t * stride + r_start + r];
            if (a.mode == 0) y = v; else y += v;
        }
    }
    __syncthreads();
}

template <int MAX_T>
__device__ __forceinline__ void gemv2_fallback_float(const Gemv2Args& j, int local_blk,
                                                     int tokens, float* red_flat) {
    const GemvArgs& a = j.a;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wpr = gemv2_wpr(a.w.type, a.w.in), rpb = GEMV_WARPS / wpr;
    const int r = local_blk * rpb + warp / wpr, part = warp % wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    float sum[MAX_T] = {};
    if (r < nrows) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
        for (int t = 0; t < tokens; ++t) {
            sum[t] = warp_sum(row_dot_float(row, a.w.type, a.w.in, a.x + (size_t) t * a.w.in, lane, part, wpr));
        }
    }
    if (wpr > 1) {
        if (lane == 0) {
            for (int t = 0; t < tokens; ++t) red_flat[t * GEMV_WARPS + warp] = sum[t];
        }
        __syncthreads();
    }
    if (r < nrows && lane == 0 && part == 0) {
        const size_t stride = j.y_stride ? j.y_stride : (size_t) nrows;
        for (int t = 0; t < tokens; ++t) {
            float s = sum[t];
            for (int p = 1; p < wpr; ++p) s += red_flat[t * GEMV_WARPS + warp + p];
            if (a.y_scale) s = __fmul_rn(s, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[(size_t) t * stride + r];
            if (a.mode == 0) y = s; else y += s;
        }
    }
    __syncthreads();
}

template <int MAX_T>
__device__ __noinline__ void gemv2_fallback_quant(const Gemv2Args& j, int local_blk,
                                                  int tokens, float* red_flat, float* hc) {
    const GemvArgs& a = j.a;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wpr = gemv2_wpr(a.w.type, a.w.in), rpb = GEMV_WARPS / wpr;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int nx = a.w.in / 32;
    const size_t stride = j.y_stride ? j.y_stride : (size_t) nrows;
#if Q4D_RPW > 1
    if (const int R = gemv2_rpw(a.w.type, a.w.in); R > 1) {
        const int rbase = (local_blk * GEMV_WARPS + warp) * R;
        if (rbase < nrows) {
            const bool q5 = a.w.type == WType::Q5_K;
            const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
            const uint8_t* base = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
#pragma unroll 1
            for (int rr = 0; rr < R && rbase + rr < nrows; ++rr) {
                float sum[MAX_T] = {};
                const uint8_t* row = base + (size_t) (rbase + rr) * a.w.row_bytes;
                if (q5) dp_q45_K_blk<MAX_T, true>(row, j.qx, nx, lane, 0, 1, sum, tokens);
                else dp_q45_K_blk<MAX_T, false>(row, j.qx, nx, lane, 0, 1, sum, tokens);
                if (lane == 0) {
                    for (int t = 0; t < tokens; ++t) {
                        float v = sum[t];
                        if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                        float& y = a.y[(size_t) t * stride + rbase + rr];
                        if (a.mode == 0) y = v; else y += v;
                    }
                }
            }
        }
        __syncthreads();
        return;
    }
#endif
    const int r = local_blk * rpb + warp / wpr, part = warp % wpr;
    const bool hcnorm = a.w.type == WType::Q8_0 && a.xmode == XM_HCNORM;
    if (hcnorm) {
        if (threadIdx.x < tokens * HC) {
            const int t = threadIdx.x / HC, route = threadIdx.x % HC;
            hc[threadIdx.x] = hc_rms_scale(a.x3 + t * j.x3_stride, route);
        }
        __syncthreads();
    }
    float sum[MAX_T] = {};
    if (r < nrows) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
        switch (a.w.type) {
        case WType::Q8_0:
            if (hcnorm) dp_q8_0_blk<MAX_T, true>(row, j.qx, nx, lane, part, wpr, hc, sum, tokens);
            else dp_q8_0_blk<MAX_T, false>(row, j.qx, nx, lane, part, wpr, hc, sum, tokens);
            break;
        case WType::Q4_K: dp_q45_K_blk<MAX_T, false>(row, j.qx, nx, lane, part, wpr, sum, tokens); break;
        case WType::Q5_K: dp_q45_K_blk<MAX_T, true>(row, j.qx, nx, lane, part, wpr, sum, tokens); break;
        case WType::Q6_K: dp_q6_K_blk<MAX_T>(row, j.qx, nx, lane, part, wpr, sum, tokens); break;
        default: break;
        }
    }
    if (wpr > 1) {
        if (lane == 0) {
            for (int t = 0; t < tokens; ++t) red_flat[t * GEMV_WARPS + warp] = sum[t];
        }
        __syncthreads();
    }
    if (r < nrows && lane == 0 && part == 0) {
        for (int t = 0; t < tokens; ++t) {
            float s = sum[t];
            for (int p = 1; p < wpr; ++p) s += red_flat[t * GEMV_WARPS + warp + p];
            if (a.y_scale) s = __fmul_rn(s, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
            float& y = a.y[(size_t) t * stride + r];
            if (a.mode == 0) y = s; else y += s;
        }
    }
    __syncthreads();
}

template <int N_TILES>
__global__ void __launch_bounds__(256, 4)
k_gemv2_mma_q8_4096(const __grid_constant__ Gemv2Args single, int tokens) {
    __shared__ float red_flat[8 * 8 * N_TILES * 8];
    const GemvArgs& a = single.a;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int r_start = blockIdx.x * 8;
    if (r_start >= nrows) return;
    const int nr_tile = min(8, nrows - r_start);
    if (!a.mat_ids) {
        const char* p = (const char*) (a.w.p + (size_t) a.mat * a.w.mat_bytes + (size_t) (a.r0 + r_start) * a.w.row_bytes);
        const size_t bytes = (size_t) nr_tile * a.w.row_bytes;
        for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += (size_t) blockDim.x * 128)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
    }
    pdl_sync();
    if (single.skip_neg && a.mat_ids[a.mat_slot] < 0) return;
    mma_q8_0_4096<N_TILES>(single, r_start, nr_tile, nrows, tokens, red_flat);
}

template <int N_TILES>
__global__ void __launch_bounds__(256, 4)
k_gemv2_mma_q6k(const __grid_constant__ Gemv2Args single, int tokens) {
    __shared__ float red_flat[16 * 8 * N_TILES * 4];
    const GemvArgs& a = single.a;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int r_start = blockIdx.x * 16;
    if (r_start >= nrows) return;
    const int nr_tile = min(16, nrows - r_start);
    if (!a.mat_ids) {
        const char* p = (const char*) (a.w.p + (size_t) a.mat * a.w.mat_bytes + (size_t) (a.r0 + r_start) * a.w.row_bytes);
        const size_t bytes = (size_t) nr_tile * a.w.row_bytes;
        for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += (size_t) blockDim.x * 128)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
    }
    pdl_sync();
    if (single.skip_neg && a.mat_ids[a.mat_slot] < 0) return;
    mma_q6_k_2048<N_TILES>(single, r_start, nr_tile, nrows, tokens, red_flat);
}

template <int N_TILES>
__global__ void __launch_bounds__(256, 4)
k_gemv2_mma_batch(const __grid_constant__ Gemv2Args single, const Gemv2Args* jobs, int n_jobs,
                  int total_blocks, int tokens) {
    constexpr int MAX_T = N_TILES == 1 ? 8 : VMAX_DEEP;
    __shared__ int sb0[128];
    __shared__ float red_flat[1024 * N_TILES];
    __shared__ float hc[VMAX_DEEP * HC];
    const int blk_lo = blockIdx.x * 4;
    if (blk_lo >= total_blocks) return;
    const int blk_hi = min(blk_lo + 4, total_blocks);
    const int job0 = gemv2_find_job(jobs, n_jobs, blk_lo, sb0);
    {
        const Gemv2Args& j0 = jobs ? jobs[job0] : single;
        const GemvArgs& a0 = j0.a;
        if (!a0.mat_ids) {
            const int j_b0 = jobs ? j0.block0 : 0;
            const int job_end0 = (jobs && job0 + 1 < n_jobs) ? jobs[job0 + 1].block0 : total_blocks;
            const int b_end0 = min(blk_hi, job_end0);
            const int rpb0 = GEMV_WARPS / gemv2_wpr(a0.w.type, a0.w.in) * gemv2_rpw(a0.w.type, a0.w.in);
            const int nr0 = a0.nrows < 0 ? a0.w.out - a0.r0 : a0.nrows;
            const int r_s = (blk_lo - j_b0) * rpb0;
            const int r_e = min(nr0, (b_end0 - j_b0) * rpb0);
            if (r_s < r_e) {
                const char* p = (const char*) (a0.w.p + (size_t) a0.mat * a0.w.mat_bytes + (size_t) (a0.r0 + r_s) * a0.w.row_bytes);
                const size_t bytes = (size_t) (r_e - r_s) * a0.w.row_bytes;
                for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += (size_t) blockDim.x * 128)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
            }
        }
    }
    pdl_sync();
    int job = job0;
    for (int b_cur = blk_lo; b_cur < blk_hi; ) {
        const Gemv2Args& j = jobs ? jobs[job] : single;
        const int j_b0 = jobs ? j.block0 : 0;
        const int job_end = (jobs && job + 1 < n_jobs) ? jobs[job + 1].block0 : total_blocks;
        const int b_end = min(blk_hi, job_end);
        const GemvArgs& a = j.a;
        if (!(j.skip_neg && a.mat_ids[a.mat_slot] < 0)) {
            const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
            const int rpb = GEMV_WARPS / gemv2_wpr(a.w.type, a.w.in) * gemv2_rpw(a.w.type, a.w.in);
            const int r_start = (b_cur - j_b0) * rpb;
            const int r_end = min(nrows, (b_end - j_b0) * rpb);
            if (r_start < r_end) {
                if (a.w.type == WType::Q8_0 && a.xmode == XM_PLAIN && a.w.in == 2048) {
                    mma_q8_0_2048<N_TILES>(j, r_start, r_end - r_start, nrows, tokens, red_flat);
                } else if (a.w.type == WType::Q8_0 && a.xmode == XM_PLAIN && a.w.in == 4096) {
                    mma_q8_0_4096<N_TILES>(j, r_start, r_end - r_start, nrows, tokens, red_flat);
                } else if (a.w.type == WType::Q8_0 && a.xmode == XM_PLAIN && a.w.in == 512) {
                    mma_q8_0_512<N_TILES>(j, r_start, r_end - r_start, nrows, tokens, red_flat);
                } else if (a.w.type == WType::Q6_K && a.xmode == XM_PLAIN && a.w.in == 2048) {
                    for (int ro = 0; ro < r_end - r_start; ro += 16) {
                        mma_q6_k_2048<N_TILES>(j, r_start + ro, min(16, r_end - r_start - ro), nrows, tokens, red_flat);
                    }
                } else if (a.w.type == WType::F32 || a.w.type == WType::BF16 || a.w.type == WType::F16) {
                    for (int b = b_cur; b < b_end; ++b) gemv2_fallback_float<MAX_T>(j, b - j_b0, tokens, red_flat);
                } else {
                    for (int b = b_cur; b < b_end; ++b) gemv2_fallback_quant<MAX_T>(j, b - j_b0, tokens, red_flat, hc);
                }
            }
        }
        b_cur = b_end;
        ++job;
    }
}

void launch_gemv2(const Gemv2Args& single, const Gemv2Args* jobs, int n_jobs, int blocks,
                  int tokens, cudaStream_t st) {
    if (blocks <= 0) return;
    const int threads = 32 * GEMV_WARPS;
    const bool blk = mma_enabled();
    switch (tokens) {
    case 1: q4d_launch(blk ? k_gemv2<1, true> : k_gemv2<1, false>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 2: q4d_launch(blk ? k_gemv2<2, true> : k_gemv2<2, false>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 3: q4d_launch(blk ? k_gemv2<3, true> : k_gemv2<3, false>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 4: q4d_launch(blk ? k_gemv2<4, true> : k_gemv2<4, false>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    case 5: q4d_launch(k_gemv2_deep<5>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 6: q4d_launch(k_gemv2_deep<6>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 7: q4d_launch(k_gemv2_deep<7>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 8: q4d_launch(k_gemv2_deep<8>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 9: q4d_launch(k_gemv2_deep<9>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 10: q4d_launch(k_gemv2_deep<10>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 11: q4d_launch(k_gemv2_deep<11>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 12: q4d_launch(k_gemv2_deep<12>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    case 13: q4d_launch(k_gemv2_deep<13>, blocks, threads, 0, st, single, jobs, n_jobs, blk); break;
    }
}

// ---- P4: Deep verify expert int8 MMA kernel (T = 5..VMAX_DEEP, N_TILES = 1 for T<=8, 2 for T<=13).
// Shared experts (Q8_0) always run MMA; routed experts (Q4_K/Q5_K/Q6_K) run MMA when nh >= p.mma_nh
// and lean unified DP4A when nh < p.mma_nh. Both match T=1..4 bitwise.
constexpr int DOWN_X_TOK_BYTES = 16 * (int) sizeof(Q8_1Block) + 16;   // 656 B: (656/4)%32 == 4 -> zero bank conflicts
static_assert(DOWN_X_TOK_BYTES == 656 && (DOWN_X_TOK_BYTES % 16) == 0 && ((DOWN_X_TOK_BYTES / 4) % 32) == 4);

__host__ __device__ constexpr int expert_mma_tile_rows(bool down, bool shared, int /*kt*/) {
    if (shared) return down ? 16 : 8;
    return 16;
}

__host__ __device__ constexpr int expert_mma_rb_pad(bool down, bool shared, int kt) {
    const int rb = shared ? (down ? 16 : 64) * 34 : expert_rb(down, kt);
    if (!shared && down && kt == 6) return rb;   // 420 B: not 16B aligned, already near conflict-free
    return ((rb / 16) & 1) ? rb : (rb + 16);     // odd 16B stride -> zero bank conflicts across 8 groups x 4 tids
}

__host__ __device__ constexpr int expert_mma_stage_bytes(bool down, bool shared, int kt) {
    return expert_mma_tile_rows(down, shared, kt) * expert_mma_rb_pad(down, shared, kt);
}

template <int TILE, int RB, int RB_PAD>
__device__ __forceinline__ void expert_copy_tile(uint8_t* dst, const uint8_t* src, uint64_t* bar) {
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(sm_addr(bar)), "r"(TILE * RB) : "memory");
        if constexpr (RB_PAD == RB) {
            expert_copy(dst, src, TILE * RB, bar);
        } else {
#pragma unroll
            for (int r = 0; r < TILE; ++r) {
                expert_copy(dst + r * RB_PAD, src + r * RB, RB, bar);
            }
        }
    }
}

template <int N_TILES, int KT>
__device__ __forceinline__ void q45k_mma_sb(const uint8_t* blk0, const uint8_t* blk1,
                                            const Q8_1Block* const (&qx_b)[N_TILES],
                                            const Q8_1Block* const (&qx_d)[2 * N_TILES],
                                            int b, int g, int nh, int tid,
                                            float (&res0)[2 * N_TILES], float (&res1)[2 * N_TILES]) {
    constexpr int QS_OFF = KT == 5 ? 48 : 16;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    float d0, dm0, d1, dm1;
    int s0_0, s0_1, m0_0, m0_1, s1_0, s1_1, m1_0, m1_1;
    decode_k45_hdr(blk0, g, d0, dm0, s0_0, s0_1, m0_0, m0_1);
    decode_k45_hdr(blk1, g, d1, dm1, s1_0, s1_1, m1_0, m1_1);
    const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(blk0 + QS_OFF + g * 32);
    const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(blk1 + QS_OFF + g * 32);
    const uint32_t q0_lo = qp0[tid], q0_hi = qp0[tid + 4];
    const uint32_t q1_lo = qp1[tid], q1_hi = qp1[tid + 4];
    uint32_t a0_sb0 = q0_lo & LO4, a0_sb1 = (q0_lo >> 4) & LO4;
    uint32_t a2_sb0 = q0_hi & LO4, a2_sb1 = (q0_hi >> 4) & LO4;
    uint32_t a1_sb0 = q1_lo & LO4, a1_sb1 = (q1_lo >> 4) & LO4;
    uint32_t a3_sb0 = q1_hi & LO4, a3_sb1 = (q1_hi >> 4) & LO4;
    if constexpr (KT == 5) {
        const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(blk0 + 16);
        const uint32_t* hp1 = reinterpret_cast<const uint32_t*>(blk1 + 16);
        const uint32_t h0_lo = (hp0[tid] >> (2 * g)) << 4, h0_hi = (hp0[tid + 4] >> (2 * g)) << 4;
        const uint32_t h1_lo = (hp1[tid] >> (2 * g)) << 4, h1_hi = (hp1[tid + 4] >> (2 * g)) << 4;
        a0_sb0 |= h0_lo & HI1; a0_sb1 |= (h0_lo >> 1) & HI1;
        a2_sb0 |= h0_hi & HI1; a2_sb1 |= (h0_hi >> 1) & HI1;
        a1_sb0 |= h1_lo & HI1; a1_sb1 |= (h1_lo >> 1) & HI1;
        a3_sb0 |= h1_hi & HI1; a3_sb1 |= (h1_hi >> 1) & HI1;
    }
    const int sb0 = b * 8 + 2 * g;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        if (nt == 1 && nh <= 8) {
            res0[2 * nt + 0] = 0.f; res0[2 * nt + 1] = 0.f;
            res1[2 * nt + 0] = 0.f; res1[2 * nt + 1] = 0.f;
            break;
        }
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (qx_b[nt]) {
            const Q8_1Block* xb = qx_b[nt] + sb0;
            b0_0 = (uint32_t) xb[0].qs[tid];
            b1_0 = (uint32_t) xb[0].qs[tid + 4];
            b0_1 = (uint32_t) xb[1].qs[tid];
            b1_1 = (uint32_t) xb[1].qs[tid + 4];
        }
        int p0, p1, p2, p3, r0, r1, r2, r3;
        mma_m16n8k32_s8(p0, p1, p2, p3, a0_sb0, a1_sb0, a2_sb0, a3_sb0, b0_0, b1_0, 0, 0, 0, 0);
        mma_m16n8k32_s8(r0, r1, r2, r3, a0_sb1, a1_sb1, a2_sb1, a3_sb1, b0_1, b1_1, 0, 0, 0, 0);
        if (qx_d[2 * nt + 0]) {
            const Q8_1Block* xd = qx_d[2 * nt + 0] + sb0;
            res0[2 * nt + 0] = k45_pair_term(d0, dm0, s0_0, s0_1, m0_0, m0_1, p0, r0, xd[0].d, xd[1].d, xd[0].s, xd[1].s);
            res1[2 * nt + 0] = k45_pair_term(d1, dm1, s1_0, s1_1, m1_0, m1_1, p2, r2, xd[0].d, xd[1].d, xd[0].s, xd[1].s);
        } else {
            res0[2 * nt + 0] = 0.f; res1[2 * nt + 0] = 0.f;
        }
        if (qx_d[2 * nt + 1]) {
            const Q8_1Block* xd = qx_d[2 * nt + 1] + sb0;
            res0[2 * nt + 1] = k45_pair_term(d0, dm0, s0_0, s0_1, m0_0, m0_1, p1, r1, xd[0].d, xd[1].d, xd[0].s, xd[1].s);
            res1[2 * nt + 1] = k45_pair_term(d1, dm1, s1_0, s1_1, m1_0, m1_1, p3, r3, xd[0].d, xd[1].d, xd[0].s, xd[1].s);
        } else {
            res0[2 * nt + 1] = 0.f; res1[2 * nt + 1] = 0.f;
        }
    }
}

template <int N_TILES>
__device__ __forceinline__ void q6k_mma_sb_smem(const uint8_t* blk,
                                                const Q8_1Block* const (&qx_b)[N_TILES],
                                                const Q8_1Block* const (&qx_d)[2 * N_TILES],
                                                int b, int half, int pair, int g0, int nh, int tid,
                                                float (&out)[2 * N_TILES]) {
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI2 = 0x30303030u;
    const bool align4 = b == 0;
    const uint8_t* qlp = blk + half * 64 + pair * 32;
    const uint8_t* qhp = blk + 128 + half * 32;
    const uint32_t ql_lo = load_word_opt(qlp + 4 * tid, align4);
    const uint32_t ql_hi = load_word_opt(qlp + 16 + 4 * tid, align4);
    const uint32_t qh_lo = load_word_opt(qhp + 4 * tid, align4) >> (2 * pair);
    const uint32_t qh_hi = load_word_opt(qhp + 16 + 4 * tid, align4) >> (2 * pair);
    const uint32_t w0_lo = sub32_u8x4((ql_lo & LO4) | ((qh_lo << 4) & HI2));
    const uint32_t w0_hi = sub32_u8x4((ql_hi & LO4) | ((qh_hi << 4) & HI2));
    const uint32_t w1_lo = sub32_u8x4(((ql_lo >> 4) & LO4) | (qh_lo & HI2));
    const uint32_t w1_hi = sub32_u8x4(((ql_hi >> 4) & LO4) | (qh_hi & HI2));
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const int s0_lo = sc[2 * g0],     s0_hi = sc[2 * g0 + 1];
    const int s1_lo = sc[2 * g0 + 4], s1_hi = sc[2 * g0 + 5];
    const float d = h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
    const int sb0 = b * 8 + g0;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        if (nt == 1 && nh <= 8) {
            out[2 * nt + 0] = 0.f; out[2 * nt + 1] = 0.f;
            break;
        }
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (qx_b[nt]) {
            const Q8_1Block* xb = qx_b[nt] + sb0;
            b0_0 = (uint32_t) xb[0].qs[tid];
            b1_0 = (uint32_t) xb[0].qs[tid + 4];
            b0_1 = (uint32_t) xb[2].qs[tid];
            b1_1 = (uint32_t) xb[2].qs[tid + 4];
        }
        int p0, p1, q0, q1;
        mma_m16n8k32_s8(p0, p1, q0, q1, w0_lo, 0u, 0u, w0_hi, b0_0, b1_0, 0, 0, 0, 0);
        const int i0_0 = s0_lo * p0 + s0_hi * q0;
        const int i0_1 = s0_lo * p1 + s0_hi * q1;
        mma_m16n8k32_s8(p0, p1, q0, q1, w1_lo, 0u, 0u, w1_hi, b0_1, b1_1, 0, 0, 0, 0);
        const int i1_0 = s1_lo * p0 + s1_hi * q0;
        const int i1_1 = s1_lo * p1 + s1_hi * q1;
        if (qx_d[2 * nt + 0]) {
            const Q8_1Block* xd = qx_d[2 * nt + 0] + sb0;
            out[2 * nt + 0] = q6k_pair_term(d, i0_0, i1_0, xd[0].d, xd[2].d);
        } else {
            out[2 * nt + 0] = 0.f;
        }
        if (qx_d[2 * nt + 1]) {
            const Q8_1Block* xd = qx_d[2 * nt + 1] + sb0;
            out[2 * nt + 1] = q6k_pair_term(d, i0_1, i1_1, xd[0].d, xd[2].d);
        } else {
            out[2 * nt + 1] = 0.f;
        }
    }
}

template <bool SHARED>
__device__ __forceinline__ void expert_load_down_x_smem(const Gemv2Args& j, uint8_t* x_base,
                                                        int nh, uint64_t rmap_bits, bool fused) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (fused) {
        for (int idx = warp; idx < nh * 16; idx += 8) {
            const int t = idx >> 4, b = idx & 15;
            const int tr = SHARED ? t : (int) ((rmap_bits >> (4 * t)) & 15ull);
            const int i = tr * 512 + b * 32 + lane;
            const float v = fu_silu(j.sg[i]) * j.su[i];
            fu_quant_warp_q8_1(v, reinterpret_cast<Q8_1Block*>(x_base + t * DOWN_X_TOK_BYTES) + b);
        }
    } else {
        for (int t = 0; t < nh; ++t) {
            const int tr = SHARED ? t : (int) ((rmap_bits >> (4 * t)) & 15ull);
            const uint32_t* src_u = reinterpret_cast<const uint32_t*>(j.qx + tr * 16);
            uint32_t* dst_u = reinterpret_cast<uint32_t*>(x_base + t * DOWN_X_TOK_BYTES);
            if (threadIdx.x < 160) dst_u[threadIdx.x] = src_u[threadIdx.x];
        }
    }
    __syncthreads();
}

template <int N_TILES, bool DOWN, bool SHARED, int KT>
__device__ __forceinline__ void expert_stripe_deep_mma(const Gemv2Args& j, int stripe, int stripes,
                                                       int tokens, int mma_nh,
                                                       uint8_t* buf, uint64_t* bar, float (&red)[512]) {
    constexpr int MAX_T = N_TILES == 1 ? 8 : VMAX_DEEP;
    constexpr int NX = DOWN ? 16 : 64;
    constexpr int ROWS = DOWN ? 2048 : 512;
    constexpr int RB = SHARED ? NX * 34 : expert_rb(DOWN, KT);
    const GemvArgs& a = j.a;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    if (j.skip_neg && mat < 0) return;

    int nh = tokens;
    uint64_t rmap_bits = 0;
    if constexpr (!SHARED) {
        if (j.umap) {
            const int ln = threadIdx.x & 31;
            unsigned rm = 0;
            constexpr int CHUNKS = (MAX_T + 3) / 4;
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int idx = c * 32 + ln;
                const unsigned hit = __ballot_sync(FULL_WARP, idx < tokens * 8 && j.umap[idx < tokens * 8 ? idx : 0] == a.mat_slot);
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

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t y_stride = j.y_stride ? j.y_stride : (size_t) ROWS;
    const bool fused = DOWN && j.sg;

    // Low-hit routed experts (nh < mma_nh, guaranteed 1 <= nh <= 4): run lean unified DP4A path.
    if constexpr (!SHARED) {
        if (nh < mma_nh) {
            constexpr int MAX_DP_NH = 4;
            constexpr int TILE_DP = DOWN ? 16 : 8;
            constexpr int GLOB_DP = TILE_DP * RB;
            const int first = stripe * (ROWS / TILE_DP) / stripes;
            const int count = (stripe + 1) * (ROWS / TILE_DP) / stripes - first;
            if (count <= 0) return;
            expert_init_barriers<2>(bar);
            const uint8_t* src = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) first * GLOB_DP;
            uint8_t* x_base = buf + 2 * GLOB_DP;
            for (int tile = -1; tile < count; ++tile) {
                const int next = tile + 1, s = next & 1;
                if (next < count) expert_copy_tile<TILE_DP, RB, RB>(buf + s * GLOB_DP, src + (size_t) next * GLOB_DP, bar + s);
                if (tile < 0) {
                    if constexpr (DOWN) expert_load_down_x_smem<false>(j, x_base, nh, rmap_bits, fused);
                    continue;
                }
                const int slot = tile & 1;
                asm volatile("{ .reg .pred p; Lwait_dp: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                             " @!p bra Lwait_dp; }" :: "r"(sm_addr(bar + slot)), "r"((tile >> 1) & 1) : "memory");
#pragma unroll 1
                for (int base = 0; base < TILE_DP; base += 8) {
                    const int r = base + warp;
                    const uint8_t* row = buf + slot * GLOB_DP + r * RB;
                    float sum[MAX_DP_NH] = {};
                    if constexpr (!DOWN) {
                        dp_q45_K_1lane<MAX_DP_NH, KT == 5>(row, j.qx, lane, sum, nh, rmap_bits, true);
                    } else if constexpr (KT == 6) {
                        dp_q6_K_4lane<MAX_DP_NH>(row, reinterpret_cast<const Q8_1Block*>(x_base), lane, sum, nh, DOWN_X_TOK_BYTES);
                    } else {
                        dp_q45_K_4lane<MAX_DP_NH, KT == 5>(row, reinterpret_cast<const Q8_1Block*>(x_base), lane, sum, nh, DOWN_X_TOK_BYTES);
                    }
                    if (lane == 0) {
#pragma unroll
                        for (int t = 0; t < MAX_DP_NH; ++t) {
                            if (t >= nh) break;
                            const int tr = (int) ((rmap_bits >> (4 * t)) & 15ull);
                            float v = sum[t];
                            if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                            a.y[(size_t) tr * y_stride + (first + tile) * TILE_DP + r] = v;
                        }
                    }
                }
                if (tile + 1 < count) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                }
            }
            return;
        }
    }

    // MMA path (all shared experts and routed experts with nh >= mma_nh).
    constexpr int TILE = expert_mma_tile_rows(DOWN, SHARED, KT);
    constexpr int RB_PAD = expert_mma_rb_pad(DOWN, SHARED, KT);
    constexpr int GLOB_BYTES = TILE * RB;
    constexpr int SMEM_BYTES = TILE * RB_PAD;
    const int first = stripe * (ROWS / TILE) / stripes;
    const int count = (stripe + 1) * (ROWS / TILE) / stripes - first;
    if (count <= 0) return;

    expert_init_barriers<2>(bar);
    const uint8_t* src = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) first * GLOB_BYTES;
    uint8_t* x_base = buf + 2 * SMEM_BYTES;
    const int gid = lane >> 2, tid = lane & 3;

    // Precompute per-token Q8_1Block pointers (global L1 for gate/up, padded SMEM for down).
    const Q8_1Block* qx_b[N_TILES];
    const Q8_1Block* qx_d[2 * N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tb = nt * 8 + gid;
        const int td0 = nt * 8 + 2 * tid, td1 = td0 + 1;
        if constexpr (DOWN) {
            qx_b[nt]         = tb  < nh ? reinterpret_cast<const Q8_1Block*>(x_base + tb  * DOWN_X_TOK_BYTES) : nullptr;
            qx_d[2 * nt + 0] = td0 < nh ? reinterpret_cast<const Q8_1Block*>(x_base + td0 * DOWN_X_TOK_BYTES) : nullptr;
            qx_d[2 * nt + 1] = td1 < nh ? reinterpret_cast<const Q8_1Block*>(x_base + td1 * DOWN_X_TOK_BYTES) : nullptr;
        } else if constexpr (SHARED) {
            qx_b[nt]         = tb  < nh ? (j.qx + tb  * 64) : nullptr;
            qx_d[2 * nt + 0] = td0 < nh ? (j.qx + td0 * 64) : nullptr;
            qx_d[2 * nt + 1] = td1 < nh ? (j.qx + td1 * 64) : nullptr;
        } else {
            qx_b[nt]         = tb  < nh ? (j.qx + (int) ((rmap_bits >> (4 * tb))  & 15ull) * 64) : nullptr;
            qx_d[2 * nt + 0] = td0 < nh ? (j.qx + (int) ((rmap_bits >> (4 * td0)) & 15ull) * 64) : nullptr;
            qx_d[2 * nt + 1] = td1 < nh ? (j.qx + (int) ((rmap_bits >> (4 * td1)) & 15ull) * 64) : nullptr;
        }
    }

    for (int tile = -1; tile < count; ++tile) {
        const int next = tile + 1, s = next & 1;
        if (next < count) expert_copy_tile<TILE, RB, RB_PAD>(buf + s * SMEM_BYTES, src + (size_t) next * GLOB_BYTES, bar + s);
        if (tile < 0) {
            if constexpr (DOWN) expert_load_down_x_smem<SHARED>(j, x_base, nh, rmap_bits, fused);
            continue;
        }
        const int slot = tile & 1;
        asm volatile("{ .reg .pred p; Lwait_mma: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                     " @!p bra Lwait_mma; }" :: "r"(sm_addr(bar + slot)), "r"((tile >> 1) & 1) : "memory");
        const uint8_t* slot_buf = buf + slot * SMEM_BYTES;
        const int tile_row0 = (first + tile) * TILE;

        if constexpr (SHARED && !DOWN) {
            // Shared gate/up (Q8_0, in=2048, TILE=8, 8 warps = 8 streams b = warp + 8*k)
            const uint8_t* row0 = slot_buf + gid * RB_PAD;
            const bool align4 = ((warp * 34 + 2) & 3) == 0;
            float acc[2 * N_TILES] = {};
#pragma unroll 2
            for (int b = warp; b < 64; b += 8) {
                const uint8_t* blk0 = row0 + b * 34;
                const float dw0 = h2f(*reinterpret_cast<const uint16_t*>(blk0));
                const uint32_t a0 = load_word_opt(blk0 + 2 + 4 * tid, align4);
                const uint32_t a2 = load_word_opt(blk0 + 18 + 4 * tid, align4);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (nt == 1 && nh <= 8) break;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (qx_b[nt]) {
                        const Q8_1Block& xb = qx_b[nt][b];
                        b0 = (uint32_t) xb.qs[tid];
                        b1 = (uint32_t) xb.qs[tid + 4];
                    }
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, 0, 0, 0, 0);
                    const float dx0 = qx_d[2 * nt + 0] ? qx_d[2 * nt + 0][b].d : 0.f;
                    const float dx1 = qx_d[2 * nt + 1] ? qx_d[2 * nt + 1][b].d : 0.f;
                    acc[2 * nt + 0] = __fmaf_rn(__fmul_rn(dw0, dx0), (float) d0, acc[2 * nt + 0]);
                    acc[2 * nt + 1] = __fmaf_rn(__fmul_rn(dw0, dx1), (float) d1, acc[2 * nt + 1]);
                }
            }
            auto r8 = reinterpret_cast<float (*)[8][8]>(red);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (nt == 1 && nh <= 8) break;
                r8[gid][2 * tid][warp]     = acc[2 * nt + 0];
                r8[gid][2 * tid + 1][warp] = acc[2 * nt + 1];
                __syncthreads();
                if (threadIdx.x < 64) {
                    const int r = threadIdx.x >> 3, c = threadIdx.x & 7, t = nt * 8 + c;
                    if (t < nh) {
                        const float* sv = r8[r][c];
                        float v = ((sv[0] + sv[2]) + (sv[1] + sv[3])) + ((sv[4] + sv[6]) + (sv[5] + sv[7]));
                        if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                        a.y[(size_t) t * y_stride + tile_row0 + r] = v;
                    }
                }
                __syncthreads();
            }
        } else if constexpr (SHARED && DOWN) {
            // Shared down (Q8_0, in=512, TILE=16, warps 0..3 -> rows 0..7, warps 4..7 -> rows 8..15)
            const int row_half = warp >> 2, k = warp & 3;
            const int rm = row_half * 8 + gid;
            const uint8_t* row0 = slot_buf + rm * RB_PAD;
            const bool align4 = ((k * 34 + 2) & 3) == 0;
            float acc[2 * N_TILES] = {};
#pragma unroll
            for (int b = k; b < 16; b += 4) {
                const uint8_t* blk0 = row0 + b * 34;
                const float dw0 = h2f(*reinterpret_cast<const uint16_t*>(blk0));
                const uint32_t a0 = load_word_opt(blk0 + 2 + 4 * tid, align4);
                const uint32_t a2 = load_word_opt(blk0 + 18 + 4 * tid, align4);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (nt == 1 && nh <= 8) break;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (qx_b[nt]) {
                        const Q8_1Block& xb = qx_b[nt][b];
                        b0 = (uint32_t) xb.qs[tid];
                        b1 = (uint32_t) xb.qs[tid + 4];
                    }
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, 0, 0, 0, 0);
                    const float dx0 = qx_d[2 * nt + 0] ? qx_d[2 * nt + 0][b].d : 0.f;
                    const float dx1 = qx_d[2 * nt + 1] ? qx_d[2 * nt + 1][b].d : 0.f;
                    acc[2 * nt + 0] = __fmaf_rn(__fmul_rn(dw0, dx0), (float) d0, acc[2 * nt + 0]);
                    acc[2 * nt + 1] = __fmaf_rn(__fmul_rn(dw0, dx1), (float) d1, acc[2 * nt + 1]);
                }
            }
            auto r16 = reinterpret_cast<float (*)[8][4]>(red);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (nt == 1 && nh <= 8) break;
                r16[rm][2 * tid][k]     = acc[2 * nt + 0];
                r16[rm][2 * tid + 1][k] = acc[2 * nt + 1];
                __syncthreads();
                if (threadIdx.x < 128) {
                    const int r = threadIdx.x >> 3, c = threadIdx.x & 7, t = nt * 8 + c;
                    if (t < nh) {
                        const float* sv = r16[r][c];
                        float v = (sv[0] + sv[2]) + (sv[1] + sv[3]);
                        if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                        a.y[(size_t) t * y_stride + tile_row0 + r] = v;
                    }
                }
                __syncthreads();
            }
        } else if constexpr (!DOWN) {
            // Routed gate/up (Q4_K / Q5_K, in=2048, TILE=16, warps 0..3 -> b={0,4,2,6}, warps 4..7 -> b={1,5,3,7})
            constexpr int BB = KT == 5 ? 176 : 144;
            const int b_half = warp >> 2, g = warp & 3;
            const uint8_t* row0 = slot_buf + gid * RB_PAD;
            const uint8_t* row1 = slot_buf + (gid + 8) * RB_PAD;
            float acc0[2 * N_TILES], acc1[2 * N_TILES];
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int b0 = b_half + 2 * p, b1 = b0 + 4;
                float ta0[2 * N_TILES], ta1[2 * N_TILES], tb0[2 * N_TILES], tb1[2 * N_TILES];
                q45k_mma_sb<N_TILES, KT>(row0 + b0 * BB, row1 + b0 * BB, qx_b, qx_d, b0, g, nh, tid, ta0, ta1);
                q45k_mma_sb<N_TILES, KT>(row0 + b1 * BB, row1 + b1 * BB, qx_b, qx_d, b1, g, nh, tid, tb0, tb1);
#pragma unroll
                for (int i = 0; i < 2 * N_TILES; ++i) {
                    const float s0 = ta0[i] + tb0[i], s1 = ta1[i] + tb1[i];
                    acc0[i] = p == 0 ? s0 : (acc0[i] + s0);
                    acc1[i] = p == 0 ? s1 : (acc1[i] + s1);
                }
            }
            auto r8 = reinterpret_cast<float (*)[8][8]>(red);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (nt == 1 && nh <= 8) break;
                // Reduce rows 0..7, then rows 8..15 using the 2 KiB red buffer.
                for (int rh = 0; rh < 2; ++rh) {
                    r8[gid][2 * tid][warp]     = rh == 0 ? acc0[2 * nt + 0] : acc1[2 * nt + 0];
                    r8[gid][2 * tid + 1][warp] = rh == 0 ? acc0[2 * nt + 1] : acc1[2 * nt + 1];
                    __syncthreads();
                    if (threadIdx.x < 64) {
                        const int r = threadIdx.x >> 3, c = threadIdx.x & 7, t = nt * 8 + c;
                        if (t < nh) {
                            const float* sv = r8[r][c];
                            const float S0 = sv[0] + sv[4], S1 = sv[1] + sv[5];
                            const float S2 = sv[2] + sv[6], S3 = sv[3] + sv[7];
                            float v = (S0 + S2) + (S1 + S3);
                            const int tr = (int) ((rmap_bits >> (4 * t)) & 15ull);
                            if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                            a.y[(size_t) tr * y_stride + tile_row0 + rh * 8 + r] = v;
                        }
                    }
                    __syncthreads();
                }
            }
        } else if constexpr (KT == 6) {
            // Routed down Q6_K (in=512, TILE=16, warps 0..3 -> rows 0..7, warps 4..7 -> rows 8..15)
            const int row_half = warp >> 2, grp = warp & 3;
            const int half = grp >> 1, pair = grp & 1, g0 = 4 * half + pair;
            const int rm = row_half * 8 + gid;
            const uint8_t* row_ptr = slot_buf + rm * RB_PAD;
            float t0[2 * N_TILES], t1[2 * N_TILES];
            q6k_mma_sb_smem<N_TILES>(row_ptr,       qx_b, qx_d, 0, half, pair, g0, nh, tid, t0);
            q6k_mma_sb_smem<N_TILES>(row_ptr + 210, qx_b, qx_d, 1, half, pair, g0, nh, tid, t1);
            auto r16 = reinterpret_cast<float (*)[8][4]>(red);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (nt == 1 && nh <= 8) break;
                r16[rm][2 * tid][grp]     = t0[2 * nt + 0] + t1[2 * nt + 0];
                r16[rm][2 * tid + 1][grp] = t0[2 * nt + 1] + t1[2 * nt + 1];
                __syncthreads();
                if (threadIdx.x < 128) {
                    const int r = threadIdx.x >> 3, c = threadIdx.x & 7, t = nt * 8 + c;
                    if (t < nh) {
                        const float* sv = r16[r][c];
                        float v = (sv[0] + sv[2]) + (sv[1] + sv[3]);
                        const int tr = (int) ((rmap_bits >> (4 * t)) & 15ull);
                        if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                        a.y[(size_t) tr * y_stride + tile_row0 + r] = v;
                    }
                }
                __syncthreads();
            }
        } else {
            // Routed down Q5_K (in=512, TILE=16, warps 0..3 -> b=0 g=0..3, warps 4..7 -> b=1 g=0..3)
            constexpr int BB = KT == 5 ? 176 : 144;
            const int b = warp >> 2, g = warp & 3;
            const uint8_t* row0 = slot_buf + gid * RB_PAD;
            const uint8_t* row1 = slot_buf + (gid + 8) * RB_PAD;
            float res0[2 * N_TILES], res1[2 * N_TILES];
            q45k_mma_sb<N_TILES, KT>(row0 + b * BB, row1 + b * BB, qx_b, qx_d, b, g, nh, tid, res0, res1);
            auto r8 = reinterpret_cast<float (*)[8][8]>(red);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (nt == 1 && nh <= 8) break;
                for (int rh = 0; rh < 2; ++rh) {
                    r8[gid][2 * tid][warp]     = rh == 0 ? res0[2 * nt + 0] : res1[2 * nt + 0];
                    r8[gid][2 * tid + 1][warp] = rh == 0 ? res0[2 * nt + 1] : res1[2 * nt + 1];
                    __syncthreads();
                    if (threadIdx.x < 64) {
                        const int r = threadIdx.x >> 3, c = threadIdx.x & 7, t = nt * 8 + c;
                        if (t < nh) {
                            const float* sv = r8[r][c];
                            const float S0 = sv[0] + sv[4], S1 = sv[1] + sv[5];
                            const float S2 = sv[2] + sv[6], S3 = sv[3] + sv[7];
                            float v = (S0 + S2) + (S1 + S3);
                            const int tr = (int) ((rmap_bits >> (4 * t)) & 15ull);
                            if (a.y_scale) v = __fmul_rn(v, a.y_scale[tr * j.y_scale_stride + a.y_scale_idx]);
                            a.y[(size_t) tr * y_stride + tile_row0 + rh * 8 + r] = v;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (tile + 1 < count) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
    }
}

template <int N_TILES, bool DOWN, int KT>
__global__ void __launch_bounds__(256, DOWN ? 3 : 2)
k_expert_gemv_deep_mma(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens) {
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[2];
    __shared__ float red[512];
    const int kblocks = p.routed * p.stripes, dense_stripes = 2 * p.stripes;
    const int dense_blocks = p.shared * dense_stripes;
    const int block = blockIdx.x;
    const int dense_block = block - p.scalar;
    const int routed_block = dense_block - dense_blocks;
    const bool routed = (unsigned) routed_block < (unsigned) kblocks;
    const bool dense = (unsigned) dense_block < (unsigned) dense_blocks;
    const int job = routed ? routed_block / p.stripes : p.routed + (dense ? dense_block / dense_stripes : p.shared);
    pdl_sync();
    const Gemv2Args& j = jobs[job];
    if (routed) {
        expert_stripe_deep_mma<N_TILES, DOWN, false, KT>(j, routed_block % p.stripes, p.stripes, tokens, p.mma_nh, buf, bar, red);
    } else if (dense) {
        expert_stripe_deep_mma<N_TILES, DOWN, true, KT>(j, dense_block % dense_stripes, dense_stripes, tokens, p.mma_nh, buf, bar, red);
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        if (warp < 2) {
            for (int t = 0; t < tokens; ++t) {
                float v = row_dot_float(j.a.w.p, WType::F32, 2048, j.a.x + (size_t) t * 2048, lane, warp, 2);
                v = warp_sum(v);
                if (!lane) red[t * 8 + warp] = v;
            }
        }
        __syncthreads();
        if (!threadIdx.x) {
            for (int t = 0; t < tokens; ++t) j.a.y[t * (j.y_stride ? j.y_stride : 1)] = red[t * 8] + red[t * 8 + 1];
        }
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
    p.blk_dot = mma_enabled();
    p.mma_nh = mma_expert_nh();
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
    const int tiles = (n_slots > 32 && p.blk_dot)
                    ? (p.down ? 128 : 32)
                    : (p.down ? 128 : 64);
    p.stripes = stripes < 1 ? 1 : (stripes > tiles ? tiles : stripes);
    return p;
}

bool moe_fuse_enabled() { const char* e = std::getenv("Q4D_FUSE"); return e && e[0] == '1'; }

void expert_plan_set_router(ExpertGemvPlan& p, const float* rl, int32_t* ids, float* rw) {
    if (!p.stripes || p.down || !moe_fuse_enabled()) return;
    p.rl = rl; p.ids_out = ids; p.rw_out = rw;
}

template <int T, bool PIPE, bool BLK_DOT = false>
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
    if constexpr (BLK_DOT) {
        constexpr bool USE_V3 = T >= 2 && T <= 4;
        auto k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6, USE_V3, PIPE, true> : k_expert_gemv<T, true, 5, USE_V3, PIPE, true>)
                        : (p.kt == 5 ? k_expert_gemv<T, false, 5, USE_V3, PIPE, true> : k_expert_gemv<T, false, 4, USE_V3, PIPE, true>);
        q4d_launch(k, blocks, PIPE ? 32 * EXPERT_PIPE_WARPS : 256, bytes, st, p, jobs);
    } else {
        auto k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6, false, PIPE, false> : k_expert_gemv<T, true, 5, false, PIPE, false>)
                        : (p.kt == 5 ? k_expert_gemv<T, false, 5, false, PIPE, false> : k_expert_gemv<T, false, 4, false, PIPE, false>);
        if constexpr (T >= 2 && T <= 4) {
            if (p.v3) {
                k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6, true, PIPE, false> : k_expert_gemv<T, true, 5, true, PIPE, false>)
                           : (p.kt == 5 ? k_expert_gemv<T, false, 5, true, PIPE, false> : k_expert_gemv<T, false, 4, true, PIPE, false>);
            }
        }
        q4d_launch(k, blocks, PIPE ? 32 * EXPERT_PIPE_WARPS : 256, bytes, st, p, jobs);
    }
}

template <int T>
static void launch_expert(ExpertGemvPlan p, const Gemv2Args* jobs, cudaStream_t st) {
    if constexpr (T <= 4) {
        // The fused router uses one thread per expert and needs the 256-thread CTA.
        // 实测（expert_bench，µs/层）只有 T=2 明显变快（gate/up Q4_K 19.5 -> 15.8），T=1 变慢、T=3/4 持平 -> 默认只对 T=2 启用。
        // Q4D_EXPERT_PIPE_T = 启用的 T 列表（如 "2" 或 "1234"）
        static const unsigned tmask = [] { const char* e = std::getenv("Q4D_EXPERT_PIPE_T"); unsigned m = 0; if (!e) return 1u << 2; for (; *e; ++e) if (*e >= '1' && *e <= '6') m |= 1u << (*e - '0'); return m; }();
        if (p.blk_dot) {
            if constexpr (T == 2) {
                if (p.pipe_sms && !p.rl && ((tmask >> 2) & 1u)) return launch_expert_impl<2, true, true>(p, jobs, st);
            }
            return launch_expert_impl<T, false, true>(p, jobs, st);
        }
        if (p.pipe_sms && !p.rl && ((tmask >> T) & 1u)) return launch_expert_impl<T, true, false>(p, jobs, st);
    }
    launch_expert_impl<T, false, false>(p, jobs, st);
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

template <int N_TILES>
static void launch_expert_deep_mma(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens, cudaStream_t st) {
    const int routed_stage = expert_mma_stage_bytes(p.down, false, p.kt);
    const int stage = p.shared ? std::max(routed_stage, expert_mma_stage_bytes(p.down, true, p.kt)) : routed_stage;
    const int bytes = 2 * stage + (p.down ? tokens * DOWN_X_TOK_BYTES : 0);
    const int blocks = p.stripes * (p.routed + 2 * p.shared) + p.scalar;
    auto k = p.down ? (p.kt == 6 ? k_expert_gemv_deep_mma<N_TILES, true, 6> : k_expert_gemv_deep_mma<N_TILES, true, 5>)
                    : (p.kt == 5 ? k_expert_gemv_deep_mma<N_TILES, false, 5> : k_expert_gemv_deep_mma<N_TILES, false, 4>);
    q4d_launch(k, blocks, 256, bytes, st, p, jobs, tokens);
}

void gemv2_expert_batch(ExpertGemvPlan plan, const Gemv2Args* jobs, int n_jobs, int blocks,
                        int tokens, cudaStream_t st) {
    if (plan.stripes && tokens >= 1 && tokens <= VMAX_DEEP) {
        switch (tokens) {
        case 1: return launch_expert<1>(plan, jobs, st);
        case 2: if (!plan.blk_dot || plan.v3) return launch_expert<2>(plan, jobs, st); break;
        case 3: if (!plan.blk_dot || plan.v3) return launch_expert<3>(plan, jobs, st); break;
        case 4: if (!plan.blk_dot || plan.v3) return launch_expert<4>(plan, jobs, st); break;
        default:
            if (plan.v3) {
                if (plan.blk_dot) {
                    if (tokens <= 8) return launch_expert_deep_mma<1>(plan, jobs, tokens, st);
                    return launch_expert_deep_mma<2>(plan, jobs, tokens, st);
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
    if (mma_enabled() && tokens >= 5 && tokens <= VMAX_DEEP) {
        const GemvArgs& a = j.a;
        const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        if (nrows <= 0) return;
        if (a.w.type == WType::Q8_0 && a.xmode == XM_PLAIN && a.w.in == 4096) {
            const int blocks = (nrows + 7) / 8;
            if (tokens <= 8) q4d_launch(k_gemv2_mma_q8_4096<1>, blocks, 256, 0, st, j, tokens);
            else             q4d_launch(k_gemv2_mma_q8_4096<2>, blocks, 256, 0, st, j, tokens);
            return;
        }
        if (a.w.type == WType::Q6_K && a.xmode == XM_PLAIN && a.w.in == 2048) {
            const int blocks = (nrows + 15) / 16;
            if (tokens <= 8) q4d_launch(k_gemv2_mma_q6k<1>, blocks, 256, 0, st, j, tokens);
            else             q4d_launch(k_gemv2_mma_q6k<2>, blocks, 256, 0, st, j, tokens);
            return;
        }
        if (a.w.type == WType::Q8_0 && a.xmode == XM_PLAIN && (a.w.in == 2048 || a.w.in == 512)) {
            const int tb = gemv2_blocks(j);
            const int blocks = (tb + 3) / 4;
            if (tokens <= 8) q4d_launch(k_gemv2_mma_batch<1>, blocks, 256, 0, st, j, (const Gemv2Args*) nullptr, 0, tb, tokens);
            else             q4d_launch(k_gemv2_mma_batch<2>, blocks, 256, 0, st, j, (const Gemv2Args*) nullptr, 0, tb, tokens);
            return;
        }
    }
    launch_gemv2(j, nullptr, 0, gemv2_blocks(j), tokens, st);
}

void gemv2_batch(const Gemv2Args* d_jobs, int n_jobs, int total_blocks, int tokens, cudaStream_t st) {
    if (n_jobs <= 0 || total_blocks <= 0) return;
    if (mma_enabled() && tokens >= 5 && tokens <= VMAX_DEEP) {
        const Gemv2Args empty{};
        const int blocks = (total_blocks + 3) / 4;
        if (tokens <= 8) q4d_launch(k_gemv2_mma_batch<1>, blocks, 256, 0, st, empty, d_jobs, n_jobs, total_blocks, tokens);
        else             q4d_launch(k_gemv2_mma_batch<2>, blocks, 256, 0, st, empty, d_jobs, n_jobs, total_blocks, tokens);
        return;
    }
    launch_gemv2({}, d_jobs, n_jobs, total_blocks, tokens, st);
}

}  // namespace q4d
