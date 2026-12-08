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

// ---- P4：统一块整数算术（Q4D_MMA != 0；Q4D_MMA=0 时 Q8_0 仍走上面的 dp_q8_0）----
// 规范运算顺序（Q8_0、XM_PLAIN；nx = in/32 个块，wpr = gemv2_wpr）：
//   I(b)  = 第 b 块 32 个 int8 乘积之和（精确整数，与求和顺序无关）
//   叶 (p, L)（p < wpr，L < 32）= 链 acc = fmaf(d_w(b) * d_x(b), (float) I(b), acc)，acc 初值 0，
//          b = 32 * (i * wpr + p) + L，i = 0, 1, ...（b < nx）
//   叶区间树：N(1, a) = 叶 a；N(n, a) = N(n/2, a) + N(n/2, a + n/2)；分区 p 的和 T_p = N(32, 0)
//          （即 warp 内 xor 1/2/4/8/16 的蝶形归约 warp_sum_rev；mma 版每个 warp 持有连续的叶）
//   行和 = ((T_0 + T_1) + T_2) + ...，再按需乘 y_scale。
// dp4a 版（所有 T）与 mma 版（深验证）都严格按这个顺序算 -> 任一 T 的每行与 T=1 逐位相同。
__device__ __forceinline__ float warp_sum_rev(float v) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(FULL_WARP, v, o);
    return v;
}

// dp4a 版（T=1、浅验证，以及不走 mma 的 job）：lane L 自己算块 base+L 的整数点积（8 次链式 dp4a，无 shfl），
// 再 fmaf 进自己的累加器。行窗口（32 块 = 1088 B，对 Q6_K 为 4 个超块 = 840 B）先由整个 warp 合并读（8B 一次）进 SMEM，
// 各 lane 再从 SMEM 读自己的块；激活由整个 CTA 一次拷进 SMEM（放得下时），各 lane 读自己的块。
// 指令数（T=4，每 32 块每 lane）：权重约 25 条 + 每列 5 次 LDS + 8 dp4a + 3 浮点，约为旧版 dp_q8_0 的一半。
constexpr int GEMV2_WST = 1104;   // 每 warp 的行窗口缓冲（1088 B + 余量，16B 对齐）
// 激活 SMEM 容量（q8_1 块数，T*nx 不超过才拷）。T <= 2 直接从 L1 读（扇区量够用，省一次 __syncthreads 的延迟）
template <int T> constexpr int gemv2_xst_blocks = T <= 2 ? 1 : 256;
// 行窗口能否用 8B 合并读进 SMEM（预取与计算两处用同一判定）
__device__ __forceinline__ bool q8_win_stage(const uint8_t* row, int nb) { return (((uintptr_t) row) & 7) == 0 && (nb & 3) == 0; }
__device__ __forceinline__ bool q6_win_stage(const uint8_t* row, int nb) { return (((uintptr_t) row) & 7) == 0 && nb == 32; }

// 2B 对齐地址 P 起的 8 个 32 位字（读 [P & ~3, P + 32)，不越过 P+32）：无分支，8 次 32 位读 + 1 次 16 位读 + 8 次 funnel
// 要求 (P & ~3) 可读：P ≡ 2 (mod 4) 时会读 P-2、P-1。
__device__ __forceinline__ void ld_words8(const uint8_t* P, uint32_t (&w)[8]) {
    const uintptr_t u = (uintptr_t) P;
    const uint32_t* z = (const uint32_t*) (u & ~(uintptr_t) 3);
    const unsigned s = (unsigned) (u & 2) * 8;   // 0 或 16
    uint32_t zz[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) zz[m] = z[m];
    const uint32_t tail = *(const uint16_t*) (P + 30);   // s == 16 时用到低 16 位（P+30, P+31）
#pragma unroll
    for (int m = 0; m < 7; ++m) w[m] = __funnelshift_r(zz[m], zz[m + 1], s);
    w[7] = __funnelshift_r(zz[7], tail, s);
}

// warp 把 [src, src + bytes) 拷到 dst（src、dst 8B 对齐，bytes % 8 == 0）
__device__ __forceinline__ void warp_stage8(uint8_t* dst, const uint8_t* src, int bytes, int lane) {
    __syncwarp();
    for (int i = lane; i < bytes / 8; i += 32) reinterpret_cast<uint2*>(dst)[i] = __ldg(reinterpret_cast<const uint2*>(src) + i);
    __syncwarp();
}

// x：激活（SMEM 或全局，通用指针），块 b 的 qs 8B 对齐
__device__ __forceinline__ int dot8_x(const uint32_t (&w)[8], const Q8_1Block& xb, int lo, int hi) {
    const int2* q = reinterpret_cast<const int2*>(xb.qs);
    int s = 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (2 * m < lo || 2 * m >= hi) continue;
        const int2 v = q[m];
        s = __dp4a((int) w[2 * m], v.x, s);
        s = __dp4a((int) w[2 * m + 1], v.y, s);
    }
    return s;
}

template <int T>
__device__ __forceinline__ void dp_q8_0_canon(const uint8_t* row, const Q8_1Block* x, int nx,
                                             int lane, int part, int wpr, uint8_t* wbuf, bool pre, float (&sum)[T]) {
    // pre：第一个窗口已在 pdl_sync 之前读进 wbuf
    for (int base = 32 * part; base < nx; base += 32 * wpr) {
        const int nb = min(32, nx - base);
        const uint8_t* wb = row + base * 34;
        if (q8_win_stage(row, nb)) {   // 窗口起点 = row + 1088k
            if (!(pre && base == 32 * part)) warp_stage8(wbuf, wb, nb * 34, lane);
            wb = wbuf;
        }
        if (lane < nb) {
            const uint8_t* P = wb + lane * 34;
            uint32_t w[8];
            ld_words8(P + 2, w);   // (P+2) & ~3 >= P：总在块内
            const float dw = h2f(*(const uint16_t*) P);
            const int b = base + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const Q8_1Block& xb = x[t * nx + b];
                const int dot = dot8_x(w, xb, 0, 8);
                sum[t] = __fmaf_rn(__fmul_rn(dw, xb.d), (float) dot, sum[t]);
            }
        }
    }
}

// Q6_K：q8_1 块 b 的 I = s_lo * Σ(前 16 值) + s_hi * Σ(后 16 值)（精确整数），再 acc = fmaf(d * d_x, (float) I, acc)。
// 布局同 ggml dequantize_row_q6_K：y[128h + 32q + l] = ql[64h + 32(q&1) + l] 的第 (q>>1) 个半字节 | qh[32h + l] 的第 q 个 2 位。
// al4：行起点 4B 对齐（ld_words8 在超块未 4B 对齐时会读前一超块的末 2 字节；否则退回 16 位读）。
template <int T>
__device__ __forceinline__ void dp_q6_K_canon(const uint8_t* row, const Q8_1Block* x, int nx,
                                             int lane, int part, int wpr, uint8_t* wbuf, bool pre, float (&sum)[T]) {
    const bool al4 = (((uintptr_t) row) & 3) == 0;
    for (int base = 32 * part; base < nx; base += 32 * wpr) {
        const int nb = min(32, nx - base);   // nx % 8 == 0
        const uint8_t* wb = row + (base / 8) * 210;
        if (q6_win_stage(row, nb)) {
            if (!(pre && base == 32 * part)) warp_stage8(wbuf, wb, 840, lane);
            wb = wbuf;
        }
        if (lane < nb) {
            const uint8_t* S = wb + (lane >> 3) * 210;
            const int c = lane & 7, h = c >> 2, q = c & 3;
            uint32_t ql[8], qh[8];
            if (al4) {
                ld_words8(S + 64 * h + 32 * (q & 1), ql);
                ld_words8(S + 128 + 32 * h, qh);
            } else {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    ql[m] = load_word_u16(S + 64 * h + 32 * (q & 1) + 4 * m);
                    qh[m] = load_word_u16(S + 128 + 32 * h + 4 * m);
                }
            }
            uint32_t w[8];
#pragma unroll
            for (int m = 0; m < 8; ++m)
                w[m] = __vsub4(((ql[m] >> (4 * (q >> 1))) & 0x0f0f0f0fu) | (((qh[m] >> (2 * q)) & 0x03030303u) << 4), 0x20202020u);
            const unsigned scw = *(const uint16_t*) (S + 192 + 8 * h + 2 * q);
            const int sl = (int8_t) (scw & 0xff), sh = (int8_t) (scw >> 8);
            const float d = h2f(*(const uint16_t*) (S + 208));
            const int b = base + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const Q8_1Block& xb = x[t * nx + b];
                const int dot = sl * dot8_x(w, xb, 0, 4) + sh * dot8_x(w, xb, 4, 8);
                sum[t] = __fmaf_rn(__fmul_rn(d, xb.d), (float) dot, sum[t]);
            }
        }
    }
}

__device__ __forceinline__ void mma_s8_16832(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 2B 对齐地址 p 起的 8 字节：从 4B 对齐处读 3 个字再拼（p 未 4B 对齐时多读到 p+9，仍在下一块内）
__device__ __forceinline__ uint2 ld8_a2(const uint8_t* p) {
    const uintptr_t u = (uintptr_t) p;
    const uint32_t* q = (const uint32_t*) (u & ~(uintptr_t) 3);
    const unsigned sh = (unsigned) (u & 3) * 8;   // 0 或 16
    const uint32_t x0 = __ldg(q), x1 = __ldg(q + 1), x2 = __ldg(q + (sh ? 2 : 1));
    return make_uint2(__funnelshift_r(x0, x1, sh), __funnelshift_r(x1, x2, sh));
}

// m16n8k16（s8）：Q6_K 的 16 值子块各有尺度，按子块分别求整数和
__device__ __forceinline__ void mma_s8_16816(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// ---- int8 tensor core 版（深验证稠密 GEMV：Q8_0 与 Q6_K LM head）----
// 一个 CTA = 16 个输出行 × 全部 T 列（T > 8 用两个 n8 片）；8 个 warp = wpr 个分区 × KS = 8/wpr 个子树。
// warp (p, j) 用 mma 算分区 p 的叶 [j*SZ, (j+1)*SZ)（SZ = 32/KS；叶 = 对 i 的链，块 b = 32(i*wpr + p) + L），按 N(·) 在寄存器里
// 加成 N(SZ, j*SZ)，写 SMEM 后由一个线程按树的上层与分区顺序加完。每个运算与 dp4a 版一一对应 -> 逐位相同。
// 块内 k 的排列可任意（A、B 同一排列即可）。Q8_0：lane (g, tig) 的 a0/a2 = 第 g 行块内字节 [8tig, 8tig+8)，b0/b1 = 激活第 2tig/2tig+1 个字；
// Q6_K：两次 k16，lo 用第 tig 个字、hi 用第 4+tig 个字；KS = 8 时一个 warp 的 4 个叶正好是一个超块半边的 4 个 q8_1 块，
// 共用 ql/qh/尺度的读取。
template <int NT> struct MmaAcc { float v[NT][4]; };

template <int T>
__device__ __forceinline__ void mma_xcol(const Q8_1Block* qx, int nx, int b, int nt, int lane, float& x0, float& x1) {
    const int c0 = nt * 8 + 2 * (lane & 3), c1 = c0 + 1;
    x0 = c0 < T ? __ldg(&qx[(size_t) c0 * nx + b].d) : 0.f;
    x1 = c1 < T ? __ldg(&qx[(size_t) c1 * nx + b].d) : 0.f;
}

// Q8_0 块 b（ra/rb/qx 已偏移到分区起点，b 为分区内块号）
template <int T>
__device__ __forceinline__ void mma_blk_q8(const uint8_t* ra, const uint8_t* rb, const Q8_1Block* qx, int nx, int b,
                                           int lane, MmaAcc<(T + 7) / 8>& r) {
    constexpr int NT = (T + 7) / 8;
    const int g = lane >> 2, tig = lane & 3;
    const uint8_t* ba = ra + b * 34;
    const uint8_t* bb = rb + b * 34;
    const uint2 wa = ld8_a2(ba + 2 + 8 * tig), wb = ld8_a2(bb + 2 + 8 * tig);
    const float da = h2f(__ldg((const unsigned short*) ba)), db = h2f(__ldg((const unsigned short*) bb));
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n = nt * 8 + g;
        int2 xq = make_int2(0, 0);
        if (n < T) xq = __ldg(reinterpret_cast<const int2*>(qx[(size_t) n * nx + b].qs + 2 * tig));
        float x0, x1;
        mma_xcol<T>(qx, nx, b, nt, lane, x0, x1);
        int c[4] = {0, 0, 0, 0};
        mma_s8_16832(c, wa.x, wb.x, wa.y, wb.y, (uint32_t) xq.x, (uint32_t) xq.y);
        r.v[nt][0] = __fmaf_rn(__fmul_rn(da, x0), (float) c[0], r.v[nt][0]);
        r.v[nt][1] = __fmaf_rn(__fmul_rn(da, x1), (float) c[1], r.v[nt][1]);
        r.v[nt][2] = __fmaf_rn(__fmul_rn(db, x0), (float) c[2], r.v[nt][2]);
        r.v[nt][3] = __fmaf_rn(__fmul_rn(db, x1), (float) c[3], r.v[nt][3]);
    }
}

// 叶 L = 对 i 的链（与 dp4a 版 lane L 的 sum 相同：初值 0，按 i 递增 fmaf）
template <bool Q6, int T, int NI, int WPR>
__device__ __forceinline__ MmaAcc<(T + 7) / 8> mma_leaf(const uint8_t* ra, const uint8_t* rb, const Q8_1Block* qx,
                                                       int nx, int L, int lane) {
    MmaAcc<(T + 7) / 8> r;
#pragma unroll
    for (int nt = 0; nt < (T + 7) / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) r.v[nt][e] = 0.f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        static_assert(!Q6, "Q6_K uses mma_q6_warp");
        mma_blk_q8<T>(ra, rb, qx, nx, L + 32 * WPR * i, lane, r);
    }
    return r;
}

// N(SZ, a)：SZ == 1 为叶 a；否则 N(SZ/2, a) + N(SZ/2, a + SZ/2)
template <int SZ, bool Q6, int T, int NI, int WPR>
__device__ __forceinline__ MmaAcc<(T + 7) / 8> mma_node(const uint8_t* ra, const uint8_t* rb, const Q8_1Block* qx,
                                                       int nx, int a, int lane) {
    if constexpr (SZ == 1) {
        return mma_leaf<Q6, T, NI, WPR>(ra, rb, qx, nx, a, lane);
    } else {
        auto l = mma_node<SZ / 2, Q6, T, NI, WPR>(ra, rb, qx, nx, a, lane);
        const auto r = mma_node<SZ / 2, Q6, T, NI, WPR>(ra, rb, qx, nx, a + SZ / 2, lane);
#pragma unroll
        for (int nt = 0; nt < (T + 7) / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) l.v[nt][e] = __fadd_rn(l.v[nt][e], r.v[nt][e]);
        return l;
    }
}

// Q6_K、KS = 8：warp jw 的 4 个叶 = 块 4jw + m + 32i（m = 0..3，i < NI），即超块 jw/2 + 4i 的第 (jw & 1) 半的 4 个 q8_1 块。
// 每个叶仍是对 i 的链；ql/qh/尺度每 (行, i) 只读一次。返回 N(4, 4jw) = (叶0 + 叶1) + (叶2 + 叶3)。
template <int T, int NI>
__device__ __forceinline__ MmaAcc<(T + 7) / 8> mma_q6_warp(const uint8_t* ra, const uint8_t* rb, const Q8_1Block* qx,
                                                          int nx, int jw, int lane) {
    constexpr int NT = (T + 7) / 8;
    const int g = lane >> 2, tig = lane & 3, h = jw & 1;
    MmaAcc<NT> leaf[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) leaf[m].v[nt][e] = 0.f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int sb = (jw >> 1) + 4 * i;
        const uint8_t* ba = ra + sb * 210;
        const uint8_t* bb = rb + sb * 210;
        // ql：[q 奇偶][lo/hi]；qh：[lo/hi]；尺度：8 字节 = 4 个 quarter × (lo, hi)
        uint32_t qla[2][2], qlb[2][2], qha[2], qhb[2];
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
#pragma unroll
            for (int q1 = 0; q1 < 2; ++q1) {
                qla[q1][hi] = load_word_u16(ba + 64 * h + 32 * q1 + 4 * (tig + 4 * hi));
                qlb[q1][hi] = load_word_u16(bb + 64 * h + 32 * q1 + 4 * (tig + 4 * hi));
            }
            qha[hi] = load_word_u16(ba + 128 + 32 * h + 4 * (tig + 4 * hi));
            qhb[hi] = load_word_u16(bb + 128 + 32 * h + 4 * (tig + 4 * hi));
        }
        const uint2 sca = ld8_a2(ba + 192 + 8 * h), scb = ld8_a2(bb + 192 + 8 * h);
        const float da = h2f(__ldg((const unsigned short*) (ba + 208))), db = h2f(__ldg((const unsigned short*) (bb + 208)));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int b = 8 * sb + 4 * h + m;   // 行内 q8_1 块号
            auto word = [&](uint32_t ql, uint32_t qh) {
                const uint32_t v = ((ql >> (4 * (m >> 1))) & 0x0f0f0f0fu) | (((qh >> (2 * m)) & 0x03030303u) << 4);
                return __vsub4(v, 0x20202020u);
            };
            const uint32_t al = word(qla[m & 1][0], qha[0]), ah = word(qla[m & 1][1], qha[1]);
            const uint32_t bl = word(qlb[m & 1][0], qhb[0]), bh = word(qlb[m & 1][1], qhb[1]);
            const uint32_t swa = m < 2 ? sca.x : sca.y, swb = m < 2 ? scb.x : scb.y;
            const int sal = (int8_t) (swa >> (16 * (m & 1))), sah = (int8_t) (swa >> (16 * (m & 1) + 8));
            const int sbl = (int8_t) (swb >> (16 * (m & 1))), sbh = (int8_t) (swb >> (16 * (m & 1) + 8));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = nt * 8 + g;
                uint32_t xl = 0, xh = 0;
                if (n < T) {
                    const Q8_1Block& xb = qx[(size_t) n * nx + b];
                    xl = (uint32_t) __ldg(&xb.qs[tig]);
                    xh = (uint32_t) __ldg(&xb.qs[4 + tig]);
                }
                float x0, x1;
                mma_xcol<T>(qx, nx, b, nt, lane, x0, x1);
                int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                mma_s8_16816(cl, al, bl, xl);
                mma_s8_16816(ch, ah, bh, xh);
                const int i0 = sal * cl[0] + sah * ch[0], i1 = sal * cl[1] + sah * ch[1];
                const int i2 = sbl * cl[2] + sbh * ch[2], i3 = sbl * cl[3] + sbh * ch[3];
                leaf[m].v[nt][0] = __fmaf_rn(__fmul_rn(da, x0), (float) i0, leaf[m].v[nt][0]);
                leaf[m].v[nt][1] = __fmaf_rn(__fmul_rn(da, x1), (float) i1, leaf[m].v[nt][1]);
                leaf[m].v[nt][2] = __fmaf_rn(__fmul_rn(db, x0), (float) i2, leaf[m].v[nt][2]);
                leaf[m].v[nt][3] = __fmaf_rn(__fmul_rn(db, x1), (float) i3, leaf[m].v[nt][3]);
            }
        }
    }
    MmaAcc<NT> r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            r.v[nt][e] = __fadd_rn(__fadd_rn(leaf[0].v[nt][e], leaf[1].v[nt][e]), __fadd_rn(leaf[2].v[nt][e], leaf[3].v[nt][e]));
    return r;
}

// SMEM 上树的上层：X(CNT, w0) = 分区 p 中 warp w0..w0+CNT-1 的子树之和（CNT == 1 读 warp (p, w0) 的结果）
template <int CNT, int KS, int LD>
__device__ __forceinline__ float mma_xnode(const float* m, int p, int w0, int row, int col) {
    if constexpr (CNT == 1) return m[((p * KS + w0) * 16 + row) * LD + col];
    else return __fadd_rn(mma_xnode<CNT / 2, KS, LD>(m, p, w0, row, col), mma_xnode<CNT / 2, KS, LD>(m, p, w0 + CNT / 2, row, col));
}

// mma kernel 接的 job（主机端 gemv2_mma_blocks 用同一判定排块前缀）：1 = Q8_0 in 2048/4096，2 = Q6_K in 2048（LM head）
__host__ __device__ inline int gemv2_mma_kind(const Gemv2Args& j) {
    const GemvArgs& a = j.a;
    const WView& w = a.w;
    if (a.xmode != XM_PLAIN || a.mat_ids || j.sg || !j.qx || !a.y || ((uintptr_t) j.qx & 7)) return 0;
    if (w.type == WType::Q8_0 && (w.in == 2048 || w.in == 4096) && w.row_bytes == (size_t) (w.in / 32 * 34) &&
        ((uintptr_t) w.p & 15) == 0 && (w.mat_bytes & 15) == 0) return 1;
    if (w.type == WType::Q6_K && w.in == 2048 && w.row_bytes == 8 * 210 && ((uintptr_t) w.p & 1) == 0 &&
        (w.mat_bytes & 1) == 0) return 2;
    return 0;
}
__host__ __device__ inline bool gemv2_mma_ok(const Gemv2Args& j) { return gemv2_mma_kind(j) != 0; }

// Q6 = Q6_K（wpr = 1，KS 必须为 8），否则 Q8_0；KS = 8 / wpr，NI = nx / (32 * wpr)
template <int T, bool Q6, int KS, int NI>
__device__ __forceinline__ void gemv2_mma_job(const Gemv2Args& j, int tile, float* mred) {
    static_assert(!Q6 || KS == 8);
    constexpr int NT = (T + 7) / 8, WPR = 8 / KS, LD = NT * 8 + 1;   // mred: GEMV_WARPS * 16 * LD
    const GemvArgs& a = j.a;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int r0 = tile * 16;
    const int nx = a.w.in / 32;
    const uint8_t* wbase = a.w.p + (size_t) a.mat * a.w.mat_bytes + (size_t) a.r0 * a.w.row_bytes;
    if (r0 < nrows) {   // PDL：权重是静态的，等上游之前预取本块 16 行
        const int n = min(16, nrows - r0);
        const char* p = (const char*) (wbase + (size_t) r0 * a.w.row_bytes);
        const size_t bytes = (size_t) n * a.w.row_bytes;
        for (size_t o = (size_t) threadIdx.x * 128; o < bytes; o += (size_t) blockDim.x * 128)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
    }
    pdl_sync();
    if (r0 >= nrows) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int p = warp / KS, jw = warp % KS;
    const int g = lane >> 2, tig = lane & 3;
    const int ia = min(r0 + g, nrows - 1), ib = min(r0 + g + 8, nrows - 1);
    const size_t poff = Q6 ? 0 : (size_t) p * 32 * 34;   // Q6_K 只有一个分区
    const uint8_t* ra = wbase + (size_t) ia * a.w.row_bytes + poff;
    const uint8_t* rb = wbase + (size_t) ib * a.w.row_bytes + poff;
    constexpr int SZ = 32 / KS;
    MmaAcc<NT> acc;
    if constexpr (Q6) acc = mma_q6_warp<T, NI>(ra, rb, j.qx, nx, jw, lane);
    else acc = mma_node<SZ, false, T, NI, WPR>(ra, rb, j.qx + p * 32, nx, jw * SZ, lane);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            mred[(warp * 16 + g + 8 * (e >> 1)) * LD + nt * 8 + 2 * tig + (e & 1)] = acc.v[nt][e];
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid >= 16 * T) return;
    const int row = tid & 15, col = tid >> 4, r = r0 + row;
    if (r >= nrows) return;
    float s = 0.f;
#pragma unroll
    for (int pp = 0; pp < WPR; ++pp) {
        const float tp = mma_xnode<KS, KS, LD>(mred, pp, 0, row, col);
        s = pp ? __fadd_rn(s, tp) : tp;
    }
    if (a.y_scale) s = __fmul_rn(s, a.y_scale[col * j.y_scale_stride + a.y_scale_idx]);
    const size_t stride = j.y_stride ? j.y_stride : nrows;
    float& y = a.y[col * stride + r];
    if (a.mode == 0) y = s; else y += s;
}

#ifndef Q4D_GEMV2_MINB
#define Q4D_GEMV2_MINB 4   // 原为 8（sm_120 每 SM 至多 1536 线程，8 超范围被 ptxas 忽略，实际 54–64 寄存器）；4 = 明确封顶 64 寄存器、每 SM 4 个 CTA
#endif

// 用 job 的块前缀定位 CTA，大小相差很大时也没有空网格。
// job 不多时先并行把各 job 的 block0 读进 smem 再二分，避免一串相互依赖的全局读。MMA = 用 mblock0。
template <bool MMA>
__device__ __forceinline__ int gemv2_find_job(const Gemv2Args* jobs, int n_jobs, int block) {
    int job = 0;
    constexpr int SJ = 128;
    __shared__ int sb0[SJ];
    if (n_jobs <= SJ) {
        for (int i = threadIdx.x; i < n_jobs; i += blockDim.x) sb0[i] = MMA ? jobs[i].mblock0 : jobs[i].block0;
        __syncthreads();
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if (sb0[mid] <= block) job = mid;
            else end = mid;
        }
    } else {
        for (int end = n_jobs; job + 1 < end;) {
            const int mid = job + (end - job) / 2;
            if ((MMA ? jobs[mid].mblock0 : jobs[mid].block0) <= block) job = mid;
            else end = mid;
        }
    }
    return job;
}

// 一个 job 的一个块（原 k_gemv2 的主体）。canon = 统一块整数算术（Q8_0 XM_PLAIN 用 dp_q8_0_canon）
template <int T>
__device__ __forceinline__ void gemv2_job(const Gemv2Args& j, int block, int canon) {
    const GemvArgs& a = j.a;
    __shared__ __align__(16) Q8_1Block xst[gemv2_xst_blocks<T>];
    __shared__ __align__(16) uint8_t wst[GEMV_WARPS][GEMV2_WST];
    // 统一算术的稠密 Q8_0 / Q6_K：权重是静态的，pdl_sync 之前就把本 warp 的第一个行窗口读进 SMEM
    const bool cq = canon && a.xmode == XM_PLAIN && (a.w.type == WType::Q8_0 || a.w.type == WType::Q6_K);
    bool pre = false;
    if (cq && !a.mat_ids) {
        const int wpr0 = gemv2_wpr(a.w.type, a.w.in);
        const int r = block * (GEMV_WARPS / wpr0) + (threadIdx.x / 32) / wpr0, part = (threadIdx.x / 32) % wpr0;
        const int nr0 = a.nrows < 0 ? a.w.out - a.r0 : a.nrows, nx0 = a.w.in / 32, base = 32 * part;
        if (r < nr0 && base < nx0) {
            const uint8_t* row = a.w.p + (size_t) a.mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
            const int nb = min(32, nx0 - base);
            uint8_t* wb = wst[threadIdx.x / 32];
            if (a.w.type == WType::Q8_0) {
                if (q8_win_stage(row, nb)) { warp_stage8(wb, row + base * 34, nb * 34, threadIdx.x % 32); pre = true; }
            } else if (q6_win_stage(row, nb)) { warp_stage8(wb, row + (base / 8) * 210, 840, threadIdx.x % 32); pre = true; }
        }
    }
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

    // 统一算术：激活整块拷进 SMEM（整个 CTA 同一 job、同一 qx），各 lane 读自己的块
    const Q8_1Block* xq = j.qx;
    if (cq && T * nx <= gemv2_xst_blocks<T>) {
        const uint2* src = reinterpret_cast<const uint2*>(j.qx);
        uint2* dst = reinterpret_cast<uint2*>(xst);
        for (int i = threadIdx.x; i < T * nx * 5; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
        xq = xst;
    }

    float sum[T] = {};
    if (r < nrows) {
        const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
        const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
        switch (a.w.type) {
        case WType::Q8_0:
            if (hcnorm) dp_q8_0<T, true>(row, j.qx, nx, lane, part, wpr, hc, sum);
            else if (canon) dp_q8_0_canon<T>(row, xq, nx, lane, part, wpr, wst[warp], pre, sum);
            else dp_q8_0<T, false>(row, j.qx, nx, lane, part, wpr, hc, sum);
            break;
        case WType::Q4_K: dp_q45_K<T, false>(row, j.qx, nx, lane, part, wpr, sum); break;
        case WType::Q5_K: dp_q45_K<T, true>(row, j.qx, nx, lane, part, wpr, sum); break;
        case WType::Q6_K:
            if (canon) dp_q6_K_canon<T>(row, xq, nx, lane, part, wpr, wst[warp], pre, sum);
            else dp_q6_K(row, j.qx, nx, lane, part, wpr, sum);
            break;
        default:
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = row_dot_float(row, a.w.type, a.w.in, a.x + (size_t) t * a.w.in, lane, part, wpr);
            }
            break;
        }
        // T 只控制列循环，列内的 block 划分和 FP32 归约顺序固定。统一算术用 xor 1→16 的蝶形（叶区间树，见上）
        if (canon && !hcnorm && (a.w.type == WType::Q8_0 || a.w.type == WType::Q6_K)) {
#pragma unroll
            for (int t = 0; t < T; ++t) sum[t] = warp_sum_rev(sum[t]);
        } else {
#pragma unroll
            for (int t = 0; t < T; ++t) sum[t] = warp_sum(sum[t]);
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

template <int T>
__global__ void __launch_bounds__(32 * GEMV_WARPS, T <= 8 ? Q4D_GEMV2_MINB : 4) k_gemv2(const __grid_constant__ Gemv2Args single,
                                                         const Gemv2Args* jobs, int n_jobs, int canon) {
    int block = blockIdx.x;
    const int job = jobs ? gemv2_find_job<false>(jobs, n_jobs, block) : 0;
    const Gemv2Args& j = jobs ? jobs[job] : single;
    if (jobs) block -= j.block0;
    gemv2_job<T>(j, block, canon);
}

#ifndef Q4D_MMA_MINB
#define Q4D_MMA_MINB 2
#endif
// 深验证：适用的 Q8_0 job 每 16 行一个 CTA 走 mma；其他 job（K-quant、F32 等）按原块划分走 gemv2_job（统一算术）
template <int T>
__global__ void __launch_bounds__(32 * GEMV_WARPS, Q4D_MMA_MINB) k_gemv2_mma(const __grid_constant__ Gemv2Args single,
                                                                           const Gemv2Args* jobs, int n_jobs) {
    int block = blockIdx.x;
    const int job = jobs ? gemv2_find_job<true>(jobs, n_jobs, block) : 0;
    const Gemv2Args& j = jobs ? jobs[job] : single;
    if (jobs) block -= j.mblock0;
    if (const int kind = gemv2_mma_kind(j)) {
        __shared__ float mred[GEMV_WARPS * 16 * ((T + 7) / 8 * 8 + 1)];
        if (kind == 2) gemv2_mma_job<T, true, 8, 2>(j, block, mred);            // Q6_K in 2048：wpr 1，nx 64
        else if (j.a.w.in == 2048) gemv2_mma_job<T, false, 4, 1>(j, block, mred);   // Q8_0 in 2048：wpr 2
        else gemv2_mma_job<T, false, 2, 1>(j, block, mred);                       // Q8_0 in 4096：wpr 4
    } else {
        gemv2_job<T>(j, block, 1);
    }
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

// Q5_K down keeps 12 activation registers per token live across tile iterations.
template <int T, bool DOWN, int KT, bool V3 = false, bool PIPE = false>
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

void launch_gemv2(const Gemv2Args& single, const Gemv2Args* jobs, int n_jobs, int blocks,
                  int tokens, cudaStream_t st, int canon) {
    if (blocks <= 0) return;
    const int threads = 32 * GEMV_WARPS;
    switch (tokens) {
#define Q4D_G2(T) case T: q4d_launch(k_gemv2<T>, blocks, threads, 0, st, single, jobs, n_jobs, canon); break;
    Q4D_G2(1) Q4D_G2(2) Q4D_G2(3) Q4D_G2(4) Q4D_G2(5) Q4D_G2(6) Q4D_G2(7)
    Q4D_G2(8) Q4D_G2(9) Q4D_G2(10) Q4D_G2(11) Q4D_G2(12) Q4D_G2(13)
#undef Q4D_G2
    }
}

void launch_gemv2_mma(const Gemv2Args& single, const Gemv2Args* jobs, int n_jobs, int blocks,
                      int tokens, cudaStream_t st) {
    if (blocks <= 0) return;
    const int threads = 32 * GEMV_WARPS;
    switch (tokens) {
#define Q4D_G2M(T) case T: q4d_launch(k_gemv2_mma<T>, blocks, threads, 0, st, single, jobs, n_jobs); break;
    Q4D_G2M(4) Q4D_G2M(5) Q4D_G2M(6) Q4D_G2M(7)
    Q4D_G2M(8) Q4D_G2M(9) Q4D_G2M(10) Q4D_G2M(11) Q4D_G2M(12) Q4D_G2M(13)
#undef Q4D_G2M
    }
}

// T >= 该值时（且 Q4D_MMA=1）稠密 Q8_0 走 mma kernel
int gemv2_mma_min_t() {
    static const int v = [] { const char* e = std::getenv("Q4D_MMA_MIN_T"); const int t = e ? std::atoi(e) : 5; return t < 4 ? 4 : t; }();
    return v;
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

void gemv2_expert_batch(ExpertGemvPlan plan, const Gemv2Args* jobs, int n_jobs, int blocks,
                        int tokens, cudaStream_t st) {
    if (plan.stripes && tokens >= 1 && tokens <= VMAX_DEEP) {
        switch (tokens) {
        case 1: return launch_expert<1>(plan, jobs, st);
        case 2: return launch_expert<2>(plan, jobs, st);
        case 3: return launch_expert<3>(plan, jobs, st);
        case 4: return launch_expert<4>(plan, jobs, st);
        default:
            if (plan.v3) {
                if (tokens <= 8) return launch_expert_deep<8>(plan, jobs, tokens, st);
                return launch_expert_deep<VMAX_DEEP>(plan, jobs, tokens, st);
            }
            break;
        }
    }
    // 有 plan 时 T=1..4（及深验证 v3）的共享专家 Q8_0 在专家 kernel 里用旧算术（dp_q8_0 / dp_q8_0_deep），
    // 回退到 gemv2 的 T 也必须用旧算术才与之逐位一致；无 plan 时所有 T 都走 gemv2，用统一算术。
    if (n_jobs > 0) launch_gemv2({}, jobs, n_jobs, blocks, tokens, st, plan.stripes ? 0 : (gemv2_mma_mode() ? 1 : 0));
}

void gemv2_quantize(const float* x, Q8_1Block* qx, int in, int tokens, cudaStream_t st) {
    if (in <= 0 || in % 32 || tokens <= 0 || tokens > VMAX_DEEP) return;
    const int blocks = in / 32;
    const dim3 grid((blocks + GEMV_WARPS - 1) / GEMV_WARPS, tokens);
    q4d_launch(k_quantize_q8_1, grid, 32 * GEMV_WARPS, 0, st, x, qx, blocks);
}

int gemv2_mma_mode() {
    static const int m = [] { const char* e = std::getenv("Q4D_MMA"); return e ? std::atoi(e) : 1; }();
    return m;
}

int gemv2_mma_blocks(const Gemv2Args& j) {
    if (!gemv2_mma_ok(j)) return gemv2_blocks(j);
    const int rows = j.a.nrows < 0 ? j.a.w.out - j.a.r0 : j.a.nrows;
    return rows > 0 ? (rows + 15) / 16 : 0;
}

int gemv2_blocks(const Gemv2Args& j) {
    const GemvArgs& a = j.a;
    const int rows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int rpb = GEMV_WARPS / gemv2_wpr(a.w.type, a.w.in) * gemv2_rpw(a.w.type, a.w.in);
    return rows > 0 ? (rows + rpb - 1) / rpb : 0;
}

void gemv2(const Gemv2Args& j, int tokens, cudaStream_t st) {
    const int mode = gemv2_mma_mode();
    if (mode == 1 && tokens >= gemv2_mma_min_t() && tokens <= VMAX_DEEP && gemv2_mma_ok(j))
        return launch_gemv2_mma(j, nullptr, 0, gemv2_mma_blocks(j), tokens, st);
    launch_gemv2(j, nullptr, 0, gemv2_blocks(j), tokens, st, mode ? 1 : 0);
}

void gemv2_batch(const Gemv2Args* d_jobs, int n_jobs, int total_blocks, int tokens, cudaStream_t st, int mma_total) {
    if (n_jobs <= 0) return;
    const int mode = gemv2_mma_mode();
    if (mode == 1 && mma_total > 0 && tokens >= gemv2_mma_min_t() && tokens <= VMAX_DEEP)
        return launch_gemv2_mma({}, d_jobs, n_jobs, mma_total, tokens, st);
    launch_gemv2({}, d_jobs, n_jobs, total_blocks, tokens, st, mode ? 1 : 0);
}

}  // namespace q4d
