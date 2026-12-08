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
    default: return launch_hc_split<1, true>(a, P, st, x_stride, p_stride, rows);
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
template <int T>
__global__ void __launch_bounds__(32 * GEMV_WARPS, Q4D_GEMV2_MINB) k_gemv2(const __grid_constant__ Gemv2Args single,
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
#pragma unroll
        for (int t = 0; t < T; ++t) {
            sum[t] = warp_sum(sum[t]);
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

// 一个 CTA 只解一次路由，随后在同一矩阵上流水处理连续的整行。
__device__ __forceinline__ unsigned sm_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void expert_copy(void* dst, const void* src, int bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sm_addr(dst)), "l"(src), "r"(bytes), "r"(sm_addr(bar)) : "memory");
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

template <int T, bool DOWN, bool SHARED, int KT, bool V3 = false>
__device__ __forceinline__ void expert_stripe(const Gemv2Args& j, int stripe, int stripes,
                                            uint8_t* buf, uint64_t* bar, float red[][8], int mat_override = -2) {
    constexpr int NX = DOWN ? 16 : 64;
    constexpr int ROWS = DOWN ? 2048 : 512;
    constexpr int WPR = SHARED && !DOWN ? 2 : 1;
    constexpr int RB = SHARED ? NX * 34 : expert_rb(DOWN, KT);
    constexpr int TILE = SHARED ? 8 / WPR : (DOWN ? 16 : 8);
    constexpr int BYTES = TILE * RB;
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
    auto* x = reinterpret_cast<Q8_1Block*>(buf + 2 * BYTES);
    auto* packed = reinterpret_cast<ExpertUpX*>(buf + 2 * BYTES);
    ExpertLaneX cache[2][T];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // 融合 swiglu：在 smem 里直接生成 q8_1 输入（与 k_swiglu + quant_warp_q8_1 逐位相同），不再从全局搬 qx
    const bool fused = DOWN && j.sg;
    if (DOWN && fused) {
        for (int idx = warp; idx < T * NX; idx += 8) {
            const int t = idx / NX, b = idx % NX;
            const int i = t * (NX * 32) + b * 32 + lane;
            const float v = fu_silu(j.sg[i]) * j.su[i];
            fu_quant_warp_q8_1(v, &x[t * NX + b]);
        }
        __syncthreads();
    }
    // 先投两笔权重搬运；第一阶段同时等 qx。后续复用同一槽前所有读者都已离开。
    for (int i = 0; i <= count; ++i) {
        const int s = i & 1;
        if (i < count && threadIdx.x == 0) {
            const int xb = (!PACK_UP && i == 0 && !fused) ? T * NX * sizeof(Q8_1Block) : 0;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(sm_addr(bar + s)), "r"(BYTES + xb) : "memory");
            expert_copy(buf + s * BYTES, src + i * BYTES, BYTES, bar + s);
            if (xb) expert_copy(x, j.qx, xb, bar + s);
        }
        if constexpr (PACK_UP) { // Pack activations while the first weight tile is in flight.
            if (i == 0) {
                expert_pack_up<T>(j.qx, packed, warp, lane, nh, rmap);
                __syncthreads();
            }
        }
        // i=1 时开始消费 tile 0，使下一笔搬运和当前计算重叠。
        const int tile = i - 1;
        if (tile < 0) continue;
        const int slot = tile & 1;
        asm volatile("{ .reg .pred p; Lwait: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                     " @!p bra Lwait; }" :: "r"(sm_addr(bar + slot)), "r"((tile / 2) & 1) : "memory");
        if constexpr (CACHE_DOWN) {
            if (tile == 0) expert_cache_down<T, KT>(x, lane, cache, rmap);
        }
#pragma unroll 1
        for (int base = 0; base < TILE; base += 8 / WPR) {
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
                    if (lane == 0) red[t][warp] = sum[t];
                }
            }
            if constexpr (WPR == 2) __syncthreads();
            if (lane == 0 && warp % WPR == 0) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (t >= nh) break;
                    const int tr = rmap[t];   // 压缩下标 -> 原行号
                    float v = sum[t];
                    if constexpr (WPR == 2) v += red[t][warp + 1];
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

// Q5_K down keeps 12 activation registers per token live across tile iterations.
template <int T, bool DOWN, int KT, bool V3 = false>
__global__ void __launch_bounds__(256, (V3 && DOWN && KT == 5 && T == 4) ? 3 : 4)
k_expert_gemv(ExpertGemvPlan p, const Gemv2Args* jobs) {
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[2];
    __shared__ float red[T][8];
    const int kblocks = p.routed * p.stripes, dense_stripes = 2 * p.stripes;
    const int block = blockIdx.x;
    const bool routed = block < kblocks;
    const int job = routed ? block / p.stripes : p.routed + (block - kblocks) / dense_stripes;
    const Gemv2Args& j = jobs[job];
    if (threadIdx.x < 2) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(bar + threadIdx.x)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // P3b：共享专家的权重不依赖路由结果 -> 在等上游之前把本块条带预取进 L2（只发请求，不占资源）
    static constexpr bool kPrefetchShared = true;
    if (kPrefetchShared && !DOWN && T == 1 && !routed && job < p.routed + p.shared && p.pf_shared) {   // 实测只对 T=1 gate/up 有利（11.9 → 11.3 µs/层），T≥2 与 down 略慢
        constexpr int NXs = DOWN ? 16 : 64, ROWSs = DOWN ? 2048 : 512, WPRs = !DOWN ? 2 : 1, TILEs = 8 / WPRs;
        constexpr int BYTESs = TILEs * NXs * 34;
        const int stripe = (block - kblocks) % dense_stripes;
        const int first = stripe * (ROWSs / TILEs) / dense_stripes, count = (stripe + 1) * (ROWSs / TILEs) / dense_stripes - first;
        const char* src = (const char*) (j.a.w.p + (size_t) j.a.mat * j.a.w.mat_bytes) + (size_t) first * BYTESs;
        for (int o = threadIdx.x * 128; o < count * BYTESs; o += 256 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(src + o));
    }
    pdl_sync();
    if constexpr (!DOWN && T == 1) {
        if (p.rl && routed) {   // 融合路由：每个路由 CTA 自算 top-8；块 0 写回供 down / combine 用
            __shared__ int sid[8]; __shared__ float sw[8];
            fu_router(p.rl, sid, sw);
            if (block == 0 && threadIdx.x < TOPK) { p.ids_out[threadIdx.x] = sid[threadIdx.x]; p.rw_out[threadIdx.x] = sw[threadIdx.x]; }
            expert_stripe<T, DOWN, false, KT>(j, block % p.stripes, p.stripes, buf, bar, red, sid[j.a.mat_slot]);
            return;
        }
    }
    if (routed) {
        expert_stripe<T, DOWN, false, KT, V3>(j, block % p.stripes, p.stripes, buf, bar, red);
    } else if (job < p.routed + p.shared) {
        expert_stripe<T, DOWN, true, KT>(j, (block - kblocks) % dense_stripes, dense_stripes, buf, bar, red);
    } else {
        // gate_inp_sh：沿用两个 warp 的 FP32 点积和归约。
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp < 2) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = row_dot_float(j.a.w.p, WType::F32, 2048, j.a.x + t * 2048, lane, warp, 2);
                v = warp_sum(v);
                if (!lane) red[t][warp] = v;
            }
        }
        __syncthreads();
        if (!threadIdx.x) {
#pragma unroll
            for (int t = 0; t < T; ++t) j.a.y[t * (j.y_stride ? j.y_stride : 1)] = red[t][0] + red[t][1];
        }
    }
}

// ---- P3b：多级持久化搬运流水线（Q4D_EXPERT_PIPE=0 回退到 k_expert_gemv）----
// 固定 2 * sms 个 CTA（每 SM 2 块，每线程 128 寄存器、smem ≤ 48.5 KB/块），按 SM 优先均分活跃 tile：
// 1. 压缩活跃路由槽，跳过 skip_neg 空槽，消除空 CTA 与尾波；
// 2. 跨专家 / gate+up / 共享专家连续 3–4 级 TMA 流水，预填满所有槽；
// 3. mbarrier.try_wait 带休眠提示，消除 MIO 队列自旋；
// 4. 逐位保留每 lane 的点积公式、超块累加顺序、warp_sum 蝶形顺序、WPR=2 合并与 y_scale 乘法。

__device__ __forceinline__ void expert_mbar_wait(uint64_t* bar, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n"
        "Lwait:\n"
        " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, %2;\n"
        " @!p bra Lwait;\n}\n"
        :: "r"(sm_addr(bar)), "r"(parity), "r"(0x989680u) : "memory");
}

__device__ __forceinline__ void expert_pipe_compact(const Gemv2Args* jobs, int routed,
                                                    int16_t* s_job, int32_t* s_mat, int& s_nact) {
    if (threadIdx.x < 32) {
        int pos = 0;
        for (int base = 0; base < routed; base += 32) {
            const int idx = base + (int) threadIdx.x;
            int m = -1;
            bool active = false;
            if (idx < routed) {
                const Gemv2Args& jr = jobs[idx];
                m = jr.a.mat_ids ? jr.a.mat_ids[jr.a.mat_slot] : jr.a.mat;
                active = !(jr.skip_neg && m < 0);
            }
            const unsigned mask = __ballot_sync(FULL_WARP, active);
            if (active) {
                const int dst = pos + __popc(mask & ((1u << threadIdx.x) - 1u));
                s_job[dst] = (int16_t) idx;
                s_mat[dst] = m;
            }
            pos += __popc(mask);
        }
        if (threadIdx.x == 0) s_nact = pos;
    }
    __syncthreads();
}

__device__ __forceinline__ void expert_pipe_sm_range(int total_tiles, int sms, int& t0, int& t1) {
    const int sm = (int) blockIdx.x % sms;
    const int k = (int) blockIdx.x / sms;
    const int sm0 = sm * total_tiles / sms;
    const int sm1 = (sm + 1) * total_tiles / sms;
    const int sm_cnt = sm1 - sm0;
    t0 = sm0 + k * sm_cnt / 2;
    t1 = sm0 + (k + 1) * sm_cnt / 2;
}

template <int T>
__device__ __forceinline__ void expert_pipe_umap_hits(const int32_t* umap, int mat_slot, int lane,
                                                      int& nh, int (&rmap)[T]) {
    const unsigned hit = __ballot_sync(FULL_WARP, lane < T * 8 && umap[lane < T * 8 ? lane : 0] == mat_slot);
    unsigned rm = 0;
#pragma unroll
    for (int t = 0; t < T; ++t) rm |= (((hit >> (8 * t)) & 0xffu) != 0u) << t;
    nh = __popc(rm);
#pragma unroll
    for (int t = 0; t < T; ++t) rmap[t] = t < nh ? (int) __fns(rm, 0, t + 1) : t;
}

template <int TILES_R, int TILES_S, int BYTES_R, int BYTES_S, int SLOT_BYTES>
__device__ __forceinline__ void expert_pipe_issue(int g, int slot, int routed_tiles, int routed_jobs,
                                                  const int16_t* s_job, const int32_t* s_mat,
                                                  const Gemv2Args* jobs, uint8_t* buf, uint64_t* bar) {
    const bool sh = g >= routed_tiles;
    int job_idx, mat, tile_in_job;
    if (!sh) {
        const int ai = g / TILES_R;
        tile_in_job = g & (TILES_R - 1);
        job_idx = (int) s_job[ai];
        mat = s_mat[ai];
    } else {
        const int sg = g - routed_tiles;
        const int si = sg / TILES_S;
        tile_in_job = sg & (TILES_S - 1);
        job_idx = routed_jobs + si;
        mat = jobs[job_idx].a.mat;
    }
    const WView& w = jobs[job_idx].a.w;
    const int bytes = sh ? BYTES_S : BYTES_R;
    const uint8_t* src = w.p + (size_t) mat * w.mat_bytes + (size_t) tile_in_job * bytes;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(sm_addr(bar + slot)), "r"(bytes) : "memory");
    expert_copy(buf + (size_t) slot * SLOT_BYTES, src, bytes, bar + slot);
}

template <int T>
__device__ __forceinline__ void expert_pack_up_all(const Q8_1Block* src, ExpertUpX* dst, int warp, int lane) {
    const int group = lane / 8, word = lane & 7;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const Q8_1Block* x = src + t * 64 + warp * 8;
        ExpertUpX& a = dst[t * 8 + warp];
        a.q[lane] = make_int2(x[2 * group].qs[word], x[2 * group + 1].qs[word]);
        if (lane < 4) {
            const Q8_1Block* pair = x + 2 * lane;
            a.ds[lane] = make_float4(pair[0].d, pair[1].d, pair[0].s, pair[1].s);
        }
    }
}

template <int T, int KT>
__device__ __forceinline__ void dp_q45_accum(const uint4& hdr, uint32_t q, uint32_t h,
                                             int group, unsigned pair_sel,
                                             const ExpertLaneX (&a)[T], float (&sum)[T], int nh) {
    constexpr uint32_t LO4 = 0x0f0f0f0fu;
    const uint32_t low = __byte_perm(hdr.y, hdr.z, pair_sel);
    const uint32_t high = __byte_perm(hdr.w, hdr.w, pair_sel);
    const uint32_t upper = ((low >> 2) & 0x30303030u)
                         | (high & 0x00000f0fu) | ((high >> 4) & 0x0f0f0000u);
    const uint32_t sm = group < 2 ? low & 0x3f3f3f3fu : upper;
    const int s0 = sm & 255, s1 = (sm >> 8) & 255;
    const int m0 = (sm >> 16) & 255, m1 = sm >> 24;
    const float d = h2f((uint16_t) hdr.x);
    const float dm = h2f((uint16_t) (hdr.x >> 16)) * 0.125f;
    uint32_t q0 = q & LO4, q1 = (q >> 4) & LO4;
    if constexpr (KT == 5) {
        const uint32_t hi = (h >> (2 * group)) << 4;
        q0 |= hi & 0x10101010u;
        q1 |= (hi >> 1) & 0x10101010u;
    }
    const int w0 = (int) q0, w1 = (int) q1;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        const int i0 = s0 * __dp4a(w0, a[t].q.x, 0);
        const int i1 = s1 * __dp4a(w1, a[t].q.y, 0);
        const float dot = __fmaf_rn(a[t].ds.y, (float) i1, a[t].ds.x * i0);
        const float mins = __fmaf_rn(a[t].ds.w, (float) m1, a[t].ds.z * m0);
        sum[t] += __fmaf_rn(-dm, mins, d * dot);
    }
}

template <int T>
__device__ __forceinline__ void dp_q6_accum(uint32_t ql, uint32_t qh, int s0, int s1, uint16_t dh,
                                            const ExpertLaneX (&a)[T], float (&sum)[T], int nh) {
    constexpr uint32_t LO4 = 0x0f0f0f0fu;
    const uint32_t q0 = (ql & LO4) | ((qh << 4) & 0x30303030u);
    const uint32_t q1 = ((ql >> 4) & LO4) | (qh & 0x30303030u);
    const int w0 = (int) (((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    const int w1 = (int) (((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    const float d = h2f(dh);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nh) break;
        const int i0 = s0 * __dp4a(w0, a[t].q.x, 0);
        const int i1 = s1 * __dp4a(w1, a[t].q.y, 0);
        const float dot = __fmaf_rn(a[t].ds.y, (float) i1, a[t].ds.x * i0);
        sum[t] = __fmaf_rn(d, dot, sum[t]);
    }
}

template <int KT>
__device__ __forceinline__ float dp_expert_up_t1(const uint8_t* row, int lane, const ExpertLaneX (&act)[8]) {
    constexpr int BLOCK_BYTES = KT == 5 ? 176 : 144;
    const int word = lane & 7, group = lane / 8;
    const unsigned pair_sel = 0x5410 + 0x2222 * (group & 1);
    float sum[1] = {0.f};
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = row + b * BLOCK_BYTES;
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        const uint32_t q = reinterpret_cast<const uint32_t*>(blk + (KT == 5 ? 48 : 16))[lane];
        uint32_t h = 0;
        if constexpr (KT == 5) h = reinterpret_cast<const uint32_t*>(blk + 16)[word];
        const ExpertLaneX a[1] = {act[b]};
        dp_q45_accum<1, KT>(hdr, q, h, group, pair_sel, a, sum, 1);
    }
    return sum[0];
}

template <int T, int KT>
__device__ __forceinline__ void dp_expert_up_x1(const uint8_t* row, const ExpertUpX* packed, int lane,
                                                float (&sum)[T], int nh, const int (&rmap)[T]) {
    constexpr int BLOCK_BYTES = KT == 5 ? 176 : 144;
    const int word = lane & 7, group = lane / 8;
    const unsigned pair_sel = 0x5410 + 0x2222 * (group & 1);
#pragma unroll 2
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = row + b * BLOCK_BYTES;
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        const uint32_t q = reinterpret_cast<const uint32_t*>(blk + (KT == 5 ? 48 : 16))[lane];
        uint32_t h = 0;
        if constexpr (KT == 5) h = reinterpret_cast<const uint32_t*>(blk + 16)[word];
        ExpertLaneX a[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < nh) {
                const ExpertUpX& x = packed[rmap[t] * 8 + b];
                a[t].q = x.q[lane];
                a[t].ds = x.ds[group];
            }
        }
        dp_q45_accum<T, KT>(hdr, q, h, group, pair_sel, a, sum, nh);
    }
}

template <int T, int KT>
__device__ __forceinline__ void dp_expert_up_x2(const uint8_t* row0, const uint8_t* row1,
                                                const ExpertUpX* packed, int lane,
                                                float (&sum0)[T], float (&sum1)[T],
                                                int nh, const int (&rmap)[T]) {
    constexpr int BLOCK_BYTES = KT == 5 ? 176 : 144;
    const int word = lane & 7, group = lane / 8;
    const unsigned pair_sel = 0x5410 + 0x2222 * (group & 1);
#pragma unroll 2
    for (int b = 0; b < 8; ++b) {
        ExpertLaneX a[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < nh) {
                const ExpertUpX& x = packed[rmap[t] * 8 + b];
                a[t].q = x.q[lane];
                a[t].ds = x.ds[group];
            }
        }
        const uint8_t* blk0 = row0 + b * BLOCK_BYTES;
        const uint8_t* blk1 = row1 + b * BLOCK_BYTES;
        const uint4 hdr0 = *reinterpret_cast<const uint4*>(blk0);
        const uint32_t q0 = reinterpret_cast<const uint32_t*>(blk0 + (KT == 5 ? 48 : 16))[lane];
        uint32_t h0 = 0;
        if constexpr (KT == 5) h0 = reinterpret_cast<const uint32_t*>(blk0 + 16)[word];
        const uint4 hdr1 = *reinterpret_cast<const uint4*>(blk1);
        const uint32_t q1 = reinterpret_cast<const uint32_t*>(blk1 + (KT == 5 ? 48 : 16))[lane];
        uint32_t h1 = 0;
        if constexpr (KT == 5) h1 = reinterpret_cast<const uint32_t*>(blk1 + 16)[word];
        dp_q45_accum<T, KT>(hdr0, q0, h0, group, pair_sel, a, sum0, nh);
        dp_q45_accum<T, KT>(hdr1, q1, h1, group, pair_sel, a, sum1, nh);
    }
}

template <int T>
__device__ __forceinline__ void dp_up_shared_q8(const uint8_t* row, const ExpertUpX* packed,
                                                int lane, int part, float (&sum)[T]) {
    const int grp = 2 * part + ((lane >> 4) & 1);
    const int odd = (lane >> 3) & 1;
    const int w = lane & 7;
    const int q_idx = grp * 16 + 2 * w + odd;
    const int b_base = 4 * part + (lane >> 3);
#pragma unroll 2
    for (int sb = 0; sb < 8; ++sb) {
        const uint8_t* blk = row + (sb * 8 + b_base) * 34;
        const float d = h2f(*reinterpret_cast<const uint16_t*>(blk));
        const int wq = (int) load_word_u16(blk + 2 + 4 * w);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const ExpertUpX& ax = packed[t * 8 + sb];
            const int xq = reinterpret_cast<const int*>(ax.q)[q_idx];
            const float xd = reinterpret_cast<const float*>(&ax.ds[grp])[odd];
            sum[t] = __fmaf_rn(d * xd, (float) __dp4a(wq, xq, 0), sum[t]);
        }
    }
}

template <int T, int KT>
__device__ __forceinline__ void dp_expert_down(const uint8_t* row, int lane,
                                               const ExpertLaneX (&cache)[2][T],
                                               float (&sum)[T], int nh) {
    const int word = lane & 7, group = lane / 8;
    if constexpr (KT == 6) {
        const int half = lane / 16, pair = group & 1;
        const int scale = 8 * half + 2 * pair + word / 4;
        const uint8_t* blk0 = row;
        const uint8_t* blk1 = row + 210;
        const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(blk0 + 4 * lane);
        const uint32_t qh0 = (*reinterpret_cast<const uint32_t*>(blk0 + 128 + half * 32 + 4 * word)) >> (2 * pair);
        const int s0_0 = reinterpret_cast<const int8_t*>(blk0 + 192)[scale];
        const int s1_0 = reinterpret_cast<const int8_t*>(blk0 + 192)[scale + 4];
        const uint16_t dh0 = *reinterpret_cast<const uint16_t*>(blk0 + 208);

        const uint32_t ql1 = load_word_u16(blk1 + 4 * lane);
        const uint32_t qh1 = load_word_u16(blk1 + 128 + half * 32 + 4 * word) >> (2 * pair);
        const int s0_1 = reinterpret_cast<const int8_t*>(blk1 + 192)[scale];
        const int s1_1 = reinterpret_cast<const int8_t*>(blk1 + 192)[scale + 4];
        const uint16_t dh1 = *reinterpret_cast<const uint16_t*>(blk1 + 208);

        dp_q6_accum<T>(ql0, qh0, s0_0, s1_0, dh0, cache[0], sum, nh);
        dp_q6_accum<T>(ql1, qh1, s0_1, s1_1, dh1, cache[1], sum, nh);
    } else {
        const unsigned pair_sel = 0x5410 + 0x2222 * (group & 1);
        const uint8_t* blk0 = row;
        const uint8_t* blk1 = row + 176;
        const uint4 hdr0 = *reinterpret_cast<const uint4*>(blk0);
        const uint32_t q0 = reinterpret_cast<const uint32_t*>(blk0 + 48)[lane];
        const uint32_t h0 = reinterpret_cast<const uint32_t*>(blk0 + 16)[word];
        const uint4 hdr1 = *reinterpret_cast<const uint4*>(blk1);
        const uint32_t q1 = reinterpret_cast<const uint32_t*>(blk1 + 48)[lane];
        const uint32_t h1 = reinterpret_cast<const uint32_t*>(blk1 + 16)[word];

        dp_q45_accum<T, 5>(hdr0, q0, h0, group, pair_sel, cache[0], sum, nh);
        dp_q45_accum<T, 5>(hdr1, q1, h1, group, pair_sel, cache[1], sum, nh);
    }
}

template <int T>
__device__ __forceinline__ void dp_down_shared_q8(const uint8_t* row, int lane,
                                                  const ExpertLaneX (&cache)[2][T], float (&sum)[T]) {
    const int b0 = lane >> 3, w = lane & 7;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const uint8_t* blk0 = row + (8 * b + b0) * 34;
        const uint8_t* blk1 = row + (8 * b + 4 + b0) * 34;
        const float d0 = h2f(*reinterpret_cast<const uint16_t*>(blk0));
        const int w0 = (int) load_word_u16(blk0 + 2 + 4 * w);
        const float d1 = h2f(*reinterpret_cast<const uint16_t*>(blk1));
        const int w1 = (int) load_word_u16(blk1 + 2 + 4 * w);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            sum[t] = __fmaf_rn(d0 * cache[b][t].ds.x, (float) __dp4a(w0, cache[b][t].q.x, 0), sum[t]);
            sum[t] = __fmaf_rn(d1 * cache[b][t].ds.y, (float) __dp4a(w1, cache[b][t].q.y, 0), sum[t]);
        }
    }
}

template <int T, int KT>
__global__ void __launch_bounds__(256, 2)
k_expert_pipe_up(ExpertGemvPlan p, const Gemv2Args* jobs) {
    constexpr int STAGES = (KT == 5 && T > 1) ? 3 : 4;
    constexpr int TILE_R = 8, TILES_R = 512 / TILE_R;
    constexpr int RB_R = expert_rb(false, KT), BYTES_R = TILE_R * RB_R;
    constexpr int TILE_S = 4, TILES_S = 512 / TILE_S;
    constexpr int RB_S = 64 * 34, BYTES_S = TILE_S * RB_S;
    constexpr int SLOT_BYTES = BYTES_R;
    static_assert(BYTES_S <= SLOT_BYTES && (SLOT_BYTES % 16) == 0 && (BYTES_S % 16) == 0);

    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[STAGES];
    __shared__ float red[2][T][8];
    __shared__ int16_t s_job[96];
    __shared__ int32_t s_mat[96];
    __shared__ int s_nact;

    if (threadIdx.x < STAGES) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(bar + threadIdx.x)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    // T=1 静态共享专家权重在 pdl_sync 前预取进 L2（只由实际消费这些 tile 的 CTA 发起）
    if constexpr (T == 1) {
        if (p.pf_shared && p.shared > 0) {
            const int est_routed = p.routed * TILES_R;
            const int est_total = est_routed + p.shared * TILES_S;
            int pt0, pt1;
            expert_pipe_sm_range(est_total, p.sms, pt0, pt1);
            const int s0 = pt0 > est_routed ? pt0 : est_routed;
            for (int g = s0; g < pt1; ++g) {
                const int sg = g - est_routed;
                const int si = sg / TILES_S;
                const int tile = sg & (TILES_S - 1);
                const Gemv2Args& js = jobs[p.routed + si];
                const char* src = (const char*) (js.a.w.p + (size_t) js.a.mat * js.a.w.mat_bytes)
                                + (size_t) tile * BYTES_S;
                for (int o = (int) threadIdx.x * 128; o < BYTES_S; o += 256 * 128) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(src + o));
                }
            }
        }
    }

    pdl_sync();
    expert_pipe_compact(jobs, p.routed, s_job, s_mat, s_nact);

    const int nact = s_nact;
    const int routed_tiles = nact * TILES_R;
    const int total_tiles = routed_tiles + p.shared * TILES_S;
    int t0, t1;
    expert_pipe_sm_range(total_tiles, p.sms, t0, t1);
    const int count = t1 - t0;

    const int prefill = count < STAGES ? count : STAGES;
    if (threadIdx.x == 0) {
        for (int i = 0; i < prefill; ++i) {
            expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                t0 + i, i, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
        }
    }

    const int warp = (int) threadIdx.x / 32, lane = (int) threadIdx.x % 32;
    auto* packed = reinterpret_cast<ExpertUpX*>(buf + (size_t) STAGES * SLOT_BYTES);
    const Q8_1Block* qx_base = jobs[0].qx;

    if constexpr (T == 1) {
        ExpertLaneX act[8];
        if (count > 0 && t0 < routed_tiles) {
            const int group = lane / 8, word = lane & 7;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const Q8_1Block* a = qx_base + b * 8 + 2 * group;
                act[b].q = make_int2(a[0].qs[word], a[1].qs[word]);
                act[b].ds = make_float4(a[0].d, a[1].d, a[0].s, a[1].s);
            }
        }
        if (count > 0 && t1 > routed_tiles) {
            expert_pack_up_all<1>(qx_base, packed, warp, lane);
            __syncthreads();
        }
        for (int i = 0; i < count; ++i) {
            const int g = t0 + i;
            const int slot = i % STAGES;
            expert_mbar_wait(bar + slot, (unsigned) ((i / STAGES) & 1));
            const uint8_t* tile_ptr = buf + (size_t) slot * SLOT_BYTES;
            if (g < routed_tiles) {
                const int job_idx = (int) s_job[g / TILES_R];
                const int tile_in_job = g & (TILES_R - 1);
                const Gemv2Args& j = jobs[job_idx];
                const uint8_t* row = tile_ptr + warp * RB_R;
                float v = warp_sum(dp_expert_up_t1<KT>(row, lane, act));
                if (lane == 0) {
                    if (j.a.y_scale) v = __fmul_rn(v, j.a.y_scale[j.a.y_scale_idx]);
                    j.a.y[tile_in_job * TILE_R + warp] = v;
                }
                if (i + STAGES < count) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                            t0 + i + STAGES, slot, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                    }
                }
            } else {
                const int sg = g - routed_tiles;
                const int job_idx = p.routed + sg / TILES_S;
                const int tile_in_job = sg & (TILES_S - 1);
                const Gemv2Args& j = jobs[job_idx];
                const int r = warp >> 1, part = warp & 1;
                const uint8_t* row = tile_ptr + r * RB_S;
                float sum[1] = {};
                dp_up_shared_q8<1>(row, packed, lane, part, sum);
                sum[0] = warp_sum(sum[0]);
                const int rb = i & 1;
                if (lane == 0) red[rb][0][warp] = sum[0];
                if (i + STAGES < count) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                if (i + STAGES < count && threadIdx.x == 0) {
                    expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                        t0 + i + STAGES, slot, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                }
                if (lane == 0 && part == 0) {
                    float v = sum[0] + red[rb][0][warp + 1];
                    if (j.a.y_scale) v = __fmul_rn(v, j.a.y_scale[j.a.y_scale_idx]);
                    j.a.y[tile_in_job * TILE_S + r] = v;
                }
            }
        }
    } else {
        if (count > 0) {
            expert_pack_up_all<T>(qx_base, packed, warp, lane);
            __syncthreads();
        }
        int nh = T, rmap[T];
#pragma unroll
        for (int t = 0; t < T; ++t) rmap[t] = t;
        int cur_umap_slot = -1;

        for (int i = 0; i < count;) {
            const int g0 = t0 + i;
            if (g0 < routed_tiles) {
                const int job0 = (int) s_job[g0 / TILES_R];
                const Gemv2Args& j0 = jobs[job0];
                if (j0.umap) {
                    if (j0.a.mat_slot != cur_umap_slot) {
                        expert_pipe_umap_hits<T>(j0.umap, j0.a.mat_slot, lane, nh, rmap);
                        cur_umap_slot = j0.a.mat_slot;
                    }
                } else if (cur_umap_slot != -2) {
                    nh = T;
#pragma unroll
                    for (int t = 0; t < T; ++t) rmap[t] = t;
                    cur_umap_slot = -2;
                }

                bool pair = false;
                int job1 = job0;
                if constexpr (STAGES >= 4) {
                    if (i + 1 < count && g0 + 1 < routed_tiles) {
                        job1 = (int) s_job[(g0 + 1) / TILES_R];
                        const Gemv2Args& j1_chk = jobs[job1];
                        pair = (j0.umap == nullptr && j1_chk.umap == nullptr)
                            || (j0.umap == j1_chk.umap && j0.a.mat_slot == j1_chk.a.mat_slot);
                    }
                }

                if (pair) {
                    const int s0 = i % STAGES, s1 = (i + 1) % STAGES;
                    expert_mbar_wait(bar + s0, (unsigned) ((i / STAGES) & 1));
                    expert_mbar_wait(bar + s1, (unsigned) (((i + 1) / STAGES) & 1));
                    if (nh > 0) {
                        const uint8_t* row0 = buf + (size_t) s0 * SLOT_BYTES + warp * RB_R;
                        const uint8_t* row1 = buf + (size_t) s1 * SLOT_BYTES + warp * RB_R;
                        float sum0[T] = {}, sum1[T] = {};
                        dp_expert_up_x2<T, KT>(row0, row1, packed, lane, sum0, sum1, nh, rmap);
                        const Gemv2Args& j1 = jobs[job1];
                        const int tile0 = g0 & (TILES_R - 1);
                        const int tile1 = (g0 + 1) & (TILES_R - 1);
                        const size_t stride0 = j0.y_stride ? j0.y_stride : 512;
                        const size_t stride1 = j1.y_stride ? j1.y_stride : 512;
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            if (t >= nh) break;
                            float v0 = warp_sum(sum0[t]);
                            float v1 = warp_sum(sum1[t]);
                            if (lane == 0) {
                                const int tr = rmap[t];
                                if (j0.a.y_scale) v0 = __fmul_rn(v0, j0.a.y_scale[tr * j0.y_scale_stride + j0.a.y_scale_idx]);
                                if (j1.a.y_scale) v1 = __fmul_rn(v1, j1.a.y_scale[tr * j1.y_scale_stride + j1.a.y_scale_idx]);
                                j0.a.y[tr * stride0 + tile0 * TILE_R + warp] = v0;
                                j1.a.y[tr * stride1 + tile1 * TILE_R + warp] = v1;
                            }
                        }
                    }
                    if (i + STAGES < count) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncthreads();
                        if (threadIdx.x == 0) {
                            expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                                t0 + i + STAGES, s0, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                            if (i + 1 + STAGES < count) {
                                expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                                    t0 + i + 1 + STAGES, s1, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                            }
                        }
                    }
                    i += 2;
                } else {
                    const int s0 = i % STAGES;
                    expert_mbar_wait(bar + s0, (unsigned) ((i / STAGES) & 1));
                    if (nh > 0) {
                        const uint8_t* row0 = buf + (size_t) s0 * SLOT_BYTES + warp * RB_R;
                        float sum0[T] = {};
                        dp_expert_up_x1<T, KT>(row0, packed, lane, sum0, nh, rmap);
                        const int tile0 = g0 & (TILES_R - 1);
                        const size_t stride0 = j0.y_stride ? j0.y_stride : 512;
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            if (t >= nh) break;
                            float v0 = warp_sum(sum0[t]);
                            if (lane == 0) {
                                const int tr = rmap[t];
                                if (j0.a.y_scale) v0 = __fmul_rn(v0, j0.a.y_scale[tr * j0.y_scale_stride + j0.a.y_scale_idx]);
                                j0.a.y[tr * stride0 + tile0 * TILE_R + warp] = v0;
                            }
                        }
                    }
                    if (i + STAGES < count) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncthreads();
                        if (threadIdx.x == 0) {
                            expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                                t0 + i + STAGES, s0, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                        }
                    }
                    i += 1;
                }
            } else {
                const int s0 = i % STAGES;
                expert_mbar_wait(bar + s0, (unsigned) ((i / STAGES) & 1));
                const int sg = g0 - routed_tiles;
                const int job_idx = p.routed + sg / TILES_S;
                const int tile_in_job = sg & (TILES_S - 1);
                const Gemv2Args& j = jobs[job_idx];
                const int r = warp >> 1, part = warp & 1;
                const uint8_t* row = buf + (size_t) s0 * SLOT_BYTES + r * RB_S;
                float sum[T] = {};
                dp_up_shared_q8<T>(row, packed, lane, part, sum);
                const int rb = i & 1;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    sum[t] = warp_sum(sum[t]);
                    if (lane == 0) red[rb][t][warp] = sum[t];
                }
                if (i + STAGES < count) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                if (i + STAGES < count && threadIdx.x == 0) {
                    expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                        t0 + i + STAGES, s0, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                }
                if (lane == 0 && part == 0) {
                    const size_t stride = j.y_stride ? j.y_stride : 512;
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        float v = sum[t] + red[rb][t][warp + 1];
                        if (j.a.y_scale) v = __fmul_rn(v, j.a.y_scale[t * j.y_scale_stride + j.a.y_scale_idx]);
                        j.a.y[t * stride + tile_in_job * TILE_S + r] = v;
                    }
                }
                i += 1;
            }
        }
    }

    // gate_inp_sh（1 行 FP32，8 KB）：由 block 0（负载最轻的 CTA 之一）在末尾顺带算完
    if (p.scalar && blockIdx.x == 0) {
        __syncthreads();
        const Gemv2Args& js = jobs[p.routed + p.shared];
        if (warp < 2) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = row_dot_float(js.a.w.p, WType::F32, 2048, js.a.x + (size_t) t * 2048, lane, warp, 2);
                v = warp_sum(v);
                if (!lane) red[0][t][warp] = v;
            }
        }
        __syncthreads();
        if (!threadIdx.x) {
            const size_t stride = js.y_stride ? js.y_stride : 1;
#pragma unroll
            for (int t = 0; t < T; ++t) js.a.y[t * stride] = red[0][t][0] + red[0][t][1];
        }
    }
}

template <int T, int KT, bool FUSED>
__device__ __forceinline__ void expert_down_load_job(const Gemv2Args& j, bool is_shared, int warp, int lane,
                                                     bool had_prev, Q8_1Block* x_smem,
                                                     ExpertLaneX (&cache)[2][T], float (&ys)[T],
                                                     bool& has_scale, int& nh, int (&rmap)[T]) {
    nh = T;
#pragma unroll
    for (int t = 0; t < T; ++t) rmap[t] = t;
    if constexpr (T >= 2) {
        if (!is_shared && j.umap) {
            expert_pipe_umap_hits<T>(j.umap, j.a.mat_slot, lane, nh, rmap);
        }
    }
    has_scale = j.a.y_scale != nullptr;
    if (has_scale) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < nh) ys[t] = j.a.y_scale[rmap[t] * j.y_scale_stride + j.a.y_scale_idx];
        }
    }
    const Q8_1Block* x_src = j.qx;
    if constexpr (FUSED) {
        if (had_prev) __syncthreads();
        for (int idx = warp; idx < T * 16; idx += 8) {
            const int t = idx / 16, b = idx % 16;
            const int off = t * 512 + b * 32 + lane;
            const float v = fu_silu(j.sg[off]) * j.su[off];
            fu_quant_warp_q8_1(v, &x_smem[t * 16 + b]);
        }
        __syncthreads();
        x_src = x_smem;
    } else {
        (void) warp; (void) had_prev; (void) x_smem;
    }
    if (!is_shared) {
        constexpr int NEXT = KT == 6 ? 2 : 1;
        const int group = KT == 6 ? 4 * (lane / 16) + ((lane / 8) & 1) : 2 * (lane / 8);
        const int word = lane & 7;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= nh) break;
                const Q8_1Block* a = x_src + rmap[t] * 16 + b * 8 + group;
                cache[b][t].q = make_int2(a[0].qs[word], a[NEXT].qs[word]);
                if constexpr (KT == 6) {
                    cache[b][t].ds = make_float4(a[0].d, a[NEXT].d, 0.f, 0.f);
                } else {
                    cache[b][t].ds = make_float4(a[0].d, a[NEXT].d, a[0].s, a[NEXT].s);
                }
            }
        }
    } else {
        const int b0 = lane >> 3, word = lane & 7;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const Q8_1Block& a0 = x_src[t * 16 + (2 * b) * 4 + b0];
                const Q8_1Block& a1 = x_src[t * 16 + (2 * b + 1) * 4 + b0];
                cache[b][t].q = make_int2(a0.qs[word], a1.qs[word]);
                cache[b][t].ds = make_float4(a0.d, a1.d, 0.f, 0.f);
            }
        }
    }
}

template <int T, int KT, bool FUSED>
__global__ void __launch_bounds__(256, 2)
k_expert_pipe_down(ExpertGemvPlan p, const Gemv2Args* jobs) {
    constexpr int TILE_R = T == 1 ? 16 : 32, TILES_R = 2048 / TILE_R;
    constexpr int RB_R = expert_rb(true, KT), BYTES_R = TILE_R * RB_R;
    constexpr int TILE_S = T == 1 ? 8 : 16, TILES_S = 2048 / TILE_S;
    constexpr int RB_S = 16 * 34, BYTES_S = TILE_S * RB_S;
    constexpr int SLOT_BYTES = BYTES_R;
    constexpr int STAGES = T == 1 ? 4 : (KT == 5 ? 4 : 3);
    static_assert(BYTES_S <= SLOT_BYTES && (SLOT_BYTES % 16) == 0 && (BYTES_S % 16) == 0);

    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[STAGES];
    __shared__ int16_t s_job[96];
    __shared__ int32_t s_mat[96];
    __shared__ int s_nact;
    __shared__ float out_smem[T >= 2 ? 2 : 1][T][T >= 2 ? 32 : 1];

    if (threadIdx.x < STAGES) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm_addr(bar + threadIdx.x)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    pdl_sync();
    expert_pipe_compact(jobs, p.routed, s_job, s_mat, s_nact);

    const int nact = s_nact;
    const int routed_tiles = nact * TILES_R;
    const int total_tiles = routed_tiles + p.shared * TILES_S;
    int t0, t1;
    expert_pipe_sm_range(total_tiles, p.sms, t0, t1);
    const int count = t1 - t0;
    if (count <= 0) return;

    const int prefill = count < STAGES ? count : STAGES;
    if (threadIdx.x == 0) {
        for (int i = 0; i < prefill; ++i) {
            expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                t0 + i, i, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
        }
    }

    const int warp = (int) threadIdx.x / 32, lane = (int) threadIdx.x % 32;
    auto* x_smem = reinterpret_cast<Q8_1Block*>(buf + (size_t) STAGES * SLOT_BYTES);

    ExpertLaneX cache[2][T];
    float ys[T];
    int rmap[T];
    int nh = T;
    bool has_scale = false;
    int cur_job = -1;

    // 趁首批 TMA 权重在途，先载入首个 job 的激活（来自 L2 或融合 SwiGLU）与路由缩放因子
    {
        const bool sh0 = t0 >= routed_tiles;
        const int j0_idx = sh0 ? (p.routed + (t0 - routed_tiles) / TILES_S) : (int) s_job[t0 / TILES_R];
        expert_down_load_job<T, KT, FUSED>(jobs[j0_idx], sh0, warp, lane, false, x_smem, cache, ys, has_scale, nh, rmap);
        cur_job = j0_idx;
    }

    for (int i = 0; i < count; ++i) {
        const int g = t0 + i;
        const bool is_shared = g >= routed_tiles;
        const int job_idx = is_shared ? (p.routed + (g - routed_tiles) / TILES_S) : (int) s_job[g / TILES_R];
        const int tile_in_job = is_shared ? ((g - routed_tiles) & (TILES_S - 1)) : (g & (TILES_R - 1));
        if (job_idx != cur_job) {
            expert_down_load_job<T, KT, FUSED>(jobs[job_idx], is_shared, warp, lane, true, x_smem, cache, ys, has_scale, nh, rmap);
            cur_job = job_idx;
        }
        const int slot = i % STAGES;
        expert_mbar_wait(bar + slot, (unsigned) ((i / STAGES) & 1));

        const Gemv2Args& j = jobs[job_idx];
        const uint8_t* tile_ptr = buf + (size_t) slot * SLOT_BYTES;
        const size_t stride = j.y_stride ? j.y_stride : 2048;

        if (!is_shared) {
            const int row0 = tile_in_job * TILE_R;
            const int ob = i & 1;
            if (nh > 0) {
                constexpr int R = TILE_R / 8;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int r = rr * 8 + warp;
                    const uint8_t* row = tile_ptr + r * RB_R;
                    float sum[T] = {};
                    dp_expert_down<T, KT>(row, lane, cache, sum, nh);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        if (t >= nh) break;
                        float v = warp_sum(sum[t]);
                        if (lane == 0) {
                            if (has_scale) v = __fmul_rn(v, ys[t]);
                            if constexpr (T == 1) {
                                j.a.y[row0 + r] = v;
                            } else {
                                out_smem[ob][t][r] = v;
                            }
                        }
                    }
                }
            }
            if constexpr (T == 1) {
                if (i + STAGES < count) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                            t0 + i + STAGES, slot, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                    }
                }
            } else {
                if (i + STAGES < count) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                if (i + STAGES < count && threadIdx.x == 0) {
                    expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                        t0 + i + STAGES, slot, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                }
                if (warp < nh) {
                    const int tr = rmap[warp];
                    j.a.y[tr * stride + row0 + lane] = out_smem[ob][warp][lane];
                }
            }
        } else {
            const int row0 = tile_in_job * TILE_S;
            const int ob = i & 1;
            constexpr int R = TILE_S / 8;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const int r = rr * 8 + warp;
                const uint8_t* row = tile_ptr + r * RB_S;
                float sum[T] = {};
                dp_down_shared_q8<T>(row, lane, cache, sum);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float v = warp_sum(sum[t]);
                    if (lane == 0) {
                        if (has_scale) v = __fmul_rn(v, ys[t]);
                        if constexpr (T == 1) {
                            j.a.y[row0 + r] = v;
                        } else {
                            out_smem[ob][t][r] = v;
                        }
                    }
                }
            }
            if constexpr (T == 1) {
                if (i + STAGES < count) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                            t0 + i + STAGES, slot, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                    }
                }
            } else {
                if (i + STAGES < count) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                if (i + STAGES < count && threadIdx.x == 0) {
                    expert_pipe_issue<TILES_R, TILES_S, BYTES_R, BYTES_S, SLOT_BYTES>(
                        t0 + i + STAGES, slot, routed_tiles, p.routed, s_job, s_mat, jobs, buf, bar);
                }
                if (warp < T && lane < TILE_S) {
                    j.a.y[warp * stride + row0 + lane] = out_smem[ob][warp][lane];
                }
            }
        }
    }
}

template <typename F>
static void set_pipe_attr(F fn, int max_dyn) {
    if (max_dyn > 0) Q4D_CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn));
    Q4D_CK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
}

template <int T>
static void reg_expert_pipe_t(int max_dyn) {
    set_pipe_attr(k_expert_pipe_up<T, 4>, max_dyn);
    set_pipe_attr(k_expert_pipe_up<T, 5>, max_dyn);
    set_pipe_attr(k_expert_pipe_down<T, 5, false>, max_dyn);
    set_pipe_attr(k_expert_pipe_down<T, 6, false>, max_dyn);
    set_pipe_attr(k_expert_pipe_down<T, 5, true>, max_dyn);
    set_pipe_attr(k_expert_pipe_down<T, 6, true>, max_dyn);
}

static void init_expert_pipe_attrs() {
    static bool done = false;
    if (done) return;
    int dev = 0, max_optin = 0;
    Q4D_CK(cudaGetDevice(&dev));
    Q4D_CK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    const int max_dyn = max_optin >= 51200 ? 49152 : 0;
    reg_expert_pipe_t<1>(max_dyn);
    reg_expert_pipe_t<2>(max_dyn);
    reg_expert_pipe_t<3>(max_dyn);
    reg_expert_pipe_t<4>(max_dyn);
    done = true;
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
    }
}

}  // namespace

ExpertGemvPlan make_expert_gemv_plan(const Gemv2Args* jobs, int n_jobs) {
    // 默认开启（2026-12-05 实测逐位相同且更快）；Q4D_EXPERT_GEMV=0 退回旧 gemv2_batch
    const char* enabled = std::getenv("Q4D_EXPERT_GEMV");
    if ((enabled && enabled[0] == '0') || n_jobs <= 0 || n_jobs > 2 * (6 * 8 + 1) + 1) return {};   // gate/up：2×(UMAX+1)+1，UMAX = 6 行 × 8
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
    bool any_sg = false, same_qx = true;
    for (int i = 0; i < n_jobs; ++i) {
        if (jobs[i].sg) any_sg = true;
        if (i > 0 && jobs[i].qx && jobs[i].qx != jobs[0].qx) same_qx = false;
    }
    if (p.down) {
        p.fuse_swiglu = moe_fuse_enabled();
        for (int i = 0; i < n_jobs; ++i) if (!jobs[i].sg || !jobs[i].su) p.fuse_swiglu = false;
    }
    int device, sms;
    Q4D_CK(cudaGetDevice(&device));
    Q4D_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    static const bool pipe_env = [] { const char* e = std::getenv("Q4D_EXPERT_PIPE"); return !e || e[0] != '0'; }();
    p.sms = sms;
    p.pipe = pipe_env && sms > 0 && p.routed <= 96 && (p.down ? (!any_sg || p.fuse_swiglu) : same_qx);
    if (p.pipe) init_expert_pipe_attrs();
    // 并集常有空槽，按至多 16 个活跃专家估算网格；每槽至少留一条流水。
    const int cap = p.down ? 16 : 32;
    // 验证（并集表 ≥ 16 槽）按上限估算，保持按 T 裁剪任务表之前的条带数（实测更多更小的条带在 T=2 时慢约 60 µs）
    const int units = (p.routed >= 16 ? cap : (p.routed < cap ? p.routed : cap)) + 2 * p.shared;
    // 验证（并集表 ≥ 16 槽）条带数加倍：每个 SM 更多块、更多在途读取。实测验证 T=2/3/4 分别 −83/−150/−240 µs；T=1 解码无变化，保持 1 倍。
    static const float smul_env = [] { const char* e = std::getenv("Q4D_EXPERT_SMUL"); return e ? (float) std::atof(e) : 0.f; }();
    const float smul = smul_env > 0.f ? smul_env : (p.routed >= 16 ? 2.f : 1.f);
    const int stripes = (int) (smul * ((2 * sms + units / 2) / units));
    const int tiles = p.down ? 128 : 64;
    p.stripes = stripes < 1 ? 1 : (stripes > tiles ? tiles : stripes);
    return p;
}

bool moe_fuse_enabled() { const char* e = std::getenv("Q4D_FUSE"); return e && e[0] == '1'; }

void expert_plan_set_router(ExpertGemvPlan& p, const float* rl, int32_t* ids, float* rw) {
    if (!p.stripes || p.down || !moe_fuse_enabled()) return;
    p.rl = rl; p.ids_out = ids; p.rw_out = rw;
}

template <int T>
static void launch_expert(ExpertGemvPlan p, const Gemv2Args* jobs, cudaStream_t st) {
    if constexpr (T >= 1 && T <= 4) {
        // 实测（expert_bench，µs/层）：只有 down 在 T=3/4 更快（Q6_K T=4 30.6 -> 27.2），gate/up 与 T=1/2 都更慢 -> 默认只用于 down T=3/4。
        // Q4D_EXPERT_PIPE_SEL：u<T>（gate/up）/ d<T>（down）的列表，如 "d3d4"（默认）或 "u1u2u3u4d1d2d3d4"
        static const unsigned sel = [] {
            const char* e = std::getenv("Q4D_EXPERT_PIPE_SEL"); if (!e) e = "d3d4";
            unsigned m = 0; for (; e[0] && e[1]; ++e) if ((e[0] == 'u' || e[0] == 'd') && e[1] >= '1' && e[1] <= '4') m |= 1u << ((e[0] == 'd' ? 4 : 0) + e[1] - '1');
            return m; }();
        const bool sel_on = (sel >> ((p.down ? 4 : 0) + T - 1)) & 1u;
        if (p.pipe && !p.rl && p.sms > 0 && sel_on) {
            const int blocks = 2 * p.sms;
            if (!p.down) {
                const int stages = (p.kt == 5 && T > 1) ? 3 : 4;
                const int slot_bytes = 8 * expert_rb(false, p.kt);
                const int bytes = stages * slot_bytes + T * 8 * (int) sizeof(ExpertUpX);
                auto k = p.kt == 5 ? k_expert_pipe_up<T, 5> : k_expert_pipe_up<T, 4>;
                q4d_launch(k, blocks, 256, bytes, st, p, jobs);
                return;
            } else {
                const int tile_r = T == 1 ? 16 : 32;
                const int stages = T == 1 ? 4 : (p.kt == 5 ? 4 : 3);
                const int slot_bytes = tile_r * expert_rb(true, p.kt);
                const int bytes = stages * slot_bytes + (p.fuse_swiglu ? T * 16 * (int) sizeof(Q8_1Block) : 0);
                auto k = p.fuse_swiglu
                    ? (p.kt == 6 ? k_expert_pipe_down<T, 6, true> : k_expert_pipe_down<T, 5, true>)
                    : (p.kt == 6 ? k_expert_pipe_down<T, 6, false> : k_expert_pipe_down<T, 5, false>);
                q4d_launch(k, blocks, 256, bytes, st, p, jobs);
                return;
            }
        }
    }
    const int blocks = p.stripes * (p.routed + 2 * p.shared) + p.scalar;
    const int bytes = 2 * (p.down ? 16 : 8) * expert_rb(p.down, p.kt) + T * (p.down ? 16 : 64) * sizeof(Q8_1Block);
    auto k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6> : k_expert_gemv<T, true, 5>)
                    : (p.kt == 5 ? k_expert_gemv<T, false, 5> : k_expert_gemv<T, false, 4>);
    if constexpr (T >= 2 && T <= 4) {
        if (p.v3) {
            k = p.down ? (p.kt == 6 ? k_expert_gemv<T, true, 6, true> : k_expert_gemv<T, true, 5, true>)
                       : (p.kt == 5 ? k_expert_gemv<T, false, 5, true> : k_expert_gemv<T, false, 4, true>);
        }
    }
    q4d_launch(k, blocks, 256, bytes, st, p, jobs);
}

void gemv2_expert_batch(ExpertGemvPlan plan, const Gemv2Args* jobs, int n_jobs, int blocks,
                        int tokens, cudaStream_t st) {
    if (plan.stripes && tokens >= 1 && tokens <= 6) {
        switch (tokens) {
        case 1: return launch_expert<1>(plan, jobs, st);
        case 2: return launch_expert<2>(plan, jobs, st);
        case 3: return launch_expert<3>(plan, jobs, st);
        case 4: return launch_expert<4>(plan, jobs, st);
        case 5: return launch_expert<5>(plan, jobs, st);
        case 6: return launch_expert<6>(plan, jobs, st);
        }
    }
    gemv2_batch(jobs, n_jobs, blocks, tokens, st);
}

void gemv2_quantize(const float* x, Q8_1Block* qx, int in, int tokens, cudaStream_t st) {
    if (in <= 0 || in % 32 || tokens <= 0 || tokens > 8) return;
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

}  // namespace q4d
