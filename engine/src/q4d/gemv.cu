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

// HC 降维按路拆 K：块 (row 组, 路 s) 只算该路 2048 维的部分和（不乘缩放），写 P[s*out + r]
template <bool MR> __global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_hc_split_kernel(GemvArgs a, float* P, size_t xs, size_t ps) {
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

void gemv_hc_split(const GemvArgs& a, float* P, cudaStream_t st, int rows, size_t x_stride, size_t p_stride) {
    q4d_launch(rows > 1 ? gemv_hc_split_kernel<true> : gemv_hc_split_kernel<false>, dim3((a.w.out + 3) / 4, HC, rows), 32 * GEMV_WARPS, 0, st, a, P, x_stride, p_stride);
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

constexpr int Q4_K_BYTES = 144, Q5_K_BYTES = 176;
constexpr int GU_ROW_BYTES = (N_EMBD / 256) * Q4_K_BYTES;
constexpr int DOWN_ROW_BYTES = (FF_EXP / 256) * Q5_K_BYTES;
constexpr int DOWN_ROWS_PER_WARP = 3;
static_assert(Q4_K_BYTES % 16 == 0 && Q5_K_BYTES % 16 == 0);
static_assert(DOWN_ROWS_PER_WARP * DOWN_ROW_BYTES <= GU_ROW_BYTES);

// 只给连续且 16B 对齐的专家矩阵开宽读；其他布局沿用原分块。
__host__ __device__ bool gemv2_moe(const WView& w) {
    if (w.n_mat <= 1) return false;
    if ((reinterpret_cast<uintptr_t>(w.p) | w.mat_bytes) & 15) return false;
    return (w.type == WType::Q4_K && w.in == N_EMBD && w.out == FF_EXP && w.row_bytes == GU_ROW_BYTES) ||
           (w.type == WType::Q5_K && w.in == FF_EXP && w.out == N_EMBD && w.row_bytes == DOWN_ROW_BYTES);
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

struct Q45Lane {
    float d, dm;
    int s0, m0, s1, m1;
    uint32_t w0, w1;
};

template <bool Q5>
__device__ __forceinline__ Q45Lane load_q45_K(const uint8_t* blk, int lane) {
    // lane 的 4 个量化字节分别覆盖同一 64 元素组的低/高半部。
    const int group = 2 * (lane / 8);
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    Q45Lane w;
    w.d = h2f(*(const uint16_t*) blk);
    // 每个子块的 min 修正均分给负责它的 8 个 lane。
    w.dm = h2f(*(const uint16_t*) (blk + 2)) * 0.125f;
    scale_min_k4(group, blk + 4, w.s0, w.m0);
    scale_min_k4(group + 1, blk + 4, w.s1, w.m1);
    const uint32_t q = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
    w.w0 = q & LO4;
    w.w1 = (q >> 4) & LO4;
    if constexpr (Q5) {
        const uint32_t h = ((const uint32_t*) (blk + 16))[lane & 7];
        // 移到对应字节的 bit 4，再去掉其他位。
        const uint32_t hi = (h >> group) << 4;
        w.w0 |= hi & HI1;
        w.w1 |= (hi >> 1) & HI1;
    }
    return w;
}

struct Q45Activation {
    int x0, x1;
    float d0, d1, s0, s1;
};

__device__ __forceinline__ Q45Activation load_q45_activation(const Q8_1Block* a, int word) {
    return {a[0].qs[word], a[1].qs[word], a[0].d, a[1].d, a[0].s, a[1].s};
}

__device__ __forceinline__ float acc_q45_K(const Q45Lane& w, const Q45Activation& a, float sum) {
    const int i0 = w.s0 * __dp4a((int) w.w0, a.x0, 0);
    const int i1 = w.s1 * __dp4a((int) w.w1, a.x1, 0);
    const float dot = __fmaf_rn(a.d1, (float) i1, a.d0 * i0);
    const float mins = __fmaf_rn(a.s1, (float) w.m1, a.s0 * w.m0);
    return sum + __fmaf_rn(-w.dm, mins, w.d * dot);
}

template <int T, bool Q5>
__device__ __forceinline__ void dp_q45_K(const uint8_t* row, const Q8_1Block* x, int nx,
                                        int lane, int part, int wpr, float (&sum)[T]) {
    const int group = 2 * (lane / 8), word = lane & 7;
    for (int b = part; b < nx / 8; b += wpr) {
        const Q45Lane w = load_q45_K<Q5>(row + b * (Q5 ? Q5_K_BYTES : Q4_K_BYTES), lane);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            sum[t] = acc_q45_K(w, load_q45_activation(a, word), sum[t]);
        }
    }
}

template <int T, bool Q5>
__device__ __forceinline__ void gemv2_moe_tile(const Gemv2Args& j, uint8_t* tile, int block, int mat) {
    constexpr int ROWS_PER_WARP = Q5 ? DOWN_ROWS_PER_WARP : 1;
    constexpr int RPB = GEMV_WARPS * ROWS_PER_WARP, THREADS = 32 * GEMV_WARPS;
    constexpr int ROW_BYTES = Q5 ? DOWN_ROW_BYTES : GU_ROW_BYTES;
    constexpr int K_BYTES = Q5 ? Q5_K_BYTES : Q4_K_BYTES, NX = (ROW_BYTES / K_BYTES) * 8;
    const GemvArgs& a = j.a;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int r0 = block * RPB, rows = min(RPB, nrows - r0);
    const uint8_t* src = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r0) * ROW_BYTES;

    // 整块连续发出 16B 读，绕开 L1；尾块补零，避免点积内按行判断。
#pragma unroll
    for (int base = 0; base < RPB * ROW_BYTES; base += THREADS * 16) {
        const int off = base + (int) threadIdx.x * 16;
        if (off < RPB * ROW_BYTES) {
            if (off < rows * ROW_BYTES) {
                const unsigned dst = (unsigned) __cvta_generic_to_shared(tile + off);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src + off) : "memory");
            } else {
                *reinterpret_cast<uint4*>(tile + off) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = 2 * (lane / 8), word = lane & 7;
    const size_t stride = j.y_stride ? j.y_stride : nrows;
    // down 展开两个超块。T<=4 时三行复用激活，更多列时逐行算以控制寄存器。
    constexpr int GROUP_ROWS = T <= 4 ? ROWS_PER_WARP : 1;
    for (int first = 0; first < ROWS_PER_WARP; first += GROUP_ROWS) {
        float sum[GROUP_ROWS][T] = {};
#pragma unroll 2
        for (int b = 0; b < NX / 8; ++b) {
            Q45Lane w[GROUP_ROWS];
#pragma unroll
            for (int i = 0; i < GROUP_ROWS; ++i) {
                const int r = warp + (first + i) * GEMV_WARPS;
                w[i] = load_q45_K<Q5>(tile + r * ROW_BYTES + b * K_BYTES, lane);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const Q45Activation x = load_q45_activation(j.qx + t * NX + b * 8 + group, word);
#pragma unroll
                for (int i = 0; i < GROUP_ROWS; ++i) {
                    sum[i][t] = acc_q45_K(w[i], x, sum[i][t]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < GROUP_ROWS; ++i) {
            const int r = warp + (first + i) * GEMV_WARPS;
            if (r >= rows) continue;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float s = warp_sum(sum[i][t]);
                if (lane == 0) {
                    if (a.y_scale) s = __fmul_rn(s, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                    float& y = a.y[t * stride + r0 + r];
                    if (a.mode == 0) y = s; else y += s;
                }
            }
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

template <int T, bool MOE>
__global__ void __launch_bounds__(32 * GEMV_WARPS) k_gemv2(const __grid_constant__ Gemv2Args single,
                                                         const Gemv2Args* jobs, int n_jobs) {
    int block = blockIdx.x;
    int job = 0;
    // 用 job 的块前缀定位 CTA，大小相差很大时也没有空网格。
    for (int end = n_jobs; job + 1 < end;) {
        const int mid = job + (end - job) / 2;
        if (jobs[mid].block0 <= block) job = mid;
        else end = mid;
    }
    const Gemv2Args& j = jobs ? jobs[job] : single;
    if (jobs) block -= j.block0;
    const GemvArgs& a = j.a;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    if (j.skip_neg && mat < 0) return;   // 未用的专家槽（M3 并集表），整块退出
    if constexpr (MOE) {
        if (gemv2_moe(a.w)) {
            __shared__ __align__(16) uint8_t tile[GEMV_WARPS * GU_ROW_BYTES];
            if (a.w.type == WType::Q5_K) gemv2_moe_tile<T, true>(j, tile, block, mat);
            else gemv2_moe_tile<T, false>(j, tile, block, mat);
            return;
        }
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wpr = gemv2_wpr(a.w.type, a.w.in), rpb = GEMV_WARPS / wpr;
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

template <bool MOE>
void launch_gemv2(const Gemv2Args& single, const Gemv2Args* jobs, int n_jobs, int blocks,
                  int tokens, cudaStream_t st) {
    if (blocks <= 0) return;
    const int threads = 32 * GEMV_WARPS;
    switch (tokens) {
    case 1: k_gemv2<1, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    case 2: k_gemv2<2, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    case 3: k_gemv2<3, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    case 4: k_gemv2<4, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    case 5: k_gemv2<5, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    case 6: k_gemv2<6, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    case 7: k_gemv2<7, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    case 8: k_gemv2<8, MOE><<<blocks, threads, 0, st>>>(single, jobs, n_jobs); break;
    }
}

}  // namespace

void gemv2_quantize(const float* x, Q8_1Block* qx, int in, int tokens, cudaStream_t st) {
    if (in <= 0 || in % 32 || tokens <= 0 || tokens > 8) return;
    const int blocks = in / 32;
    const dim3 grid((blocks + GEMV_WARPS - 1) / GEMV_WARPS, tokens);
    k_quantize_q8_1<<<grid, 32 * GEMV_WARPS, 0, st>>>(x, qx, blocks);
}

int gemv2_blocks(const Gemv2Args& j) {
    const GemvArgs& a = j.a;
    const int rows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int rpb = a.w.type == WType::Q5_K && gemv2_moe(a.w) ? GEMV_WARPS * DOWN_ROWS_PER_WARP :
                    GEMV_WARPS / gemv2_wpr(a.w.type, a.w.in);
    return rows > 0 ? (rows + rpb - 1) / rpb : 0;
}

void gemv2(const Gemv2Args& j, int tokens, cudaStream_t st) {
    const int blocks = gemv2_blocks(j);
    if (gemv2_moe(j.a.w)) launch_gemv2<true>(j, nullptr, 0, blocks, tokens, st);
    else launch_gemv2<false>(j, nullptr, 0, blocks, tokens, st);
}

void gemv2_batch(const Gemv2Args* d_jobs, int n_jobs, int total_blocks, int tokens, cudaStream_t st) {
    if (n_jobs > 0) launch_gemv2<true>({}, d_jobs, n_jobs, total_blocks, tokens, st);
}

}  // namespace q4d
