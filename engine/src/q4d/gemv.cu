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

__global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_kernel(GemvArgs a) {
    prefetch_rows(a);
    pdl_sync();
    float sc4[HC];
    const float* scp = nullptr;
    if (a.xmode == XM_HCNORM) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float t = 0.f;
            for (int p = 0; p < 8; ++p) t += a.x3[s * 8 + p];
            sc4[s] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
        }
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
        for (int s = 0; s < HC; ++s) {
            float t = 0.f;
            for (int p = 0; p < 8; ++p) t += a.x3[s * 8 + p];
            sc4[s] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
        }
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
__global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_hc_split_kernel(GemvArgs a, float* P) {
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

void gemv_hc_split(const GemvArgs& a, float* P, cudaStream_t st) {
    q4d_launch(gemv_hc_split_kernel, dim3((a.w.out + 3) / 4, HC), 32 * GEMV_WARPS, 0, st, a, P);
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
    if (threadIdx.x < HC) {
        float t = 0.f;
        for (int p = 0; p < 8; ++p) t += a.x3[threadIdx.x * 8 + p];
        sc[threadIdx.x] = 1.f / sqrtf(t / N_EMBD + RMS_EPS);
    }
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
    q4d_launch(gemv_kernel, gemv_blocks(a), 32 * GEMV_WARPS, 0, st, a);
}

}  // namespace q4d
