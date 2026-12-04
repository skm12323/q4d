#include "gemv.cuh"
#include "kernels.cuh"

namespace q4d {

constexpr int GEMV_WARPS = 8;

__global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_kernel(GemvArgs a) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * GEMV_WARPS + warp;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    if (r >= nrows) return;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
    float s = row_dot(row, a.w.type, a.w.in, a.x, lane);
    if (lane == 0) {
        if (a.y_scale) s *= a.y_scale[a.y_scale_idx];
        if (a.mode == 0) a.y[r] = s; else a.y[r] += s;
    }
}

__global__ void __launch_bounds__(32 * GEMV_WARPS) gemv_batch_kernel(const GemvArgs* jobs) {
    const GemvArgs& a = jobs[blockIdx.y];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * GEMV_WARPS + warp;
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    if (r >= nrows) return;
    const int mat = a.mat_ids ? a.mat_ids[a.mat_slot] : a.mat;
    const uint8_t* row = a.w.p + (size_t) mat * a.w.mat_bytes + (size_t) (a.r0 + r) * a.w.row_bytes;
    float s = row_dot(row, a.w.type, a.w.in, a.x, lane);
    if (lane == 0) {
        if (a.y_scale) s *= a.y_scale[a.y_scale_idx];
        if (a.mode == 0) a.y[r] = s; else a.y[r] += s;
    }
}

void gemv_batch(const GemvArgs* d_jobs, int n_jobs, int max_rows, cudaStream_t st) {
    dim3 grid((max_rows + GEMV_WARPS - 1) / GEMV_WARPS, n_jobs);
    gemv_batch_kernel<<<grid, 32 * GEMV_WARPS, 0, st>>>(d_jobs);
}

static bool g_emulate_q8 = false;
static float* g_qdq = nullptr;
void gemv_set_emulate_q8(bool on) {
    g_emulate_q8 = on;
    if (on && !g_qdq) Q4D_CK(cudaMalloc(&g_qdq, 16384 * sizeof(float)));
}

bool gemv_emulate_q8() { return g_emulate_q8; }

void gemv(const GemvArgs& a0, cudaStream_t st) {
    GemvArgs a = a0;
    const bool quant = a.w.type == WType::Q8_0 || a.w.type == WType::Q4_K || a.w.type == WType::Q5_K || a.w.type == WType::Q6_K;
    if (g_emulate_q8 && quant) { q8_qdq(a.x, g_qdq, a.w.in, st); a.x = g_qdq; }
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    gemv_kernel<<<(nrows + GEMV_WARPS - 1) / GEMV_WARPS, 32 * GEMV_WARPS, 0, st>>>(a);
}

}  // namespace q4d
