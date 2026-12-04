#include "gemv.cuh"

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

void gemv(const GemvArgs& a, cudaStream_t st) {
    const int nrows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    gemv_kernel<<<(nrows + GEMV_WARPS - 1) / GEMV_WARPS, 32 * GEMV_WARPS, 0, st>>>(a);
}

}  // namespace q4d
