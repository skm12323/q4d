#pragma once
// GEMV 的主机侧接口（可被 .cpp 包含）
#include "common.hpp"

namespace q4d {

// y[r0 + r] (*= / +=) 规则：mode 0 写入，1 累加
// mat: 专家下标；mat_ids != nullptr 时从设备数组 mat_ids[mat_slot] 读
struct GemvArgs {
    WView w; const float* x; float* y; int r0 = 0; int nrows = -1; int mode = 0;
    const int32_t* mat_ids = nullptr; int mat_slot = 0; int mat = 0;
    const float* y_scale = nullptr; int y_scale_idx = 0;   // 输出乘以 y_scale[idx]（专家路由权重）
    // 输入变换（非 0 时先在 smem 里物化 x）：
    //   1 SILU_MUL: x = silu(x[i]) * x2[i]
    //   2 SILU_Q  : x = silu(x[i] / 4)
    //   3 HCNORM  : x = x[i] * x2[i] * scale(stream)，scale 由 x3 里每路 8 个平方和分片算出（RMS，eps 1e-6）
    int xmode = 0; const float* x2 = nullptr; const float* x3 = nullptr;
};
enum { XM_PLAIN = 0, XM_SILU_MUL = 1, XM_SILU_Q = 2, XM_HCNORM = 3 };

void gemv(const GemvArgs& a, cudaStream_t st);

// 批量 GEMV：一次发射处理若干个互相独立的 GemvArgs（每个 job 占 gridDim.y 的一格）。
// jobs 数组需在设备内存里（指针在 CUDA graph 捕获后不能变，所以由调用方预先建好并保持存活）。
void gemv_batch(const GemvArgs* d_jobs, int n_jobs, int max_blocks, cudaStream_t st, int smem_floats = 0);
// 每行分给几个 warp（按输入长度）；一个块 8 个 warp，处理 8/wpr 行
#ifdef __CUDACC__
#define Q4D_HD __host__ __device__
#else
#define Q4D_HD
#endif
Q4D_HD inline int gemv_wpr(int in) { return in >= 8192 ? 8 : in >= 4096 ? 4 : in >= 2048 ? 2 : 1; }
inline int gemv_blocks(const GemvArgs& a) {
    const int rows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
    const int rpb = 8 / gemv_wpr(a.w.in);
    return (rows + rpb - 1) / rpb;
}
// 调试开关：对量化权重的 GEMV，先把激活按 q8_1 量化再反量化（仿真 llama.cpp mmvq），便于逐层严格对齐
void gemv_set_emulate_q8(bool on);
bool gemv_emulate_q8();

}  // namespace q4d
