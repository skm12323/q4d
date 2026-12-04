#pragma once
// int8 GEMV（Claude 版）：见 gemv8.cu 顶部说明
#include "common.hpp"

namespace q4d {

struct G8Job {
    const uint8_t* w = nullptr; WType type = WType::Q8_0;
    int in = 0, out = 0; size_t row_bytes = 0, mat_bytes = 0;
    const int32_t* mat_ids = nullptr; int mat_slot = 0;
    const int8_t* xq = nullptr; const float* xd = nullptr; const float* xs = nullptr;   // [T][in] / [T][in/32]
    float* y = nullptr; int ldy = 0; int mode = 0;                                       // y[t*ldy + r]
    const float* y_scale = nullptr; int y_scale_idx = 0, y_scale_ld = 0;
    int wpr = 1;   // 每行几个 warp（1/2/4/8）
};

inline int g8_wpr(int in) { return in >= 8192 ? 8 : in >= 4096 ? 4 : in >= 2048 ? 2 : 1; }
inline int g8_blocks(const G8Job& j) { const int rpb = 8 / j.wpr; return (j.out + rpb - 1) / rpb; }

// x[t*ldx + i] -> q8_1：q[t*n + i]、d/s[t*(n/32) + b]
void quant_q8(const float* x, int n, int T, int ldx, int8_t* q, float* d, float* s, cudaStream_t st);
void gemv8_batch(const G8Job* d_jobs, int n_jobs, int max_blocks, int T, cudaStream_t st);

}  // namespace q4d
