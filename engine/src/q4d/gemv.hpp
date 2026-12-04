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
};

void gemv(const GemvArgs& a, cudaStream_t st);

}  // namespace q4d
