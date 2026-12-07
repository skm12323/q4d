#pragma once
#include "common.hpp"

namespace q4d {

constexpr int IDX_MAX_POOLS = 32768;   // 128K 上下文（基数选择版选块；旧双调排序版只支持 4096 池 = 16K）
constexpr int IDX_BITONIC_MAX = 4096;

// 写 raw 键到 itail[pos_n[1]]，算索引查询 qi[4][128]；块凑满时算池化键写入同一行后半
void idx_prep(const float* kraw, const float* qraw, const float* qnw, const float* knw, const int32_t* pos_n,
              const uint16_t* ibase, int n_base, uint16_t* itail, float* qi, cudaStream_t st, int rows = 1);
// 可见块打分 score[j]
void idx_score(const float* qi, const int32_t* pos_n, const uint16_t* ibase, int n_base, const uint16_t* itail, int max_pools,
               float* score, cudaStream_t st, int rows = 1);
// 选块，输出要注意的 cell 列表与个数（≤ 2048 + 3）
void idx_select(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells, cudaStream_t st, int rows = 1);
// Packed rows use the projection widths, IDX_MAX_POOLS, IDX_CELL_STRIDE and IDX_COUNT_STRIDE.
// Row r uses position pos_n[0]+r and tail slot pos_n[1]+r.

}  // namespace q4d
