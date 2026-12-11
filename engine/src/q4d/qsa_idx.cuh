#pragma once
#include "common.hpp"

namespace q4d {

constexpr int IDX_MAX_POOLS = 262144;   // 1M 上下文（分数缓冲行距 / 大池数选块）
constexpr int IDX_SMALL_POOLS = 32768;   // 128K：cluster 选块（键放共享内存）与单块基数选择版的上限；旧双调排序版只支持 4096 池
constexpr int IDX_BITONIC_MAX = 4096;

// 写 raw 键到 itail[pos_n[1]]，算索引查询 qi[4][128]；块凑满时算池化键写入同一行后半
void idx_prep(const float* kraw, const float* qraw, const float* qnw, const float* knw, const int32_t* pos_n,
              const uint16_t* ibase, int n_base, uint16_t* itail, float* qi, cudaStream_t st, int rows = 1);
// 可见块打分 score[j]
// pbase/npb：base 中已完整的池（j < npb）的池化键紧凑副本（[npb][128] f16，GPU）；npb = 0 时全部按缓存行读
void idx_score(const float* qi, const int32_t* pos_n, const uint16_t* ibase, int n_base, const uint16_t* itail, int max_pools,
               float* score, cudaStream_t st, int rows = 1, const uint16_t* pbase = nullptr, int npb = 0);
// 收集 base 中池 [0, npb) 的池化键到 dst（[npb][128] f16）；ibase 可在主机（UVA）
void idx_compact_pooled(const uint16_t* ibase, int npb, uint16_t* dst, cudaStream_t st);
// 选块，输出要注意的 cell 列表与个数（≤ 2048 + 3）
// max_pools > IDX_SMALL_POOLS 时用大池数版（8 CTA × 1024 线程，最多 IDX_MAX_POOLS 池）
void idx_select(const float* score, const int32_t* pos_n, int32_t* cells, int32_t* n_cells, cudaStream_t st, int rows = 1, int max_pools = 0, int slot = 0);
// Packed rows use the projection widths, IDX_MAX_POOLS, IDX_CELL_STRIDE and IDX_COUNT_STRIDE.
// Row r uses position pos_n[0]+r and tail slot pos_n[1]+r.

}  // namespace q4d
