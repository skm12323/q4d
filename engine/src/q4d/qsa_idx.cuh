#pragma once
#include "common.hpp"

namespace q4d {

constexpr int IDX_CLUSTER_POOLS = 32768;
constexpr int IDX_MAX_POOLS = 262144;
constexpr int IDX_MAX_CELLS = IDX_MAX_POOLS * KPOOL;
constexpr int IDX_BITONIC_MAX = 4096;
constexpr int IDX_WINNERS = IDX_TOPK / KPOOL;

// Preserve the original pitch on the short path. Larger graphs reuse the end
// of the score allocation for one score and one original ID per shard winner.
constexpr int idx_score_stride(int pools) {
    return pools <= IDX_CLUSTER_POOLS ? IDX_CLUSTER_POOLS : (pools + 31) / 32 * 32;
}
constexpr int idx_shards(int pools) { return (pools + IDX_CLUSTER_POOLS - 1) / IDX_CLUSTER_POOLS; }
constexpr size_t idx_score_elements(int pools, int rows) {
    const int candidates = pools > IDX_CLUSTER_POOLS ? idx_shards(pools) * IDX_WINNERS : 0;
    return size_t(rows) * (idx_score_stride(pools) + 2 * candidates);
}

void idx_gather_pooled(const uint16_t* base, int pools, uint16_t* compact, cudaStream_t st);

// 写 raw 键到 itail[pos_n[1]]，算索引查询 qi[4][128]；块凑满时算池化键写入同一行后半
void idx_prep(const float* kraw, const float* qraw, const float* qnw, const float* knw, const int32_t* pos_n,
              const uint16_t* ibase, int n_base, uint16_t* itail, float* qi, cudaStream_t st, int rows = 1,
              uint16_t* compact_out = nullptr);
// 可见块打分 score[j]
void idx_score(const float* qi, const int32_t* pos_n, const uint16_t* ibase, int n_base, const uint16_t* itail, int max_pools,
               float* score, cudaStream_t st, int rows = 1, const uint16_t* compact = nullptr, int compact_pools = 0);
// 选块，输出要注意的 cell 列表与个数（≤ 2048 + 3）
void idx_select(float* score, const int32_t* pos_n, int max_pools, int32_t* cells, int32_t* n_cells,
                cudaStream_t st, int rows = 1);
// Packed rows use the projection widths, idx_score_stride(max_pools), IDX_CELL_STRIDE and IDX_COUNT_STRIDE.
// Row r uses position pos_n[0]+r and tail slot pos_n[1]+r.

}  // namespace q4d
