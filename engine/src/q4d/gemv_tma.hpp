#pragma once
// 专家 GEMV v2（Claude 版）：持久化网格 + TMA 流水。适用于一批全部是 Q4_K / Q5_K / Q8_0（非 HCNORM）的 job。
#include "gemv.hpp"
#include <vector>

namespace q4d {

struct TmaTile { int job, row0, nrows; };   // 某 job 的连续行 [row0, row0+nrows)（相对 r0）

// 由静态 job 表生成 tile 表；有不支持的 job 时返回 false（调用方走旧 gemv2_batch）
bool gemv2_tma_tiles(const std::vector<Gemv2Args>& jobs, std::vector<TmaTile>& tiles);
int gemv2_tma_smem();
// grid：持久化块数（建议 SM 数 × 每 SM 驻留块数）。tokens 1..4。job 表与 tile 表在设备内存
void gemv2_tma_batch(const Gemv2Args* d_jobs, const TmaTile* d_tiles, int ntiles, int tokens, int grid, cudaStream_t st);

}  // namespace q4d
