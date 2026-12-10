#pragma once
// KV 分层（1M 方案第 ③ 步，Claude）：base K/V 在 pinned 主机内存时，每个 QSA 层在 GPU 上缓存 S 个池（每池 4 个 cell）。
// 每次前向在 idx_select 之后：计划 kernel 查表 / 去重未命中 / 时钟淘汰（不淘汰本步用到的槽）/ 把 cell 改写成缓存位置，
// 拷贝 kernel 把未命中池从主机拷进槽。qsa_attn 以缓存为 base 读取：同一份 f16 数据、cell 顺序不变 -> 逐位一致。
// 全部状态在设备上，可被 CUDA graph 捕获。
#include "common.hpp"

namespace q4d {

struct KvCacheState {   // 每层一个（设备内存）
    uint32_t step;      // 每次前向 +1
    int32_t hand;       // 时钟指针
    int32_t nmiss;      // 本步未命中池数
    uint32_t pad;
    unsigned long long total_miss, total_steps;
};

struct KvCacheLayer {
    uint16_t* k = nullptr;          // [S*4][512] f16
    uint16_t* v = nullptr;
    int32_t* map = nullptr;         // [max_pools] pool -> slot（-1 不在，-2 本步认领中）
    int32_t* slot_pool = nullptr;   // [S]
    uint32_t* stamp = nullptr;      // [S] 最近使用的步号
    int32_t* miss = nullptr;        // [max_miss] 本步未命中的池
    int32_t* miss_slot = nullptr;   // [max_miss] 分到的槽
    KvCacheState* st = nullptr;
};

// 改写 rows 行的 cell 列表（行距 IDX_CELL_STRIDE / IDX_COUNT_STRIDE），并把未命中池从 hk/hv（主机 base）拷进缓存
void kv_cache_fetch(const KvCacheLayer& L, int S, int max_miss, int32_t* cells, const int32_t* n_cells, int rows, int n_base,
                    const uint16_t* hk, const uint16_t* hv, cudaStream_t st);
// attach：清映射并把 pool [p0, p0+n) 装进槽 [0, n)
void kv_cache_reset(const KvCacheLayer& L, int S, int max_pools, int p0, int n, const uint16_t* hk, const uint16_t* hv, cudaStream_t st);

}  // namespace q4d
