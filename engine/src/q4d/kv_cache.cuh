#pragma once
#include "common.hpp"

namespace q4d {

constexpr int KV_GROUPS_PER_ROW = IDX_TOPK / KPOOL + 1;

struct KvCacheState {
    unsigned long long step, total_misses, bypasses;
    int hand, copies;
    // Read by attention only when the configured capacity can overflow.
    const uint16_t *read_k, *read_v;
};

struct KvPoolCache {
    int slots = 0, pools = 0;
    uint16_t *k = nullptr, *v = nullptr;
    int *map = nullptr, *owner = nullptr, *miss_pool = nullptr, *miss_slot = nullptr;
    unsigned long long* stamp = nullptr;
    KvCacheState* state = nullptr;

    __host__ __device__ bool may_overflow(int rows) const {
        return slots < rows * KV_GROUPS_PER_ROW && slots < pools;
    }
};

// Reuse allocations on reattach (captured graphs hold their addresses), but
// always rebuild contents, even if llama reused the same buffers and length.
bool reset_kv_cache(KvPoolCache& cache, int slots, int n_base, const uint16_t*& k,
                    const uint16_t*& v, cudaStream_t st);
void free_kv_cache(KvPoolCache& cache);
void prepare_kv_cache(KvPoolCache cache, const uint16_t* base_k, const uint16_t* base_v,
                      int n_base, int* cells, const int* counts, int rows, bool stats, cudaStream_t st);

}  // namespace q4d
