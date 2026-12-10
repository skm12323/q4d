#include "kv_cache.cuh"
#include "launch.cuh"
#include <cub/block/block_scan.cuh>
#include <algorithm>

namespace q4d {
namespace {
constexpr int Width = N_HEAD_KV * HEAD_DIM;
constexpr int Threads = 256;
constexpr int CopyThreads = 128;
constexpr int MaxMisses = VMAX_DEEP * KV_GROUPS_PER_ROW;
static_assert(KPOOL == 4 && Width == 512);

const uint16_t* mapped_host(const uint16_t* p) {
    cudaPointerAttributes a{};
    Q4D_CK(cudaPointerGetAttributes(&a, p));
    return a.type == cudaMemoryTypeHost ? static_cast<const uint16_t*>(a.devicePointer) : nullptr;
}

__global__ void init_slots(KvPoolCache c) {
    pdl_sync();
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= c.slots) return;
    const int pool = c.pools - c.slots + s;
    c.map[pool] = s;
    c.owner[s] = pool;
    c.stamp[s] = 0;
}

// A single CTA provides a barrier across the entire row union. Work in
// groups of four, including the final (descending) group of 1..3 cells.
__global__ void plan_pools(KvPoolCache c, const uint16_t* base_k, const uint16_t* base_v,
                           int n_base, const int* cells, const int* counts, int rows, bool stats) {
    pdl_sync();
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ Scan::TempStorage storage;
    __shared__ int misses, hits, next_hand;
    extern __shared__ unsigned seen[];
    const int t = threadIdx.x;
    const unsigned long long step = c.state->step + 1;
    const int start = c.state->hand;
    // idx_select never repeats a pool within one row. Across rows only the
    // first visitor records the pool, so the global map is read-only here.
    if (rows > 1)
        for (int i = t; i < (c.pools + 31) / 32; i += Threads) seen[i] = 0;
    if (!t) { misses = 0; hits = 0; next_hand = start; }
    __syncthreads();
    const bool may_overflow = c.may_overflow(rows);
    for (int r = 0; r < rows; ++r) {
        const int n = counts[r * IDX_COUNT_STRIDE];
        const int* row = cells + r * IDX_CELL_STRIDE;
        for (int i = t * KPOOL; i < n; i += Threads * KPOOL) {
            const int cell = row[i + KPOOL <= n ? i : n - 1]; // smallest cell in this group
            if (cell >= n_base) continue;
            const int pool = cell / KPOOL;
            if (rows > 1) {
                const unsigned mask = 1u << (pool % 32);
                if (atomicOr(&seen[pool / 32], mask) & mask) continue;
            }
            const int slot = c.map[pool];
            if (slot < 0) {
                c.miss_pool[atomicAdd(&misses, 1)] = pool;
            } else {
                c.stamp[slot] = step;
                if (may_overflow) atomicAdd(&hits, 1);
            }
        }
    }
    __syncthreads();
    const bool bypass = may_overflow && hits + misses > c.slots;
    if (!bypass) {
        int assigned = 0;
        const int recent_begin = c.pools - min(4096, c.slots / 2);
        // Prefer old slots outside the last 16K cells. If necessary, borrow
        // any slot not in this forward's union. Each sweep visits S slots once.
        for (int pass = 0; pass < 2 && assigned < misses; ++pass) {
            for (int offset = 0; offset < c.slots && assigned < misses; offset += Threads) {
                const int s = (start + offset + t) % c.slots;
                bool victim = false;
                if (offset + t < c.slots) {
                    const auto last = c.stamp[s];
                    victim = last != step && (pass || (c.owner[s] < recent_begin && (!last || step - last > 2)));
                }
                int rank, available;
                Scan(storage).ExclusiveSum(static_cast<int>(victim), rank, available);
                const int j = assigned + rank;
                if (victim && j < misses) {
                    const int pool = c.miss_pool[j];
                    c.map[c.owner[s]] = -1;
                    c.map[pool] = s;
                    c.owner[s] = pool;
                    c.stamp[s] = step;
                    c.miss_slot[j] = s;
                    if (j + 1 == misses) next_hand = (s + 1) % c.slots;
                }
                assigned += available;
                __syncthreads();
            }
        }
    }
    if (!t) {
        c.state->step = step;
        c.state->hand = next_hand;
        c.state->copies = bypass ? 0 : misses;
        c.state->read_k = bypass ? base_k : c.k;
        c.state->read_v = bypass ? base_v : c.v;
        if (stats) {
            c.state->total_misses += misses;
            c.state->bypasses += bypass;
        }
    }
}

__global__ void fill_and_remap(KvPoolCache c, const uint4* base_k, const uint4* base_v,
                               int n_base, int* cells, const int* counts, int rows) {
    pdl_sync();
    if (c.state->read_k != c.k) return;
    constexpr int Vectors = KPOOL * Width * sizeof(uint16_t) / sizeof(uint4);
    static_assert(Vectors == 2 * CopyThreads);
    // Two CTAs per pool, each warp reads contiguous 16-byte vectors.
    const int lane = (blockIdx.x % 2) * (Vectors / 2) + threadIdx.x;
    for (int j = blockIdx.x / 2; j < c.state->copies; j += gridDim.x / 2) {
        const int src = c.miss_pool[j] * Vectors + lane;
        const int dst = c.miss_slot[j] * Vectors + lane;
        if (src < n_base * (Width / 8)) {
            reinterpret_cast<uint4*>(c.k)[dst] = base_k[src];
            reinterpret_cast<uint4*>(c.v)[dst] = base_v[src];
        }
    }
    constexpr int Tiles = (IDX_TOPK + KPOOL - 1 + CopyThreads - 1) / CopyThreads;
    for (int tile = blockIdx.x; tile < rows * Tiles; tile += gridDim.x) {
        const int r = tile / Tiles, i = tile % Tiles * CopyThreads + threadIdx.x;
        if (i < counts[r * IDX_COUNT_STRIDE]) {
            int& cell = cells[r * IDX_CELL_STRIDE + i];
            if (cell < n_base) cell = c.map[cell / KPOOL] * KPOOL + cell % KPOOL;
        }
    }
}
}  // namespace

void free_kv_cache(KvPoolCache& c) {
    if (!c.slots) return;
    Q4D_CK(cudaFree(c.k)); Q4D_CK(cudaFree(c.v));
    Q4D_CK(cudaFree(c.map)); Q4D_CK(cudaFree(c.owner)); Q4D_CK(cudaFree(c.stamp));
    Q4D_CK(cudaFree(c.miss_pool)); Q4D_CK(cudaFree(c.miss_slot)); Q4D_CK(cudaFree(c.state));
    c = {};
}

bool reset_kv_cache(KvPoolCache& c, int slots, int n_base, const uint16_t*& k,
                    const uint16_t*& v, cudaStream_t st) {
    if (slots > 0 && slots <= n_base / KPOOL) {
        const auto* hk = mapped_host(k);
        const auto* hv = mapped_host(v);
        if (hk && hv) { k = hk; v = hv; }
        else slots = 0;
    } else slots = 0;
    const int pools = (n_base + KPOOL - 1) / KPOOL;
    const bool changed = slots != c.slots || (slots && pools != c.pools);
    if (changed) free_kv_cache(c);
    if (!slots) return changed;
    if (changed) {
        c.pools = pools;
        c.slots = slots;
        const size_t bytes = size_t(slots) * KPOOL * Width * sizeof(uint16_t);
        Q4D_CK(cudaMalloc(&c.k, bytes)); Q4D_CK(cudaMalloc(&c.v, bytes));
        Q4D_CK(cudaMalloc(&c.map, pools * sizeof(int)));
        Q4D_CK(cudaMalloc(&c.owner, slots * sizeof(int)));
        Q4D_CK(cudaMalloc(&c.stamp, slots * sizeof(*c.stamp)));
        const int tasks = std::min(pools, MaxMisses);
        Q4D_CK(cudaMalloc(&c.miss_pool, tasks * sizeof(int)));
        Q4D_CK(cudaMalloc(&c.miss_slot, tasks * sizeof(int)));
        Q4D_CK(cudaMalloc(&c.state, sizeof(KvCacheState)));
    }
    const size_t first = size_t(pools - slots) * KPOOL;
    const size_t bytes = (n_base - first) * Width * sizeof(uint16_t);
    Q4D_CK(cudaMemcpyAsync(c.k, k + first * Width, bytes, cudaMemcpyDefault, st));
    Q4D_CK(cudaMemcpyAsync(c.v, v + first * Width, bytes, cudaMemcpyDefault, st));
    Q4D_CK(cudaMemsetAsync(c.map, 0xff, pools * sizeof(int), st));
    Q4D_CK(cudaMemsetAsync(c.state, 0, sizeof(KvCacheState), st));
    q4d_launch(init_slots, (slots + Threads - 1) / Threads, Threads, 0, st, c);
    return changed;
}

void prepare_kv_cache(KvPoolCache c, const uint16_t* base_k, const uint16_t* base_v, int n_base,
                      int* cells, const int* counts, int rows, bool stats, cudaStream_t st) {
    const size_t seen_bytes = rows > 1 ? ((c.pools + 31) / 32) * sizeof(unsigned) : 0;
    q4d_launch(plan_pools, 1, Threads, seen_bytes, st, c, base_k, base_v, n_base, cells, counts, rows, stats);
    q4d_launch(fill_and_remap, 128, CopyThreads, 0, st, c, reinterpret_cast<const uint4*>(base_k),
               reinterpret_cast<const uint4*>(base_v), n_base, cells, counts, rows);
}
}  // namespace q4d
