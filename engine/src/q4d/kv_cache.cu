#include "kv_cache.cuh"
#include "launch.cuh"

namespace q4d {

namespace {

constexpr int PLAN_T = 1024;
constexpr int POOL_U4 = KPOOL * 512 / 8;   // 一个池的 K（或 V）有多少个 uint4：4 cell × 512 f16 / 8 = 256

__global__ void __launch_bounds__(PLAN_T) k_kvc_plan(KvCacheLayer L, int S, int max_miss, int32_t* cells, const int32_t* n_cells,
                                                     int rows, int n_base) {
    pdl_sync();
    __shared__ uint32_t s_cur;
    __shared__ int s_nmiss, s_hand;
    const int t = threadIdx.x, lane = t & 31;
    if (t == 0) { s_cur = L.st->step + 1; L.st->step = s_cur; s_nmiss = 0; s_hand = L.st->hand; }
    __syncthreads();
    const uint32_t cur = s_cur;
    // 1. 命中盖戳；未命中按池去重认领（map: -1 -> -2）
    for (int r = 0; r < rows; ++r) {
        const int n = n_cells[r * IDX_COUNT_STRIDE];
        const int32_t* cr = cells + r * IDX_CELL_STRIDE;
        for (int i = t; i < n; i += PLAN_T) {
            const int c = cr[i];
            if (c >= n_base) continue;
            const int p = c >> 2;
            const int s = L.map[p];
            if (s >= 0) L.stamp[s] = cur;
            else if (s == -1 && atomicCAS(&L.map[p], -1, -2) == -1) {
                const int k = atomicAdd(&s_nmiss, 1);
                if (k < max_miss) L.miss[k] = p;
            }
        }
    }
    __syncthreads();
    const int nmiss = min(s_nmiss, max_miss);
    // 2. 时钟淘汰（warp 0 顺序分配）：只取 stamp != cur 的槽；分到后立即盖戳，后续不会再选中
    if (t < 32) {
        volatile uint32_t* vst = L.stamp;
        int hand = s_hand;
        for (int k = 0; k < nmiss; ++k) {
            int s = -1;
            for (int it = 0; it < S / 32 + 2 && s < 0; ++it) {
                const int idx = (hand + lane) % S;
                const unsigned ok = __ballot_sync(0xffffffffu, vst[idx] != cur);
                if (ok) { s = (hand + __ffs(ok) - 1) % S; hand = (s + 1) % S; }
                else hand = (hand + 32) % S;
            }
            if (lane == 0 && s >= 0) {
                const int p = L.miss[k];
                const int q = L.slot_pool[s];
                if (q >= 0) L.map[q] = -1;
                L.map[p] = s;
                L.slot_pool[s] = p;
                vst[s] = cur;
                L.miss_slot[k] = s;
                __threadfence_block();
            }
            __syncwarp();
        }
        if (lane == 0) {
            L.st->hand = hand; L.st->nmiss = nmiss;
            L.st->total_miss += nmiss; L.st->total_steps += 1;
        }
    }
    __syncthreads();
    // 3. 改写 cell：base cell -> 缓存位置
    for (int r = 0; r < rows; ++r) {
        const int n = n_cells[r * IDX_COUNT_STRIDE];
        int32_t* cr = cells + r * IDX_CELL_STRIDE;
        for (int i = t; i < n; i += PLAN_T) {
            const int c = cr[i];
            if (c < n_base) cr[i] = L.map[c >> 2] * KPOOL + (c & 3);
        }
    }
}

// 未命中池拷贝：每池 K、V 各 256 个 uint4，网格跨步
__global__ void __launch_bounds__(256) k_kvc_copy(KvCacheLayer L, const uint4* hk, const uint4* hv) {
    pdl_sync();
    const int nmiss = L.st->nmiss;
    const int total = nmiss * 2 * POOL_U4;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < total; i += gridDim.x * 256) {
        const int job = i / (2 * POOL_U4), w = i % (2 * POOL_U4);
        const int kv = w / POOL_U4, u = w % POOL_U4;
        const size_t src = (size_t) L.miss[job] * POOL_U4 + u, dst = (size_t) L.miss_slot[job] * POOL_U4 + u;
        if (kv == 0) reinterpret_cast<uint4*>(L.k)[dst] = hk[src];
        else reinterpret_cast<uint4*>(L.v)[dst] = hv[src];
    }
}

__global__ void k_kvc_reset(KvCacheLayer L, int S, int max_pools, int p0, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < max_pools; i += gridDim.x * blockDim.x) L.map[i] = -1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < S; i += gridDim.x * blockDim.x) { L.slot_pool[i] = -1; L.stamp[i] = 0; }
    __syncthreads();
    // 第二阶段需要全局顺序：由单独的 kernel 完成（见 k_kvc_reset2）
}
__global__ void k_kvc_reset2(KvCacheLayer L, int p0, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { L.map[p0 + i] = i; L.slot_pool[i] = p0 + i; }
    if (blockIdx.x == 0 && threadIdx.x == 0) { L.st->step = 0; L.st->hand = n; L.st->nmiss = 0; L.st->total_miss = 0; L.st->total_steps = 0; }
}

}  // namespace

void kv_cache_fetch(const KvCacheLayer& L, int S, int max_miss, int32_t* cells, const int32_t* n_cells, int rows, int n_base,
                    const uint16_t* hk, const uint16_t* hv, cudaStream_t st) {
    q4d_launch(k_kvc_plan, dim3(1), dim3(PLAN_T), 0, st, L, S, max_miss, cells, n_cells, rows, n_base);
    q4d_launch(k_kvc_copy, dim3(170), dim3(256), 0, st, L, (const uint4*) hk, (const uint4*) hv);
}

void kv_cache_reset(const KvCacheLayer& L, int S, int max_pools, int p0, int n, const uint16_t* hk, const uint16_t* hv, cudaStream_t st) {
    k_kvc_reset<<<64, 256, 0, st>>>(L, S, max_pools, p0, n);
    k_kvc_reset2<<<64, 256, 0, st>>>(L, p0, n);
    const size_t bytes = (size_t) n * KPOOL * 512 * sizeof(uint16_t);
    Q4D_CK(cudaMemcpyAsync(L.k, hk + (size_t) p0 * KPOOL * 512, bytes, cudaMemcpyDefault, st));
    Q4D_CK(cudaMemcpyAsync(L.v, hv + (size_t) p0 * KPOOL * 512, bytes, cudaMemcpyDefault, st));
    Q4D_CK(cudaStreamSynchronize(st));
}

}  // namespace q4d
