// 专家 GEMV v2（Claude 版）：持久化网格 + TMA 1D bulk copy 多级流水。
// ncu（docs/attempts/expert-gemv-ncu.md）：旧 kernel 停在等全局读（long scoreboard），DRAM 只用 27–33%。
// 这里每块 1 个 producer warp 用 cp.async.bulk 把"tile = 某 job 的连续若干行"搬进 smem 环（S 级），8 个 consumer warp 从 smem 算。
// 每个 lane 的元素分工、超块累加顺序、warp 归约（含 Q8_0 两 warp 分一行的合并顺序）与 k_gemv2 相同 -> 结果逐位一致。
#include "launch.cuh"
#include "gemv.cuh"
#include "gemv_tma.hpp"
#include <algorithm>

namespace q4d {

// 与 gemv.cu 里的实现相同（那边在匿名命名空间，这里复制一份）
namespace {
#ifndef Q4D_TMA_CW
#define Q4D_TMA_CW 16
#endif
#ifndef Q4D_TMA_STAGES
#define Q4D_TMA_STAGES 8
#endif
// 每 SM 一次 kernel 只分到 ~7 个 tile（~69 KB），要几乎全部一开始就在途：深流水 + 多 consumer warp
constexpr int CW = Q4D_TMA_CW;   // consumer warps
constexpr int STAGES = Q4D_TMA_STAGES;
constexpr int TILE_MAX = 9216;   // 字节

__host__ __device__ inline int wpr_of(WType type, int in) {
    switch (type) {
    case WType::Q4_K: case WType::Q5_K: return gemv_wpr(in / 2);
    default: return gemv_wpr(in);
    }
}

__device__ __forceinline__ uint32_t ld_u16x2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}

template <int T>
__device__ __forceinline__ void tq8_0(const uint8_t* row, const Q8_1Block* x, int nx, int lane, int part, int wpr, float (&sum)[T]) {
    for (int b = 4 * part + lane / 8; b < nx; b += 4 * wpr) {
        const uint8_t* blk = row + b * 34;
        const float d = h2f(*(const uint16_t*) blk);
        const int w = (int) ld_u16x2(blk + 2 + 4 * (lane & 7));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block& a = x[t * nx + b];
            sum[t] = __fmaf_rn(d * a.d, (float) __dp4a(w, a.qs[lane & 7], 0), sum[t]);
        }
    }
}

template <int T, bool Q5>
__device__ __forceinline__ void tq45_K(const uint8_t* row, const Q8_1Block* x, int nx, int lane, float (&sum)[T]) {
    const int group = 2 * (lane / 8), word = lane & 7;
    constexpr uint32_t LO4 = 0x0f0f0f0fu, HI1 = 0x10101010u;
    for (int b = 0; b < nx / 8; ++b) {
        const uint8_t* blk = row + b * (Q5 ? 176 : 144);
        const float d = h2f(*(const uint16_t*) blk);
        const float dm = h2f(*(const uint16_t*) (blk + 2)) * 0.125f;
        int s0, m0, s1, m1;
        scale_min_k4(group, blk + 4, s0, m0);
        scale_min_k4(group + 1, blk + 4, s1, m1);
        const uint32_t q = ((const uint32_t*) (blk + (Q5 ? 48 : 16)))[lane];
        uint32_t w0 = q & LO4, w1 = (q >> 4) & LO4;
        if constexpr (Q5) {
            const uint32_t h = ((const uint32_t*) (blk + 16))[word];
            const uint32_t hi = (h >> group) << 4;
            w0 |= hi & HI1;
            w1 |= (hi >> 1) & HI1;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q8_1Block* a = x + t * nx + b * 8 + group;
            const int i0 = s0 * __dp4a((int) w0, a[0].qs[word], 0);
            const int i1 = s1 * __dp4a((int) w1, a[1].qs[word], 0);
            const float dot = __fmaf_rn(a[1].d, (float) i1, a[0].d * i0);
            const float mins = __fmaf_rn(a[1].s, (float) m1, a[0].s * m0);
            sum[t] += __fmaf_rn(-dm, mins, d * dot);
        }
    }
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"((unsigned) __cvta_generic_to_shared(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned parity) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(bar);
    asm volatile("{\n .reg .pred p;\n"
                 "W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes),
                    "r"((unsigned) __cvta_generic_to_shared(bar)) : "memory");
}

__device__ __forceinline__ int tile_mat(const Gemv2Args& j) { return j.a.mat_ids ? j.a.mat_ids[j.a.mat_slot] : j.a.mat; }

template <int T>
__global__ void __launch_bounds__(32 * (CW + 1)) k_gemv2_tma(const Gemv2Args* __restrict__ jobs, const TmaTile* __restrict__ tiles, int ntiles) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = (uint64_t*) smem;
    uint64_t* empty = full + STAGES;
    float* red = (float*) (smem + 256);             // [T][CW]
    uint8_t* ring = smem + 1024;                    // red 最多 4*32 floats；mbarrier 在前 2*STAGES*8 字节
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], CW); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    pdl_sync();   // mat_ids / qx / y 都依赖上游
    const int G = gridDim.x, B = blockIdx.x;
    if (warp == CW) {   // producer
        if (lane == 0) {
            int it = 0;
            for (int c = B; c < ntiles; c += G) {
                const TmaTile tl = tiles[c];
                const Gemv2Args& j = jobs[tl.job];
                const int mat = tile_mat(j);
                if (j.skip_neg && mat < 0) continue;
                const int s = it % STAGES; const unsigned ph = (it / STAGES) & 1;
                if (it >= STAGES) mbar_wait(&empty[s], ph ^ 1);
                const unsigned bytes = (unsigned) (tl.nrows * j.a.w.row_bytes);
                const uint8_t* src = j.a.w.p + (size_t) mat * j.a.w.mat_bytes + (size_t) (j.a.r0 + tl.row0) * j.a.w.row_bytes;
                mbar_expect_tx(&full[s], bytes);
                bulk_g2s(ring + (size_t) s * TILE_MAX, src, bytes, &full[s]);
                ++it;
            }
        }
        return;
    }
    // consumers
    int it = 0;
    for (int c = B; c < ntiles; c += G) {
        const TmaTile tl = tiles[c];
        const Gemv2Args& j = jobs[tl.job];
        const GemvArgs& a = j.a;
        if (j.skip_neg && tile_mat(j) < 0) continue;
        const int s = it % STAGES; const unsigned ph = (it / STAGES) & 1;
        mbar_wait(&full[s], ph);
        const uint8_t* buf = ring + (size_t) s * TILE_MAX;
        const int wpr = wpr_of(a.w.type, a.w.in), rpp = CW / wpr;
        const int nx = a.w.in / 32;
        const int nrows_job = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        const size_t stride = j.y_stride ? j.y_stride : nrows_job;
        for (int base = 0; base < tl.nrows; base += rpp) {
            const int rl = base + warp / wpr, part = warp % wpr;
            float sum[T] = {};
            if (rl < tl.nrows) {
                const uint8_t* row = buf + (size_t) rl * a.w.row_bytes;
                switch (a.w.type) {
                case WType::Q8_0: tq8_0<T>(row, j.qx, nx, lane, part, wpr, sum); break;
                case WType::Q4_K: tq45_K<T, false>(row, j.qx, nx, lane, sum); break;
                case WType::Q5_K: tq45_K<T, true>(row, j.qx, nx, lane, sum); break;
                default: break;
                }
#pragma unroll
                for (int t = 0; t < T; ++t) sum[t] = wsum(sum[t]);
            }
            if (wpr > 1) {   // 与 k_gemv2 相同：part 0 的 warp 依次加上 part 1.. 的部分和
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < T; ++t) red[t * CW + warp] = sum[t];
                }
                asm volatile("bar.sync 1, %0;" :: "r"(32 * CW));
            }
            if (rl < tl.nrows && lane == 0 && part == 0) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float v = sum[t];
                    for (int p = 1; p < wpr; ++p) v += red[t * CW + warp + p];
                    if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
                    float& y = a.y[t * stride + tl.row0 + rl];
                    if (a.mode == 0) y = v; else y += v;
                }
            }
            if (wpr > 1) asm volatile("bar.sync 1, %0;" :: "r"(32 * CW));   // red 复用前
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
        ++it;
    }
}

}  // namespace

bool gemv2_tma_tiles(const std::vector<Gemv2Args>& jobs, std::vector<TmaTile>& tiles) {
    tiles.clear();
    for (int ji = 0; ji < (int) jobs.size(); ++ji) {
        const Gemv2Args& j = jobs[ji];
        const GemvArgs& a = j.a;
        const WType ty = a.w.type;
        if (!(ty == WType::Q4_K || ty == WType::Q5_K || ty == WType::Q8_0)) return false;
        if (a.xmode != XM_PLAIN || !j.qx) return false;
        if (a.w.row_bytes % 16 || ((uintptr_t) a.w.p) % 16 || (a.mat_ids && a.w.mat_bytes % 16)) return false;
        const int wpr = wpr_of(ty, a.w.in), rpp = CW / wpr;
        if (wpr > CW) return false;
        int per = (int) (TILE_MAX / a.w.row_bytes) / rpp * rpp;   // 每 tile 行数取 rpp 的倍数
        if (per <= 0) return false;
        const int rows = a.nrows < 0 ? a.w.out - a.r0 : a.nrows;
        for (int r = 0; r < rows; r += per) tiles.push_back({ji, r, std::min(per, rows - r)});
    }
    return true;
}

int gemv2_tma_smem() { return 1024 + STAGES * TILE_MAX; }

void gemv2_tma_batch(const Gemv2Args* d_jobs, const TmaTile* d_tiles, int ntiles, int tokens, int grid, cudaStream_t st) {
    if (ntiles <= 0) return;
    static bool init = false;
    if (!init) {
        const int sm = gemv2_tma_smem();
        Q4D_CK(cudaFuncSetAttribute(k_gemv2_tma<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        Q4D_CK(cudaFuncSetAttribute(k_gemv2_tma<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        Q4D_CK(cudaFuncSetAttribute(k_gemv2_tma<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        Q4D_CK(cudaFuncSetAttribute(k_gemv2_tma<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        init = true;
    }
    const int g = std::min(grid, ntiles);
    const int sm = gemv2_tma_smem();
    switch (tokens) {
    case 1: q4d_launch(k_gemv2_tma<1>, g, 32 * (CW + 1), sm, st, d_jobs, d_tiles, ntiles); break;
    case 2: q4d_launch(k_gemv2_tma<2>, g, 32 * (CW + 1), sm, st, d_jobs, d_tiles, ntiles); break;
    case 3: q4d_launch(k_gemv2_tma<3>, g, 32 * (CW + 1), sm, st, d_jobs, d_tiles, ntiles); break;
    case 4: q4d_launch(k_gemv2_tma<4>, g, 32 * (CW + 1), sm, st, d_jobs, d_tiles, ntiles); break;
    default: break;
    }
}

}  // namespace q4d
